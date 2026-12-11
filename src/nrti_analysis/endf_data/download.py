"""Finds the ENDF/B-VIII.0 neutron library, downloading it on first use.

Only the ``neutrons`` sublibrary of ENDF/B-VIII.0 is read. It is not shipped
with the package (it is 1.2 GB unpacked); :func:`database_root` looks for it
in this order:

1. the folder in the ``NRTI_ENDF_DIR`` environment variable, e.g. a copy
   shared by everyone on a machine;
2. a folder named ``ENDF...`` in the current folder or one above it (as
   in development, next to a checkout of the repository);
3. the user's data folder (:func:`nrti_analysis.paths.data_dir`), where it is
   downloaded to;

and, when none has it, downloads it from the NNDC to the user's data folder
(310 MB, once). Set ``NRTI_ENDF_DOWNLOAD=0`` to raise an error instead, e.g.
on a machine without internet access, and run ``nrti-download-endf`` to
download it ahead of time.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path

from nrti_analysis.paths import data_dir

__all__ = ["database_root", "default_location", "download_database", "main"]

URL = "https://www.nndc.bnl.gov/endf-b8.0/zips/ENDF-B-VIII.0_neutrons.zip"
# The zip has no published checksum, so the one downloaded when this was
# written is pinned: a changed or damaged file is refused.
SHA256 = "a1cced11710eb36690c5ad7b64d414465c5849f5428904049c864e9beca28894"
SIZE = 310_158_456
# the folder the files are in inside the zip
ZIP_FOLDER = "ENDF-B-VIII.0_neutrons/"
# the fewest ENDF files a complete neutrons sublibrary has (it has 557)
MIN_FILES = 550


def default_location() -> Path:
    """Where the database is downloaded to: ``<data folder>/ENDF-B-VIII.0``."""
    return data_dir() / "ENDF-B-VIII.0"


def database_root(download: bool | None = None) -> Path:
    """The root of the ENDF database (the folder holding ``neutrons/``).

    Args:
        download: Whether to download the database when it is not found.
            By default it is, unless ``NRTI_ENDF_DOWNLOAD`` is ``0``.

    Raises:
        FileNotFoundError: If ``NRTI_ENDF_DIR`` does not hold the database,
            or the database is not found and is not downloaded.
        OSError: If the download fails.
    """
    from nrti_analysis.endf_data.local_endf import find_database_root

    override = os.environ.get("NRTI_ENDF_DIR")
    if override:
        root = _search(Path(override).expanduser())
        if root is None:
            raise FileNotFoundError(
                f"NRTI_ENDF_DIR is {override!r}, which holds no ENDF database "
                "(a folder with 'neutrons/n-*.endf' files)."
            )
        return root
    try:
        return find_database_root()
    except FileNotFoundError:
        pass
    root = _search(default_location())
    if root is not None:
        return root
    if download is None:
        download = os.environ.get("NRTI_ENDF_DOWNLOAD", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
    if not download:
        raise FileNotFoundError(
            "Could not find the ENDF/B-VIII.0 neutron library. Run "
            "nrti-download-endf to download it, or set NRTI_ENDF_DIR to a "
            "folder that has it."
        )
    return download_database()


def download_database(
    destination: str | Path | None = None, *, quiet: bool = False
) -> Path:
    """Download the ENDF/B-VIII.0 neutron library and unpack it.

    The zip is checked against its pinned SHA-256 before it is unpacked, and
    the database only appears at ``destination`` once it is complete, so an
    interrupted download leaves nothing behind.

    Args:
        destination: The database root to create (default
            :func:`default_location`); the files go in its ``neutrons``.
        quiet: Whether to leave out the progress messages.

    Returns:
        The database root.

    Raises:
        OSError: If the download fails or the file is not the expected one.
    """
    destination = Path(destination) if destination else default_location()
    say = (lambda *args: None) if quiet else _say
    if _search(destination) == destination:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    say(
        f"Downloading the ENDF/B-VIII.0 neutron library ({SIZE / 1e6:.0f} MB, "
        f"needed once) from {URL} to {destination}"
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        archive = Path(work) / "neutrons.zip"
        digest = _fetch(URL, archive, say)
        if digest != SHA256:
            raise OSError(
                f"The downloaded file's SHA-256 is {digest}, not {SHA256}: it is "
                "damaged or has been changed. Download it by hand and set "
                "NRTI_ENDF_DIR to where it is unpacked."
            )
        say("Unpacking")
        unpacked = Path(work) / "root"
        _unpack(archive, unpacked / "neutrons")
        try:
            os.replace(unpacked, destination)
        except OSError:
            # another process finished first; keep its copy
            if _search(destination) != destination:
                raise
    say(f"The ENDF database is in {destination}")
    return destination


def _fetch(url: str, path: Path, say) -> str:
    """Download ``url`` to ``path``; returns the file's SHA-256."""
    from nrti_analysis import __version__

    request = urllib.request.Request(
        url, headers={"User-Agent": f"nrti-analysis/{__version__}"}
    )
    digest = hashlib.sha256()
    done = 0
    reported = 0
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        path.open("wb") as out,
    ):
        total = int(response.headers.get("Content-Length") or SIZE)
        while chunk := response.read(1 << 20):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            percent = 100 * done // total
            if percent >= reported + 10:
                reported = percent - percent % 10
                say(f"  {reported}% ({done / 1e6:.0f} of {total / 1e6:.0f} MB)")
    if done != total:
        raise OSError(f"The download stopped after {done} of {total} bytes.")
    return digest.hexdigest()


def _unpack(archive: Path, neutrons: Path) -> None:
    """Unpack the files of the zip's neutrons folder into ``neutrons``."""
    neutrons.mkdir(parents=True)
    count = 0
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            name = member.filename
            if member.is_dir() or not name.startswith(ZIP_FOLDER):
                continue
            leaf = name[len(ZIP_FOLDER) :]
            # only plain file names: nothing can be written outside the folder
            if not leaf or "/" in leaf or "\\" in leaf or leaf.startswith("."):
                continue
            with bundle.open(member) as source, (neutrons / leaf).open("wb") as out:
                shutil.copyfileobj(source, out)
            count += leaf.endswith(".endf")
    if count < MIN_FILES:
        raise OSError(
            f"The zip holds {count} ENDF files, not the {MIN_FILES}+ of the "
            "neutron library."
        )


def _search(path: Path) -> Path | None:
    """The database root at or just inside ``path``, or None."""
    for level in (path, *(p for p in sorted(path.glob("*")) if p.is_dir())):
        neutrons = level / "neutrons"
        if neutrons.is_dir() and any(neutrons.glob("n-*.endf")):
            return level
    return None


def _say(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    """Download the ENDF database ahead of its first use."""
    parser = argparse.ArgumentParser(
        description="Download the ENDF/B-VIII.0 neutron library (310 MB) that "
        "the fit and the calibration use. Without this it is downloaded the "
        "first time it is needed."
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=None,
        help=f"Where to put it (default {default_location()}). Set NRTI_ENDF_DIR "
        "to this folder for it to be found anywhere else than the default.",
    )
    args = parser.parse_args(argv)
    try:
        download_database(args.destination)
    except OSError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
