"""Tests for finding the ENDF database and downloading it on first use."""

import hashlib
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from nrti_analysis import paths
from nrti_analysis.endf_data import download


def _zip(path: Path, names: list[str]) -> Path:
    """A zip shaped like the NNDC's, with the given files in its folder."""
    with zipfile.ZipFile(path, "w") as bundle:
        for name in names:
            bundle.writestr(name, f"contents of {name}")
    return path


def _neutron_files(n: int) -> list[str]:
    return [f"{download.ZIP_FOLDER}n-{i:03d}_X_{i:03d}.endf" for i in range(n)]


class DownloadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        names = [*_neutron_files(3), download.ZIP_FOLDER + "README.txt"]
        self.archive = _zip(self.folder / "neutrons.zip", names)
        digest = hashlib.sha256(self.archive.read_bytes()).hexdigest()
        for name, value in (
            ("URL", self.archive.as_uri()),
            ("SHA256", digest),
            ("SIZE", self.archive.stat().st_size),
            ("MIN_FILES", 3),
        ):
            patcher = mock.patch.object(download, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_the_neutron_files_are_unpacked_into_the_destination(self):
        root = download.download_database(self.folder / "ENDF", quiet=True)
        self.assertEqual(root, self.folder / "ENDF")
        files = sorted(p.name for p in (root / "neutrons").iterdir())
        self.assertEqual(len([f for f in files if f.endswith(".endf")]), 3)
        self.assertIn("README.txt", files)

    def test_a_changed_file_is_refused_and_leaves_nothing(self):
        with (
            mock.patch.object(download, "SHA256", "0" * 64),
            self.assertRaises(OSError),
        ):
            download.download_database(self.folder / "ENDF", quiet=True)
        self.assertFalse((self.folder / "ENDF").exists())
        # nor any leftover download
        self.assertEqual(
            sorted(p.name for p in self.folder.iterdir()), ["neutrons.zip"]
        )

    def test_a_zip_without_the_library_is_refused(self):
        with (
            mock.patch.object(download, "MIN_FILES", 10),
            self.assertRaises(OSError),
        ):
            download.download_database(self.folder / "ENDF", quiet=True)
        self.assertFalse((self.folder / "ENDF").exists())

    def test_files_outside_the_neutrons_folder_are_left_out(self):
        names = [
            *_neutron_files(3),
            "elsewhere/n-999_Y_999.endf",
            download.ZIP_FOLDER + "../escape.endf",
        ]
        unpacked = self.folder / "out" / "neutrons"
        download._unpack(_zip(self.folder / "odd.zip", names), unpacked)
        self.assertEqual(len(list(unpacked.iterdir())), 3)
        self.assertFalse((self.folder / "out" / "escape.endf").exists())

    def test_an_existing_database_is_not_downloaded_again(self):
        root = download.download_database(self.folder / "ENDF", quiet=True)
        with mock.patch.object(download, "_fetch") as fetch:
            self.assertEqual(download.download_database(root, quiet=True), root)
        fetch.assert_not_called()


class DatabaseRootTests(unittest.TestCase):
    """Where database_root looks, with the current folder holding no database."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        cwd = os.getcwd()
        os.chdir(self.folder)
        self.addCleanup(os.chdir, cwd)
        environment = {"NRTI_DATA_DIR": str(self.folder / "data")}
        patcher = mock.patch.dict(os.environ, environment)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("NRTI_ENDF_DIR", None)
        os.environ.pop("NRTI_ENDF_DOWNLOAD", None)

    def _database(self, root: Path) -> Path:
        (root / "neutrons").mkdir(parents=True)
        (root / "neutrons" / "n-001_H_001.endf").write_text("")
        return root

    def test_the_environment_variable_comes_first(self):
        root = self._database(self.folder / "shared" / "ENDF-B-VIII.0")
        os.environ["NRTI_ENDF_DIR"] = str(self.folder / "shared")
        self.assertEqual(download.database_root(download=False), root)

    def test_a_wrong_environment_variable_is_an_error(self):
        os.environ["NRTI_ENDF_DIR"] = str(self.folder / "nothing")
        with self.assertRaises(FileNotFoundError):
            download.database_root()

    def test_a_downloaded_copy_is_found(self):
        root = self._database(download.default_location())
        self.assertEqual(download.database_root(download=False), root)

    def test_it_is_downloaded_when_missing(self):
        with mock.patch.object(download, "download_database") as fetch:
            fetch.return_value = Path("downloaded")
            self.assertEqual(download.database_root(), Path("downloaded"))

    def test_the_download_can_be_turned_off(self):
        os.environ["NRTI_ENDF_DOWNLOAD"] = "0"
        with (
            mock.patch.object(download, "download_database") as fetch,
            self.assertRaises(FileNotFoundError),
        ):
            download.database_root()
        fetch.assert_not_called()


class PathsTests(unittest.TestCase):
    def test_the_folders_can_be_moved(self):
        with mock.patch.dict(os.environ, {"NRTI_DATA_DIR": "d", "NRTI_CACHE_DIR": "c"}):
            self.assertEqual(paths.data_dir(), Path("d"))
            self.assertEqual(paths.cache_dir("templates"), Path("c") / "templates")

    def test_the_folders_are_outside_the_package(self):
        package = Path(paths.__file__).parent
        with mock.patch.dict(os.environ):
            os.environ.pop("NRTI_DATA_DIR", None)
            os.environ.pop("NRTI_CACHE_DIR", None)
            for folder in (paths.data_dir(), paths.cache_dir()):
                self.assertNotIn(package, folder.parents)


if __name__ == "__main__":
    unittest.main()
