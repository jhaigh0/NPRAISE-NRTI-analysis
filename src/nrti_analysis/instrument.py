"""The instruments the analysis knows, and what it reads from a run's file.

Most of what the analysis needs about an instrument comes from the run
itself: its energy bins, its flux (the empty run), and, for a Mantid file,
the flight path its energies were converted with. An :class:`Instrument`
holds only what the data cannot tell: the parts of the energy resolution
that belong to the instrument, the name of its detector bank, and the
geometry to use when a run carries none.

The instrument of a Mantid file is found from the name of its instrument
(:func:`instrument_of`). For runs given as arrays it is :data:`DEFAULT`
unless another is named.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "DEFAULT",
    "INSTRUMENTS",
    "LUMACAM",
    "NGEM",
    "Instrument",
    "flight_path_of",
    "get_instrument",
    "instrument_of",
]

_ANALYSIS = Path(__file__).with_name("analysis")


@dataclass(frozen=True)
class Instrument:
    """The constants of an instrument that a run's data does not hold.

    Attributes:
        name: The short name, as given to ``instrument=``.
        mantid_name: The instrument's name in Mantid files, by which a
            run's instrument is recognised.
        source_distance: The distance from the moderator to the sample, in
            metres.
        detector_distance: The distance from the sample to the detector, in
            metres. With ``source_distance``, the geometry used to convert
            time of flight to energy when a run carries none.
        time_bin: The width of the raw time-of-flight bins, in seconds, or
            0 when the run's own energy bins are its only binning. A run
            whose file sets its own frame width uses that instead.
        moderator_pulse: The Gaussian spread of the times of flight, in
            seconds: the moderator pulse and any other timing spread.
        detector_width: The part of the energy resolution that is the
            same fraction of the energy at every energy, as a relative
            Gaussian width.
        detector_bank: The name of the detector bank in Mantid files, whose
            pixels make the image.
        flux: An empty-beam run of the instrument (``.npz``) whose spectrum
            gives the shape of its flux, used where a run has no empty run
            of its own, or None to take the flux as flat.
        time_offset: The true time of flight minus the recorded one, in
            seconds. The LumaCam loader applies it when it converts the
            frames to energy; for runs converted elsewhere (by Mantid), the
            pipeline applies it with the energy scale.
        frame_range: For a camera that saves one image per time frame, the
            span of time its frames cover, in seconds: a run's frames are
            this over their number wide. 0 when the frames are always
            ``time_bin`` wide.
    """

    name: str
    mantid_name: str
    source_distance: float
    detector_distance: float
    time_bin: float
    moderator_pulse: float
    detector_width: float
    detector_bank: str
    flux: Path | None
    time_offset: float = 0.0
    frame_range: float = 0.0

    @property
    def flight_path(self) -> float:
        """The distance from the moderator to the detector, in metres."""
        return self.source_distance + self.detector_distance


# The nGEM detector on the INES beamline at ISIS. The resolution was
# measured with scripts/measure_resolution.py from the widths of 121 single
# dips from 2 to 330 eV in four runs (Au, Ta, In, Hg).
# The time offset was measured from the shifts of single dips from 1 to
# 480 eV in five runs (Au, Ta, In, W, Hg), which grow with the neutron
# speed as a 0.75 us offset makes them.
NGEM = Instrument(
    name="ngem",
    mantid_name="NGEM",
    source_distance=22.8,
    detector_distance=0.63,
    time_bin=0.0,
    moderator_pulse=250.0e-9,
    detector_width=0.0020,
    detector_bank="main-detector-bank",
    flux=_ANALYSIS / "open_beam_flux.npz",
    time_offset=0.75e-6,
)

# The LumaCam event camera on INES. Its runs are saved as one image per time
# frame, the frames covering 2 ms (2000 frames of 1 us, or 4000 of 0.5 us).
# The time offset was measured from the Au, Ta, In and Ag resonances between
# 1 and 500 eV, whose shifts from ENDF grow with the neutron speed as a 1 us
# offset makes them. The resolution was measured with
# scripts/measure_resolution.py from the widths of 34 single dips from 4 to
# 310 eV in four runs (Au, Ta, In, Ag) with 1 us frames.
LUMACAM = Instrument(
    name="lumacam",
    mantid_name="LUMACAM",
    source_distance=22.8,
    detector_distance=0.63,
    time_bin=1.0e-6,
    moderator_pulse=500.0e-9,
    detector_width=0.0050,
    detector_bank="",
    flux=_ANALYSIS / "lumacam_flux.npz",
    time_offset=1.0e-6,
    frame_range=2.0e-3,
)

INSTRUMENTS = {instrument.name: instrument for instrument in (NGEM, LUMACAM)}

# The instrument of runs that do not say which they are from.
DEFAULT = NGEM


def get_instrument(instrument: str | Instrument | None = None) -> Instrument:
    """An instrument by its name, or :data:`DEFAULT` for None.

    Raises:
        ValueError: If no instrument has that name.
    """
    if instrument is None:
        return DEFAULT
    if isinstance(instrument, Instrument):
        return instrument
    key = str(instrument).lower()
    for known in INSTRUMENTS.values():
        if key in (known.name, known.mantid_name.lower()):
            return known
    raise ValueError(
        f"Unknown instrument {instrument!r}; the known ones are "
        f"{', '.join(INSTRUMENTS)}."
    )


def instrument_of(ws) -> Instrument | None:
    """The instrument of a Mantid workspace, or None if it is not one we know."""
    name = ws.getInstrument().getName()
    for known in INSTRUMENTS.values():
        if name.lower() in (known.name, known.mantid_name.lower()):
            return known
    return None


def flight_path_of(ws) -> float | None:
    """The flight path a workspace's geometry gives, in metres, or None.

    This is the moderator-sample distance plus the median sample-detector
    distance of its pixels: the path a conversion from time of flight to
    energy with that geometry used.
    """
    try:
        info = ws.spectrumInfo()
        l1 = float(info.l1())
        l2 = [
            info.l2(i)
            for i in range(len(info))
            if info.hasDetectors(i) and not info.isMonitor(i)
        ]
    except (AttributeError, RuntimeError):
        return None
    if not l2 or l1 <= 0:
        return None
    return l1 + float(np.median(l2))
