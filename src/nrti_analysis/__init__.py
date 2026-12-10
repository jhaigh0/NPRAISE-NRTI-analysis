"""Identify the elements in neutron resonance transmission imaging (NRTI) data.

To analyse a run from a script, use :class:`NRTIAnalysis`::

    from nrti_analysis import NRTIAnalysis

    result = NRTIAnalysis(sample="sample.nxs", empty="empty.nxs", fit=True).run()
    print(result.summary())

The package has three parts:

- :mod:`nrti_analysis.loading`: loading and normalising the sample and empty runs.
- :mod:`nrti_analysis.analysis`: segmenting the image into regions, fitting their
  spectra and classifying them.
- :mod:`nrti_analysis.endf_data`: reading the ENDF cross-sections that the fits
  and the synthetic training data are built from.
"""

__version__ = "0.1.0"

from nrti_analysis.pipeline import AnalysisResult, NRTIAnalysis

__all__ = ["AnalysisResult", "NRTIAnalysis", "__version__"]
