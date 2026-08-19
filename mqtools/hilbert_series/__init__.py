"""
Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb 
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities 
for plethystic exponentials, integration over Haar measures, and branch-specific 
integrations.
"""
from .utils.plethystics import PolySeries, PE, PL, PEF, PLF, plethystic_logarithm_list
from .algebra.group_theory import haar_measure
from .branches.coulomb import hilbert_series_coulomb, delta_contribution, hilbert_series_wreathed_coulomb
from .branches.higgs import hilbert_series_higgs

__all__ = [
    "PolySeries",
    "PE",
    "PL",
    "PEF",
    "PLF",
    "plethystic_logarithm_list",
    "haar_measure",
    "hilbert_series_coulomb",
    "delta_contribution",
    "hilbert_series_higgs",
    "hilbert_series_wreathed_coulomb",
]
