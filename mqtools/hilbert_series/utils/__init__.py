"""Hilbert Series plethystic utilities.

This module provides implementations for Plethystic Exponentials (PE, PEF)
and Plethystic Logarithms (PL, PLF) operating either on SymPy expressions
or optimized dictionary-based PolySeries objects.
"""

from .factorization import (
    decompose_branches,
    find_cut_vertices,
    group_isomorphic_branches,
)
from .hwg import highest_weight_generating_function, hwg_to_hs
from .integration import integrate_series
from .plethystics import (
    PolySeries,
    pe,
    pef,
    pl,
    plf,
)
from .utils import (
    collect_expansion,
    decompose_series_characters,
    free_hypers_hilbert_series,
    omega_z2_replace,
    resum_hilbert_series,
    rewrite_in_fugacities,
    to_latex,
    to_mathematica,
)


__all__ = [
    "PolySeries",
    "collect_expansion",
    "decompose_branches",
    "decompose_series_characters",
    "find_cut_vertices",
    "free_hypers_hilbert_series",
    "group_isomorphic_branches",
    "highest_weight_generating_function",
    "hwg_to_hs",
    "integrate_series",
    "omega_z2_replace",
    "pe",
    "pef",
    "pl",
    "plf",
    "resum_hilbert_series",
    "rewrite_in_fugacities",
    "to_latex",
    "to_mathematica",
]
