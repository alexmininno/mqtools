"""Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities
for plethystic exponentials and branch-specific integrations.
"""

import sys

from .branches.coulomb import (
    delta_contribution,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
)
from .branches.higgs import (
    higgs_bifundamental_character,
    hilbert_series_higgs_branch,
)
from .core import _CallableHilbertSeriesModule, hilbert_series
from .utils.hwg import highest_weight_generating_function, hwg_to_hs
from .utils.plethystics import (
    PolySeries,
    pe,
    pef,
    pl,
    plf,
)
from .utils.utils import (
    decompose_series_characters,
    resum_hilbert_series,
    rewrite_in_fugacities,
)


__all__ = [
    "PolySeries",
    "decompose_series_characters",
    "delta_contribution",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "hilbert_series",
    "hilbert_series_coulomb_branch",
    "hilbert_series_coulomb_branch_wreathed",
    "hilbert_series_higgs_branch",
    "hwg_to_hs",
    "pe",
    "pef",
    "pl",
    "plf",
    "resum_hilbert_series",
    "rewrite_in_fugacities",
]

sys.modules[__name__].__class__ = _CallableHilbertSeriesModule

