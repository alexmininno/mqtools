"""Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities
for plethystic exponentials and branch-specific integrations.
"""

import sys

from .branches.coulomb import (
    delta_contribution,
    estimate_hs_complexity,
    generate_fluxes,
    get_best_cut_vertex,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    local_monopole_dim_2x,
    mixing_dim_2x,
    prefactor,
    prefactor_series_2x,
)
from .branches.higgs import (
    ResPoly,
    get_dynkin,
    higgs_bifundamental_character,
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
)
from .core import _CallableHilbertSeriesModule, hilbert_series
from .result import SeriesResult, unrefine
from .utils.factorization import (
    decompose_branches,
    find_cut_vertices,
    group_isomorphic_branches,
)
from .utils.hwg import highest_weight_generating_function, hwg_to_hs
from .utils.integration import integrate_series
from .utils.plethystics import (
    PolySeries,
    pe,
    pef,
    pl,
    plf,
)
from .utils.utils import (
    collect_expansion,
    decompose_series_characters,
    omega_z2_replace,
    resum_hilbert_series,
    rewrite_in_fugacities,
    to_latex,
    to_mathematica,
)


__all__ = [
    "PolySeries",
    "ResPoly",
    "SeriesResult",
    "collect_expansion",
    "decompose_branches",
    "decompose_series_characters",
    "delta_contribution",
    "estimate_hs_complexity",
    "find_cut_vertices",
    "generate_fluxes",
    "get_best_cut_vertex",
    "get_dynkin",
    "group_isomorphic_branches",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "hilbert_series",
    "hilbert_series_coulomb_branch",
    "hilbert_series_coulomb_branch_wreathed",
    "hilbert_series_higgs_branch",
    "hilbert_series_higgs_branch_wreathed",
    "hwg_to_hs",
    "integrate_series",
    "local_monopole_dim_2x",
    "mixing_dim_2x",
    "omega_z2_replace",
    "pe",
    "pef",
    "pl",
    "plf",
    "prefactor",
    "prefactor_series_2x",
    "resum_hilbert_series",
    "rewrite_in_fugacities",
    "to_latex",
    "to_mathematica",
    "unrefine",
]

sys.modules[__name__].__class__ = _CallableHilbertSeriesModule
