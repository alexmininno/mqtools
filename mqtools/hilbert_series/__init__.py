"""Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities
for plethystic exponentials and branch-specific integrations.
"""

import inspect
import sys

from . import branches, core, result, utils
from .branches.coulomb import (
    class_s_hl_index,
    delta_contribution,
    dual_hall_littlewood_polynomial,
    estimate_hs_complexity,
    generate_fluxes,
    get_best_cut_vertex,
    hall_littlewood_polynomial,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    hilbert_series_star_quiver,
    local_monopole_dim_2x,
    mixing_dim_2x,
    prefactor,
    prefactor_series_2x,
    slodowy_slice_hs,
    t_rho_sigma_coulomb_hs,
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
    free_hypers_hilbert_series,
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
    "class_s_hl_index",
    "collect_expansion",
    "decompose_branches",
    "decompose_series_characters",
    "delta_contribution",
    "dual_hall_littlewood_polynomial",
    "estimate_hs_complexity",
    "find_cut_vertices",
    "free_hypers_hilbert_series",
    "generate_fluxes",
    "get_best_cut_vertex",
    "get_dynkin",
    "group_isomorphic_branches",
    "hall_littlewood_polynomial",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "hilbert_series",
    "hilbert_series_coulomb_branch",
    "hilbert_series_coulomb_branch_wreathed",
    "hilbert_series_higgs_branch",
    "hilbert_series_higgs_branch_wreathed",
    "hilbert_series_star_quiver",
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
    "slodowy_slice_hs",
    "t_rho_sigma_coulomb_hs",
    "to_latex",
    "to_mathematica",
    "unrefine",
]

_self_mod = sys.modules[__name__]
_self_mod.branches = branches
_self_mod.core = core
_self_mod.result = result
_self_mod.utils = utils
_self_mod.__class__ = _CallableHilbertSeriesModule
_self_mod.__doc__ = hilbert_series.__doc__
_self_mod.__signature__ = inspect.signature(hilbert_series)
