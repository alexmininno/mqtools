"""Coulomb branch Hilbert series evaluation routines.

Provides algorithms for computing refined and unrefined Coulomb branch
Hilbert series, monopole formula evaluations, and twisted sector averages.
"""

from .core import (
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
)
from .evaluation import (
    _average_twisted_hs,
    _evaluate_hs_coulomb,
    _evaluate_hs_twisted_element,
)
from .hall_littlewood import (
    class_s_hl_index,
    dual_hall_littlewood_polynomial,
    hall_littlewood_polynomial,
    hilbert_series_star_quiver,
    slodowy_slice_hs,
    t_rho_sigma_coulomb_hs,
)
from .utils import (
    delta_contribution,
    estimate_hs_complexity,
    generate_fluxes,
    get_best_cut_vertex,
    local_monopole_dim_2x,
    mixing_dim_2x,
    prefactor,
    prefactor_series_2x,
)


__all__ = [
    "_average_twisted_hs",
    "_evaluate_hs_coulomb",
    "_evaluate_hs_twisted_element",
    "class_s_hl_index",
    "delta_contribution",
    "dual_hall_littlewood_polynomial",
    "estimate_hs_complexity",
    "generate_fluxes",
    "get_best_cut_vertex",
    "hall_littlewood_polynomial",
    "hilbert_series_coulomb_branch",
    "hilbert_series_coulomb_branch_wreathed",
    "hilbert_series_star_quiver",
    "local_monopole_dim_2x",
    "mixing_dim_2x",
    "prefactor",
    "prefactor_series_2x",
    "slodowy_slice_hs",
    "t_rho_sigma_coulomb_hs",
]
