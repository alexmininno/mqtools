"""Quiver generation algorithms.

This module provides tools for generating finite and affine Dynkin quivers,
constructing T^sigma_rho(G) theories, and searching through configuration
spaces of star-shaped quivers for valid theories.
"""

from .dynkin import AffineDynkinQuivers, DynkinDiagram
from .merging import TRhoSigmaMerger
from .quotients import QuotientQuivers
from .search import (
    E7QuiverDatabase,
    E8QuiverDatabase,
    StarQuiverDatabase,
    get_partitions,
)
from .t_rho_sigma import (
    TSU,
    TSO_even,
    TSO_odd,
    TUSp,
    TUSp_prime,
    dual_partition,
    t_so_even,
    t_so_odd,
    t_su,
    t_su_ranks,
    t_usp,
    t_usp_prime,
)


# Backward-compatibility aliases (to be removed in a future release):
# TSU -> t_su, TSO_even -> t_so_even, TSO_odd -> t_so_odd,
# TUSp -> t_usp, TUSp_prime -> t_usp_prime

__all__ = [
    "AffineDynkinQuivers",
    "DynkinDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "QuotientQuivers",
    "StarQuiverDatabase",
    "TRhoSigmaMerger",
    "TSO_even",
    "TSO_odd",
    "TSU",
    "TUSp",
    "TUSp_prime",
    "dual_partition",
    "get_partitions",
    "t_so_even",
    "t_so_odd",
    "t_su",
    "t_su_ranks",
    "t_usp",
    "t_usp_prime",
]
