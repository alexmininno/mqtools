"""
Quiver generation algorithms.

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
    t_su_ranks,
)

__all__ = [
    "TSU",
    "AffineDynkinQuivers",
    "DynkinDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "QuotientQuivers",
    "StarQuiverDatabase",
    "TRhoSigmaMerger",
    "TSO_even",
    "TSO_odd",
    "TUSp",
    "TUSp_prime",
    "dual_partition",
    "get_partitions",
    "t_su_ranks",
]
