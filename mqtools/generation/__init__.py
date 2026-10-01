"""
Quiver generation algorithms.

This module provides tools for generating finite and affine Dynkin quivers, 
constructing T^sigma_rho(G) theories, and searching through configuration 
spaces of star-shaped quivers for valid theories.
"""

from .t_rho_sigma import TSU, dual_partition, t_su_ranks, TSO_even, TSO_odd, TUSp, TUSp_prime
from .merging import TRhoSigmaMerger
from .dynkin import AffineDynkinQuivers, DynkinDiagram
from .quotients import QuotientQuivers
from .search import (
    StarQuiverDatabase,
    E8QuiverDatabase,
    E7QuiverDatabase,
    get_partitions,
)

__all__ = [
    "TSU",
    "dual_partition",
    "t_su_ranks",
    "TSO_even",
    "TSO_odd",
    "TUSp",
    "TUSp_prime",
    "TRhoSigmaMerger",
    "AffineDynkinQuivers",
    "DynkinDiagram",
    "QuotientQuivers",
    "StarQuiverDatabase",
    "E8QuiverDatabase",
    "E7QuiverDatabase",
    "get_partitions",
]
