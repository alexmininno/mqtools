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
    collapse_partition,
    is_partition,
    r_o_even,
    r_o_odd,
    r_usp,
    spaltenstein_dual,
    t_so_even,
    t_so_even_ranks,
    t_so_odd,
    t_so_odd_ranks,
    t_su,
    t_su_ranks,
    t_usp,
    t_usp_prime,
    t_usp_prime_ranks,
    t_usp_ranks,
)


__all__ = [
    "AffineDynkinQuivers",
    "DynkinDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "QuotientQuivers",
    "StarQuiverDatabase",
    "TRhoSigmaMerger",
    "collapse_partition",
    "get_partitions",
    "is_partition",
    "r_o_even",
    "r_o_odd",
    "r_usp",
    "spaltenstein_dual",
    "t_so_even",
    "t_so_even_ranks",
    "t_so_odd",
    "t_so_odd_ranks",
    "t_su",
    "t_su_ranks",
    "t_usp",
    "t_usp_prime",
    "t_usp_prime_ranks",
    "t_usp_ranks",
]
