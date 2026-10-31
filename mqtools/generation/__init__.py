"""Quiver generation algorithms.

This module provides tools for generating finite and affine Dynkin quivers,
constructing T^sigma_rho(G) theories, and searching through configuration
spaces of star-shaped quivers for valid theories.
"""

from .dynkin import (
    AffineDynkinQuivers,
    DynkinDiagram,
    affine_dynkin_quiver,
    affine_dynkin_quivers,
    dynkin_quiver,
    dynkin_quivers,
)
from .merging import TRhoSigmaMerger, star_quiver
from .quotients import QuotientQuivers, quotient_quiver, quotient_quivers
from .search import (
    E7QuiverDatabase,
    E8QuiverDatabase,
    StarQuiverDatabase,
    e7_quiver_database,
    e8_quiver_database,
    get_partitions,
    star_quiver_database,
)
from .t_rho_sigma import (
    collapse_partition,
    dominates_partition,
    is_partition,
    r_o_even,
    r_o_odd,
    r_usp,
    spaltenstein_dual,
    t_rho_sigma,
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
    "affine_dynkin_quiver",
    "affine_dynkin_quivers",
    "collapse_partition",
    "dominates_partition",
    "dynkin_quiver",
    "dynkin_quivers",
    "e7_quiver_database",
    "e8_quiver_database",
    "get_partitions",
    "is_partition",
    "quotient_quiver",
    "quotient_quivers",
    "r_o_even",
    "r_o_odd",
    "r_usp",
    "spaltenstein_dual",
    "star_quiver",
    "star_quiver_database",
    "t_rho_sigma",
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
