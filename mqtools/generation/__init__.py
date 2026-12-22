"""Quiver generation algorithms.

This module provides tools for generating finite and affine Dynkin quivers,
constructing T^sigma_rho(G) theories, and searching through configuration
spaces of star-shaped quivers for valid theories.
"""

from typing import Any

from .connected import (
    ConnectedQuiverDatabase,
    connected_quiver_database,
    generate_connected_multigraphs,
)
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
from .slices import (
    ElementarySliceQuivers,
    OrthosymplecticSliceQuivers,
    elementary_slice_quiver,
    elementary_slice_quivers,
    identify_elementary_slice,
    os_slice_quiver,
    os_slice_quivers,
)
from .spinor_blocks import (
    implosion_quiver,
    spin_magnetic_quiver,
    spinor_free_quiver,
)
from .t_rho_sigma import (
    collapse_partition,
    dominates_partition,
    is_partition,
    r_o_even,
    r_o_odd,
    r_usp,
    slodowy_quiver,
    spaltenstein_dual,
    t_rho_sigma,
    t_so_even,
    t_so_odd,
    t_su,
    t_usp,
    t_usp_prime,
)


_DEPRECATED_RANK_HELPERS = (
    "t_su_ranks",
    "t_so_even_ranks",
    "t_so_odd_ranks",
    "t_usp_ranks",
    "t_usp_prime_ranks",
)


def __getattr__(name: str) -> Any:
    """Resolve deprecated `t_*_ranks` helpers dynamically.

    Args:
        name (str): Requested module attribute name.

    Returns:
        Any: Deprecated rank helper function.

    Raises:
        AttributeError: If `name` is not a recognized attribute.
    """
    if name in _DEPRECATED_RANK_HELPERS:
        import importlib

        _trs = importlib.import_module(".t_rho_sigma", __name__)
        return getattr(_trs, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "AffineDynkinQuivers",
    "ConnectedQuiverDatabase",
    "DynkinDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "ElementarySliceQuivers",
    "OrthosymplecticSliceQuivers",
    "QuotientQuivers",
    "StarQuiverDatabase",
    "TRhoSigmaMerger",
    "affine_dynkin_quiver",
    "affine_dynkin_quivers",
    "collapse_partition",
    "connected_quiver_database",
    "dominates_partition",
    "dynkin_quiver",
    "dynkin_quivers",
    "e7_quiver_database",
    "e8_quiver_database",
    "elementary_slice_quiver",
    "elementary_slice_quivers",
    "generate_connected_multigraphs",
    "get_partitions",
    "identify_elementary_slice",
    "implosion_quiver",
    "is_partition",
    "os_slice_quiver",
    "os_slice_quivers",
    "quotient_quiver",
    "quotient_quivers",
    "r_o_even",
    "r_o_odd",
    "r_usp",
    "slodowy_quiver",
    "spaltenstein_dual",
    "spin_magnetic_quiver",
    "spinor_free_quiver",
    "star_quiver",
    "star_quiver_database",
    "t_rho_sigma",
    "t_so_even",
    "t_so_odd",
    "t_su",
    "t_usp",
    "t_usp_prime",
]
