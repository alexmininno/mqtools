"""
Algebraic computation tools for Hilbert series.

This module provides tools for group theory, Lie algebras, representation
theory, and invariant measure integration (Haar measures) required to evaluate
the integrands of Hilbert series integrals.
"""

from .lieart import (
    RootSpace,
    Representation,
    weyl_dimension,
    casimir_invariant,
    index_of,
    orbit,
    dim_orbit,
    lowest_orbit,
    parse_algebra,
    dim_of,
    rank_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_lie_algebras_by_dimension,
    RepSum,
    decompose_product,
    decompose_irrep,
    adjoint_highest_weight,
    BranchingEngine,
    projection_matrix,
    decompose_representation,
    find_highest_weights_by_dimension,
    find_name_by_highest_weights,
)

__all__ = [
    "RootSpace",
    "Representation",
    "weyl_dimension",
    "casimir_invariant",
    "index_of",
    "orbit",
    "dim_orbit",
    "lowest_orbit",
    "parse_algebra",
    "dim_of",
    "rank_of",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_lie_algebras_by_dimension",
    "RepSum",
    "decompose_product",
    "decompose_irrep",
    "adjoint_highest_weight",
    "BranchingEngine",
    "projection_matrix",
    "decompose_representation",
    "find_highest_weights_by_dimension",
    "find_name_by_highest_weights",
]
