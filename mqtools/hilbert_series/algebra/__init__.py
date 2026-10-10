"""
Algebraic computation tools for Hilbert series.

This module provides tools for group theory, Lie algebras, representation
theory, and invariant measure integration (Haar measures) required to evaluate
the integrands of Hilbert series integrals.
"""

from .lieart import (
    BranchingEngine,
    Representation,
    RepSum,
    RootSpace,
    adjoint_highest_weight,
    casimir_invariant,
    decompose_irrep,
    decompose_product,
    decompose_representation,
    dim_of,
    dim_orbit,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_highest_weights_by_dimension,
    find_lie_algebras_by_dimension,
    find_name_by_highest_weights,
    index_of,
    lowest_orbit,
    orbit,
    parse_algebra,
    projection_matrix,
    rank_of,
    weyl_dimension,
)

__all__ = [
    "BranchingEngine",
    "RepSum",
    "Representation",
    "RootSpace",
    "adjoint_highest_weight",
    "casimir_invariant",
    "decompose_irrep",
    "decompose_product",
    "decompose_representation",
    "dim_of",
    "dim_orbit",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_highest_weights_by_dimension",
    "find_lie_algebras_by_dimension",
    "find_name_by_highest_weights",
    "index_of",
    "lowest_orbit",
    "orbit",
    "parse_algebra",
    "projection_matrix",
    "rank_of",
    "weyl_dimension",
]
