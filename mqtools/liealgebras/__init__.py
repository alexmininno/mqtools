"""Lie algebra and representation theory toolkit.

This package provides algorithms for root systems, Weyl reflections, weight
generation, character computation, Haar measure integration, and branching rules
for semi-simple Lie algebras and direct product groups.
"""

from . import (
    branching_rules,
    characters,
    lieart,
    nilpotent_orbits,
    properties,
    representations,
    root_space,
    tensor_products,
)
from .branching_rules import (
    BranchingEngine,
    _ParametrizedSpecialEmbeddings,
    decompose_irrep,
    decompose_irrep_by_projection,
    projection_matrix,
)
from .characters import (
    FindWeylMapping,
    FugRep,
    FugRoots,
    GetAdjointChar,
    IdentifyAndMap,
    MakeItCharacter,
    StarProduct,
    TFRep,
    adjoint_character,
    character_decomposition,
    find_fugacity_mapping,
    haar_measure,
    highest_weights_from,
    identify_algebra,
    irrep_character,
    make_character,
    monomial_coefficient,
    star_product,
)

# Backward-compatibility aliases (to be removed in a future release):
# FindWeylMapping -> find_fugacity_mapping
# GetAdjointChar -> adjoint_character
# IdentifyAndMap -> identify_algebra
# MakeItCharacter -> make_character / adjoint_character
# StarProduct -> star_product
# TFRep -> irrep_character
# FugRoots, FugRep -> internal private helpers
from .nilpotent_orbits import (
    EXCEPTIONAL_ORBITS,
    NilpotentOrbit,
    NilpotentOrbitCatalog,
    classical_partition_to_weighted_dynkin,
    dual_partition,
)
from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_lie_algebras_by_dimension,
    get_slansky_permutation,
    rank_of,
)
from .representations import (
    HighestWeight,
    Representation,
    RepresentationList,
    adjoint_highest_weight,
    casimir_invariant,
    find_highest_weights_by_dimension,
    find_name_by_highest_weights,
    get_conjugate_irrep,
    get_conjugate_weight,
    index_of,
    is_complex_irrep,
    is_real_irrep,
    weyl_dimension,
)
from .root_space import (
    RootSpace,
    dim_orbit,
    lowest_orbit,
    orbit,
    parse_algebra,
)
from .tensor_products import (
    RepSum,
    _repsum_to_slansky,
    decompose_product,
)


# Convenience alias for branching_rules
branchingrules = branching_rules


__all__ = [
    # Submodules
    "branching_rules",
    "branchingrules",
    "characters",
    "lieart",
    "nilpotent_orbits",
    "properties",
    "representations",
    "root_space",
    "tensor_products",
    # Nilpotent Orbits
    "EXCEPTIONAL_ORBITS",
    "NilpotentOrbit",
    "NilpotentOrbitCatalog",
    "classical_partition_to_weighted_dynkin",
    "dual_partition",
    # Branching Rules
    "BranchingEngine",
    "_ParametrizedSpecialEmbeddings",
    "decompose_irrep",
    "decompose_irrep_by_projection",
    "projection_matrix",
    # Characters
    "FindWeylMapping",
    "FugRep",
    "FugRoots",
    "GetAdjointChar",
    "IdentifyAndMap",
    "MakeItCharacter",
    "StarProduct",
    "TFRep",
    "adjoint_character",
    "character_decomposition",
    "find_fugacity_mapping",
    "haar_measure",
    "highest_weights_from",
    "identify_algebra",
    "irrep_character",
    "make_character",
    "monomial_coefficient",
    "star_product",
    # Properties
    "canonicalize_algebra",
    "dim_of",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_lie_algebras_by_dimension",
    "get_slansky_permutation",
    "rank_of",
    # Representations
    "HighestWeight",
    "Representation",
    "RepresentationList",
    "adjoint_highest_weight",
    "casimir_invariant",
    "find_highest_weights_by_dimension",
    "find_name_by_highest_weights",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "index_of",
    "is_complex_irrep",
    "is_real_irrep",
    "weyl_dimension",
    # Root Space
    "RootSpace",
    "dim_orbit",
    "lowest_orbit",
    "orbit",
    "parse_algebra",
    # Tensor Products
    "RepSum",
    "_repsum_to_slansky",
    "decompose_product",
]
