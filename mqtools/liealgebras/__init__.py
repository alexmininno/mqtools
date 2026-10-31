"""Lie algebra and representation theory toolkit.

This package provides algorithms for root systems, Weyl reflections, weight
generation, character computation, Haar measure integration, and branching rules
for semi-simple Lie algebras and direct product groups.
"""

from . import (
    branching_rules,
    characters,
    plotting,
    properties,
    representations,
    root_space,
    tensor_products,
)
from . import (
    nilpotent_orbits as _nilpotent_orbits_mod,
)
from .branching_rules import (
    BranchingEngine,
    _ParametrizedSpecialEmbeddings,
    decompose_irrep,
    decompose_irrep_by_projection,
    get_subalgebras,
    projection_matrix,
)
from .characters import (
    AlgebraMatch,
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
from .nilpotent_orbits import (
    EXCEPTIONAL_ORBITS,
    NilpotentOrbit,
    NilpotentOrbitCatalog,
    NilpotentOrbitList,
    classical_partition_to_weighted_dynkin,
    dim_so,
    dim_su,
    dim_usp,
    get_nilpotent_orbit,
    identify_classical,
    identify_nilpotent_orbit,
    nilpotent_orbits,
)
from .plotting import (
    plot_branching,
    plot_dynkin,
    plot_dynkins,
    plot_roots,
    plot_weights,
)
from .properties import (
    affine_marks,
    canonicalize_algebra,
    coxeter_number,
    dim_of,
    dimension_of,
    dual_coxeter_number,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_lie_algebras_by_dimension,
    get_slansky_permutation,
    kac_marks,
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
    irrep,
    is_complex_irrep,
    is_real_irrep,
    resolve_representation,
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


nilpotent_orbits.__dict__.update(
    {
        k: v
        for k, v in _nilpotent_orbits_mod.__dict__.items()
        if not k.startswith("__")
    }
)


__all__ = [
    # Submodules
    "branching_rules",
    "characters",
    "nilpotent_orbits",
    "plotting",
    "properties",
    "representations",
    "root_space",
    "tensor_products",
    # Nilpotent Orbits
    "EXCEPTIONAL_ORBITS",
    "NilpotentOrbit",
    "NilpotentOrbitCatalog",
    "NilpotentOrbitList",
    "classical_partition_to_weighted_dynkin",
    "dim_so",
    "dim_su",
    "dim_usp",
    "get_nilpotent_orbit",
    "identify_classical",
    "identify_nilpotent_orbit",
    "nilpotent_orbits",
    # Branching Rules
    "BranchingEngine",
    "_ParametrizedSpecialEmbeddings",
    "decompose_irrep",
    "decompose_irrep_by_projection",
    "get_subalgebras",
    "projection_matrix",
    # Characters
    "AlgebraMatch",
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
    # Plotting
    "plot_branching",
    "plot_dynkin",
    "plot_dynkins",
    "plot_roots",
    "plot_weights",
    # Properties
    "affine_marks",
    "canonicalize_algebra",
    "coxeter_number",
    "dim_of",
    "dimension_of",
    "dual_coxeter_number",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_lie_algebras_by_dimension",
    "get_slansky_permutation",
    "kac_marks",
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
    "irrep",
    "is_complex_irrep",
    "is_real_irrep",
    "resolve_representation",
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
