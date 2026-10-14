"""DEPRECATED: This module is retained solely for backward compatibility.

The monolithic `lieart` module has been decomposed into dedicated
submodules:
  - `mqtools.liealgebras.properties`: Classification, dimensions, ranks,
    and Dynkin conventions.
  - `mqtools.liealgebras.root_space`: Root systems, Cartan matrices,
    Weyl orbits, and reflections.
  - `mqtools.liealgebras.representations`: Representations, Freudenthal
    multiplicities, and invariants.
  - `mqtools.liealgebras.tensor_products`: Direct sums (`RepSum`) and
    Clebsch-Gordan series (`decompose_product`).
  - `mqtools.liealgebras.branching_rules`: Subalgebra embeddings,
    projection matrices, and branching rules.

Please update your imports to import from `mqtools.liealgebras` or the
specific submodule directly. This module will be removed in a future release.
"""

from .branching_rules import (
    BranchingEngine,
    _ParametrizedSpecialEmbeddings,
    decompose_irrep,
    decompose_irrep_by_projection,
    projection_matrix,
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
    Representation,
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


__all__ = [
    # Properties
    "canonicalize_algebra",
    "dim_of",
    "rank_of",
    "find_lie_algebras_by_dimension",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "get_slansky_permutation",
    # Root Space
    "RootSpace",
    "parse_algebra",
    "orbit",
    "dim_orbit",
    "lowest_orbit",
    # Representations
    "Representation",
    "weyl_dimension",
    "find_highest_weights_by_dimension",
    "find_name_by_highest_weights",
    "casimir_invariant",
    "index_of",
    "get_conjugate_weight",
    "get_conjugate_irrep",
    "is_real_irrep",
    "is_complex_irrep",
    "adjoint_highest_weight",
    # Tensor Products
    "RepSum",
    "_repsum_to_slansky",
    "decompose_product",
    # Branching Rules
    "_ParametrizedSpecialEmbeddings",
    "BranchingEngine",
    "projection_matrix",
    "decompose_irrep",
    "decompose_irrep_by_projection",
]
