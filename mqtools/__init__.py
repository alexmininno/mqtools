"""mqtools - Magnetic Quiver Tools.

This package provides a comprehensive set of tools for generating, analyzing,
and computing the properties (such as Hilbert Series, Higgs/Coulomb branch
dimensions) of quiver gauge theories, alongside machine learning integrations.

Modules and Classes:
    - Quiver: Core structure representing a quiver graph.
    - QuiverNode: Data structure for individual gauge nodes.
    - QuiverDeformer: Engine for computing quiver subtractions and transitions.
    - TSU, TRhoSigmaMerger: Generation tools for star-shaped quivers.
    - HasseDiagram: Structure for mapping deformation transitions.
"""

# Import modules so they are accessible as mqtools.submodule
# Backward-compatibility aliases (to be removed in a future release)
import sys

from . import (
    analysis,
    core,
    deformation,
    diagrams,
    generation,
    liealgebras,
    physics,
    plotting,
    quiver,
)
from .analysis import (
    are_isomorphic,
    compute_connection,
    find_all_subgroups,
    find_center_node,
    generate_subgroup,
    get_generating_partitions,
    get_legs_lengths,
    get_symmetries,
    get_wl_hash,
    is_e_shaped,
    is_scaled_affine,
    is_star_shaped,
)
from .core import CoreQuiver, QuiverNode
from .deformation import (
    BaseQuotientSubtraction,
    ClassicalQuotientSubtraction,
    OrthosymplecticQuotientSubtraction,
    QuiverDeformer,
    QuiverSubtraction,
    SubQuiver,
    SubQuiverIterator,
    UnitaryQuotientSubtraction,
)
from .diagrams import DeformerDiagram, HasseDiagram, interactive_spine_plot
from .generation import (
    TSU,
    E7QuiverDatabase,
    E8QuiverDatabase,
    QuotientQuivers,
    StarQuiverDatabase,
    TRhoSigmaMerger,
    TSO_even,
    TSO_odd,
    TUSp,
    TUSp_prime,
    t_so_even,
    t_so_odd,
    t_su,
    t_usp,
    t_usp_prime,
)
from .hilbert_series import (
    PE,
    PEF,
    PL,
    PLF,
    PolySeries,
    decompose_series_characters,
    delta_contribution,
    higgs_bifundamental_character,
    highest_weight_generating_function,
    hilbert_series,
    hilbert_series_coulomb,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    hilbert_series_coulomb_wreathed,
    hilbert_series_higgs,
    hilbert_series_higgs_branch,
    hilbert_series_wreathed_coulomb,
    hwg_to_hs,
    pe,
    pef,
    pl,
    plf,
    rewrite_in_fugacities,
)
from .liealgebras import (
    BranchingEngine,
    FindWeylMapping,
    FugRep,
    FugRoots,
    GetAdjointChar,
    HighestWeight,
    IdentifyAndMap,
    MakeItCharacter,
    Representation,
    RepresentationList,
    RepSum,
    RootSpace,
    StarProduct,
    TFRep,
    _ParametrizedSpecialEmbeddings,
    _repsum_to_slansky,
    adjoint_character,
    adjoint_highest_weight,
    branching_rules,
    branchingrules,
    canonicalize_algebra,
    casimir_invariant,
    character_decomposition,
    characters,
    decompose_irrep,
    decompose_irrep_by_projection,
    decompose_product,
    dim_of,
    dim_orbit,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_fugacity_mapping,
    find_highest_weights_by_dimension,
    find_lie_algebras_by_dimension,
    find_name_by_highest_weights,
    get_conjugate_irrep,
    get_conjugate_weight,
    get_slansky_permutation,
    haar_measure,
    highest_weights_from,
    identify_algebra,
    index_of,
    irrep_character,
    is_complex_irrep,
    is_real_irrep,
    lieart,
    lowest_orbit,
    make_character,
    monomial_coefficient,
    orbit,
    parse_algebra,
    projection_matrix,
    properties,
    rank_of,
    representations,
    root_space,
    star_product,
    tensor_products,
    weyl_dimension,
)
from .liealgebras.nilpotent_orbits import (
    EXCEPTIONAL_ORBITS,
    NilpotentOrbit,
    NilpotentOrbitCatalog,
    classical_partition_to_weighted_dynkin,
)
from .physics import (
    classify_quiver,
    compute_excess,
    dim_cb,
    dim_hb,
    validate_excess,
)
from .plotting import plot_quiver
from .quiver import Quiver
from .utils import dual_partition


# Backward-compatibility aliases (to be removed in a future release)
algebra = liealgebras
liealgebra = liealgebras
nilpotent_orbits = liealgebras.nilpotent_orbits
sys.modules["mqtools.algebra"] = liealgebras
sys.modules["mqtools.liealgebra"] = liealgebras
sys.modules["mqtools.nilpotent_orbits"] = liealgebras.nilpotent_orbits
sys.modules["mqtools.nilpotent_orbits.catalog"] = liealgebras.nilpotent_orbits
sys.modules["mqtools.algebra.characters"] = liealgebras.characters
sys.modules["mqtools.liealgebra.characters"] = liealgebras.characters
sys.modules["mqtools.algebra.lieart"] = liealgebras.lieart
sys.modules["mqtools.liealgebra.lieart"] = liealgebras.lieart
sys.modules["mqtools.algebra.branching_rules"] = liealgebras.branching_rules
sys.modules["mqtools.liealgebra.branching_rules"] = liealgebras.branching_rules
sys.modules["mqtools.algebra.branchingrules"] = liealgebras.branching_rules
sys.modules["mqtools.liealgebra.branchingrules"] = liealgebras.branching_rules
sys.modules["mqtools.algebra.properties"] = liealgebras.properties
sys.modules["mqtools.liealgebra.properties"] = liealgebras.properties
sys.modules["mqtools.algebra.representations"] = liealgebras.representations
sys.modules["mqtools.liealgebra.representations"] = liealgebras.representations
sys.modules["mqtools.algebra.root_space"] = liealgebras.root_space
sys.modules["mqtools.liealgebra.root_space"] = liealgebras.root_space
sys.modules["mqtools.algebra.tensor_products"] = liealgebras.tensor_products
sys.modules["mqtools.liealgebra.tensor_products"] = liealgebras.tensor_products


# Backward-compatibility aliases (to be removed in a future release):
# PE -> pe, PL -> pl, PEF -> pef, PLF -> plf
# TSU -> t_su, TSO_even -> t_so_even, TSO_odd -> t_so_odd
# TUSp -> t_usp, TUSp_prime -> t_usp_prime
# FindWeylMapping -> find_fugacity_mapping
# GetAdjointChar -> adjoint_character
# IdentifyAndMap -> identify_algebra
# MakeItCharacter -> make_character / adjoint_character
# StarProduct -> star_product
# TFRep -> irrep_character
# FugRoots, FugRep -> internal private helpers

__all__ = [
    "PE",
    "PEF",
    "PL",
    "PLF",
    "TSO_even",
    "TSO_odd",
    "TSU",
    "TUSp",
    "TUSp_prime",
    "BaseQuotientSubtraction",
    "BranchingEngine",
    "ClassicalQuotientSubtraction",
    "CoreQuiver",
    "DeformerDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "FindWeylMapping",
    "FugRep",
    "FugRoots",
    "GetAdjointChar",
    "HasseDiagram",
    "HighestWeight",
    "IdentifyAndMap",
    "MakeItCharacter",
    "NilpotentOrbitCatalog",
    "OrthosymplecticQuotientSubtraction",
    "PolySeries",
    "Quiver",
    "QuiverDeformer",
    "QuiverNode",
    "QuiverSubtraction",
    "QuotientQuivers",
    "RepSum",
    "Representation",
    "RepresentationList",
    "RootSpace",
    "StarProduct",
    "StarQuiverDatabase",
    "SubQuiver",
    "SubQuiverIterator",
    "TFRep",
    "TRhoSigmaMerger",
    "UnitaryQuotientSubtraction",
    "_ParametrizedSpecialEmbeddings",
    "_repsum_to_slansky",
    "adjoint_character",
    "adjoint_highest_weight",
    "algebra",
    "analysis",
    "are_isomorphic",
    "branching_rules",
    "branchingrules",
    "canonicalize_algebra",
    "casimir_invariant",
    "character_decomposition",
    "characters",
    "classify_quiver",
    "compute_connection",
    "compute_excess",
    "core",
    "decompose_irrep",
    "decompose_irrep_by_projection",
    "decompose_product",
    "decompose_series_characters",
    "deformation",
    "delta_contribution",
    "diagrams",
    "dim_cb",
    "dim_hb",
    "dim_of",
    "dim_orbit",
    "dual_partition",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_all_subgroups",
    "find_center_node",
    "find_fugacity_mapping",
    "find_highest_weights_by_dimension",
    "find_lie_algebras_by_dimension",
    "find_name_by_highest_weights",
    "generate_subgroup",
    "generation",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "get_generating_partitions",
    "get_legs_lengths",
    "get_slansky_permutation",
    "get_symmetries",
    "get_wl_hash",
    "haar_measure",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "highest_weights_from",
    "hilbert_series",
    "hilbert_series_coulomb",
    "hilbert_series_coulomb_branch",
    "hilbert_series_coulomb_branch_wreathed",
    "hilbert_series_coulomb_wreathed",
    "hilbert_series_higgs",
    "hilbert_series_higgs_branch",
    "hilbert_series_wreathed_coulomb",
    "hwg_to_hs",
    "identify_algebra",
    "index_of",
    "interactive_spine_plot",
    "irrep_character",
    "is_complex_irrep",
    "is_e_shaped",
    "is_real_irrep",
    "is_scaled_affine",
    "is_star_shaped",
    "liealgebra",
    "liealgebras",
    "lieart",
    "lowest_orbit",
    "make_character",
    "monomial_coefficient",
    "nilpotent_orbits",
    "EXCEPTIONAL_ORBITS",
    "NilpotentOrbit",
    "NilpotentOrbitCatalog",
    "classical_partition_to_weighted_dynkin",
    "orbit",
    "parse_algebra",
    "pe",
    "pef",
    "physics",
    "pl",
    "plf",
    "plot_quiver",
    "plotting",
    "projection_matrix",
    "properties",
    "quiver",
    "rank_of",
    "representations",
    "rewrite_in_fugacities",
    "root_space",
    "star_product",
    "t_so_even",
    "t_so_odd",
    "t_su",
    "t_usp",
    "t_usp_prime",
    "tensor_products",
    "validate_excess",
    "weyl_dimension",
]
