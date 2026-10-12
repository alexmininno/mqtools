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
from . import (
    algebra,
    analysis,
    core,
    deformation,
    diagrams,
    generation,
    hilbert_series,
    nilpotent_orbits,
    physics,
    plotting,
    quiver,
)

# Import algebra tools
from .algebra import (
    BranchingEngine,
    FindWeylMapping,
    FugRep,
    FugRoots,
    GetAdjointChar,
    IdentifyAndMap,
    MakeItCharacter,
    Representation,
    RepSum,
    RootSpace,
    StarProduct,
    TFRep,
    adjoint_highest_weight,
    canonicalize_algebra,
    casimir_invariant,
    character_decomposition,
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
    get_conjugate_irrep,
    get_conjugate_weight,
    haar_measure,
    highest_weights_from,
    index_of,
    is_complex_irrep,
    is_real_irrep,
    lowest_orbit,
    monomial_coefficient,
    orbit,
    parse_algebra,
    projection_matrix,
    rank_of,
    weyl_dimension,
)

# Import analysis functions
from .analysis import (
    compute_connection,
    find_all_subgroups,
    find_center_node,
    generate_subgroup,
    get_generating_partitions,
    get_legs_lengths,
    get_symmetries,
    is_e_shaped,
    is_scaled_affine,
    is_star_shaped,
)
from .core import QuiverNode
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
)

# Import hilbert series tools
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
    hilbert_series_coulomb,
    hilbert_series_higgs,
    hilbert_series_wreathed_coulomb,
    hwg_to_hs,
    rewrite_in_fugacities,
)

# Import nilpotent orbits tools
from .nilpotent_orbits import NilpotentOrbitCatalog

# Import physics functions
from .physics import (
    classify_quiver,
    compute_excess,
    dim_cb,
    dim_hb,
    validate_excess,
)

# Import plotting functions
from .plotting import plot_quiver
from .quiver import Quiver


__all__ = [
    "PE",
    "PEF",
    "PL",
    "PLF",
    "TSU",
    "BaseQuotientSubtraction",
    "BranchingEngine",
    "ClassicalQuotientSubtraction",
    "DeformerDiagram",
    "E7QuiverDatabase",
    "E8QuiverDatabase",
    "FindWeylMapping",
    "FugRep",
    "FugRoots",
    "GetAdjointChar",
    "HasseDiagram",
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
    "RootSpace",
    "StarProduct",
    "StarQuiverDatabase",
    "SubQuiver",
    "SubQuiverIterator",
    "TFRep",
    "TRhoSigmaMerger",
    "UnitaryQuotientSubtraction",
    "adjoint_highest_weight",
    "algebra",
    "analysis",
    "canonicalize_algebra",
    "casimir_invariant",
    "character_decomposition",
    "classify_quiver",
    "compute_connection",
    "compute_excess",
    "core",
    "decompose_irrep",
    "decompose_product",
    "decompose_representation",
    "decompose_series_characters",
    "deformation",
    "delta_contribution",
    "diagrams",
    "dim_cb",
    "dim_hb",
    "dim_of",
    "dim_orbit",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_all_subgroups",
    "find_center_node",
    "find_highest_weights_by_dimension",
    "find_lie_algebras_by_dimension",
    "find_name_by_highest_weights",
    "generate_subgroup",
    "generation",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "get_generating_partitions",
    "get_legs_lengths",
    "get_symmetries",
    "haar_measure",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "highest_weights_from",
    "hilbert_series",
    "hilbert_series_coulomb",
    "hilbert_series_higgs",
    "hilbert_series_wreathed_coulomb",
    "hwg_to_hs",
    "index_of",
    "interactive_spine_plot",
    "is_complex_irrep",
    "is_e_shaped",
    "is_real_irrep",
    "is_scaled_affine",
    "is_star_shaped",
    "lowest_orbit",
    "monomial_coefficient",
    "nilpotent_orbits",
    "orbit",
    "parse_algebra",
    "physics",
    "plot_quiver",
    "plotting",
    "projection_matrix",
    "quiver",
    "rank_of",
    "rewrite_in_fugacities",
    "validate_excess",
    "weyl_dimension",
]
