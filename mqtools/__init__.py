"""
mqtools - Magnetic Quiver Tools

This package provides a comprehensive set of tools for generating, analyzing,
and computing the properties (such as Hilbert Series, Higgs/Coulomb branch dimensions)
of quiver gauge theories, alongside machine learning integrations.

Modules and Classes:
    - Quiver: Core structure representing a quiver graph.
    - QuiverNode: Data structure for individual gauge nodes.
    - QuiverDeformer: Engine for computing quiver subtractions and transitions.
    - TSU, TRhoSigmaMerger: Generation tools for star-shaped quivers.
    - HasseDiagram: Structure for mapping deformation transitions.
"""

from .core import QuiverNode
from .quiver import Quiver
from .deformation import (
    QuiverDeformer,
    QuiverSubtraction,
    SubQuiver,
    SubQuiverIterator,
    BaseQuotientSubtraction,
    UnitaryQuotientSubtraction,
    ClassicalQuotientSubtraction,
    OrthosymplecticQuotientSubtraction,
)
from .generation import (
    TSU,
    TRhoSigmaMerger,
    StarQuiverDatabase,
    E8QuiverDatabase,
    E7QuiverDatabase,
    QuotientQuivers,
)
from .diagrams import HasseDiagram, DeformerDiagram, interactive_spine_plot

# Import analysis functions
from .analysis import (
    compute_connection,
    find_center_node,
    is_star_shaped,
    get_legs_lengths,
    is_scaled_affine,
    is_e_shaped,
    get_generating_partitions,
    get_symmetries,
    generate_subgroup,
    find_all_subgroups,
)

# Import physics functions
from .physics import compute_excess, dim_cb, dim_hb, validate_excess, classify_quiver

# Import plotting functions
from .plotting import plot_quiver

# Import hilbert series tools
from .hilbert_series import (
    PolySeries,
    PE,
    PL,
    PEF,
    PLF,
    haar_measure,
    hilbert_series_coulomb,
    delta_contribution,
    hilbert_series_higgs,
    higgs_bifundamental_character,
    hilbert_series_wreathed_coulomb,
    rewrite_in_fugacities,
    decompose_series_characters,
    highest_weight_generating_function,
    hwg_to_hs,
    FugRoots,
    FugRep,
    TFRep,
    FindWeylMapping,
    IdentifyAndMap,
    find_lie_algebras_by_dimension,
    MakeItCharacter,
    monomial_coefficient,
    highest_weights_from,
    character_decomposition,
    GetAdjointChar,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    weyl_dimension,
    find_highest_weights_by_dimension,
    casimir_invariant,
    index_of,
    orbit,
    dim_orbit,
    lowest_orbit,
    canonicalize_algebra,
    RepSum,
    decompose_product,
    decompose_irrep,
    get_conjugate_weight,
    get_conjugate_irrep,
    is_real_irrep,
    is_complex_irrep,
    adjoint_highest_weight,
    BranchingEngine,
    projection_matrix,
    decompose_representation,
    find_name_by_highest_weights,
)

# Import nilpotent orbits tools

from .nilpotent_orbits import NilpotentOrbitCatalog

# Import modules so they are accessible as mqtools.submodule
from . import (
    core,
    quiver,
    deformation,
    generation,
    diagrams,
    analysis,
    physics,
    plotting,
    hilbert_series,
    nilpotent_orbits,
)

__all__ = [
    "QuiverNode",
    "Quiver",
    "QuiverDeformer",
    "QuiverSubtraction",
    "SubQuiver",
    "SubQuiverIterator",
    "BaseQuotientSubtraction",
    "UnitaryQuotientSubtraction",
    "ClassicalQuotientSubtraction",
    "OrthosymplecticQuotientSubtraction",
    "TSU",
    "TRhoSigmaMerger",
    "StarQuiverDatabase",
    "E8QuiverDatabase",
    "E7QuiverDatabase",
    "QuotientQuivers",
    "HasseDiagram",
    "DeformerDiagram",
    "interactive_spine_plot",
    "compute_connection",
    "find_center_node",
    "is_star_shaped",
    "get_legs_lengths",
    "is_scaled_affine",
    "is_e_shaped",
    "get_generating_partitions",
    "get_symmetries",
    "generate_subgroup",
    "find_all_subgroups",
    "compute_excess",
    "dim_cb",
    "dim_hb",
    "validate_excess",
    "classify_quiver",
    "plot_quiver",
    "PolySeries",
    "PE",
    "PL",
    "PEF",
    "PLF",
    "haar_measure",
    "hilbert_series_coulomb",
    "delta_contribution",
    "hilbert_series_higgs",
    "higgs_bifundamental_character",
    "hilbert_series_wreathed_coulomb",
    "rewrite_in_fugacities",
    "decompose_series_characters",
    "highest_weight_generating_function",
    "hwg_to_hs",
    "FugRoots",
    "FugRep",
    "TFRep",
    "FindWeylMapping",
    "IdentifyAndMap",
    "find_lie_algebras_by_dimension",
    "MakeItCharacter",
    "monomial_coefficient",
    "highest_weights_from",
    "character_decomposition",
    "GetAdjointChar",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "weyl_dimension",
    "find_highest_weights_by_dimension",
    "casimir_invariant",
    "index_of",
    "orbit",
    "dim_orbit",
    "lowest_orbit",
    "canonicalize_algebra",
    "RepSum",
    "decompose_product",
    "decompose_irrep",
    "get_conjugate_weight",
    "get_conjugate_irrep",
    "is_real_irrep",
    "is_complex_irrep",
    "adjoint_highest_weight",
    "NilpotentOrbitCatalog",
    "core",
    "quiver",
    "deformation",
    "generation",
    "diagrams",
    "analysis",
    "physics",
    "plotting",
    "hilbert_series",
    "nilpotent_orbits",
    "BranchingEngine",
    "projection_matrix",
    "decompose_representation",
    "find_name_by_highest_weights",
]
