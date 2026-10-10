"""
Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities
for plethystic exponentials, integration over Haar measures, and branch-specific
integrations.
"""

from .algebra.characters import (
    FindWeylMapping,
    FugRep,
    FugRoots,
    GetAdjointChar,
    IdentifyAndMap,
    MakeItCharacter,
    TFRep,
    character_decomposition,
    find_lie_algebras_by_dimension,
    haar_measure,
    highest_weights_from,
    monomial_coefficient,
)
from .algebra.lieart import (
    BranchingEngine,
    RepSum,
    adjoint_highest_weight,
    canonicalize_algebra,
    casimir_invariant,
    decompose_irrep,
    decompose_product,
    decompose_representation,
    dim_orbit,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_highest_weights_by_dimension,
    find_name_by_highest_weights,
    get_conjugate_irrep,
    get_conjugate_weight,
    index_of,
    is_complex_irrep,
    is_real_irrep,
    lowest_orbit,
    orbit,
    projection_matrix,
    weyl_dimension,
)
from .branches.coulomb import (
    delta_contribution,
    hilbert_series_coulomb,
    hilbert_series_wreathed_coulomb,
)
from .branches.higgs import higgs_bifundamental_character, hilbert_series_higgs
from .utils.hwg import highest_weight_generating_function, hwg_to_hs
from .utils.plethystics import PE, PEF, PL, PLF, PolySeries
from .utils.utils import decompose_series_characters, rewrite_in_fugacities

__all__ = [
    "PE",
    "PEF",
    "PL",
    "PLF",
    "BranchingEngine",
    "FindWeylMapping",
    "FugRep",
    "FugRoots",
    "GetAdjointChar",
    "IdentifyAndMap",
    "MakeItCharacter",
    "PolySeries",
    "RepSum",
    "TFRep",
    "adjoint_highest_weight",
    "canonicalize_algebra",
    "casimir_invariant",
    "character_decomposition",
    "decompose_irrep",
    "decompose_product",
    "decompose_representation",
    "decompose_series_characters",
    "delta_contribution",
    "dim_orbit",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_highest_weights_by_dimension",
    "find_lie_algebras_by_dimension",
    "find_name_by_highest_weights",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "haar_measure",
    "higgs_bifundamental_character",
    "highest_weight_generating_function",
    "highest_weights_from",
    "hilbert_series_coulomb",
    "hilbert_series_higgs",
    "hilbert_series_wreathed_coulomb",
    "hwg_to_hs",
    "index_of",
    "is_complex_irrep",
    "is_real_irrep",
    "lowest_orbit",
    "monomial_coefficient",
    "orbit",
    "projection_matrix",
    "rewrite_in_fugacities",
    "weyl_dimension",
]
