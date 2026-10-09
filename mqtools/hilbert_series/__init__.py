"""
Hilbert Series computation toolkit.

This package provides high-performance algorithms to evaluate the Coulomb 
and Higgs branch Hilbert series of quiver gauge theories. It exposes utilities 
for plethystic exponentials, integration over Haar measures, and branch-specific 
integrations.
"""
from .utils.plethystics import PolySeries, PE, PL, PEF, PLF
from .utils.utils import rewrite_in_fugacities, decompose_series_characters
from .utils.hwg import highest_weight_generating_function, hwg_to_hs
from .algebra.characters import (
    haar_measure,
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
    GetAdjointChar
)
from .algebra.lieart import (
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
from .branches.coulomb import hilbert_series_coulomb, delta_contribution, hilbert_series_wreathed_coulomb
from .branches.higgs import hilbert_series_higgs, higgs_bifundamental_character

__all__ = [
    "PolySeries",
    "PE",
    "PL",
    "PEF",
    "PLF",
    "rewrite_in_fugacities",
    "decompose_series_characters",
    "haar_measure",
    "hilbert_series_coulomb",
    "delta_contribution",
    "hilbert_series_higgs",
    "higgs_bifundamental_character",
    "hilbert_series_wreathed_coulomb",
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
    "BranchingEngine",
    "projection_matrix",
    "decompose_representation",
    "find_name_by_highest_weights",
]
