r"""Nilpotent orbit classification and branching rules.

This module provides a rigorous algebraic catalog of nilpotent orbits for
classical and exceptional Lie algebras, integrating their Jacobson--Morozov
$\mathfrak{sl}_2$-triples, weighted Dynkin diagrams, and representation
branching decompositions.
"""

import re

import numpy as np

from ..utils import dual_partition
from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    rank_of,
)
from .representations import (
    Representation,
    adjoint_highest_weight,
)
from .root_space import RootSpace
from .tensor_products import RepSum


def _canonicalize_orbit_algebra(algebra: str | RootSpace) -> str:
    """Preserves B1 (SO(3)) and C1 (USp(2)) for classical orbit partitions.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`
            instance.

    Returns:
        str: Canonical Cartan label, preserving ``"B1"`` and ``"C1"``.
    """
    if isinstance(algebra, str):
        s = algebra.strip()
        if re.match(r"^(?:SO\s*\(\s*3\s*\)|B_?1)$", s, re.IGNORECASE):
            return "B1"
        if re.match(r"^(?:(?:USp|Sp)\s*\(\s*2\s*\)|C_?1)$", s, re.IGNORECASE):
            return "C1"
    return canonicalize_algebra(algebra)


__all__ = [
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
    "nilpotent_orbits",
]


# Complete exceptional nilpotent orbit classifications
# Format: {algebra: {label: {"dim": complex_dim,
#                            "d": weighted_dynkin_bourbaki,
#                            "f": centralizer}}}
EXCEPTIONAL_ORBITS: dict[str, dict[str, dict[str, object]]] = {
    "G2": {
        "0": {"dim": 0, "d": [0, 0], "f": "G2"},
        "A1": {"dim": 6, "d": [0, 1], "f": "A1"},
        "~A1": {"dim": 8, "d": [1, 0], "f": "A1"},
        "G2(a1)": {"dim": 10, "d": [2, 0], "f": "-"},
        "G2": {"dim": 12, "d": [2, 2], "f": "-"},
    },
    "F4": {
        "0": {"dim": 0, "d": [0, 0, 0, 0], "f": "F4"},
        "A1": {"dim": 16, "d": [1, 0, 0, 0], "f": "C3"},
        "~A1": {"dim": 22, "d": [0, 0, 0, 1], "f": "A1+A1"},
        "A1+~A1": {"dim": 28, "d": [0, 1, 0, 0], "f": "A1"},
        "A2": {"dim": 30, "d": [2, 0, 0, 0], "f": "A2"},
        "~A2": {"dim": 30, "d": [0, 0, 0, 2], "f": "G2"},
        "A2+~A1": {"dim": 34, "d": [0, 0, 1, 0], "f": "A1"},
        "B2": {"dim": 36, "d": [2, 0, 0, 1], "f": "A1"},
        "~A2+A1": {"dim": 36, "d": [0, 1, 0, 1], "f": "A1"},
        "C3(a1)": {"dim": 38, "d": [1, 0, 1, 0], "f": "A1"},
        "F4(a3)": {"dim": 40, "d": [0, 2, 0, 0], "f": "-"},
        "B3": {"dim": 42, "d": [2, 2, 0, 0], "f": "A1"},
        "C3": {"dim": 42, "d": [1, 0, 1, 2], "f": "A1"},
        "F4(a2)": {"dim": 44, "d": [0, 2, 0, 2], "f": "-"},
        "F4(a1)": {"dim": 46, "d": [2, 2, 0, 2], "f": "-"},
        "F4": {"dim": 48, "d": [2, 2, 2, 2], "f": "-"},
    },
    "E6": {
        "0": {"dim": 0, "d": [0, 0, 0, 0, 0, 0], "f": "E6"},
        "A1": {"dim": 22, "d": [0, 1, 0, 0, 0, 0], "f": "A5"},
        "2A1": {"dim": 32, "d": [1, 0, 0, 0, 0, 1], "f": "A3+A1"},
        "3A1": {"dim": 40, "d": [0, 0, 0, 1, 0, 0], "f": "A1+A1"},
        "A2": {"dim": 42, "d": [0, 2, 0, 0, 0, 0], "f": "A2+A2"},
        "A2+A1": {"dim": 46, "d": [1, 1, 0, 0, 0, 1], "f": "A2+U1"},
        "2A2": {"dim": 48, "d": [2, 0, 0, 0, 0, 2], "f": "G2"},
        "A2+2A1": {"dim": 50, "d": [0, 0, 1, 0, 1, 0], "f": "A1+U1"},
        "A3": {"dim": 52, "d": [1, 2, 0, 0, 0, 1], "f": "B2+U1"},
        "2A2+A1": {"dim": 54, "d": [1, 0, 0, 1, 0, 1], "f": "U1"},
        "A3+A1": {"dim": 56, "d": [0, 1, 1, 0, 1, 0], "f": "A1+U1"},
        "D4(a1)": {"dim": 58, "d": [0, 0, 0, 2, 0, 0], "f": "U1+U1"},
        "A4": {"dim": 60, "d": [2, 2, 0, 0, 0, 2], "f": "A1+U1"},
        "D4": {"dim": 60, "d": [0, 2, 0, 2, 0, 0], "f": "A2"},
        "A4+A1": {"dim": 62, "d": [1, 1, 1, 0, 1, 1], "f": "U1"},
        "D5(a1)": {"dim": 64, "d": [2, 1, 1, 0, 1, 2], "f": "U1"},
        "A5": {"dim": 64, "d": [1, 2, 1, 0, 1, 1], "f": "A1"},
        "E6(a3)": {"dim": 66, "d": [2, 0, 0, 2, 0, 2], "f": "-"},
        "D5": {"dim": 68, "d": [2, 2, 0, 2, 0, 2], "f": "A1"},
        "E6(a1)": {"dim": 70, "d": [2, 2, 2, 0, 2, 2], "f": "-"},
        "E6": {"dim": 72, "d": [2, 2, 2, 2, 2, 2], "f": "-"},
    },
    "E7": {
        "0": {"dim": 0, "d": [0, 0, 0, 0, 0, 0, 0], "f": "E7"},
        "A1": {"dim": 34, "d": [1, 0, 0, 0, 0, 0, 0], "f": "D6"},
        "2A1": {"dim": 52, "d": [0, 0, 0, 0, 0, 1, 0], "f": "B4+A1"},
        "(3A1)''": {"dim": 54, "d": [0, 0, 0, 0, 0, 0, 2], "f": "F4"},
        "(3A1)'": {"dim": 64, "d": [0, 0, 1, 0, 0, 0, 0], "f": "C3+A1"},
        "A2": {"dim": 66, "d": [2, 0, 0, 0, 0, 0, 0], "f": "A5"},
        "4A1": {"dim": 70, "d": [0, 1, 0, 0, 0, 0, 1], "f": "C3"},
        "A2+A1": {"dim": 76, "d": [1, 0, 0, 0, 0, 1, 0], "f": "A3+U1"},
        "A2+2A1": {"dim": 82, "d": [0, 0, 0, 1, 0, 0, 0], "f": "A1+A1+A1"},
        "A3": {"dim": 84, "d": [2, 0, 0, 0, 0, 1, 0], "f": "B3+A1"},
        "2A2": {"dim": 84, "d": [0, 0, 0, 0, 0, 2, 0], "f": "G2+A1"},
        "A2+3A1": {"dim": 84, "d": [0, 2, 0, 0, 0, 0, 0], "f": "G2"},
        "(A3+A1)''": {"dim": 86, "d": [2, 0, 0, 0, 0, 0, 2], "f": "B3"},
        "2A2+A1": {"dim": 90, "d": [0, 0, 1, 0, 0, 1, 0], "f": "A1+A1"},
        "(A3+A1)'": {"dim": 92, "d": [1, 0, 0, 1, 0, 0, 0], "f": "A1+A1+A1"},
        "D4(a1)": {"dim": 94, "d": [0, 0, 2, 0, 0, 0, 0], "f": "A1+A1+A1"},
        "A3+2A1": {"dim": 94, "d": [1, 0, 0, 0, 1, 0, 1], "f": "A1+A1"},
        "D4": {"dim": 96, "d": [2, 0, 2, 0, 0, 0, 0], "f": "C3"},
        "D4(a1)+A1": {"dim": 96, "d": [0, 1, 1, 0, 0, 0, 1], "f": "A1+A1"},
        "A3+A2": {"dim": 98, "d": [0, 0, 0, 1, 0, 1, 0], "f": "A1+U1"},
        "A4": {"dim": 100, "d": [2, 0, 0, 0, 0, 2, 0], "f": "A2+U1"},
        "A3+A2+A1": {"dim": 100, "d": [0, 0, 0, 0, 2, 0, 0], "f": "A1"},
        "(A5)''": {"dim": 102, "d": [2, 0, 0, 0, 0, 2, 2], "f": "G2"},
        "D4+A1": {"dim": 102, "d": [2, 1, 1, 0, 0, 0, 1], "f": "C2"},
        "A4+A1": {"dim": 104, "d": [1, 0, 0, 1, 0, 1, 0], "f": "U1+U1"},
        "D5(a1)": {"dim": 106, "d": [2, 0, 0, 1, 0, 1, 0], "f": "A1+U1"},
        "A4+A2": {"dim": 106, "d": [0, 0, 0, 2, 0, 0, 0], "f": "A1"},
        "(A5)'": {"dim": 108, "d": [1, 0, 0, 1, 0, 2, 0], "f": "A1+A1"},
        "A5+A1": {"dim": 108, "d": [1, 0, 0, 1, 0, 1, 2], "f": "A1"},
        "D5(a1)+A1": {"dim": 108, "d": [2, 0, 0, 0, 2, 0, 0], "f": "A1"},
        "D6(a2)": {"dim": 110, "d": [0, 1, 1, 0, 1, 0, 2], "f": "A1"},
        "E6(a3)": {"dim": 110, "d": [0, 0, 2, 0, 0, 2, 0], "f": "A1"},
        "D5": {"dim": 112, "d": [2, 0, 2, 0, 0, 2, 0], "f": "A1+A1"},
        "E7(a5)": {"dim": 112, "d": [0, 0, 0, 2, 0, 0, 2], "f": "-"},
        "A6": {"dim": 114, "d": [0, 0, 0, 2, 0, 2, 0], "f": "A1"},
        "D5+A1": {"dim": 114, "d": [2, 1, 1, 0, 1, 1, 0], "f": "A1"},
        "D6(a1)": {"dim": 114, "d": [2, 1, 1, 0, 1, 0, 2], "f": "A1"},
        "E7(a4)": {"dim": 116, "d": [2, 0, 0, 2, 0, 0, 2], "f": "-"},
        "D6": {"dim": 118, "d": [2, 1, 1, 0, 1, 2, 2], "f": "A1"},
        "E6(a1)": {"dim": 118, "d": [2, 0, 0, 2, 0, 2, 0], "f": "U1"},
        "E6": {"dim": 120, "d": [2, 0, 2, 2, 0, 2, 0], "f": "A1"},
        "E7(a3)": {"dim": 120, "d": [2, 0, 0, 2, 0, 2, 2], "f": "-"},
        "E7(a2)": {"dim": 122, "d": [2, 2, 2, 0, 2, 0, 2], "f": "-"},
        "E7(a1)": {"dim": 124, "d": [2, 2, 2, 0, 2, 2, 2], "f": "-"},
        "E7": {"dim": 126, "d": [2, 2, 2, 2, 2, 2, 2], "f": "-"},
    },
    "E8": {
        "0": {"dim": 0, "d": [0, 0, 0, 0, 0, 0, 0, 0], "f": "E8"},
        "A1": {"dim": 58, "d": [0, 0, 0, 0, 0, 0, 0, 1], "f": "E7"},
        "2A1": {"dim": 92, "d": [1, 0, 0, 0, 0, 0, 0, 0], "f": "B6"},
        "3A1": {"dim": 112, "d": [0, 0, 0, 0, 0, 0, 1, 0], "f": "F4+A1"},
        "A2": {"dim": 114, "d": [0, 0, 0, 0, 0, 0, 0, 2], "f": "E6"},
        "4A1": {"dim": 128, "d": [0, 1, 0, 0, 0, 0, 0, 0], "f": "C4"},
        "A2+A1": {"dim": 136, "d": [1, 0, 0, 0, 0, 0, 0, 1], "f": "A5"},
        "A2+2A1": {"dim": 146, "d": [0, 0, 0, 0, 0, 1, 0, 0], "f": "B3+A1"},
        "A3": {"dim": 148, "d": [1, 0, 0, 0, 0, 0, 0, 2], "f": "B5"},
        "A2+3A1": {"dim": 154, "d": [0, 0, 1, 0, 0, 0, 0, 0], "f": "G2+A1"},
        "2A2": {"dim": 156, "d": [2, 0, 0, 0, 0, 0, 0, 0], "f": "G2+G2"},
        "2A2+A1": {"dim": 162, "d": [1, 0, 0, 0, 0, 0, 1, 0], "f": "G2+A1"},
        "A3+A1": {"dim": 164, "d": [0, 0, 0, 0, 0, 1, 0, 1], "f": "B3+A1"},
        "D4(a1)": {"dim": 166, "d": [0, 0, 0, 0, 0, 0, 2, 0], "f": "D4"},
        "D4": {"dim": 168, "d": [0, 0, 0, 0, 0, 0, 2, 2], "f": "F4"},
        "2A2+2A1": {"dim": 168, "d": [0, 0, 0, 0, 1, 0, 0, 0], "f": "C2"},
        "A3+2A1": {"dim": 172, "d": [0, 0, 1, 0, 0, 0, 0, 1], "f": "C2+A1"},
        "D4(a1)+A1": {
            "dim": 176,
            "d": [0, 1, 0, 0, 0, 0, 1, 0],
            "f": "A1+A1+A1",
        },
        "A3+A2": {"dim": 178, "d": [1, 0, 0, 0, 0, 1, 0, 0], "f": "C2+U1"},
        "A4": {"dim": 180, "d": [2, 0, 0, 0, 0, 0, 0, 2], "f": "A4"},
        "A3+A2+A1": {"dim": 182, "d": [0, 0, 0, 1, 0, 0, 0, 0], "f": "A1+A1"},
        "D4+A1": {"dim": 184, "d": [0, 1, 0, 0, 0, 0, 1, 2], "f": "C3"},
        "D4(a1)+A2": {"dim": 184, "d": [0, 2, 0, 0, 0, 0, 0, 0], "f": "A2"},
        "A4+A1": {"dim": 188, "d": [1, 0, 0, 0, 0, 1, 0, 1], "f": "A2+U1"},
        "2A3": {"dim": 188, "d": [1, 0, 0, 0, 1, 0, 0, 0], "f": "C2"},
        "D5(a1)": {"dim": 190, "d": [1, 0, 0, 0, 0, 1, 0, 2], "f": "A3"},
        "A4+2A1": {"dim": 192, "d": [0, 0, 0, 1, 0, 0, 0, 1], "f": "A1+U1"},
        "A4+A2": {"dim": 194, "d": [0, 0, 0, 0, 0, 2, 0, 0], "f": "A1+A1"},
        "A5": {"dim": 196, "d": [2, 0, 0, 0, 0, 1, 0, 1], "f": "G2+A1"},
        "D5(a1)+A1": {"dim": 196, "d": [0, 0, 0, 1, 0, 0, 0, 2], "f": "A1+A1"},
        "A4+A2+A1": {"dim": 196, "d": [0, 0, 1, 0, 0, 1, 0, 0], "f": "A1"},
        "D4+A2": {"dim": 198, "d": [0, 2, 0, 0, 0, 0, 0, 2], "f": "A2"},
        "E6(a3)": {"dim": 198, "d": [2, 0, 0, 0, 0, 0, 2, 0], "f": "G2"},
        "D5": {"dim": 200, "d": [2, 0, 0, 0, 0, 0, 2, 2], "f": "B3"},
        "A4+A3": {"dim": 200, "d": [0, 0, 0, 1, 0, 0, 1, 0], "f": "A1"},
        "A5+A1": {"dim": 202, "d": [1, 0, 0, 1, 0, 0, 0, 1], "f": "A1+A1"},
        "D5(a1)+A2": {"dim": 202, "d": [0, 0, 1, 0, 0, 1, 0, 1], "f": "A1"},
        "D6(a2)": {"dim": 204, "d": [0, 1, 1, 0, 0, 0, 1, 0], "f": "A1+A1"},
        "E6(a3)+A1": {"dim": 204, "d": [1, 0, 0, 0, 1, 0, 1, 0], "f": "A1"},
        "E7(a5)": {"dim": 206, "d": [0, 0, 0, 1, 0, 1, 0, 0], "f": "A1"},
        "D5+A1": {"dim": 208, "d": [1, 0, 0, 0, 1, 0, 1, 2], "f": "A1+A1"},
        "E8(a7)": {"dim": 208, "d": [0, 0, 0, 0, 2, 0, 0, 0], "f": "-"},
        "A6": {"dim": 210, "d": [2, 0, 0, 0, 0, 2, 0, 0], "f": "A1+A1"},
        "D6(a1)": {"dim": 210, "d": [0, 1, 1, 0, 0, 0, 1, 2], "f": "A1+A1"},
        "A6+A1": {"dim": 212, "d": [1, 0, 0, 1, 0, 1, 0, 0], "f": "A1"},
        "E7(a4)": {"dim": 212, "d": [0, 0, 0, 1, 0, 1, 0, 2], "f": "A1"},
        "E6(a1)": {"dim": 214, "d": [2, 0, 0, 0, 0, 2, 0, 2], "f": "A2"},
        "D5+A2": {"dim": 214, "d": [0, 0, 0, 0, 2, 0, 0, 2], "f": "U1"},
        "D6": {"dim": 216, "d": [2, 1, 1, 0, 0, 0, 1, 2], "f": "C2"},
        "E6": {"dim": 216, "d": [2, 0, 0, 0, 0, 2, 2, 2], "f": "G2"},
        "D7(a2)": {"dim": 216, "d": [1, 0, 0, 1, 0, 1, 0, 1], "f": "U1"},
        "A7": {"dim": 218, "d": [1, 0, 0, 1, 0, 1, 1, 0], "f": "A1"},
        "E6(a1)+A1": {"dim": 218, "d": [1, 0, 0, 1, 0, 1, 0, 2], "f": "U1"},
        "E7(a3)": {"dim": 220, "d": [2, 0, 0, 1, 0, 1, 0, 2], "f": "A1"},
        "E8(b6)": {"dim": 220, "d": [0, 0, 0, 2, 0, 0, 0, 2], "f": "-"},
        "D7(a1)": {"dim": 222, "d": [2, 0, 0, 0, 2, 0, 0, 2], "f": "U1"},
        "E6+A1": {"dim": 222, "d": [1, 0, 0, 1, 0, 1, 2, 2], "f": "A1"},
        "E7(a2)": {"dim": 224, "d": [0, 1, 1, 0, 1, 0, 2, 2], "f": "A1"},
        "E8(a6)": {"dim": 224, "d": [0, 0, 0, 2, 0, 0, 2, 0], "f": "-"},
        "D7": {"dim": 226, "d": [2, 1, 1, 0, 1, 1, 0, 1], "f": "A1"},
        "E8(b5)": {"dim": 226, "d": [0, 0, 0, 2, 0, 0, 2, 2], "f": "-"},
        "E7(a1)": {"dim": 228, "d": [2, 1, 1, 0, 1, 0, 2, 2], "f": "A1"},
        "E8(a5)": {"dim": 228, "d": [2, 0, 0, 2, 0, 0, 2, 0], "f": "-"},
        "E8(b4)": {"dim": 230, "d": [2, 0, 0, 2, 0, 0, 2, 2], "f": "-"},
        "E7": {"dim": 232, "d": [2, 1, 1, 0, 1, 2, 2, 2], "f": "A1"},
        "E8(a4)": {"dim": 232, "d": [2, 0, 0, 2, 0, 2, 0, 2], "f": "-"},
        "E8(a3)": {"dim": 234, "d": [2, 0, 0, 2, 0, 2, 2, 2], "f": "-"},
        "E8(a2)": {"dim": 236, "d": [2, 2, 2, 0, 2, 0, 2, 2], "f": "-"},
        "E8(a1)": {"dim": 238, "d": [2, 2, 2, 0, 2, 2, 2, 2], "f": "-"},
        "E8": {"dim": 240, "d": [2, 2, 2, 2, 2, 2, 2, 2], "f": "-"},
    },
}


def classical_partition_to_weighted_dynkin(
    algebra: str,
    partition: list[int],
    slansky: bool = False,
) -> list[int]:
    r"""Constructs the weighted Dynkin diagram for a classical nilpotent orbit.

    Under the Jacobson--Morozov theorem, the semisimple generator $h$ in
    the standard matrix representation has integer eigenvalues sorted
    non-increasingly. The simple roots evaluate on $h$ to yield the Dynkin
    labels $d_i = \alpha_i(h)$.

    Args:
        algebra: Classical algebra Cartan label or physics group string.
        partition: Integer partition specifying Jordan block sizes.
        slansky: If True, returns labels in Slansky convention.

    Returns:
        List of integers representing the weighted Dynkin diagram.

    Raises:
        ValueError: If the partition violates parity constraints for the
            algebra family.
    """
    algebra = _canonicalize_orbit_algebra(algebra)
    fam = algebra[0].upper()
    try:
        rank = int(algebra[1:])
    except ValueError as err:
        raise ValueError(
            f"Invalid classical algebra specification: {algebra}"
        ) from err

    # Parity and size checks
    from ..generation.t_rho_sigma import _validate_partition

    if fam == "A":
        expected_n = rank + 1
    elif fam == "B":
        expected_n = 2 * rank + 1
    elif fam in ("C", "D"):
        expected_n = 2 * rank
    else:
        raise ValueError(
            f"Algebra {algebra} is not a classical Lie algebra (A, B, C, D)."
        )

    _validate_partition(partition, algebra=fam, n=expected_n, name="partition")

    # Generate sl_2 weights for each block
    weights = []
    for p in partition:
        weights.extend(list(range(p - 1, -(p), -2)))
    weights.sort(reverse=True)

    if fam == "A":
        d = [weights[i] - weights[i + 1] for i in range(rank)]
    elif fam == "C":
        m = weights[:rank]
        d = [m[i] - m[i + 1] for i in range(rank - 1)]
        d.append(2 * m[-1])
    elif fam == "B":
        m = weights[:rank]
        d = [m[i] - m[i + 1] for i in range(rank - 1)]
        d.append(m[-1])
    elif fam == "D":
        m = weights[:rank]
        d = [m[i] - m[i + 1] for i in range(rank - 1)]
        d.append(m[-2] + m[-1])

    if slansky:
        d = list(dynkin_bourbaki_to_slansky(algebra, d))
    return d


class NilpotentOrbit:
    r"""Represents a nilpotent orbit $\mathcal{O}_e$ in algebra $\mathfrak{g}$.

    Under the Jacobson--Morozov theorem, any non-zero nilpotent element
    $e \in \mathfrak{g}$ can be embedded into an $\mathfrak{sl}_2$-triple
    $(e, h, f)$ satisfying $[h, e] = 2e$, $[h, f] = -2f$, and $[e, f] = h$.
    The semisimple element $h$ lies in the Cartan subalgebra $\mathfrak{h}$,
    and its eigenvalues on simple roots define the weighted Dynkin diagram
    (Dynkin characteristic):
    $$d_i = \alpha_i(h) \in \{0, 1, 2\}.$$

    The orbit $\mathcal{O}_e$ has complex dimension:
    $$
    \dim_{\mathbb{C}} \mathcal{O}_e =
    \dim \mathfrak{g} - \dim \mathfrak{c}_{\mathfrak{g}}(e),
    $$
    where $\mathfrak{c}_{\mathfrak{g}}(e) = \ker(\mathrm{ad}_e)$ is the
    centralizer of $e$ in $\mathfrak{g}$. Under the $\mathfrak{sl}_2$
    branching of the adjoint representation:
    $$
    \mathrm{adj}(\mathfrak{g}) \downarrow \mathfrak{sl}_2 \cong
    \bigoplus_k m_k [k],
    $$
    the centralizer dimension equals the total multiplicity:
    $$\dim \mathfrak{c}_{\mathfrak{g}}(e) = \sum_k m_k.$$
    """

    def __init__(
        self,
        algebra: str,
        label: str,
        dim: int,
        weighted_dynkin: list[int],
        centralizer: str = "-",
        partition: list[int] | None = None,
    ):
        """Initializes a NilpotentOrbit instance.

        Args:
            algebra (str): Lie algebra identifier.
            label (str): Bala-Carter label or partition string.
            dim (int): Complex dimension of the nilpotent orbit.
            weighted_dynkin (list[int]): Weighted Dynkin diagram in Bourbaki
                ordering.
            centralizer (str): Reductive part of the centralizer subalgebra.
            partition (list[int] | None): Integer partition for classical
                algebras, or `None` for exceptional algebras.
        """
        self.algebra = _canonicalize_orbit_algebra(algebra)
        self.label = str(label)
        self.dim = int(dim)
        self.weighted_dynkin = list(weighted_dynkin)
        self.centralizer = str(centralizer)
        self.partition = list(partition) if partition is not None else None

    @property
    def dimension(self) -> int:
        """Alias for `dim` returning the complex dimension of the orbit.

        Returns:
            int: Complex dimension of the nilpotent orbit.
        """
        return self.dim

    def weighted_dynkin_diagram(self, slansky: bool = False) -> list[int]:
        r"""Returns weighted Dynkin diagram in Bourbaki or Slansky basis.

        Args:
            slansky (bool): If True, returns labels in Slansky numbering.

        Returns:
            list[int]: Weighted Dynkin diagram characteristics
                $d_i \in \{0, 1, 2\}$.
        """
        if slansky:
            return list(
                dynkin_bourbaki_to_slansky(self.algebra, self.weighted_dynkin)
            )
        return list(self.weighted_dynkin)

    def sl2_projection_matrix(self, slansky: bool = False) -> np.ndarray:
        r"""Constructs projection matrix $P$ embedding $\mathfrak{sl}_2$.

        The projection matrix maps weight vectors $w$ in the Dynkin basis of
        $\mathfrak{g}$ to the weight lattice of $\mathfrak{sl}_2$:
        $$P = (A^{-1} d)^T,$$
        where $A$ is the Cartan matrix of $\mathfrak{g}$ and $d$ is the
        weighted Dynkin diagram.

        Args:
            slansky: If True, aligns columns with Slansky simple root indexing.

        Returns:
            A $1 \times r$ projection matrix.
        """
        rs = RootSpace(self.algebra, slansky=False)
        inv_a = rs.cartan_matrix_inv
        d = np.array(self.weighted_dynkin, dtype=float)
        h = np.dot(inv_a, d)
        proj_mat = h.reshape(1, rs.rank)
        if slansky:
            perm = dynkin_bourbaki_to_slansky(
                self.algebra, tuple(range(rs.rank))
            )
            proj_mat = proj_mat[:, perm]
        return proj_mat

    def branch_sl2_irrep(
        self, highest_weight: list | tuple | str | int, slansky: bool = False
    ) -> RepSum:
        r"""Decomposes an irrep under the orbit $\mathfrak{sl}_2$ triple.

        Decomposes under the Jacobson--Morozov embedding
        $\mathfrak{sl}_2 \hookrightarrow \mathfrak{g}$.

        Args:
            highest_weight: Highest weight Dynkin labels or representation spec.
            slansky: If True, interprets highest_weight in Slansky convention.

        Returns:
            RepSum object containing the $\mathfrak{sl}_2$ irreducible summands.
        """
        from .branching_rules import decompose_irrep_by_projection

        rs = RootSpace(self.algebra, slansky=slansky)
        rep = Representation(rs, highest_weight, slansky=slansky)
        proj_mat = self.sl2_projection_matrix(slansky=slansky)
        return decompose_irrep_by_projection(
            rep, RootSpace("A1"), proj_mat, slansky=slansky
        )

    def branch_sl2_adjoint(self, slansky: bool = False) -> RepSum:
        r"""Decomposes the adjoint representation under $\mathfrak{sl}_2$.

        Args:
            slansky (bool): If True, interprets weights in Slansky numbering.

        Returns:
            RepSum: Direct-sum decomposition of $\mathrm{adj}(\mathfrak{g})$
                under $\mathfrak{sl}_2$.
        """
        if self.algebra == "D2":
            r1 = self.branch_sl2_irrep((2, 0), slansky=slansky)
            r2 = self.branch_sl2_irrep((0, 2), slansky=slansky)
            for k, v in r2.items():
                r1[k] = r1.get(k, 0) + v
            return r1
        adj_hw = adjoint_highest_weight(self.algebra, slansky=slansky)
        return self.branch_sl2_irrep(adj_hw, slansky=slansky)

    def dim_from_branching(self, slansky: bool = False) -> int:
        r"""Evaluates orbit dimension via adjoint branching.

        Computes $\dim_{\mathbb{C}} \mathcal{O}_e = \dim \mathfrak{g} -
        \dim \mathfrak{c}_{\mathfrak{g}}(e)$.

        Args:
            slansky (bool): If True, evaluates branching in Slansky numbering.

        Returns:
            int: Complex dimension $\dim_{\mathbb{C}} \mathcal{O}_e$ of the
                orbit.
        """
        decomp = self.branch_sl2_adjoint(slansky=slansky)
        c_dim = sum(decomp.values())
        g_dim = dim_of(self.algebra)
        return int(g_dim - c_dim)

    def __eq__(self, other: object) -> bool:
        """Compares equality against `NilpotentOrbit`, label, or partition.

        Args:
            other (object): `NilpotentOrbit`, Bala-Carter label string, or
                integer partition sequence.

        Returns:
            bool: True if `other` matches this nilpotent orbit.
        """
        if isinstance(other, NilpotentOrbit):
            return (
                self.algebra == other.algebra
                and self.label == other.label
                and self.dim == other.dim
                and self.weighted_dynkin == other.weighted_dynkin
            )
        if isinstance(other, str):
            return self.label == other
        if isinstance(other, (list, tuple)) and self.partition is not None:
            return list(other) == self.partition
        return False

    def __repr__(self) -> str:
        """Returns the string representation of the NilpotentOrbit instance.

        Returns:
            str: Unambiguous constructor-style string representation.
        """
        part_str = (
            f", partition={self.partition}"
            if self.partition is not None
            else ""
        )
        return (
            f"NilpotentOrbit(algebra={self.algebra!r}, label={self.label!r}, "
            f"dim={self.dim}, weighted_dynkin={self.weighted_dynkin}, "
            f"centralizer={self.centralizer!r}{part_str})"
        )

    def _repr_latex_(self) -> str:
        r"""Returns LaTeX representation for IPython/Jupyter.

        Returns:
            str: Math-mode LaTeX string summarizing the nilpotent orbit.
        """
        return (
            rf"$\mathcal{{O}}_{{{self.label}}}(\text{{{self.algebra}}}): "
            rf"\dim_{{\mathbb{{C}}}} = {self.dim},"
            rf"\; d = {self.weighted_dynkin},"
            rf"\; \mathfrak{{f}} = \text{{{self.centralizer}}}$"
        )

    def _repr_html_(self) -> str:
        """Returns HTML summary table for Jupyter notebooks.

        Returns:
            str: HTML table markup displaying orbit properties.
        """
        return (
            "<table><thead><tr><th>Algebra</th><th>Orbit / Partition</th>"
            "<th>Dimension</th><th>Weighted Dynkin</th>"
            "<th>Centralizer</th></tr></thead>"
            f"<tbody><tr><td>{self.algebra}</td>"
            f"<td><code>{self.label}</code></td>"
            f"<td>{self.dim}</td>"
            f"<td><code>{self.weighted_dynkin}</code></td>"
            f"<td><code>{self.centralizer}</code></td></tr></tbody></table>"
        )


class NilpotentOrbitList(list):
    """List subclass holding `NilpotentOrbit` instances with tabular display."""

    def __init__(
        self, orbits: list[NilpotentOrbit] | None = None, algebra: str = ""
    ):
        """Initializes a `NilpotentOrbitList`.

        Args:
            orbits (list[NilpotentOrbit] | None): Initial sequence of
                `NilpotentOrbit` instances.
            algebra (str): Canonical Cartan algebra identifier.
        """
        super().__init__(orbits or [])
        self.algebra = _canonicalize_orbit_algebra(algebra) if algebra else ""

    @property
    def labels(self) -> list[str]:
        """Returns the list of orbit Bala-Carter or partition labels.

        Returns:
            list[str]: Bala-Carter or partition labels for each orbit.
        """
        return [orb.label for orb in self]

    @property
    def partitions(self) -> list[list[int] | None]:
        """Returns the list of classical integer partitions.

        Returns:
            list[list[int] | None]: Classical integer partitions for each
                orbit.
        """
        return [orb.partition for orb in self]

    @property
    def by_label(self) -> dict[str, NilpotentOrbit]:
        """Maps orbit labels to `NilpotentOrbit` instances.

        Returns:
            dict[str, NilpotentOrbit]: Mapping from orbit label to
                `NilpotentOrbit` instance.
        """
        return {orb.label: orb for orb in self}

    def _repr_html_(self) -> str:
        """Returns HTML table representation for Jupyter notebooks.

        Returns:
            str: HTML table markup of the nilpotent orbits.
        """
        rows = [
            f"<tr><td>{orb.algebra}</td>"
            f"<td><code>{orb.label}</code></td>"
            f"<td>{orb.dim}</td>"
            f"<td><code>{orb.weighted_dynkin}</code></td>"
            f"<td><code>{orb.centralizer}</code></td></tr>"
            for orb in self
        ]
        return (
            "<table><thead><tr><th>Algebra</th><th>Orbit / Partition</th>"
            "<th>Dimension</th><th>Weighted Dynkin</th>"
            "<th>Centralizer</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )

    def _repr_latex_(self) -> str:
        r"""Returns LaTeX table representation for IPython/Jupyter.

        Returns:
            str: LaTeX array markup of the nilpotent orbits.
        """
        rows = [
            rf"\text{{{orb.algebra}}} & \text{{{orb.label}}} & {orb.dim} & "
            rf"{orb.weighted_dynkin} & \text{{{orb.centralizer}}} \\"
            for orb in self
        ]
        return (
            r"\begin{array}{ccccc}"
            r"\text{Algebra} & \text{Orbit} & \text{Dim} & "
            r"\text{Weighted Dynkin} & \text{Centralizer} \\ \hline "
            + " ".join(rows)
            + r" \end{array}"
        )


def dim_su(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int:
    r"""Complex dimension of nilpotent orbit for $\mathfrak{su}(n)$.

    Supports both ``dim_su(n, partition)`` and ``dim_su(partition)`` (inferring
    $n = \sum \lambda_i$).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental
            dimension $n$ of $\mathfrak{su}(n)$, or the integer partition
            $\lambda$ directly.
        partition (list[int] | tuple[int, ...] | None): Integer partition of
            $n$ when `n_or_partition` is an integer.

    Returns:
        int: Complex dimension of the nilpotent orbit, or `-1` if invalid.

    Raises:
        ValueError: If `partition` is omitted when `n_or_partition` is an
            integer.
    """
    from ..generation.t_rho_sigma import is_partition

    if partition is None:
        if not isinstance(n_or_partition, (list, tuple)):
            raise ValueError("partition must be provided.")
        part = list(n_or_partition)
        n = sum(part)
    else:
        n = int(n_or_partition)
        part = list(partition)

    if not is_partition(part, algebra="A", n=n):
        return -1
    dual = dual_partition(part)
    return n**2 - sum(x**2 for x in dual)


def dim_so(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int:
    r"""Complex dimension of nilpotent orbit for $\mathfrak{so}(n)$.

    Supports both ``dim_so(n, partition)`` and ``dim_so(partition)`` (inferring
    $n = \sum \lambda_i$).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental vector
            dimension $n$ of $\mathfrak{so}(n)$, or the BD-partition $\lambda$
            directly.
        partition (list[int] | tuple[int, ...] | None): BD-partition of $n$
            when `n_or_partition` is an integer.

    Returns:
        int: Complex dimension of the nilpotent orbit, or `-1` if invalid.

    Raises:
        ValueError: If `partition` is omitted when `n_or_partition` is an
            integer.
    """
    from ..generation.t_rho_sigma import is_partition

    if partition is None:
        if not isinstance(n_or_partition, (list, tuple)):
            raise ValueError("partition must be provided.")
        part = list(n_or_partition)
        n = sum(part)
    else:
        n = int(n_or_partition)
        part = list(partition)

    alg = "B" if n % 2 == 1 else "D"
    if not is_partition(part, algebra=alg, n=n):
        return -1
    dual = dual_partition(part)
    odd_parts_count = sum(1 for x in part if x % 2 != 0)
    return (n**2 - n - sum(x**2 for x in dual) + odd_parts_count) // 2


def dim_usp(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int:
    r"""Complex dimension of a nilpotent orbit in $\mathfrak{usp}(n)$.

    Supports both ``dim_usp(n, partition)`` and ``dim_usp(partition)``
    (inferring $n = \sum \lambda_i$).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental
            symplectic dimension $n = 2r$ of $\mathfrak{usp}(2r)$, or the
            C-partition $\lambda$ directly.
        partition (list[int] | tuple[int, ...] | None): C-partition of $n$
            when `n_or_partition` is an integer.

    Returns:
        int: Complex dimension of the nilpotent orbit, or `-1` if invalid.

    Raises:
        ValueError: If `partition` is omitted when `n_or_partition` is an
            integer.
    """
    from ..generation.t_rho_sigma import is_partition

    if partition is None:
        if not isinstance(n_or_partition, (list, tuple)):
            raise ValueError("partition must be provided.")
        part = list(n_or_partition)
        n = sum(part)
    else:
        n = int(n_or_partition)
        part = list(partition)

    if not is_partition(part, algebra="C", n=n):
        return -1
    dual = dual_partition(part)
    odd_parts_count = sum(1 for x in part if x % 2 != 0)
    return (n**2 + n - sum(x**2 for x in dual) - odd_parts_count) // 2


def identify_classical(
    algebra: str,
    n_or_target_dim: int,
    target_dim: int | None = None,
) -> NilpotentOrbitList:
    """Identifies classical nilpotent orbits by their dimension.

    Supports both ``identify_classical("A", 4, 6)`` /
    ``identify_classical("SU", 4, 6)`` and ``identify_classical("SU(4)", 6)`` /
    ``identify_classical("A3", 6)``.

    Args:
        algebra (str): Classical series letter (``"A"``, ``"B"``, ``"C"``,
            ``"D"``, ``"SU"``, ``"SO"``, ``"USp"``) or full algebra label
            (e.g., ``"SU(4)"``, ``"A3"``).
        n_or_target_dim (int): Matrix size $n$ when `algebra` is a series
            letter, or `target_dim` when `algebra` includes the rank.
        target_dim (int | None): Target complex orbit dimension when `algebra`
            is a series letter.

    Returns:
        NilpotentOrbitList: Matching classical nilpotent orbits.
    """
    if target_dim is None:
        target_dim = int(n_or_target_dim)
        canon = _canonicalize_orbit_algebra(algebra)
        fam = canon[0].upper()
        rk = rank_of(canon)
        if fam == "A":
            n = rk + 1
        elif fam == "B":
            n = 2 * rk + 1
        elif fam in ("C", "D"):
            n = 2 * rk
        else:
            return NilpotentOrbitList([], algebra=canon)
        algebra = fam
    else:
        n = int(n_or_target_dim)
        alg_up = algebra.strip().upper()
        if alg_up in ("SU", "SL", "A"):
            algebra = "A"
            canon = f"A{n - 1}"
        elif alg_up in ("USP", "SP", "C"):
            algebra = "C"
            canon = f"C{n // 2}"
        elif alg_up in ("SO", "B", "D"):
            if n % 2 == 1:
                algebra = "B"
                canon = f"B{(n - 1) // 2}"
            else:
                algebra = "D"
                canon = f"D{n // 2}"
        elif len(alg_up) > 1:
            canon = _canonicalize_orbit_algebra(algebra)
            algebra = canon[0].upper()
        else:
            algebra = alg_up
            canon = ""

    candidates = []
    partitions = NilpotentOrbitCatalog.get_classical_partitions(n)
    for p in partitions:
        if algebra == "A":
            d = dim_su(n, p)
        elif algebra in ["B", "D"]:
            d = dim_so(n, p)
        elif algebra == "C":
            d = dim_usp(n, p)
        else:
            continue

        if d == target_dim:
            candidates.append(p)
    if canon:
        return NilpotentOrbitList(
            [NilpotentOrbitCatalog.get_orbit(canon, p) for p in candidates],
            algebra=canon,
        )
    return NilpotentOrbitList(candidates)


class NilpotentOrbitCatalog:
    """Catalog of nilpotent orbits and branching embeddings."""

    dim_su = staticmethod(dim_su)
    dim_so = staticmethod(dim_so)
    dim_usp = staticmethod(dim_usp)
    identify_classical = staticmethod(identify_classical)

    @staticmethod
    def get_classical_partitions(n: int) -> list[list[int]]:
        """Generates all integer partitions of `n` in non-increasing order.

        Args:
            n (int): Non-negative integer to partition.

        Returns:
            list[list[int]]: List of non-increasing integer partitions of `n`.
        """

        def generate_partitions(n: int, max_val: int):
            """Yields integer partitions of `n` with parts at most `max_val`.

            Args:
                n (int): Remaining integer sum to partition.
                max_val (int): Maximum allowed part size.

            Yields:
                list[int]: Non-increasing integer partition of `n`.
            """
            if n == 0:
                yield []
                return
            for i in range(min(n, max_val), 0, -1):
                for p in generate_partitions(n - i, i):
                    yield [i] + p

        return list(generate_partitions(n, n))

    @staticmethod
    def get_exceptional_orbits() -> dict[str, dict[str, int]]:
        """Returns mapping of exceptional algebra to label and dimension.

        Returns:
            dict[str, dict[str, int]]: Nested dictionary mapping exceptional
                algebra identifiers to `{label: dim}` pairs.
        """
        return {
            alg: {
                label: info["dim"]
                for label, info in orbits.items()
                if label != "0"
            }
            for alg, orbits in EXCEPTIONAL_ORBITS.items()
        }

    @staticmethod
    def identify_exceptional(algebra: str, target_dim: int) -> list[str]:
        """Identifies exceptional nilpotent orbits matching `target_dim`.

        Args:
            algebra (str): Exceptional Lie algebra identifier.
            target_dim (int): Target complex orbit dimension.

        Returns:
            list[str]: Bala-Carter labels matching `target_dim`.
        """
        canon = canonicalize_algebra(algebra)
        candidates = []
        orbits = EXCEPTIONAL_ORBITS.get(canon, {})
        for label, info in orbits.items():
            if info["dim"] == target_dim and label != "0":
                candidates.append(label)
        return candidates

    @classmethod
    def identify_orbit(
        cls, algebra: str, target_dim: int
    ) -> NilpotentOrbitList:
        """Main entry point for identifying nilpotent orbits by dimension.

        Args:
            algebra (str): Classical or exceptional Lie algebra identifier.
            target_dim (int): Target complex orbit dimension.

        Returns:
            NilpotentOrbitList: Orbits of `algebra` with dimension `target_dim`.
        """
        canon = _canonicalize_orbit_algebra(algebra)
        fam = canon[0].upper()
        if fam in ["G", "F", "E"]:
            labels = cls.identify_exceptional(canon, target_dim)
            return NilpotentOrbitList(
                [cls.get_orbit(canon, lbl) for lbl in labels],
                algebra=canon,
            )

        try:
            rank = int(canon[1:])
        except ValueError:
            return NilpotentOrbitList([], algebra=canon)

        if fam == "A":
            n = rank + 1
            parts = cls.identify_classical("A", n, target_dim)
        elif fam == "B":
            n = 2 * rank + 1
            parts = cls.identify_classical("B", n, target_dim)
        elif fam == "C":
            n = 2 * rank
            parts = cls.identify_classical("C", n, target_dim)
        elif fam == "D":
            n = 2 * rank
            parts = cls.identify_classical("D", n, target_dim)
        else:
            parts = []

        return NilpotentOrbitList(
            [cls.get_orbit(canon, p) for p in parts],
            algebra=canon,
        )

    @classmethod
    def get_orbit(
        cls, algebra: str, label_or_partition: str | list[int] | tuple[int, ...]
    ) -> NilpotentOrbit:
        """Retrieves `NilpotentOrbit` by algebra and label or partition.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int] | tuple[int, ...]): Bala-Carter
                label, partition string, or integer partition sequence.

        Returns:
            NilpotentOrbit: Resolved nilpotent orbit instance.

        Raises:
            KeyError: If an exceptional Bala-Carter label is not found.
            ValueError: If a classical orbit string is not a valid partition.
        """
        if isinstance(label_or_partition, NilpotentOrbit):
            return label_or_partition
        canon = _canonicalize_orbit_algebra(algebra)
        fam = canon[0].upper()

        if fam in ["G", "F", "E"]:
            orbits = EXCEPTIONAL_ORBITS.get(canon, {})
            # Look up normalized label
            query = str(label_or_partition).replace("_", "").replace(" ", "")
            for label, info in orbits.items():
                norm = label.replace("_", "").replace(" ", "")
                if norm.lower() == query.lower():
                    return NilpotentOrbit(
                        algebra=canon,
                        label=label,
                        dim=info["dim"],
                        weighted_dynkin=info["d"],
                        centralizer=info["f"],
                    )
            raise KeyError(
                f"Nilpotent orbit '{label_or_partition}' not found in {canon}."
            )

        # Classical algebra
        rank = rank_of(canon)
        if isinstance(label_or_partition, str):
            import ast

            try:
                part = ast.literal_eval(label_or_partition)
                if isinstance(part, tuple):
                    part = list(part)
                if not isinstance(part, list):
                    raise ValueError
            except Exception as err:
                raise ValueError(
                    "Classical orbit label must be an integer partition: "
                    f"{label_or_partition}"
                ) from err
        else:
            part = list(label_or_partition)

        d = classical_partition_to_weighted_dynkin(canon, part, slansky=False)
        if fam == "A":
            dim = cls.dim_su(rank + 1, part)
        elif fam == "C":
            dim = cls.dim_usp(2 * rank, part)
        elif fam in ["B", "D"]:
            dim = cls.dim_so(2 * rank + 1 if fam == "B" else 2 * rank, part)
        else:
            dim = 0

        return NilpotentOrbit(
            algebra=canon,
            label=str(part),
            dim=dim,
            weighted_dynkin=d,
            partition=part,
        )

    @classmethod
    def get_orbits(cls, algebra: str) -> NilpotentOrbitList:
        """Returns all nilpotent orbits as a `NilpotentOrbitList`.

        Args:
            algebra (str): Lie algebra identifier.

        Returns:
            NilpotentOrbitList: Complete list of nilpotent orbits for `algebra`.
        """
        canon = _canonicalize_orbit_algebra(algebra)
        fam = canon[0].upper()
        if fam in ["G", "F", "E"]:
            orbits = EXCEPTIONAL_ORBITS.get(canon, {})
            return NilpotentOrbitList(
                [
                    NilpotentOrbit(
                        algebra=canon,
                        label=label,
                        dim=info["dim"],
                        weighted_dynkin=info["d"],
                        centralizer=info["f"],
                    )
                    for label, info in orbits.items()
                ],
                algebra=canon,
            )

        # Classical algebra
        rank = rank_of(canon)
        if fam == "A":
            n = rank + 1
            parts = cls.get_classical_partitions(n)
            res = [cls.get_orbit(canon, p) for p in parts]
            return NilpotentOrbitList(res, algebra=canon)
        elif fam == "C":
            n = 2 * rank
            parts = cls.get_classical_partitions(n)
            res = [
                cls.get_orbit(canon, p)
                for p in parts
                if cls.dim_usp(n, p) >= 0
            ]
            return NilpotentOrbitList(res, algebra=canon)
        elif fam in ["B", "D"]:
            n = 2 * rank + 1 if fam == "B" else 2 * rank
            parts = cls.get_classical_partitions(n)
            res = [
                cls.get_orbit(canon, p)
                for p in parts
                if cls.dim_so(n, p) >= 0
            ]
            return NilpotentOrbitList(res, algebra=canon)

        return NilpotentOrbitList([], algebra=canon)

    @classmethod
    def weighted_dynkin_diagram(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        slansky: bool = False,
    ) -> list[int]:
        """Returns the weighted Dynkin diagram for a nilpotent orbit.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int]): Bala-Carter label or integer
                partition.
            slansky (bool): If True, returns labels in Slansky numbering.

        Returns:
            list[int]: Weighted Dynkin diagram characteristics.
        """
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.weighted_dynkin_diagram(slansky=slansky)

    @classmethod
    def sl2_projection_matrix(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        slansky: bool = False,
    ) -> np.ndarray:
        """Computes the sl2 projection matrix for a nilpotent orbit.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int]): Bala-Carter label or integer
                partition.
            slansky (bool): If True, aligns columns with Slansky numbering.

        Returns:
            np.ndarray: Projection matrix of shape `(1, rank)`.
        """
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.sl2_projection_matrix(slansky=slansky)

    @classmethod
    def branch_sl2_irrep(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        highest_weight: list | tuple | str | int,
        slansky: bool = False,
    ) -> RepSum:
        r"""Branches an irrep under a nilpotent orbit $\mathfrak{sl}_2$.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int]): Bala-Carter label or integer
                partition.
            highest_weight (list | tuple | str | int): Highest weight or
                representation specification.
            slansky (bool): If True, interprets weights in Slansky numbering.

        Returns:
            RepSum: Direct-sum decomposition under $\mathfrak{sl}_2$.
        """
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.branch_sl2_irrep(highest_weight, slansky=slansky)


def nilpotent_orbits(algebra: str | RootSpace) -> NilpotentOrbitList:
    """Returns all nilpotent orbits of `algebra` as a `NilpotentOrbitList`.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`
            instance.

    Returns:
        NilpotentOrbitList: Complete list of nilpotent orbits for `algebra`.
    """
    return NilpotentOrbitCatalog.get_orbits(
        _canonicalize_orbit_algebra(algebra)
    )


def get_nilpotent_orbit(
    algebra: str | RootSpace,
    label_or_partition: str | list[int] | tuple[int, ...],
) -> NilpotentOrbit:
    """Retrieves a `NilpotentOrbit` by Bala-Carter label or partition.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`
            instance.
        label_or_partition (str | list[int] | tuple[int, ...]): Bala-Carter
            label or classical integer partition.

    Returns:
        NilpotentOrbit: Resolved nilpotent orbit instance.
    """
    return NilpotentOrbitCatalog.get_orbit(
        _canonicalize_orbit_algebra(algebra), label_or_partition
    )
