r"""Nilpotent orbit classification and branching rules.

This module provides a rigorous algebraic catalog of nilpotent orbits for
classical and exceptional Lie algebras, integrating their Jacobson--Morozov
$\mathfrak{sl}_2$-triples, weighted Dynkin diagrams, and representation
branching decompositions.
"""

from collections import Counter

import numpy as np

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


__all__ = [
    "EXCEPTIONAL_ORBITS",
    "NilpotentOrbit",
    "NilpotentOrbitCatalog",
    "classical_partition_to_weighted_dynkin",
    "dual_partition",
]


def dual_partition(partition: list[int]) -> list[int]:
    """Computes the transpose (conjugate) of an integer partition.

    Args:
        partition: Non-increasing sequence of positive integers.

    Returns:
        The dual partition.
    """
    if not partition:
        return []
    dual = []
    max_val = partition[0]
    for i in range(1, max_val + 1):
        count = sum(1 for x in partition if x >= i)
        dual.append(count)
    return dual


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
        algebra: Classical algebra Cartan label (e.g., 'A3', 'B2', 'C3', 'D4').
        partition: Integer partition specifying Jordan block sizes.
        slansky: If True, returns labels in Slansky convention.

    Returns:
        List of integers representing the weighted Dynkin diagram.

    Raises:
        ValueError: If the partition violates parity constraints for the
            algebra family.
    """
    fam = algebra[0].upper()
    try:
        rank = int(algebra[1:])
    except ValueError as err:
        raise ValueError(
            f"Invalid classical algebra specification: {algebra}"
        ) from err

    # Parity and size checks
    if fam == "A":
        expected_n = rank + 1
        if sum(partition) != expected_n:
            raise ValueError(

                    f"Partition {partition} does not sum to {expected_n} "
                    f"for {algebra}"

            )
    elif fam == "B":
        expected_n = 2 * rank + 1
        if sum(partition) != expected_n:
            raise ValueError(

                    f"Partition {partition} does not sum to {expected_n} "
                    f"for {algebra}"

            )
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 == 0 and count % 2 != 0:
                raise ValueError(

                        f"Even part {part} must appear with even multiplicity "
                        f"in SO({expected_n})"

                )
    elif fam == "C":
        expected_n = 2 * rank
        if sum(partition) != expected_n:
            raise ValueError(

                    f"Partition {partition} does not sum to {expected_n} "
                    f"for {algebra}"

            )
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 != 0 and count % 2 != 0:
                raise ValueError(

                        f"Odd part {part} must appear with even multiplicity "
                        f"in Sp({expected_n})"

                )
    elif fam == "D":
        expected_n = 2 * rank
        if sum(partition) != expected_n:
            raise ValueError(

                    f"Partition {partition} does not sum to {expected_n} "
                    f"for {algebra}"

            )
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 == 0 and count % 2 != 0:
                raise ValueError(

                        f"Even part {part} must appear with even multiplicity "
                        f"in SO({expected_n})"

                )
    else:
        raise ValueError(
            f"Algebra {algebra} is not a classical Lie algebra (A, B, C, D)."
        )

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
        d = dynkin_bourbaki_to_slansky(algebra, d)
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
        """Initializes a NilpotentOrbit instance."""
        self.algebra = canonicalize_algebra(algebra)
        self.label = str(label)
        self.dim = int(dim)
        self.weighted_dynkin = list(weighted_dynkin)
        self.centralizer = str(centralizer)
        self.partition = list(partition) if partition is not None else None

    def weighted_dynkin_diagram(self, slansky: bool = False) -> list[int]:
        """Returns weighted Dynkin diagram in Bourbaki or Slansky basis."""
        if slansky:
            return dynkin_bourbaki_to_slansky(
                self.algebra, self.weighted_dynkin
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
        inv_A = rs.cartan_matrix_inv
        d = np.array(self.weighted_dynkin, dtype=float)
        h = np.dot(inv_A, d)
        P = h.reshape(1, rs.rank)
        if slansky:
            perm = dynkin_bourbaki_to_slansky(
                self.algebra, tuple(range(rs.rank))
            )
            P = P[:, perm]
        return P

    def branch_sl2_irrep(
        self, highest_weight: list | tuple, slansky: bool = False
    ) -> RepSum:
        r"""Decomposes an irrep under the orbit $\mathfrak{sl}_2$ triple.

        Decomposes under the Jacobson--Morozov embedding
        $\mathfrak{sl}_2 \hookrightarrow \mathfrak{g}$.

        Args:
            highest_weight: Highest weight Dynkin labels of the representation.
            slansky: If True, interprets highest_weight in Slansky convention.

        Returns:
            RepSum object containing the $\mathfrak{sl}_2$ irreducible summands.
        """
        from .branching_rules import decompose_irrep_by_projection

        rs = RootSpace(self.algebra, slansky=slansky)
        rep = Representation(rs, highest_weight, slansky=slansky)
        P = self.sl2_projection_matrix(slansky=slansky)
        return decompose_irrep_by_projection(
            rep, RootSpace("A1"), P, slansky=slansky
        )

    def branch_sl2_adjoint(self, slansky: bool = False) -> RepSum:
        r"""Decomposes the adjoint representation under $\mathfrak{sl}_2$."""
        adj_hw = adjoint_highest_weight(self.algebra, slansky=slansky)
        return self.branch_sl2_irrep(adj_hw, slansky=slansky)

    def dim_from_branching(self, slansky: bool = False) -> int:
        r"""Evaluates orbit dimension via adjoint branching.

        Computes $\dim_{\mathbb{C}} \mathcal{O}_e = \dim \mathfrak{g} -
        \dim \mathfrak{c}_{\mathfrak{g}}(e)$.
        """
        decomp = self.branch_sl2_adjoint(slansky=slansky)
        c_dim = sum(decomp.values())
        g_dim = dim_of(self.algebra)
        return int(g_dim - c_dim)

    def __repr__(self) -> str:
        """Returns the string representation of the NilpotentOrbit instance."""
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


class NilpotentOrbitCatalog:
    """Catalog of nilpotent orbits and branching embeddings."""

    @staticmethod
    def dim_su(n: int, partition: list[int]) -> int:
        """Complex dimension of nilpotent orbit for su(N) given partition."""
        if sum(partition) != n:
            return -1
        dual = dual_partition(partition)
        return n**2 - sum(x**2 for x in dual)

    @staticmethod
    def dim_so(n: int, partition: list[int]) -> int:
        """Complex dimension of nilpotent orbit for so(N)."""
        if sum(partition) != n:
            return -1
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 == 0 and count % 2 != 0:
                return -1
        dual = dual_partition(partition)
        odd_parts_count = sum(1 for x in partition if x % 2 != 0)
        return (n**2 - n - sum(x**2 for x in dual) + odd_parts_count) // 2

    @staticmethod
    def dim_usp(n_2: int, partition: list[int]) -> int:
        """Complex dimension of nilpotent orbit for usp(2N). n_2 is 2N."""
        if sum(partition) != n_2:
            return -1
        counts = Counter(partition)
        for part, count in counts.items():
            if part % 2 != 0 and count % 2 != 0:
                return -1
        dual = dual_partition(partition)
        odd_parts_count = sum(1 for x in partition if x % 2 != 0)
        return (n_2**2 + n_2 - sum(x**2 for x in dual) - odd_parts_count) // 2

    @staticmethod
    def get_classical_partitions(n: int) -> list[list[int]]:
        """Generates all integer partitions of n."""

        def generate_partitions(n, max_val):
            if n == 0:
                yield []
                return
            for i in range(min(n, max_val), 0, -1):
                for p in generate_partitions(n - i, i):
                    yield [i] + p

        return list(generate_partitions(n, n))

    @staticmethod
    def identify_classical(
        algebra: str, n: int, target_dim: int
    ) -> list[list[int]]:
        """Identifies classical nilpotent orbits by their dimension."""
        candidates = []
        partitions = NilpotentOrbitCatalog.get_classical_partitions(n)
        for p in partitions:
            if algebra == "A":
                d = NilpotentOrbitCatalog.dim_su(n, p)
            elif algebra in ["B", "D"]:
                d = NilpotentOrbitCatalog.dim_so(n, p)
            elif algebra == "C":
                d = NilpotentOrbitCatalog.dim_usp(n, p)
            else:
                continue

            if d == target_dim:
                candidates.append(p)
        return candidates

    @staticmethod
    def get_exceptional_orbits() -> dict[str, dict[str, int]]:
        """Returns mapping of exceptional algebra to label and dimension."""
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
        """Identifies exceptional nilpotent orbits matching target_dim."""
        canon = canonicalize_algebra(algebra)
        candidates = []
        orbits = EXCEPTIONAL_ORBITS.get(canon, {})
        for label, info in orbits.items():
            if info["dim"] == target_dim and label != "0":
                candidates.append(label)
        return candidates

    @staticmethod
    def identify_orbit(algebra: str, target_dim: int) -> list[str]:
        """Main entry point for identifying nilpotent orbits by dimension."""
        canon = canonicalize_algebra(algebra)
        fam = canon[0].upper()
        if fam in ["G", "F", "E"]:
            return NilpotentOrbitCatalog.identify_exceptional(canon, target_dim)

        try:
            rank = int(canon[1:])
        except ValueError:
            return []

        if fam == "A":
            n = rank + 1
            parts = NilpotentOrbitCatalog.identify_classical("A", n, target_dim)
            return [str(p) for p in parts]
        elif fam == "B":
            n = 2 * rank + 1
            parts = NilpotentOrbitCatalog.identify_classical("B", n, target_dim)
            return [str(p) for p in parts]
        elif fam == "C":
            n = 2 * rank
            parts = NilpotentOrbitCatalog.identify_classical("C", n, target_dim)
            return [str(p) for p in parts]
        elif fam == "D":
            n = 2 * rank
            parts = NilpotentOrbitCatalog.identify_classical("D", n, target_dim)
            return [str(p) for p in parts]

        return []

    @classmethod
    def get_orbit(
        cls, algebra: str, label_or_partition: str | list[int]
    ) -> NilpotentOrbit:
        """Retrieves NilpotentOrbit by algebra and label or partition."""
        canon = canonicalize_algebra(algebra)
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
    def get_orbits(cls, algebra: str) -> list[NilpotentOrbit]:
        """Returns all nilpotent orbits for an algebra."""
        canon = canonicalize_algebra(algebra)
        fam = canon[0].upper()
        if fam in ["G", "F", "E"]:
            orbits = EXCEPTIONAL_ORBITS.get(canon, {})
            return [
                NilpotentOrbit(
                    algebra=canon,
                    label=label,
                    dim=info["dim"],
                    weighted_dynkin=info["d"],
                    centralizer=info["f"],
                )
                for label, info in orbits.items()
            ]

        # Classical algebra
        rank = rank_of(canon)
        if fam == "A":
            n = rank + 1
            parts = cls.get_classical_partitions(n)
            res = []
            for p in parts:
                res.append(cls.get_orbit(canon, p))
            return res
        elif fam == "C":
            n = 2 * rank
            parts = cls.get_classical_partitions(n)
            res = []
            for p in parts:
                if cls.dim_usp(n, p) >= 0:
                    res.append(cls.get_orbit(canon, p))
            return res
        elif fam in ["B", "D"]:
            n = 2 * rank + 1 if fam == "B" else 2 * rank
            parts = cls.get_classical_partitions(n)
            res = []
            for p in parts:
                if cls.dim_so(n, p) >= 0:
                    res.append(cls.get_orbit(canon, p))
            return res

        return []

    @classmethod
    def weighted_dynkin_diagram(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        slansky: bool = False,
    ) -> list[int]:
        """Returns the weighted Dynkin diagram for a nilpotent orbit."""
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.weighted_dynkin_diagram(slansky=slansky)

    @classmethod
    def sl2_projection_matrix(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        slansky: bool = False,
    ) -> np.ndarray:
        """Computes the sl2 projection matrix for a nilpotent orbit."""
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.sl2_projection_matrix(slansky=slansky)

    @classmethod
    def branch_sl2_irrep(
        cls,
        algebra: str,
        label_or_partition: str | list[int],
        highest_weight: list | tuple,
        slansky: bool = False,
    ) -> RepSum:
        r"""Branches an irrep under a nilpotent orbit $\mathfrak{sl}_2$."""
        orb = cls.get_orbit(algebra, label_or_partition)
        return orb.branch_sl2_irrep(highest_weight, slansky=slansky)
