"""Nilpotent orbit classification and branching rules.

This module provides a rigorous algebraic catalog of nilpotent orbits for
classical and exceptional Lie algebras, integrating their Jacobson--Morozov
sl(2)-triples, weighted Dynkin diagrams, and representation branching
decompositions.
"""

import re
from collections.abc import Sequence
from typing import TypedDict

import networkx as nx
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
        str: Canonical Cartan label, preserving `"B1"` and `"C1"`.

    Raises:
        ValueError: If a symplectic group specification has odd dimension.
    """
    if isinstance(algebra, str):
        s = algebra.strip()
        if re.match(r"^(?:S?O\s*\(\s*3\s*\)|B_?1)$", s, re.IGNORECASE):
            return "B1"
        if re.match(
            r"^(?:(?:USp|Sp)(?:_?prime|')?\s*\(\s*2\s*\)|C(?:'|_?prime)?_?1)$",
            s,
            re.IGNORECASE,
        ):
            return "C1"
        m_o = re.match(r"^O\s*\(\s*(\d+)\s*\)$", s, re.IGNORECASE)
        if m_o:
            return canonicalize_algebra(f"SO({m_o.group(1)})")
        m_spp = re.match(
            r"^(?:USp|Sp|C)(?:_?prime|')\s*\(\s*(\d+)\s*\)$",
            s,
            re.IGNORECASE,
        )
        if m_spp:
            val = int(m_spp.group(1))
            if val < 2 or val % 2 != 0:
                raise ValueError(
                    f"Symplectic group {algebra!r} requires an even "
                    "dimension 2N."
                )
            return "C1" if val == 2 else f"C{val // 2}"
    return canonicalize_algebra(algebra)


def _resolve_classical_orbit_algebra(
    algebra: str | RootSpace, total: int | None = None
) -> str:
    """Resolve bare classical family names (`"D"`, `"SO"`) using `total`.

    Args:
        algebra (str | RootSpace): Classical family or ranked algebra string.
        total (int | None, optional): Sum of the partition parts used to infer
            the Cartan rank when `algebra` omits it. Defaults to `None`.

    Returns:
        str: Canonical Cartan label (preserving `"B1"` and `"C1"`).

    Raises:
        ValueError: If `total` is incompatible with the requested classical
            series parity.
    """
    if isinstance(algebra, str) and total is not None and total > 0:
        compact = re.sub(r"[\s_]+", "", algebra).upper()
        if compact in ("A", "SU", "SL"):
            return f"A{total - 1}"
        if compact in ("B", "SOODD", "OODD"):
            if total % 2 != 1:
                raise ValueError(
                    f"Odd orthogonal algebra {algebra!r} requires odd "
                    f"partition sum, got {total}."
                )
            return "B1" if total == 3 else f"B{(total - 1) // 2}"
        if compact in ("C", "USP", "SP", "USPPRIME", "USP'", "SP'", "C'"):
            if total % 2 != 0:
                raise ValueError(
                    f"Symplectic algebra {algebra!r} requires even "
                    f"partition sum, got {total}."
                )
            return "C1" if total == 2 else f"C{total // 2}"
        if compact in ("D", "SOEVEN", "OEVEN"):
            if total % 2 != 0 or total < 4:
                raise ValueError(
                    f"Even orthogonal algebra {algebra!r} requires even "
                    f"partition sum >= 4, got {total}."
                )
            return f"D{total // 2}"
        if compact in ("SO", "O"):
            if total % 2 == 1:
                return "B1" if total == 3 else f"B{(total - 1) // 2}"
            if total >= 4:
                return f"D{total // 2}"
    return _canonicalize_orbit_algebra(algebra)


def _is_very_even_d_partition(partition: list[int] | tuple[int, ...]) -> bool:
    """Return True if `partition` is non-empty and has only even parts.

    Args:
        partition (list[int] | tuple[int, ...]): Admissible D-type partition.

    Returns:
        bool: True when every part of `partition` is even.
    """
    return bool(partition) and all(int(p) % 2 == 0 for p in partition)


def _normalize_spinor_label(spinor: str | int | None) -> str:
    """Normalize a very-even D_2k spinor branch label to `"I"` or `"II"`.

    Args:
        spinor (str | int | None): Spinor branch selector (`"I"`, `"II"`,
            `1`, `2`, or `None`).

    Returns:
        str: Canonical spinor label `"I"` or `"II"`.

    Raises:
        ValueError: If `spinor` is not a recognized spinor branch selector.
    """
    if spinor is None:
        return "I"
    if isinstance(spinor, int) and not isinstance(spinor, bool):
        if spinor == 1:
            return "I"
        if spinor == 2:
            return "II"
    if isinstance(spinor, str):
        clean = spinor.strip().upper()
        if clean in ("I", "1"):
            return "I"
        if clean in ("II", "2"):
            return "II"
    raise ValueError(
        f"Invalid spinor orbit label {spinor!r}; expected 'I' or 'II'."
    )


def _classical_centralizer(canon_algebra: str, partition: list[int]) -> str:
    """Compute the reductive centralizer `f` of a classical nilpotent orbit.

    Applies Collingwood--McGovern Theorem 6.1.3 to express the reductive part
    of the centralizer in canonical Cartan notation (`"A1+U1"`, `"C2"`,
    `"-"` when trivial).

    Args:
        canon_algebra (str): Canonical classical Cartan label (`A_r`, `B_r`,
            `C_r`, or `D_r`).
        partition (list[int]): Jordan block partition of the orbit.

    Returns:
        str: Canonical `"+"`-joined reductive centralizer label, or `"-"`.
    """
    counts: dict[int, int] = {}
    for p in partition:
        counts[p] = counts.get(p, 0) + 1

    fam = canon_algebra[0].upper()
    non_abelian: list[str] = []
    u1_count = 0

    def _add_sp(m: int) -> None:
        """Append the symplectic centralizer factor `sp(m)` for even `m`.

        Args:
            m (int): Even Jordan block multiplicity.
        """
        if m == 2:
            non_abelian.append("A1")
        elif m >= 4:
            non_abelian.append(f"C{m // 2}")

    def _add_so(m: int) -> None:
        """Append the orthogonal centralizer factor `so(m)`.

        Args:
            m (int): Jordan block multiplicity.
        """
        nonlocal u1_count
        if m == 2:
            u1_count += 1
        elif m == 3:
            non_abelian.append("A1")
        elif m == 4:
            non_abelian.extend(["A1", "A1"])
        elif m >= 5:
            if m % 2 == 1:
                non_abelian.append(f"B{(m - 1) // 2}")
            else:
                non_abelian.append(f"D{m // 2}")

    if fam == "A":
        for mult in counts.values():
            if mult >= 2:
                non_abelian.append(f"A{mult - 1}")
        u1_count = max(0, len(counts) - 1)
    elif fam in ("B", "D"):
        for part, mult in counts.items():
            if part % 2 == 0:
                _add_sp(mult)
            else:
                _add_so(mult)
    elif fam == "C":
        for part, mult in counts.items():
            if part % 2 == 1:
                _add_sp(mult)
            else:
                _add_so(mult)

    non_abelian.sort(key=lambda tok: (-dim_of(tok), tok))
    tokens = non_abelian + ["U1"] * u1_count
    return "+".join(tokens) if tokens else "-"


_NON_SPECIAL_EXCEPTIONAL_ORBITS: dict[str, set[str]] = {
    "G2": {"A1", "~A1"},
    "F4": {"A1", "A2+~A1", "B2", "~A2+A1", "C3(a1)"},
    "E6": {"3A1", "2A2+A1", "A3+A1", "A5"},
    "E7": {
        "(3A1)'",
        "4A1",
        "2A2+A1",
        "(A3+A1)'",
        "A3+2A1",
        "D4+A1",
        "(A5)'",
        "A5+A1",
        "D6(a2)",
        "D6",
    },
    "E8": {
        "3A1",
        "4A1",
        "A2+3A1",
        "2A2+A1",
        "A3+A1",
        "2A2+2A1",
        "A3+2A1",
        "A3+A2+A1",
        "D4+A1",
        "2A3",
        "A5",
        "A4+A3",
        "A5+A1",
        "D5(a1)+A2",
        "D6(a2)",
        "E6(a3)+A1",
        "E7(a5)",
        "D5+A1",
        "D6",
        "A7",
        "E6+A1",
        "E7(a2)",
        "D7",
        "E7",
    },
}


_EXCEPTIONAL_SPALTENSTEIN_DUALS: dict[str, dict[str, str]] = {
    "G2": {
        "0": "G2",
        "A1": "G2(a1)",
        "~A1": "G2(a1)",
        "G2(a1)": "G2(a1)",
        "G2": "0",
    },
    "F4": {
        "0": "F4",
        "A1": "F4(a1)",
        "~A1": "F4(a1)",
        "A1+~A1": "F4(a2)",
        "A2": "B3",
        "~A2": "C3",
        "A2+~A1": "F4(a3)",
        "B2": "F4(a3)",
        "~A2+A1": "F4(a3)",
        "C3(a1)": "F4(a3)",
        "F4(a3)": "F4(a3)",
        "B3": "A2",
        "C3": "~A2",
        "F4(a2)": "A1+~A1",
        "F4(a1)": "~A1",
        "F4": "0",
    },
    "E6": {
        "0": "E6",
        "A1": "E6(a1)",
        "2A1": "D5",
        "3A1": "E6(a3)",
        "A2": "E6(a3)",
        "A2+A1": "D5(a1)",
        "2A2": "D4",
        "A2+2A1": "A4+A1",
        "A3": "A4",
        "2A2+A1": "D4(a1)",
        "A3+A1": "D4(a1)",
        "D4(a1)": "D4(a1)",
        "A4": "A3",
        "D4": "2A2",
        "A4+A1": "A2+2A1",
        "D5(a1)": "A2+A1",
        "A5": "A2",
        "E6(a3)": "A2",
        "D5": "2A1",
        "E6(a1)": "A1",
        "E6": "0",
    },
    "E7": {
        "0": "E7",
        "A1": "E7(a1)",
        "2A1": "E7(a2)",
        "(3A1)''": "E6",
        "(3A1)'": "E7(a3)",
        "A2": "E7(a3)",
        "4A1": "E6(a1)",
        "A2+A1": "E6(a1)",
        "A2+2A1": "E7(a4)",
        "A3": "D6(a1)",
        "2A2": "D5+A1",
        "A2+3A1": "A6",
        "(A3+A1)''": "D5",
        "2A2+A1": "E7(a5)",
        "(A3+A1)'": "E7(a5)",
        "D4(a1)": "E7(a5)",
        "A3+2A1": "E6(a3)",
        "D4": "(A5)''",
        "D4(a1)+A1": "E6(a3)",
        "A3+A2": "D5(a1)+A1",
        "A4": "D5(a1)",
        "A3+A2+A1": "A4+A2",
        "(A5)''": "D4",
        "D4+A1": "A4",
        "A4+A1": "A4+A1",
        "D5(a1)": "A4",
        "A4+A2": "A3+A2+A1",
        "(A5)'": "D4(a1)+A1",
        "A5+A1": "D4(a1)",
        "D5(a1)+A1": "A3+A2",
        "D6(a2)": "D4(a1)",
        "E6(a3)": "D4(a1)+A1",
        "D5": "(A3+A1)''",
        "E7(a5)": "D4(a1)",
        "A6": "A2+3A1",
        "D5+A1": "2A2",
        "D6(a1)": "A3",
        "E7(a4)": "A2+2A1",
        "D6": "A2",
        "E6(a1)": "A2+A1",
        "E6": "(3A1)''",
        "E7(a3)": "A2",
        "E7(a2)": "2A1",
        "E7(a1)": "A1",
        "E7": "0",
    },
    "E8": {
        "0": "E8",
        "A1": "E8(a1)",
        "2A1": "E8(a2)",
        "3A1": "E8(a3)",
        "A2": "E8(a3)",
        "4A1": "E8(a4)",
        "A2+A1": "E8(a4)",
        "A2+2A1": "E8(b4)",
        "A3": "E7(a1)",
        "A2+3A1": "E8(a5)",
        "2A2": "E8(a5)",
        "2A2+A1": "E8(b5)",
        "A3+A1": "E8(b5)",
        "D4(a1)": "E8(b5)",
        "D4": "E6",
        "2A2+2A1": "E8(a6)",
        "A3+2A1": "E8(a6)",
        "D4(a1)+A1": "E8(a6)",
        "A3+A2": "D7(a1)",
        "A4": "E7(a3)",
        "A3+A2+A1": "E8(b6)",
        "D4+A1": "E6(a1)",
        "D4(a1)+A2": "E8(b6)",
        "A4+A1": "E6(a1)+A1",
        "2A3": "D7(a2)",
        "D5(a1)": "E6(a1)",
        "A4+2A1": "D7(a2)",
        "A4+A2": "D5+A2",
        "A5": "D6(a1)",
        "D5(a1)+A1": "E7(a4)",
        "A4+A2+A1": "A6+A1",
        "D4+A2": "A6",
        "E6(a3)": "D6(a1)",
        "D5": "D5",
        "A4+A3": "E8(a7)",
        "A5+A1": "E8(a7)",
        "D5(a1)+A2": "E8(a7)",
        "D6(a2)": "E8(a7)",
        "E6(a3)+A1": "E8(a7)",
        "E7(a5)": "E8(a7)",
        "D5+A1": "E6(a3)",
        "D6(a1)": "E6(a3)",
        "A6": "D4+A2",
        "D5+A2": "A4+A2",
        "E6(a1)": "D5(a1)",
        "A6+A1": "A4+A2+A1",
        "D6": "A4",
        "E6": "D4",
        "D7(a2)": "A4+2A1",
        "E7(a4)": "D5(a1)+A1",
        "E6(a1)+A1": "A4+A1",
        "D7(a1)": "A3+A2",
        "A7": "D4(a1)+A2",
        "E7(a3)": "A4",
        "D7": "2A2",
        "E6+A1": "D4(a1)",
        "E7(a2)": "D4(a1)",
        "E8(a7)": "E8(a7)",
        "E7(a1)": "A3",
        "E8(b6)": "D4(a1)+A2",
        "E7": "A2",
        "E8(a6)": "D4(a1)+A1",
        "E8(b5)": "D4(a1)",
        "E8(a5)": "2A2",
        "E8(b4)": "A2+2A1",
        "E8(a4)": "A2+A1",
        "E8(a3)": "A2",
        "E8(a2)": "2A1",
        "E8(a1)": "A1",
        "E8": "0",
    },
}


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
    "identify_nilpotent_orbit",
    "nilpotent_orbits",
]


class _ExceptionalOrbitInfo(TypedDict):
    """Typed Bala--Carter table entry for an exceptional nilpotent orbit."""

    dim: int
    d: list[int]
    f: str


# Complete exceptional nilpotent orbit classifications
# Format: {algebra: {label: {"dim": complex_dim,
#                            "d": weighted_dynkin_bourbaki,
#                            "f": centralizer}}}
EXCEPTIONAL_ORBITS: dict[str, dict[str, _ExceptionalOrbitInfo]] = {
    "G2": {
        "0": {"dim": 0, "d": [0, 0], "f": "G2"},
        "A1": {"dim": 6, "d": [0, 1], "f": "A1"},
        "~A1": {"dim": 8, "d": [1, 0], "f": "A1"},
        "G2(a1)": {"dim": 10, "d": [0, 2], "f": "-"},
        "G2": {"dim": 12, "d": [2, 2], "f": "-"},
    },
    "F4": {
        "0": {"dim": 0, "d": [0, 0, 0, 0], "f": "F4"},
        "A1": {"dim": 16, "d": [1, 0, 0, 0], "f": "C3"},
        "~A1": {"dim": 22, "d": [0, 0, 0, 1], "f": "A3"},
        "A1+~A1": {"dim": 28, "d": [0, 1, 0, 0], "f": "A1+A1"},
        "A2": {"dim": 30, "d": [2, 0, 0, 0], "f": "A2"},
        "~A2": {"dim": 30, "d": [0, 0, 0, 2], "f": "G2"},
        "A2+~A1": {"dim": 34, "d": [0, 0, 1, 0], "f": "A1"},
        "B2": {"dim": 36, "d": [2, 0, 0, 1], "f": "A1+A1"},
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
        "2A1": {"dim": 32, "d": [1, 0, 0, 0, 0, 1], "f": "B3+U1"},
        "3A1": {"dim": 40, "d": [0, 0, 0, 1, 0, 0], "f": "A2+A1"},
        "A2": {"dim": 42, "d": [0, 2, 0, 0, 0, 0], "f": "A2+A2"},
        "A2+A1": {"dim": 46, "d": [1, 1, 0, 0, 0, 1], "f": "A2+U1"},
        "2A2": {"dim": 48, "d": [2, 0, 0, 0, 0, 2], "f": "G2"},
        "A2+2A1": {"dim": 50, "d": [0, 0, 1, 0, 1, 0], "f": "A1+U1"},
        "A3": {"dim": 52, "d": [1, 2, 0, 0, 0, 1], "f": "B2+U1"},
        "2A2+A1": {"dim": 54, "d": [1, 0, 0, 1, 0, 1], "f": "A1"},
        "A3+A1": {"dim": 56, "d": [0, 1, 1, 0, 1, 0], "f": "A1+U1"},
        "D4(a1)": {"dim": 58, "d": [0, 0, 0, 2, 0, 0], "f": "U1+U1"},
        "A4": {"dim": 60, "d": [2, 2, 0, 0, 0, 2], "f": "A1+U1"},
        "D4": {"dim": 60, "d": [0, 2, 0, 2, 0, 0], "f": "A2"},
        "A4+A1": {"dim": 62, "d": [1, 1, 1, 0, 1, 1], "f": "U1"},
        "D5(a1)": {"dim": 64, "d": [1, 2, 1, 0, 1, 1], "f": "U1"},
        "A5": {"dim": 64, "d": [2, 1, 1, 0, 1, 2], "f": "A1"},
        "E6(a3)": {"dim": 66, "d": [2, 0, 0, 2, 0, 2], "f": "-"},
        "D5": {"dim": 68, "d": [2, 2, 0, 2, 0, 2], "f": "U1"},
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


# Covering relations (u, v) from higher-dimensional orbit u to covered orbit v
# in the Bala--Carter closure Hasse diagrams of G2, F4, E6, E7, and E8
# (Spaltenstein, Lecture Notes in Math. 946, pp. 247--255).
_EXCEPTIONAL_CLOSURE_COVERS: dict[str, tuple[tuple[str, str], ...]] = {
    "G2": (
        ("G2", "G2(a1)"),
        ("G2(a1)", "~A1"),
        ("~A1", "A1"),
        ("A1", "0"),
    ),
    "F4": (
        ("F4", "F4(a1)"),
        ("F4(a1)", "F4(a2)"),
        ("F4(a2)", "B3"),
        ("F4(a2)", "C3"),
        ("B3", "F4(a3)"),
        ("C3", "F4(a3)"),
        ("F4(a3)", "C3(a1)"),
        ("C3(a1)", "B2"),
        ("C3(a1)", "~A2+A1"),
        ("B2", "A2+~A1"),
        ("~A2+A1", "A2+~A1"),
        ("~A2+A1", "~A2"),
        ("A2+~A1", "A2"),
        ("A2", "A1+~A1"),
        ("~A2", "A1+~A1"),
        ("A1+~A1", "~A1"),
        ("~A1", "A1"),
        ("A1", "0"),
    ),
    "E6": (
        ("E6", "E6(a1)"),
        ("E6(a1)", "D5"),
        ("D5", "E6(a3)"),
        ("E6(a3)", "A5"),
        ("E6(a3)", "D5(a1)"),
        ("A5", "A4+A1"),
        ("D5(a1)", "A4+A1"),
        ("D5(a1)", "D4"),
        ("A4+A1", "A4"),
        ("A4", "D4(a1)"),
        ("D4", "D4(a1)"),
        ("D4(a1)", "A3+A1"),
        ("A3+A1", "2A2+A1"),
        ("A3+A1", "A3"),
        ("2A2+A1", "2A2"),
        ("2A2+A1", "A2+2A1"),
        ("A3", "A2+2A1"),
        ("A2+2A1", "A2+A1"),
        ("2A2", "A2+A1"),
        ("A2+A1", "A2"),
        ("A2", "3A1"),
        ("3A1", "2A1"),
        ("2A1", "A1"),
        ("A1", "0"),
    ),
    "E7": (
        ("E7", "E7(a1)"),
        ("E7(a1)", "E7(a2)"),
        ("E7(a2)", "E6"),
        ("E7(a2)", "E7(a3)"),
        ("E6", "E6(a1)"),
        ("E7(a3)", "D6"),
        ("E7(a3)", "E6(a1)"),
        ("D6", "E7(a4)"),
        ("E6(a1)", "E7(a4)"),
        ("E7(a4)", "A6"),
        ("E7(a4)", "D5+A1"),
        ("E7(a4)", "D6(a1)"),
        ("A6", "E7(a5)"),
        ("D5+A1", "D5"),
        ("D5+A1", "E7(a5)"),
        ("D6(a1)", "D5"),
        ("D6(a1)", "E7(a5)"),
        ("D5", "E6(a3)"),
        ("E7(a5)", "D6(a2)"),
        ("E7(a5)", "E6(a3)"),
        ("D6(a2)", "(A5)'"),
        ("D6(a2)", "A5+A1"),
        ("D6(a2)", "D5(a1)+A1"),
        ("E6(a3)", "(A5)'"),
        ("E6(a3)", "D5(a1)+A1"),
        ("(A5)'", "A4+A2"),
        ("A5+A1", "(A5)''"),
        ("A5+A1", "A4+A2"),
        ("D5(a1)+A1", "A4+A2"),
        ("D5(a1)+A1", "D5(a1)"),
        ("A4+A2", "A4+A1"),
        ("D5(a1)", "A4+A1"),
        ("D5(a1)", "D4+A1"),
        ("A4+A1", "A3+A2+A1"),
        ("A4+A1", "A4"),
        ("(A5)''", "A4"),
        ("D4+A1", "A3+A2+A1"),
        ("D4+A1", "D4"),
        ("A3+A2+A1", "A3+A2"),
        ("A4", "A3+A2"),
        ("A3+A2", "D4(a1)+A1"),
        ("D4", "D4(a1)"),
        ("D4(a1)+A1", "A3+2A1"),
        ("D4(a1)+A1", "D4(a1)"),
        ("A3+2A1", "(A3+A1)'"),
        ("A3+2A1", "(A3+A1)''"),
        ("D4(a1)", "(A3+A1)'"),
        ("(A3+A1)'", "2A2+A1"),
        ("(A3+A1)'", "A3"),
        ("2A2+A1", "2A2"),
        ("2A2+A1", "A2+3A1"),
        ("(A3+A1)''", "2A2"),
        ("(A3+A1)''", "A3"),
        ("2A2", "A2+2A1"),
        ("A2+3A1", "A2+2A1"),
        ("A3", "A2+2A1"),
        ("A2+2A1", "A2+A1"),
        ("A2+A1", "4A1"),
        ("A2+A1", "A2"),
        ("4A1", "(3A1)'"),
        ("4A1", "(3A1)''"),
        ("A2", "(3A1)'"),
        ("(3A1)'", "2A1"),
        ("(3A1)''", "2A1"),
        ("2A1", "A1"),
        ("A1", "0"),
    ),
    "E8": (
        ("E8", "E8(a1)"),
        ("E8(a1)", "E8(a2)"),
        ("E8(a2)", "E8(a3)"),
        ("E8(a3)", "E7"),
        ("E8(a3)", "E8(a4)"),
        ("E7", "E8(b4)"),
        ("E8(a4)", "E8(b4)"),
        ("E8(b4)", "E7(a1)"),
        ("E8(b4)", "E8(a5)"),
        ("E7(a1)", "E8(b5)"),
        ("E8(a5)", "D7"),
        ("E8(a5)", "E8(b5)"),
        ("D7", "E7(a2)"),
        ("D7", "E8(a6)"),
        ("E8(b5)", "E7(a2)"),
        ("E8(b5)", "E8(a6)"),
        ("E7(a2)", "D7(a1)"),
        ("E7(a2)", "E6+A1"),
        ("E8(a6)", "D7(a1)"),
        ("D7(a1)", "E7(a3)"),
        ("D7(a1)", "E8(b6)"),
        ("E6+A1", "E6"),
        ("E6+A1", "E7(a3)"),
        ("E6+A1", "E8(b6)"),
        ("E7(a3)", "D6"),
        ("E7(a3)", "E6(a1)+A1"),
        ("E8(b6)", "A7"),
        ("E8(b6)", "E6(a1)+A1"),
        ("A7", "D7(a2)"),
        ("E6(a1)+A1", "D7(a2)"),
        ("E6(a1)+A1", "E6(a1)"),
        ("D6", "D5+A2"),
        ("D7(a2)", "D5+A2"),
        ("E6", "E6(a1)"),
        ("D5+A2", "A6+A1"),
        ("D5+A2", "E7(a4)"),
        ("E6(a1)", "E7(a4)"),
        ("A6+A1", "A6"),
        ("E7(a4)", "A6"),
        ("E7(a4)", "D6(a1)"),
        ("A6", "E8(a7)"),
        ("D6(a1)", "D5+A1"),
        ("D6(a1)", "E8(a7)"),
        ("D5+A1", "D5"),
        ("D5+A1", "E7(a5)"),
        ("E8(a7)", "E7(a5)"),
        ("E7(a5)", "D6(a2)"),
        ("E7(a5)", "E6(a3)+A1"),
        ("D6(a2)", "A5+A1"),
        ("D6(a2)", "D5(a1)+A2"),
        ("D6(a2)", "E6(a3)"),
        ("E6(a3)+A1", "A5+A1"),
        ("E6(a3)+A1", "D5(a1)+A2"),
        ("E6(a3)+A1", "E6(a3)"),
        ("A5+A1", "A4+A3"),
        ("A5+A1", "A5"),
        ("A5+A1", "D4+A2"),
        ("D5(a1)+A2", "A4+A3"),
        ("D5(a1)+A2", "D4+A2"),
        ("A4+A3", "A4+A2+A1"),
        ("D5", "E6(a3)"),
        ("D4+A2", "A4+A2+A1"),
        ("D4+A2", "D5(a1)+A1"),
        ("E6(a3)", "A5"),
        ("E6(a3)", "D5(a1)+A1"),
        ("A4+A2+A1", "A4+A2"),
        ("A5", "A4+A2"),
        ("D5(a1)+A1", "A4+A2"),
        ("D5(a1)+A1", "D5(a1)"),
        ("A4+A2", "A4+2A1"),
        ("A4+2A1", "2A3"),
        ("A4+2A1", "A4+A1"),
        ("D5(a1)", "A4+A1"),
        ("D5(a1)", "D4+A1"),
        ("2A3", "D4(a1)+A2"),
        ("A4+A1", "A4"),
        ("A4+A1", "D4(a1)+A2"),
        ("D4(a1)+A2", "A3+A2+A1"),
        ("D4+A1", "A3+A2+A1"),
        ("D4+A1", "D4"),
        ("A3+A2+A1", "A3+A2"),
        ("A4", "A3+A2"),
        ("A3+A2", "D4(a1)+A1"),
        ("D4(a1)+A1", "A3+2A1"),
        ("D4(a1)+A1", "D4(a1)"),
        ("A3+2A1", "2A2+2A1"),
        ("A3+2A1", "A3+A1"),
        ("2A2+2A1", "2A2+A1"),
        ("D4", "D4(a1)"),
        ("D4(a1)", "A3+A1"),
        ("A3+A1", "2A2+A1"),
        ("A3+A1", "A3"),
        ("2A2+A1", "2A2"),
        ("2A2", "A2+3A1"),
        ("A2+3A1", "A2+2A1"),
        ("A3", "A2+2A1"),
        ("A2+2A1", "A2+A1"),
        ("A2+A1", "4A1"),
        ("A2+A1", "A2"),
        ("4A1", "3A1"),
        ("A2", "3A1"),
        ("3A1", "2A1"),
        ("2A1", "A1"),
        ("A1", "0"),
    ),
}

_EXCEPTIONAL_CLOSURE_GRAPHS: dict[str, nx.DiGraph] = {}


def _get_exceptional_closure_graph(canon_algebra: str) -> nx.DiGraph:
    """Return cached transitive-reduction closure Hasse diagram for G2..E8.

    Args:
        canon_algebra (str): Canonical exceptional Lie algebra label (`"G2"`,
            `"F4"`, `"E6"`, `"E7"`, or `"E8"`).

    Returns:
        nx.DiGraph: Directed closure Hasse diagram with edges `(u, v)` from
        higher-dimensional orbit `u` to covered orbit `v`.
    """
    cached = _EXCEPTIONAL_CLOSURE_GRAPHS.get(canon_algebra)
    if cached is not None:
        return cached

    g = nx.DiGraph()
    for orb in NilpotentOrbitCatalog.get_orbits(canon_algebra):
        g.add_node(orb.label, dim=orb.dim, orbit=orb)
    g.add_edges_from(_EXCEPTIONAL_CLOSURE_COVERS.get(canon_algebra, ()))
    _EXCEPTIONAL_CLOSURE_GRAPHS[canon_algebra] = g
    return g


def _parse_classical_orbit_spec(
    label_or_partition: str | list[int] | tuple[int, ...],
    spinor: str | int | None = None,
) -> tuple[list[int], str | None]:
    """Parse a classical partition and optional `^I` / `^II` spinor suffix.

    Args:
        label_or_partition (str | list[int] | tuple[int, ...]): Partition
            sequence or string such as `"[4, 4]"` or `"[4, 4]^II"`.
        spinor (str | int | None, optional): Explicit spinor branch selector
            (`"I"`, `"II"`, `1`, `2`, or `None`). Defaults to `None`.

    Returns:
        tuple[list[int], str | None]: Parsed `(partition, spinor_label)` pair.

    Raises:
        ValueError: If `label_or_partition` cannot be parsed as a partition or
            if `spinor` conflicts with an embedded string suffix.
    """
    import ast

    parsed_spinor: str | None = None
    if isinstance(label_or_partition, str):
        raw = label_or_partition.strip()
        m_suf = re.match(r"^(.*?)(?:\^|_)\s*(II|I|2|1)\s*$", raw, re.IGNORECASE)
        if m_suf:
            raw = m_suf.group(1).strip()
            parsed_spinor = _normalize_spinor_label(m_suf.group(2))
        try:
            part = ast.literal_eval(raw)
            if isinstance(part, tuple):
                part = list(part)
            if not isinstance(part, list):
                raise ValueError
        except Exception as err:
            raise ValueError(
                "Classical orbit label must be an integer partition: "
                f"{label_or_partition}"
            ) from err
    elif isinstance(label_or_partition, (list, tuple)):
        part = list(label_or_partition)
    else:
        raise ValueError(
            "Classical orbit label must be an integer partition: "
            f"{label_or_partition!r}"
        )

    if spinor is not None:
        norm_sp = _normalize_spinor_label(spinor)
        if parsed_spinor is not None and parsed_spinor != norm_sp:
            raise ValueError(
                f"Conflicting spinor labels {parsed_spinor!r} and {norm_sp!r} "
                f"for {label_or_partition!r}."
            )
        parsed_spinor = norm_sp
    return part, parsed_spinor


def classical_partition_to_weighted_dynkin(
    algebra: str,
    partition: list[int] | tuple[int, ...],
    slansky: bool = False,
    spinor: str | int = "I",
) -> list[int]:
    """Constructs the weighted Dynkin diagram for a classical nilpotent orbit.

    Under the Jacobson--Morozov theorem, the semisimple generator `h` in
    the standard matrix representation has integer eigenvalues sorted
    non-increasingly. The simple roots evaluate on `h` to yield the Dynkin
    labels `d_i = alpha_i(h)`. For very-even partitions of `D_{2k}`
    (`SO(4k)`), `spinor="I"` sets `(d_{2k-1}, d_{2k}) = (2, 0)` whereas
    `spinor="II"` sets `(d_{2k-1}, d_{2k}) = (0, 2)` in Bourbaki ordering.

    Args:
        algebra (str): Classical algebra Cartan label, series letter (`"A"`,
            `"B"`, `"C"`, `"D"`), or physics group string.
        partition (list[int] | tuple[int, ...]): Integer partition specifying
            Jordan block sizes.
        slansky (bool, optional): If True, returns labels in Slansky
            convention. Defaults to `False`.
        spinor (str | int, optional): Spinor orbit branch (`"I"` or `"II"`)
            for very-even `D_{2k}` partitions. Defaults to `"I"`.

    Returns:
        list[int]: Weighted Dynkin diagram characteristics `d_i in {0, 1, 2}`.

    Raises:
        ValueError: If the partition violates parity constraints for the
            algebra family or `spinor` is invalid.
    """
    part_list = (
        list(partition) if isinstance(partition, (list, tuple)) else partition
    )
    tot = (
        sum(part_list)
        if isinstance(part_list, list)
        and part_list
        and all(isinstance(x, int) for x in part_list)
        else None
    )
    canon = _resolve_classical_orbit_algebra(algebra, total=tot)
    fam = canon[0].upper()
    try:
        rank = int(canon[1:])
    except ValueError as err:
        raise ValueError(
            f"Invalid classical algebra specification: {algebra}"
        ) from err

    from ..generation.t_rho_sigma import _validate_partition

    if fam == "A":
        expected_n = rank + 1
    elif fam == "B":
        expected_n = 2 * rank + 1
    elif fam in ("C", "D"):
        expected_n = 2 * rank
    else:
        raise ValueError(
            f"Algebra {canon} is not a classical Lie algebra (A, B, C, D)."
        )

    _validate_partition(part_list, algebra=fam, n=expected_n, name="partition")
    sp_lbl = _normalize_spinor_label(spinor)

    # Generate sl(2) weights for each Jordan block
    weights = []
    for p in part_list:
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
        if _is_very_even_d_partition(part_list):
            if sp_lbl == "I":
                d[-2], d[-1] = 2, 0
            else:
                d[-2], d[-1] = 0, 2

    if slansky:
        d = list(dynkin_bourbaki_to_slansky(canon, d))
    return d


class NilpotentOrbit:
    """Represents a nilpotent orbit `O_e` in a Lie algebra `g`.

    Under the Jacobson--Morozov theorem, any non-zero nilpotent element
    `e in g` can be embedded into an sl(2)-triple `(e, h, f)` satisfying
    `[h, e] = 2e`, `[h, f] = -2f`, and `[e, f] = h`. The semisimple element
    `h` lies in the Cartan subalgebra `h`, and its eigenvalues on simple
    roots define the weighted Dynkin diagram (Dynkin characteristic):

        d_i = alpha_i(h) in {0, 1, 2}

    The orbit `O_e` has complex dimension:

        dim_C(O_e) = dim(g) - dim(c_g(e))

    where `c_g(e) = ker(ad_e)` is the centralizer of `e` in `g`. Under the
    sl(2) branching of the adjoint representation:

        adj(g) -> sl(2) ~= sum_k m_k [k]

    the centralizer dimension equals the total multiplicity:

        dim(c_g(e)) = sum_k m_k
    """

    def __init__(
        self,
        algebra: str,
        label: str,
        dim: int,
        weighted_dynkin: list[int],
        centralizer: str = "-",
        partition: list[int] | None = None,
        spinor: str | None = None,
    ):
        """Initializes a NilpotentOrbit instance.

        Args:
            algebra (str): Lie algebra identifier.
            label (str): Bala-Carter label or partition string.
            dim (int): Complex dimension of the nilpotent orbit.
            weighted_dynkin (list[int]): Weighted Dynkin diagram in Bourbaki
                ordering.
            centralizer (str, optional): Reductive part of the centralizer
                subalgebra. Defaults to `"-"`.
            partition (list[int] | None, optional): Integer partition for
                classical algebras, or `None` for exceptional algebras.
                Defaults to `None`.
            spinor (str | None, optional): Spinor branch label (`"I"` or
                `"II"`) for very-even `D_{2k}` orbits. Defaults to `None`.
        """
        self.algebra = _canonicalize_orbit_algebra(algebra)
        self.label = str(label)
        self.dim = int(dim)
        self.weighted_dynkin = list(weighted_dynkin)
        self.centralizer = str(centralizer)
        self.partition = list(partition) if partition is not None else None
        if spinor is not None:
            self.spinor: str | None = _normalize_spinor_label(spinor)
        elif self.label.endswith("^II"):
            self.spinor = "II"
        elif self.label.endswith("^I"):
            self.spinor = "I"
        else:
            self.spinor = None

    @property
    def dimension(self) -> int:
        """Alias for `dim` returning the complex dimension of the orbit.

        Returns:
            int: Complex dimension of the nilpotent orbit.
        """
        return self.dim

    @property
    def quaternionic_dim(self) -> int:
        """Returns the quaternionic dimension `dim_H(O_e) = dim_C(O_e) // 2`.

        Returns:
            int: Quaternionic (hyper-Kaehler) dimension of the orbit.
        """
        return self.dim // 2

    @property
    def centralizer_dim(self) -> int:
        """Returns the Lie centralizer dimension `dim(c_g(e)) = dim(g) - dim`.

        Returns:
            int: Complex dimension of the full Lie algebra centralizer
            `ker(ad_e)` in `g`.
        """
        return int(dim_of(self.algebra) - self.dim)

    @property
    def is_even(self) -> bool:
        """Returns True if all weighted Dynkin labels lie in `{0, 2}`.

        Returns:
            bool: True when the ad(h)-grading of `g` has vanishing odd-degree
            subspace `g_1 = 0`.
        """
        return all(x in (0, 2) for x in self.weighted_dynkin)

    @property
    def is_special(self) -> bool:
        """Returns True if this nilpotent orbit is special in Lusztig's sense.

        For classical Lie algebras, an orbit is special if and only if its
        partition lies in the image of the Barbasch--Vogan--Spaltenstein
        duality map (`lambda == (lambda^v)^v`). For exceptional Lie algebras,
        checks Carter's Bala--Carter classification of special orbits.

        Returns:
            bool: True if the nilpotent orbit is special.
        """
        if self.partition is not None:
            from ..generation.t_rho_sigma import spaltenstein_dual

            fam = self.algebra[0].upper()
            dual_fam = {"A": "A", "B": "C", "C": "B", "D": "D"}[fam]
            return self.partition == spaltenstein_dual(
                spaltenstein_dual(self.partition, fam), dual_fam
            )
        return self.label not in _NON_SPECIAL_EXCEPTIONAL_ORBITS.get(
            self.algebra, set()
        )

    def spaltenstein_dual(self) -> "NilpotentOrbit":
        """Returns the Barbasch--Vogan--Spaltenstein dual `NilpotentOrbit`.

        Maps a classical orbit of `g` (`A_r`, `B_r`, `C_r`, or `D_r`) to its
        special dual orbit in the Langlands dual Lie algebra `g^v` (`A_r`,
        `C_r`, `B_r`, or `D_r`), and maps an exceptional orbit of `G2`, `F4`,
        `E6`, `E7`, or `E8` to its Bala--Carter Spaltenstein dual orbit. On
        very-even orbits of `D_{2k}`, preserves spinor labels (`I -> I`,
        `II -> II`) when `2k` is divisible by `4` and exchanges them
        (`I <-> II`) when `2k == 2 (mod 4)`.

        Returns:
            NilpotentOrbit: Spaltenstein dual nilpotent orbit in `g^v`.

        Raises:
            ValueError: If `self.algebra` or `self.label` has no tabulated
                Spaltenstein dual.
        """
        if self.partition is None:
            dual_table = _EXCEPTIONAL_SPALTENSTEIN_DUALS.get(self.algebra)
            if dual_table is None or self.label not in dual_table:
                raise ValueError(
                    f"No tabulated Spaltenstein dual for exceptional orbit "
                    f"{self.label!r} of {self.algebra}."
                )
            return NilpotentOrbitCatalog.get_orbit(
                self.algebra, dual_table[self.label]
            )
        from ..generation.t_rho_sigma import spaltenstein_dual as _sp_dual

        fam = self.algebra[0].upper()
        rk = rank_of(self.algebra)
        dual_alg_map = {
            "A": f"A{rk}",
            "B": "C1" if rk == 1 else f"C{rk}",
            "C": "B1" if rk == 1 else f"B{rk}",
            "D": self.algebra,
        }
        dual_alg = dual_alg_map[fam]
        dual_part = _sp_dual(self.partition, fam)
        if fam == "D" and _is_very_even_d_partition(dual_part):
            cur_sp = self.spinor or "I"
            dual_sp = (
                cur_sp if (rk % 4 == 0) else ("II" if cur_sp == "I" else "I")
            )
            return NilpotentOrbitCatalog.get_orbit(
                dual_alg, dual_part, spinor=dual_sp
            )
        return NilpotentOrbitCatalog.get_orbit(dual_alg, dual_part)

    def dominates(self, other: "NilpotentOrbit") -> bool:
        """Return True if the Zariski closure of `self` contains `other`.

        For classical Lie algebras (`A_r`, `B_r`, `C_r`, `D_r`), evaluates the
        Gerstenhaber--Hesselink partition dominance partial order (Collingwood
        and McGovern, Theorem 6.2.5), requiring matching spinor branch labels
        (`"I"` vs `"II"`) when comparing equal very-even `D_{2k}` partitions.
        For exceptional Lie algebras (`G2`, `F4`, `E6`, `E7`, `E8`), checks
        reachability in Spaltenstein's Bala--Carter closure Hasse diagram.

        Args:
            other (NilpotentOrbit): Candidate nilpotent orbit in the same Lie
                algebra.

        Returns:
            bool: True when `other` lies in the Zariski closure of `self`.

        Raises:
            TypeError: If `other` is not a `NilpotentOrbit` instance.
            ValueError: If `self.algebra` and `other.algebra` differ.
        """
        if not isinstance(other, NilpotentOrbit):
            raise TypeError(
                f"Expected NilpotentOrbit instance, got {type(other).__name__}."
            )
        if self.algebra != other.algebra:
            raise ValueError(
                f"Cannot compare nilpotent orbits from different algebras: "
                f"{self.algebra!r} vs {other.algebra!r}."
            )
        if self == other:
            return True
        if self.dim <= other.dim:
            return False
        if self.partition is not None and other.partition is not None:
            from ..generation.t_rho_sigma import dominates_partition

            return dominates_partition(self.partition, other.partition)
        cls_graph = _get_exceptional_closure_graph(self.algebra)
        if self.label not in cls_graph or other.label not in cls_graph:
            return False
        return bool(nx.has_path(cls_graph, self.label, other.label))

    def weighted_dynkin_diagram(self, slansky: bool = False) -> list[int]:
        """Returns weighted Dynkin diagram in Bourbaki or Slansky basis.

        Args:
            slansky (bool): If True, returns labels in Slansky numbering.

        Returns:
            list[int]: Weighted Dynkin diagram characteristics
                `d_i in {0, 1, 2}`.
        """
        if slansky:
            return list(
                dynkin_bourbaki_to_slansky(self.algebra, self.weighted_dynkin)
            )
        return list(self.weighted_dynkin)

    def sl2_projection_matrix(self, slansky: bool = False) -> np.ndarray:
        """Constructs projection matrix `P` embedding sl(2).

        The projection matrix maps weight vectors `w` in the Dynkin basis of
        `g` to the weight lattice of sl(2):

            P = (A^-1 d)^T

        where `A` is the Cartan matrix of `g` and `d` is the weighted Dynkin
        diagram.

        Args:
            slansky: If True, aligns columns with Slansky simple root indexing.

        Returns:
            A `1 x r` projection matrix.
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
        """Decomposes an irrep under the orbit sl(2) triple.

        Decomposes under the Jacobson--Morozov embedding `sl(2) -> g`.

        Args:
            highest_weight: Highest weight Dynkin labels or representation spec.
            slansky: If True, interprets highest_weight in Slansky convention.

        Returns:
            RepSum object containing the sl(2) irreducible summands.
        """
        from .branching_rules import decompose_irrep_by_projection

        rs = RootSpace(self.algebra, slansky=slansky)
        rep = Representation(rs, highest_weight, slansky=slansky)
        proj_mat = self.sl2_projection_matrix(slansky=slansky)
        return decompose_irrep_by_projection(
            rep, RootSpace("A1"), proj_mat, slansky=slansky
        )

    def branch_sl2_adjoint(self, slansky: bool = False) -> RepSum:
        """Decomposes the adjoint representation under sl(2).

        Args:
            slansky (bool): If True, interprets weights in Slansky numbering.

        Returns:
            RepSum: Direct-sum decomposition of `adj(g)` under sl(2).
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
        """Compute the orbit dimension from adjoint branching.

        Computes `dim_C(O_e) = dim(g) - dim(c_g(e))`.

        Args:
            slansky (bool): If True, evaluates branching in Slansky numbering.

        Returns:
            int: Complex dimension `dim_C(O_e)` of the orbit.
        """
        decomp = self.branch_sl2_adjoint(slansky=slansky)
        c_dim = sum(decomp.values())
        g_dim = dim_of(self.algebra)
        return int(g_dim - c_dim)

    def plot_dynkin(
        self,
        *,
        slansky: bool = False,
        show_indices: bool = False,
        highlight_nonzero: bool = True,
        **kwargs: object,
    ) -> object:
        """Plot the weighted Dynkin diagram `d_i in {0, 1, 2}` of this orbit.

        Args:
            slansky (bool, optional): If True, render in the Slansky numbering
                convention. Defaults to False.
            show_indices (bool, optional): Display 1-based simple-root indices
                inside the node circles. Defaults to False.
            highlight_nonzero (bool, optional): Highlight nodes with non-zero
                characteristic `d_i > 0`. Defaults to True.
            **kwargs (object): Additional styling arguments forwarded to
                `plot_dynkin`.

        Returns:
            object: Matplotlib `Figure` when `return_fig=True`, else `None`.
        """
        from .plotting import plot_dynkin

        return plot_dynkin(
            self,
            slansky=slansky,
            show_indices=show_indices,
            highlight_nonzero=highlight_nonzero,
            **kwargs,
        )

    def __eq__(self, other: object) -> bool:
        """Compares equality strictly against another `NilpotentOrbit`.

        Args:
            other (object): Candidate `NilpotentOrbit` instance.

        Returns:
            bool: True if `other` is a `NilpotentOrbit` with identical algebra,
            label, dimension, and weighted Dynkin diagram.
        """
        if not isinstance(other, NilpotentOrbit):
            return NotImplemented
        return (
            self.algebra == other.algebra
            and self.label == other.label
            and self.dim == other.dim
            and self.weighted_dynkin == other.weighted_dynkin
        )

    def __hash__(self) -> int:
        """Returns hash consistent with `NilpotentOrbit` equality.

        Returns:
            int: Hash computed from `(algebra, label, dim, weighted_dynkin)`.
        """
        return hash(
            (
                self.algebra,
                self.label,
                self.dim,
                tuple(self.weighted_dynkin),
            )
        )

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
        """Returns LaTeX representation for IPython/Jupyter.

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

    def save(
        self,
        path: object,
        format: str | None = None,
        **kwargs: object,
    ) -> object:
        """Save this `NilpotentOrbit` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (object): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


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

    def __getitem__(
        self,
        key: int | slice | str | list[int] | tuple[int, ...],
    ) -> "NilpotentOrbit | NilpotentOrbitList":
        """Retrieve an orbit by index, slice, Bala-Carter label, or partition.

        Args:
            key (int | slice | str | list[int] | tuple[int, ...]): Integer
                index, slice, Bala-Carter label string (e.g. `"A2"`,
                `"[4, 4]^II"`), or classical partition sequence (e.g.
                `[2, 1, 1]`).

        Returns:
            NilpotentOrbit | NilpotentOrbitList: Matched orbit or sliced
            `NilpotentOrbitList`.

        Raises:
            KeyError: If a string label or partition key is not present.
            ValueError: If a bare partition string or sequence matches multiple
                very-even `D_{2k}` spinor-split orbits (`^I` and `^II`).
        """
        if isinstance(key, int):
            return super().__getitem__(key)
        if isinstance(key, slice):
            return NilpotentOrbitList(
                super().__getitem__(key), algebra=self.algebra
            )
        if isinstance(key, str):
            norm_q = key.strip().replace("_", "").replace(" ", "").lower()
            exact_matches = [
                orb
                for orb in self
                if orb.label.replace("_", "").replace(" ", "").lower() == norm_q
            ]
            if len(exact_matches) == 1:
                return exact_matches[0]
            if len(exact_matches) > 1:
                labels_str = ", ".join(repr(o.label) for o in exact_matches)
                raise ValueError(
                    f"Ambiguous nilpotent orbit key {key!r} in "
                    f"{self.algebra or 'NilpotentOrbitList'} matches multiple "
                    f"orbits ({labels_str})."
                )
            if "^" not in norm_q:
                part_matches = [
                    orb
                    for orb in self
                    if orb.partition is not None
                    and str(orb.partition).replace(" ", "").lower() == norm_q
                ]
                if len(part_matches) > 1:
                    labels_str = ", ".join(repr(o.label) for o in part_matches)
                    raise ValueError(
                        f"Ambiguous nilpotent orbit key {key!r} in "
                        f"{self.algebra or 'NilpotentOrbitList'} matches "
                        f"multiple spinor-split orbits ({labels_str}); specify "
                        f"{part_matches[0].label!r} or "
                        f"{part_matches[1].label!r} (or call "
                        "get_nilpotent_orbit(..., spinor='I' | 'II'))."
                    )
                if len(part_matches) == 1:
                    return part_matches[0]
            raise KeyError(
                f"Nilpotent orbit {key!r} not found in "
                f"{self.algebra or 'NilpotentOrbitList'}."
            )
        if isinstance(key, (list, tuple)):
            target = list(key)
            matches = [orb for orb in self if orb.partition == target]
            if len(matches) > 1:
                labels_str = ", ".join(repr(o.label) for o in matches)
                raise ValueError(
                    f"Ambiguous nilpotent orbit partition {target} in "
                    f"{self.algebra or 'NilpotentOrbitList'} matches multiple "
                    f"spinor-split orbits ({labels_str}); specify "
                    f"{matches[0].label!r} or {matches[1].label!r} (or call "
                    "get_nilpotent_orbit(..., spinor='I' | 'II'))."
                )
            if len(matches) == 1:
                return matches[0]
            raise KeyError(
                f"Nilpotent orbit partition {target} not found in "
                f"{self.algebra or 'NilpotentOrbitList'}."
            )
        return super().__getitem__(key)

    def __contains__(self, item: object) -> bool:
        """Check whether an orbit, Bala-Carter label, or partition is present.

        Args:
            item (object): `NilpotentOrbit`, label string, or partition
                sequence.

        Returns:
            bool: True if a matching orbit exists in this list.
        """
        if isinstance(item, str):
            norm_q = item.strip().replace("_", "").replace(" ", "").lower()
            for orb in self:
                norm_lbl = orb.label.replace("_", "").replace(" ", "").lower()
                if norm_lbl == norm_q:
                    return True
                if (
                    "^" not in norm_q
                    and orb.partition is not None
                    and str(orb.partition).replace(" ", "").lower() == norm_q
                ):
                    return True
            return False
        if isinstance(item, (list, tuple)):
            target = list(item)
            return any(orb.partition == target for orb in self)
        return super().__contains__(item)

    def by_dim(self, target_dim: int) -> "NilpotentOrbitList":
        """Filter orbits matching complex dimension `target_dim`.

        Args:
            target_dim (int): Target complex orbit dimension `dim_C(O_e)`.

        Returns:
            NilpotentOrbitList: Filtered orbits with `dim == target_dim`.
        """
        return NilpotentOrbitList(
            [orb for orb in self if orb.dim == int(target_dim)],
            algebra=self.algebra,
        )

    @property
    def zero(self) -> NilpotentOrbit:
        """Returns the zero (trivial) nilpotent orbit (`dim == 0`).

        Returns:
            NilpotentOrbit: Trivial orbit of complex dimension `0`.

        Raises:
            ValueError: If no zero-dimensional orbit is present.
        """
        for orb in self:
            if orb.dim == 0:
                return orb
        raise ValueError("No zero-dimensional nilpotent orbit in list.")

    @property
    def minimal(self) -> NilpotentOrbit:
        """Returns the minimal non-zero nilpotent orbit.

        Returns:
            NilpotentOrbit: Non-zero orbit of smallest positive complex
            dimension.

        Raises:
            ValueError: If the list contains no positive-dimensional orbit.
        """
        pos = [orb for orb in self if orb.dim > 0]
        if not pos:
            raise ValueError("No positive-dimensional nilpotent orbit in list.")
        min_d = min(orb.dim for orb in pos)
        return next(orb for orb in pos if orb.dim == min_d)

    @property
    def principal(self) -> NilpotentOrbit:
        """Returns the principal (regular) nilpotent orbit of maximal dimension.

        Returns:
            NilpotentOrbit: Orbit of maximum complex dimension in this list.

        Raises:
            ValueError: If the orbit list is empty.
        """
        if not self:
            raise ValueError("NilpotentOrbitList is empty.")
        max_d = max(orb.dim for orb in self)
        return next(orb for orb in self if orb.dim == max_d)

    @property
    def regular(self) -> NilpotentOrbit:
        """Alias for `principal` returning the regular nilpotent orbit.

        Returns:
            NilpotentOrbit: Principal (regular) nilpotent orbit.
        """
        return self.principal

    @property
    def subregular(self) -> NilpotentOrbit:
        """Returns the subregular nilpotent orbit of second-largest dimension.

        Returns:
            NilpotentOrbit: Orbit with largest complex dimension strictly below
            `principal.dim`.

        Raises:
            ValueError: If fewer than two distinct orbit dimensions exist.
        """
        if not self:
            raise ValueError("NilpotentOrbitList is empty.")
        max_d = max(orb.dim for orb in self)
        lower = [orb for orb in self if orb.dim < max_d]
        if not lower:
            raise ValueError("No subregular nilpotent orbit in list.")
        sub_d = max(orb.dim for orb in lower)
        return next(orb for orb in lower if orb.dim == sub_d)

    @property
    def labels(self) -> list[str]:
        """Return the list of orbit Bala--Carter or partition labels.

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

    def save(
        self,
        path: object,
        format: str | None = None,
        **kwargs: object,
    ) -> object:
        """Save this `NilpotentOrbitList` to disk (`.mqdb`, `.json`, or `.pkl`).

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (object): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def dim_su(
    n_or_partition: int | list[int] | tuple[int, ...],
    partition: list[int] | tuple[int, ...] | None = None,
) -> int:
    """Complex dimension of nilpotent orbit for su(n).

    Supports both `dim_su(n, partition)` and `dim_su(partition)` (inferring
    `n = sum(lambda_i)`).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental
            dimension `n` of su(n), or the integer partition `lambda`
            directly.
        partition (list[int] | tuple[int, ...] | None): Integer partition of
            `n` when `n_or_partition` is an integer.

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
    """Complex dimension of nilpotent orbit for so(n).

    Supports both `dim_so(n, partition)` and `dim_so(partition)` (inferring
    `n = sum(lambda_i)`).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental vector
            dimension `n` of so(n), or the BD-partition `lambda` directly.
        partition (list[int] | tuple[int, ...] | None): BD-partition of `n`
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
    """Complex dimension of a nilpotent orbit in usp(n).

    Supports both `dim_usp(n, partition)` and `dim_usp(partition)`
    (inferring `n = sum(lambda_i)`).

    Args:
        n_or_partition (int | list[int] | tuple[int, ...]): Fundamental
            symplectic dimension `n = 2r` of usp(2r), or the C-partition
            `lambda` directly.
        partition (list[int] | tuple[int, ...] | None): C-partition of `n`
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
    """Identifies classical nilpotent orbits by their complex dimension.

    Supports both `identify_classical("A", 4, 6)` /
    `identify_classical("SU", 4, 6)` / `identify_classical("SO_odd", 5, 4)`
    and `identify_classical("SU(4)", 6)` / `identify_classical("A3", 6)`.

    Args:
        algebra (str): Classical series label (`"A"`, `"B"`, `"C"`, `"D"`,
            `"SU"`, `"SL"`, `"SO"`, `"SO_odd"`, `"SO_even"`, `"USp"`, `"Sp"`,
            `"USp_prime"`) or ranked algebra label (e.g., `"SU(4)"`, `"D4"`).
        n_or_target_dim (int): Matrix size `n` when `algebra` is a series
            label, or `target_dim` when `algebra` includes the rank.
        target_dim (int | None, optional): Target complex orbit dimension when
            `algebra` is a series label. Defaults to `None`.

    Returns:
        NilpotentOrbitList: Matching classical nilpotent orbits.

    Raises:
        ValueError: If `n` violates parity constraints for `SO_odd`,
            `SO_even`, or `USp`.
    """
    if target_dim is None:
        target_dim = int(n_or_target_dim)
        canon = _canonicalize_orbit_algebra(algebra)
        return NilpotentOrbitCatalog.get_orbits(canon).by_dim(target_dim)

    n = int(n_or_target_dim)
    canon = _resolve_classical_orbit_algebra(algebra, total=n)
    fam = canon[0].upper()
    if fam not in ("A", "B", "C", "D"):
        return NilpotentOrbitList([], algebra=canon)
    return NilpotentOrbitCatalog.get_orbits(canon).by_dim(target_dim)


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
        """Return exceptional orbit `{label: dim}` tables, excluding `'0'`.

        Returns:
            dict[str, dict[str, int]]: Nested dictionary mapping exceptional
                algebra identifiers to non-trivial `{label: dim}` pairs,
                excluding the trivial `'0'` orbit.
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
            if info["dim"] == target_dim:
                candidates.append(label)
        return candidates

    @classmethod
    def identify_orbit(
        cls, algebra: str | RootSpace, target_dim: int
    ) -> NilpotentOrbitList:
        """Main entry point for identifying nilpotent orbits by dimension.

        Args:
            algebra (str | RootSpace): Classical or exceptional Lie algebra
                identifier.
            target_dim (int): Target complex orbit dimension.

        Returns:
            NilpotentOrbitList: Orbits of `algebra` with dimension
            `target_dim`.
        """
        canon = _canonicalize_orbit_algebra(algebra)
        return cls.get_orbits(canon).by_dim(target_dim)

    @classmethod
    def get_orbit(
        cls,
        algebra: str | RootSpace,
        label_or_partition: str | list[int] | tuple[int, ...] | NilpotentOrbit,
        spinor: str | int | None = None,
    ) -> NilpotentOrbit:
        """Retrieves `NilpotentOrbit` by algebra and label or partition.

        Args:
            algebra: Lie algebra identifier.
            label_or_partition: Bala-Carter label, partition string (including
                `"[4, 4]^I"` or `"[4, 4]^II"`), or integer partition sequence.
            spinor: Spinor branch selector (`"I"` or `"II"`) for very-even
                `D_{2k}` partitions. Defaults to `None` (`"I"`).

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
            query = str(label_or_partition).replace("_", "").replace(" ", "")
            for label, info in orbits.items():
                norm = label.replace("_", "").replace(" ", "")
                if norm.lower() == query.lower():
                    return NilpotentOrbit(
                        algebra=canon,
                        label=label,
                        dim=info["dim"],
                        weighted_dynkin=list(info["d"]),
                        centralizer=info["f"],
                    )
            raise KeyError(
                f"Nilpotent orbit '{label_or_partition}' not found in {canon}."
            )

        rank = rank_of(canon)
        part, parsed_sp = _parse_classical_orbit_spec(
            label_or_partition, spinor=spinor
        )
        eff_sp = parsed_sp if parsed_sp is not None else "I"
        d = classical_partition_to_weighted_dynkin(
            canon, part, slansky=False, spinor=eff_sp
        )
        if fam == "A":
            dim = cls.dim_su(rank + 1, part)
        elif fam == "C":
            dim = cls.dim_usp(2 * rank, part)
        elif fam in ["B", "D"]:
            dim = cls.dim_so(2 * rank + 1 if fam == "B" else 2 * rank, part)
        else:
            raise AssertionError(f"Unreachable family {fam!r}")

        cent = _classical_centralizer(canon, part)
        is_ve = fam == "D" and _is_very_even_d_partition(part)
        lbl = f"{part}^{eff_sp}" if is_ve else str(part)
        return NilpotentOrbit(
            algebra=canon,
            label=lbl,
            dim=dim,
            weighted_dynkin=d,
            centralizer=cent,
            partition=part,
            spinor=eff_sp if is_ve else None,
        )

    @classmethod
    def get_orbits(cls, algebra: str | RootSpace) -> NilpotentOrbitList:
        """Returns all nilpotent orbits as a `NilpotentOrbitList`.

        Args:
            algebra (str | RootSpace): Lie algebra identifier.

        Returns:
            NilpotentOrbitList: Complete list of nilpotent orbits for `algebra`.

        Raises:
            ValueError: If `algebra` is not a supported simple Lie algebra.
            AssertionError: If canonicalization reaches an unexpected Cartan
                family.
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
                        weighted_dynkin=list(info["d"]),
                        centralizer=info["f"],
                    )
                    for label, info in orbits.items()
                ],
                algebra=canon,
            )

        rank = rank_of(canon)
        if fam == "A":
            n = rank + 1
            parts = cls.get_classical_partitions(n)
            res = [cls.get_orbit(canon, p) for p in parts]
            return NilpotentOrbitList(res, algebra=canon)
        if fam == "C":
            n = 2 * rank
            parts = cls.get_classical_partitions(n)
            res = [
                cls.get_orbit(canon, p) for p in parts if cls.dim_usp(n, p) >= 0
            ]
            return NilpotentOrbitList(res, algebra=canon)
        if fam == "B":
            n = 2 * rank + 1
            parts = cls.get_classical_partitions(n)
            res = [
                cls.get_orbit(canon, p) for p in parts if cls.dim_so(n, p) >= 0
            ]
            return NilpotentOrbitList(res, algebra=canon)
        if fam == "D":
            n = 2 * rank
            parts = cls.get_classical_partitions(n)
            res = []
            for p in parts:
                if cls.dim_so(n, p) < 0:
                    continue
                if _is_very_even_d_partition(p):
                    res.append(cls.get_orbit(canon, p, spinor="I"))
                    res.append(cls.get_orbit(canon, p, spinor="II"))
                else:
                    res.append(cls.get_orbit(canon, p))
            return NilpotentOrbitList(res, algebra=canon)

        raise AssertionError(f"Unreachable family {fam!r}")

    @classmethod
    def weighted_dynkin_diagram(
        cls,
        algebra: str,
        label_or_partition: str | list[int] | tuple[int, ...],
        slansky: bool = False,
        spinor: str | int | None = None,
    ) -> list[int]:
        """Returns the weighted Dynkin diagram for a nilpotent orbit.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int] | tuple[int, ...]): Bala-Carter
                label or integer partition.
            slansky (bool, optional): If True, returns labels in Slansky
                numbering. Defaults to `False`.
            spinor (str | int | None, optional): Spinor branch selector
                (`"I"` or `"II"`) for very-even `D_{2k}` orbits. Defaults to
                `None`.

        Returns:
            list[int]: Weighted Dynkin diagram characteristics.
        """
        orb = cls.get_orbit(algebra, label_or_partition, spinor=spinor)
        return orb.weighted_dynkin_diagram(slansky=slansky)

    @classmethod
    def sl2_projection_matrix(
        cls,
        algebra: str,
        label_or_partition: str | list[int] | tuple[int, ...],
        slansky: bool = False,
        spinor: str | int | None = None,
    ) -> np.ndarray:
        """Computes the sl2 projection matrix for a nilpotent orbit.

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int] | tuple[int, ...]): Bala-Carter
                label or integer partition.
            slansky (bool, optional): If True, aligns columns with Slansky
                numbering. Defaults to `False`.
            spinor (str | int | None, optional): Spinor branch selector
                (`"I"` or `"II"`) for very-even `D_{2k}` orbits. Defaults to
                `None`.

        Returns:
            np.ndarray: Projection matrix of shape `(1, rank)`.
        """
        orb = cls.get_orbit(algebra, label_or_partition, spinor=spinor)
        return orb.sl2_projection_matrix(slansky=slansky)

    @classmethod
    def branch_sl2_irrep(
        cls,
        algebra: str,
        label_or_partition: str | list[int] | tuple[int, ...],
        highest_weight: list | tuple | str | int,
        slansky: bool = False,
        spinor: str | int | None = None,
    ) -> RepSum:
        """Branches an irrep under a nilpotent orbit sl(2).

        Args:
            algebra (str): Lie algebra identifier.
            label_or_partition (str | list[int] | tuple[int, ...]): Bala-Carter
                label or integer partition.
            highest_weight (list | tuple | str | int): Highest weight or
                representation specification.
            slansky (bool, optional): If True, interprets weights in Slansky
                numbering. Defaults to `False`.
            spinor (str | int | None, optional): Spinor branch selector
                (`"I"` or `"II"`) for very-even `D_{2k}` orbits. Defaults to
                `None`.

        Returns:
            RepSum: Direct-sum decomposition under sl(2).
        """
        orb = cls.get_orbit(algebra, label_or_partition, spinor=spinor)
        return orb.branch_sl2_irrep(highest_weight, slansky=slansky)

    @classmethod
    def closure_hasse_diagram(
        cls,
        algebra: str | RootSpace,
        *,
        root_orbit: str | Sequence[int] | NilpotentOrbit | None = None,
        min_dim: int = 0,
    ) -> nx.DiGraph:
        """Build the transitive-reduction closure Hasse diagram of `algebra`.

        Vertices are keyed by `NilpotentOrbit.label` with node attributes
        `dim` (complex orbit dimension) and `orbit` (`NilpotentOrbit`), and
        directed edges `(u, v)` run from higher-dimensional orbit `u` to each
        immediately covered orbit `v` in its Zariski closure.

        Args:
            algebra (str | RootSpace): Classical or exceptional Lie algebra
                identifier.
            root_orbit (str | Sequence[int] | NilpotentOrbit | None, optional):
                Optional upper-bound nilpotent orbit restricting the diagram
                to the closure `{O' : O' <= root_orbit}`. Defaults to `None`
                (full nilpotent cone).
            min_dim (int, optional): Minimum complex orbit dimension retained
                in the diagram (useful for truncated Slodowy slices). Defaults
                to `0`.

        Returns:
            nx.DiGraph: Directed acyclic covering graph of nilpotent orbit
            closures.
        """
        canon = _canonicalize_orbit_algebra(algebra)
        root = (
            cls.get_orbit(canon, root_orbit) if root_orbit is not None else None
        )
        min_d = int(min_dim)
        fam = canon[0].upper()

        if fam in ("G", "F", "E"):
            base_g = _get_exceptional_closure_graph(canon)
            if root is None and min_d <= 0:
                return base_g.copy()
            kept = [
                lbl
                for lbl, data in base_g.nodes(data=True)
                if data["dim"] >= min_d
                and (root is None or root.dominates(data["orbit"]))
            ]
            return base_g.subgraph(kept).copy()

        orbs = [
            orb
            for orb in cls.get_orbits(canon)
            if orb.dim >= min_d and (root is None or root.dominates(orb))
        ]
        raw = nx.DiGraph()
        for orb in orbs:
            raw.add_node(orb.label, dim=orb.dim, orbit=orb)
        for o1 in orbs:
            for o2 in orbs:
                if o1.dim > o2.dim and o1.dominates(o2):
                    raw.add_edge(o1.label, o2.label)
        tr = nx.transitive_reduction(raw)
        out = nx.DiGraph()
        for lbl in raw.nodes():
            out.add_node(
                lbl,
                dim=raw.nodes[lbl]["dim"],
                orbit=raw.nodes[lbl]["orbit"],
            )
        for u_lbl, v_lbl in tr.edges():
            if fam == "A":
                p_top = out.nodes[u_lbl]["orbit"].partition
                p_bot = out.nodes[v_lbl]["orbit"].partition
                sl = (
                    _sl_cover_slice(p_top, p_bot)
                    if p_top is not None and p_bot is not None
                    else None
                )
                out.add_edge(u_lbl, v_lbl, slice=sl)
            else:
                out.add_edge(u_lbl, v_lbl)
        return out


def _sl_cover_slice(p_top: Sequence[int], p_bot: Sequence[int]) -> str | None:
    """Compute the Kraft--Procesi slice label for a `sl_N` covering relation.

    By the Brylawski / Kraft--Procesi minimal degeneration theorem, a covering
    edge `p_top > p_bot` in the dominance poset of partitions of `N` differs in
    exactly two zero-padded positions `i < j` with `p_bot[i] = p_top[i] - 1`
    and `p_bot[j] = p_top[j] + 1`:
    - When `j - i == 1`, the transverse slice is the Kleinian surface
      singularity `A_{p_top[i] - p_top[j] - 1}` (rendered as `"A1^(1)"` when
      `gap == 1` and `f"A{gap}"` for `gap >= 2`).
    - When `j - i >= 2`, the transverse slice is the minimal nilpotent orbit
      closure `"A{j - i}^(1)"` of `sl_{j - i + 1}`.

    Args:
        p_top (Sequence[int]): Non-increasing partition of the upper orbit.
        p_bot (Sequence[int]): Non-increasing partition of the covered orbit.

    Returns:
        str | None: Canonical `mqtools` slice label (`"A1^(1)"`, `"Ak"`, or
            `"Ak^(1)"`), or `None` if `(p_top, p_bot)` is not an elementary
            covering move.
    """
    m = max(len(p_top), len(p_bot))
    a = [*p_top, *([0] * (m - len(p_top)))]
    b = [*p_bot, *([0] * (m - len(p_bot)))]
    diffs = [idx for idx in range(m) if a[idx] != b[idx]]
    if len(diffs) != 2:
        return None
    i, j = diffs
    if b[i] != a[i] - 1 or b[j] != a[j] + 1:
        return None
    if j - i == 1:
        gap = a[i] - a[j] - 1
        if gap <= 0:
            return None
        return "A1^(1)" if gap == 1 else f"A{gap}"
    return f"A{j - i}^(1)"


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
    label_or_partition: str | list[int] | tuple[int, ...] | NilpotentOrbit,
    *,
    spinor: str | int | None = None,
) -> NilpotentOrbit:
    """Retrieve a `NilpotentOrbit` by Bala--Carter label or partition.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`
            instance.
        label_or_partition (str | list[int] | tuple[int, ...] | NilpotentOrbit):
            Bala-Carter label or classical integer partition (including
            `"[4, 4]^I"` or `"[4, 4]^II"`).
        spinor (str | int | None, optional): Spinor branch selector (`"I"` or
            `"II"`) for very-even `D_{2k}` orbits. Defaults to `None`.

    Returns:
        NilpotentOrbit: Resolved nilpotent orbit instance.
    """
    return NilpotentOrbitCatalog.get_orbit(
        _canonicalize_orbit_algebra(algebra),
        label_or_partition,
        spinor=spinor,
    )


def identify_nilpotent_orbit(
    algebra: str | RootSpace,
    target_dim: int,
    *,
    n: int | None = None,
) -> NilpotentOrbitList:
    """Identifies nilpotent orbits of `algebra` matching complex `target_dim`.

    Works uniformly across classical (`"SU(4)"`, `"SO(8)"`, `"USp(6)"`,
    `"A3"`, `"D4"`) and exceptional (`"G2"`, `"F4"`, `"E6"`, `"E7"`, `"E8"`)
    Lie algebras, as well as classical series labels paired with `n` (e.g.
    `identify_nilpotent_orbit("SO_odd", 4, n=5)`).

    Args:
        algebra (str | RootSpace): Classical or exceptional Lie algebra
            identifier, `RootSpace`, or classical series label when `n` is
            provided.
        target_dim (int): Target complex orbit dimension `dim_C(O_e)`.
        n (int | None, optional): Matrix dimension `N` when `algebra` is an
            unranked classical series label (`"SU"`, `"SO_odd"`, `"SO_even"`,
            `"USp"`). Defaults to `None`.

    Returns:
        NilpotentOrbitList: All nilpotent orbits of `algebra` with complex
        dimension equal to `target_dim`.
    """
    if n is not None:
        return identify_classical(str(algebra), n, target_dim)
    return NilpotentOrbitCatalog.identify_orbit(algebra, target_dim)
