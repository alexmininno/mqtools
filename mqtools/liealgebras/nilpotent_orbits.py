"""Nilpotent orbit classification and branching rules.

This module provides a rigorous algebraic catalog of nilpotent orbits for
classical and exceptional Lie algebras, integrating their Jacobson--Morozov
sl(2)-triples, weighted Dynkin diagrams, and representation branching
decompositions.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypedDict

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from ..diagrams.base import BaseDiagram, _short_diagonal_pill_offset
from ..plotting import _safe_plt_show
from ..quiver import Quiver
from ..utils import _is_numeric_color_seq, _parse_color_spec, dual_partition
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


if TYPE_CHECKING:
    from matplotlib.figure import Figure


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
    if isinstance(algebra, str):
        compact = re.sub(r"[\s_]+", "", algebra).upper()
        if compact in (
            "A",
            "SU",
            "SL",
            "B",
            "SOODD",
            "OODD",
            "C",
            "USP",
            "SP",
            "USPPRIME",
            "USP'",
            "SP'",
            "C'",
            "D",
            "SOEVEN",
            "OEVEN",
            "SO",
            "O",
        ):
            if total is None or total <= 0:
                raise ValueError(
                    f"Classical series {algebra!r} requires a positive matrix "
                    f"dimension / partition sum, got {total}."
                )
            if compact in ("A", "SU", "SL"):
                return f"A{total - 1}"
            if compact in ("B", "SOODD", "OODD"):
                if total < 3 or total % 2 != 1:
                    raise ValueError(
                        f"Odd orthogonal algebra {algebra!r} requires odd "
                        f"partition sum >= 3, got {total}."
                    )
                return "B1" if total == 3 else f"B{(total - 1) // 2}"
            if compact in (
                "C",
                "USP",
                "SP",
                "USPPRIME",
                "USP'",
                "SP'",
                "C'",
            ):
                if total < 2 or total % 2 != 0:
                    raise ValueError(
                        f"Symplectic algebra {algebra!r} requires even "
                        f"partition sum >= 2, got {total}."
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
                if total < 3:
                    raise ValueError(
                        f"Orthogonal algebra {algebra!r} requires partition "
                        f"sum >= 3, got {total}."
                    )
                if total % 2 == 1:
                    return "B1" if total == 3 else f"B{(total - 1) // 2}"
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


_NON_NORMAL_EXCEPTIONAL_ORBITS: dict[str, set[str]] = {
    "G2": {"~A1"},
    "F4": {"~A2", "B2", "~A2+A1", "C3(a1)", "C3"},
    "E6": {"A2+A1", "2A2", "A3", "A3+A1", "A4"},
    "E7": {
        "A3",
        "(A3+A1)''",
        "(A3+A1)'",
        "A3+2A1",
        "D4(a1)+A1",
        "A3+A2",
        "A4",
        "(A5)''",
        "D6(a2)",
        "D6(a1)",
    },
    "E8": {
        "A3",
        "A3+A1",
        "D4",
        "A3+2A1",
        "A3+A2",
        "A4",
        "D4+A1",
        "D5(a1)",
        "D5(a1)+A1",
        "A5",
        "E6(a3)",
        "D4+A2",
        "D5",
        "A5+A1",
        "D5(a1)+A2",
        "D6(a2)",
        "E6(a3)+A1",
        "E7(a5)",
        "D5+A1",
        "D6(a1)",
        "A6",
        "E7(a4)",
        "E6(a1)",
        "E6",
        "D6",
        "E7(a3)",
        "D7(a1)",
        "E7(a2)",
        "E7(a1)",
    },
}


_EXCEPTIONAL_LUSZTIG_QUOTIENTS: dict[str, dict[str, str]] = {
    "G2": {"G2(a1)": "S3"},
    "F4": {"~A1": "S2", "F4(a3)": "S4", "F4(a1)": "S2"},
    "E6": {"A2": "S2", "D4(a1)": "S3", "E6(a3)": "S2"},
    "E7": {
        "A2": "S2",
        "A2+A1": "S2",
        "D4(a1)": "S3",
        "D4(a1)+A1": "S2",
        "A4": "S2",
        "A4+A1": "S2",
        "D5(a1)": "S2",
        "E6(a3)": "S2",
        "E7(a5)": "S3",
        "E6(a1)": "S2",
        "E7(a3)": "S2",
    },
    "E8": {
        "A2": "S2",
        "A2+A1": "S2",
        "2A2": "S2",
        "D4(a1)": "S3",
        "D4(a1)+A1": "S3",
        "A4": "S2",
        "D4(a1)+A2": "S2",
        "A4+A1": "S2",
        "D5(a1)": "S2",
        "A4+2A1": "S2",
        "E6(a3)": "S2",
        "E8(a7)": "S5",
        "D6(a1)": "S2",
        "E6(a1)": "S2",
        "D7(a2)": "S2",
        "E6(a1)+A1": "S2",
        "E8(b6)": "S2",
        "E7(a3)": "S2",
        "E8(a6)": "S3",
        "E8(b5)": "S3",
        "E8(a5)": "S2",
        "E8(a4)": "S2",
        "E8(a3)": "S2",
    },
}


_EXCEPTIONAL_SN_SUBGROUPS: dict[tuple[str, str], str] = {
    ("F4", "F4(a3)"): "(S4, 1)",
    ("F4", "C3(a1)"): "(S2, S2)",
    ("F4", "B2"): "(S2, S2xS2)",
    ("F4", "~A2+A1"): "(1, S3)",
    ("F4", "A2+~A1"): "(1, S4)",
    ("E8", "E8(a7)"): "(S5, 1)",
    ("E8", "E7(a5)"): "(S3, S2)",
    ("E8", "D6(a2)"): "(S2, S2xS2)",
    ("E8", "E6(a3)+A1"): "(S2, S3)",
    ("E8", "D5(a1)+A2"): "(1, S4)",
    ("E8", "A5+A1"): "(1, S3xS2)",
    ("E8", "A4+A3"): "(1, S5)",
}


def _format_s2_power(power: int) -> str:
    """Format `(S2)^power` using compact `"1"`, `"S2"`, `"S2xS2"` notation.

    Args:
        power (int): Non-negative exponent of `S2`.

    Returns:
        str: Formatted product of `S2` factors, or `"1"` when `power <= 0`.
    """
    if power <= 0:
        return "1"
    return "x".join(["S2"] * power)


def _classical_lusztig_quotient_rank(fam: str, part: Sequence[int]) -> int:
    """Compute exponent `k` of Lusztig's canonical quotient `(S2)^k`.

    Evaluates the Springer--Lusztig symbol `(X, Y)` of a special classical
    partition `part` (Lusztig 1984, Chapters 4.5 and 13.1; Carter 1985,
    Section 13.3), returning `(|X ^ Y| - 1) // 2` for types `B` and `C` and
    `max(0, (|X ^ Y| - 2) // 2)` for type `D`.

    Args:
        fam (str): Classical Cartan family letter (`"A"`, `"B"`, `"C"`, `"D"`).
        part (Sequence[int]): Special classical partition.

    Returns:
        int: Non-negative integer `k` such that `A_bar(O_sp) ~= (S2)^k`.
    """
    if fam == "A":
        return 0
    asc = sorted(int(p) for p in part if p > 0)
    if fam in ("B", "C"):
        if len(asc) % 2 == 0:
            asc = [0, *asc]
    elif len(asc) % 2 == 1:
        asc = [0, *asc]
    shifted = [val + idx for idx, val in enumerate(asc)]
    x_set = {v // 2 for v in shifted if v % 2 == 0}
    y_set = {(v - 1) // 2 for v in shifted if v % 2 == 1}
    n_singles = len(x_set ^ y_set)
    if fam in ("B", "C"):
        return max(0, (n_singles - 1) // 2)
    return max(0, (n_singles - 2) // 2)


__all__ = [
    "EXCEPTIONAL_ORBITS",
    "NilpotentOrbit",
    "NilpotentOrbitCatalog",
    "NilpotentOrbitList",
    "OrbitHasseDiagram",
    "classical_partition_to_weighted_dynkin",
    "dim_so",
    "dim_su",
    "dim_usp",
    "get_nilpotent_orbit",
    "identify_classical",
    "identify_nilpotent_orbit",
    "nilpotent_orbit_hasse_diagram",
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


# Covering relations (u, v, raw_fjls) from higher-dimensional orbit u to
# covered orbit v with transverse slice singularity raw_fjls in G2, F4, E6,
# E7, and E8 (Spaltenstein 1982; Fu--Juteau--Levy--Sommers, arXiv:1502.05770).
_EXCEPTIONAL_FJLS_RAW: dict[str, tuple[tuple[str, str, str], ...]] = {
    "G2": (
        ("G2", "G2(a1)", "G_2"),
        ("G2(a1)", "~A1", "A_1"),
        ("~A1", "A1", "m"),
        ("A1", "0", "g_2"),
    ),
    "F4": (
        ("F4", "F4(a1)", "F_4"),
        ("F4(a1)", "F4(a2)", "C_3"),
        ("F4(a2)", "B3", "A_1"),
        ("F4(a2)", "C3", "A_1"),
        ("B3", "F4(a3)", "G_2"),
        ("C3", "F4(a3)", "4 G_2"),
        ("F4(a3)", "C3(a1)", "A_1"),
        ("C3(a1)", "B2", "[2A_1]^+"),
        ("C3(a1)", "~A2+A1", "m"),
        ("B2", "A2+~A1", "A_1"),
        ("~A2+A1", "A2+~A1", "m"),
        ("~A2+A1", "~A2", "g_2"),
        ("A2+~A1", "A2", "a^{+}_2"),
        ("A2", "A1+~A1", "A_1"),
        ("~A2", "A1+~A1", "A_1"),
        ("A1+~A1", "~A1", "a^{+}_3"),
        ("~A1", "A1", "c_3"),
        ("A1", "0", "f_4"),
    ),
    "E6": (
        ("E6", "E6(a1)", "E_6"),
        ("E6(a1)", "D5", "A_5"),
        ("D5", "E6(a3)", "C_3"),
        ("E6(a3)", "A5", "A_1"),
        ("E6(a3)", "D5(a1)", "A_2"),
        ("A5", "A4+A1", "A_2"),
        ("D5(a1)", "A4+A1", "A_2"),
        ("D5(a1)", "D4", "a_2"),
        ("A4+A1", "A4", "A_1"),
        ("A4", "D4(a1)", "3C_2"),
        ("D4", "D4(a1)", "G_2"),
        ("D4(a1)", "A3+A1", "A_1"),
        ("A3+A1", "2A2+A1", "m"),
        ("A3+A1", "A3", "b_2"),
        ("2A2+A1", "2A2", "g_2"),
        ("2A2+A1", "A2+2A1", "\\tau"),
        ("A3", "A2+2A1", "A_1"),
        ("A2+2A1", "A2+A1", "a_2"),
        ("2A2", "A2+A1", "A_2"),
        ("A2+A1", "A2", "[2a_2]^+"),
        ("A2", "3A1", "A_1"),
        ("3A1", "2A1", "b_3"),
        ("2A1", "A1", "a_5"),
        ("A1", "0", "e_6"),
    ),
    "E7": (
        ("E7", "E7(a1)", "E_7"),
        ("E7(a1)", "E7(a2)", "D_6"),
        ("E7(a2)", "E6", "A_1"),
        ("E7(a2)", "E7(a3)", "C_4"),
        ("E6", "E6(a1)", "F_4"),
        ("E7(a3)", "D6", "A_1"),
        ("E7(a3)", "E6(a1)", "B_3"),
        ("D6", "E7(a4)", "C_3"),
        ("E6(a1)", "E7(a4)", "C_3"),
        ("E7(a4)", "A6", "A_1"),
        ("E7(a4)", "D5+A1", "A_1"),
        ("E7(a4)", "D6(a1)", "A_1"),
        ("A6", "E7(a5)", "G_2"),
        ("D5+A1", "D5", "A_1"),
        ("D5+A1", "E7(a5)", "G_2"),
        ("D6(a1)", "D5", "A_1"),
        ("D6(a1)", "E7(a5)", "3 C_3"),
        ("D5", "E6(a3)", "C_3"),
        ("E7(a5)", "D6(a2)", "A_1"),
        ("E7(a5)", "E6(a3)", "A_1"),
        ("D6(a2)", "(A5)'", "A_1"),
        ("D6(a2)", "A5+A1", "m"),
        ("D6(a2)", "D5(a1)+A1", "A_1"),
        ("E6(a3)", "(A5)'", "A_1"),
        ("E6(a3)", "D5(a1)+A1", "A_1"),
        ("(A5)'", "A4+A2", "A_1"),
        ("A5+A1", "(A5)''", "g_2"),
        ("A5+A1", "A4+A2", "A_1"),
        ("D5(a1)+A1", "A4+A2", "A_1"),
        ("D5(a1)+A1", "D5(a1)", "A_1"),
        ("A4+A2", "A4+A1", "A^{+}_2"),
        ("D5(a1)", "A4+A1", "A^{+}_2"),
        ("D5(a1)", "D4+A1", "b_2"),
        ("A4+A1", "A3+A2+A1", "a_2/\\mathfrak{S}_2"),
        ("A4+A1", "A4", "a^{+}_2"),
        ("(A5)''", "A4", "B_3"),
        ("D4+A1", "A3+A2+A1", "A_1"),
        ("D4+A1", "D4", "c_3"),
        ("A3+A2+A1", "A3+A2", "A_1"),
        ("A4", "A3+A2", "C_2"),
        ("A3+A2", "D4(a1)+A1", "[2A_1]^+"),
        ("D4", "D4(a1)", "G_2"),
        ("D4(a1)+A1", "A3+2A1", "A_1"),
        ("D4(a1)+A1", "D4(a1)", "[3A_1]^{++}"),
        ("A3+2A1", "(A3+A1)'", "A_1"),
        ("A3+2A1", "(A3+A1)''", "b_3"),
        ("D4(a1)", "(A3+A1)'", "A_1"),
        ("(A3+A1)'", "2A2+A1", "m"),
        ("(A3+A1)'", "A3", "b_3"),
        ("2A2+A1", "2A2", "g_2"),
        ("2A2+A1", "A2+3A1", "g_2"),
        ("(A3+A1)''", "2A2", "A_1"),
        ("(A3+A1)''", "A3", "A_1"),
        ("2A2", "A2+2A1", "A_1"),
        ("A2+3A1", "A2+2A1", "A_1"),
        ("A3", "A2+2A1", "A_1"),
        ("A2+2A1", "A2+A1", "a^{+}_3"),
        ("A2+A1", "4A1", "c_3"),
        ("A2+A1", "A2", "a^{+}_5"),
        ("4A1", "(3A1)'", "c_3"),
        ("4A1", "(3A1)''", "f_4"),
        ("A2", "(3A1)'", "A_1"),
        ("(3A1)'", "2A1", "b_4"),
        ("(3A1)''", "2A1", "A_1"),
        ("2A1", "A1", "d_6"),
        ("A1", "0", "e_7"),
    ),
    "E8": (
        ("E8", "E8(a1)", "E_8"),
        ("E8(a1)", "E8(a2)", "E_7"),
        ("E8(a2)", "E8(a3)", "C_6"),
        ("E8(a3)", "E7", "A_1"),
        ("E8(a3)", "E8(a4)", "F_4"),
        ("E7", "E8(b4)", "F_4"),
        ("E8(a4)", "E8(b4)", "C_4"),
        ("E8(b4)", "E7(a1)", "A_1"),
        ("E8(b4)", "E8(a5)", "C_3"),
        ("E7(a1)", "E8(b5)", "3 (C_5)"),
        ("E8(a5)", "D7", "A_1"),
        ("E8(a5)", "E8(b5)", "G_2"),
        ("D7", "E8(a6)", "(G_2)"),
        ("E8(b5)", "E7(a2)", "A_1"),
        ("E8(b5)", "E8(a6)", "(G_2)"),
        ("E7(a2)", "D7(a1)", "(B_3)"),
        ("E7(a2)", "E6+A1", "m"),
        ("E8(a6)", "D7(a1)", "C_2"),
        ("D7(a1)", "E7(a3)", "A_1"),
        ("D7(a1)", "E8(b6)", "\\mu"),
        ("E6+A1", "E6", "g_2"),
        ("E6+A1", "E8(b6)", "(G_2)"),
        ("E7(a3)", "D6", "b_2"),
        ("E7(a3)", "E6(a1)+A1", "(A^{+}_4)"),
        ("E8(b6)", "A7", "A_1"),
        ("E8(b6)", "E6(a1)+A1", "A^{+}_2"),
        ("A7", "D7(a2)", "(A_2^+)"),
        ("E6(a1)+A1", "D7(a2)", "(A_2^+)"),
        ("E6(a1)+A1", "E6(a1)", "a^{+}_2"),
        ("D6", "D5+A2", "(C_2)"),
        ("D7(a2)", "D5+A2", "(C_2)"),
        ("E6", "E6(a1)", "F_4"),
        ("D5+A2", "A6+A1", "A_1"),
        ("D5+A2", "E7(a4)", "A_1"),
        ("E6(a1)", "E7(a4)", "C_3"),
        ("A6+A1", "A6", "A_1"),
        ("E7(a4)", "A6", "A_1"),
        ("E7(a4)", "D6(a1)", "[2A_1]^+"),
        ("A6", "E8(a7)", "5G_2"),
        ("D6(a1)", "D5+A1", "A_1"),
        ("D6(a1)", "E8(a7)", "10G_2"),
        ("D5+A1", "D5", "b_3"),
        ("D5+A1", "E7(a5)", "G_2"),
        ("E8(a7)", "E7(a5)", "A_1"),
        ("E7(a5)", "D6(a2)", "[2A_1]^+"),
        ("E7(a5)", "E6(a3)+A1", "m"),
        ("D6(a2)", "A5+A1", "m"),
        ("D6(a2)", "D5(a1)+A2", "A_1"),
        ("E6(a3)+A1", "A5+A1", "A_1"),
        ("E6(a3)+A1", "D5(a1)+A2", "m"),
        ("E6(a3)+A1", "E6(a3)", "g_2"),
        ("A5+A1", "A4+A3", "m"),
        ("A5+A1", "A5", "g_2"),
        ("D5(a1)+A2", "A4+A3", "m"),
        ("D5(a1)+A2", "D4+A2", "a^{+}_2"),
        ("A4+A3", "A4+A2+A1", "\\chi"),
        ("D5", "E6(a3)", "C_3"),
        ("D4+A2", "A4+A2+A1", "A_1"),
        ("D4+A2", "D5(a1)+A1", "A_1"),
        ("E6(a3)", "A5", "A_1"),
        ("E6(a3)", "D5(a1)+A1", "A_1"),
        ("A4+A2+A1", "A4+A2", "A_1"),
        ("A5", "A4+A2", "A_1"),
        ("D5(a1)+A1", "A4+A2", "A_1"),
        ("D5(a1)+A1", "D5(a1)", "a^{+}_3"),
        ("A4+A2", "A4+2A1", "A_1"),
        ("A4+2A1", "2A3", "b_2"),
        ("A4+2A1", "A4+A1", "a^{+}_2"),
        ("D5(a1)", "A4+A1", "A^{+}_2"),
        ("D5(a1)", "D4+A1", "c_3"),
        ("2A3", "D4(a1)+A2", "a^{+}_2"),
        ("A4+A1", "A4", "a^{+}_4"),
        ("A4+A1", "D4(a1)+A2", "a^{+}_2"),
        ("D4(a1)+A2", "A3+A2+A1", "A_1"),
        ("D4+A1", "A3+A2+A1", "A_1"),
        ("D4+A1", "D4", "f_4"),
        ("A3+A2+A1", "A3+A2", "b_2"),
        ("A4", "A3+A2", "C_2"),
        ("A3+A2", "D4(a1)+A1", "[3A_1]^{++}"),
        ("D4(a1)+A1", "A3+2A1", "b_2"),
        ("D4(a1)+A1", "D4(a1)", "d^{++}_4"),
        ("A3+2A1", "2A2+2A1", "m'"),
        ("A3+2A1", "A3+A1", "b_3"),
        ("2A2+2A1", "2A2+A1", "g_2"),
        ("D4", "D4(a1)", "G_2"),
        ("D4(a1)", "A3+A1", "A_1"),
        ("A3+A1", "2A2+A1", "m"),
        ("A3+A1", "A3", "b_5"),
        ("2A2+A1", "2A2", "[2g_2]^+"),
        ("2A2", "A2+3A1", "A_1"),
        ("A2+3A1", "A2+2A1", "b_3"),
        ("A3", "A2+2A1", "A_1"),
        ("A2+2A1", "A2+A1", "a^{+}_5"),
        ("A2+A1", "4A1", "c_4"),
        ("A2+A1", "A2", "e^{+}_6"),
        ("4A1", "3A1", "f_4"),
        ("A2", "3A1", "A_1"),
        ("3A1", "2A1", "b_6"),
        ("2A1", "A1", "e_7"),
        ("A1", "0", "e_8"),
    ),
}

_EXCEPTIONAL_CLOSURE_COVERS: dict[str, tuple[tuple[str, str], ...]] = {
    alg: tuple((u, v) for u, v, _ in entries)
    for alg, entries in _EXCEPTIONAL_FJLS_RAW.items()
}


def _slice_expected_dim_c(base_slice: str) -> int:
    """Return complex dimension `dim_C(S)` of an elementary slice label.

    Args:
        base_slice (str): Canonical physics slice label (e.g. `"A1"`, `"a2^+"`,
            `"b3"`, `"e8"`, `"4G2"`, `"a2/S2"`, `"tau"`, `"m'"`).

    Returns:
        int: Complex dimension of the transverse slice variety.

    Raises:
        ValueError: If `base_slice` is not a recognized slice singularity.
    """
    s = base_slice.strip()
    if s in ("m", "mu"):
        return 2
    if s in ("m'", "tau", "chi", "a2/S2", "cg2"):
        return 4
    m_aff = re.match(r"^A(\d+)\^\(1\)$", s)
    if m_aff:
        return 2 * int(m_aff.group(1))
    s_core = re.sub(r"^\d+", "", s)
    s_core = re.sub(r"\^\++$", "", s_core)
    if re.match(r"^[A-G]\d+$", s_core):
        return 2
    m_min = re.match(r"^([a-g])(\d+)$", s_core)
    if m_min:
        fam_l = m_min.group(1)
        rk = int(m_min.group(2))
        if fam_l in ("a", "c"):
            return 2 * rk
        if fam_l == "b":
            return 4 * rk - 4
        if fam_l == "d":
            return 2 if rk == 2 else 4 * rk - 6
        if fam_l == "g" and rk == 2:
            return 6
        if fam_l == "f" and rk == 4:
            return 16
        if fam_l == "e":
            return {6: 22, 7: 34, 8: 58}[rk]
    raise ValueError(f"Unrecognized transverse slice label {base_slice!r}.")


def _canonical_slice_label(label: str) -> str:
    """Normalize a raw FJLS, LaTeX, or physics slice token to canonical form.

    Maps FJLS surface, minimal, multi-branch, and exotic slice tokens (e.g.
    `"A_1"` -> `"A1"`, `"(G_2)"` -> `"G2"`, `"[2A_1]^+"` -> `"2A1"`,
    `"3 (C_5)"` -> `"3C5"`, `"a^{+}_2"` / `"cg2"` -> `"a2^+"`,
    `"a_2/S_2"` -> `"a2/S2"`, `"tau"` -> `"tau"`) to clean human-readable
    physics labels.

    Args:
        label (str): Input slice token.

    Returns:
        str: Canonical physics slice label.
    """
    s = label.strip()
    alias_map = {
        "\\tau": "tau",
        "tau": "tau",
        "\\chi": "chi",
        "chi": "chi",
        "\\mu": "mu",
        "mu": "mu",
        "m": "m",
        "m'": "m'",
        "m_2": "m'",
        "cg2": "a2^+",
        "a_2/\\mathfrak{S}_2": "a2/S2",
        "a2/\\mathfrak{S}_2": "a2/S2",
        "a_2/S_2": "a2/S2",
        "a2/S2": "a2/S2",
    }
    if s in alias_map:
        return alias_map[s]
    m_aff = re.match(r"^A_?(\d+)\^\(1\)$", s)
    if m_aff:
        rk = int(m_aff.group(1))
        return "A1" if rk == 1 else f"a{rk}"

    clean = s.replace(" ", "")
    m_br = re.match(r"^\[(\d+)(.+)\]\^\{?(\++)\}?$", clean)
    if m_br:
        mult = m_br.group(1)
        inner = _canonical_slice_label(m_br.group(2))
        return f"{mult}{inner}"
    m_par = re.match(r"^(\d*)\((.+)\)$", clean)
    if m_par:
        mult = m_par.group(1)
        inner = _canonical_slice_label(m_par.group(2))
        return f"{mult}{inner}"

    m_sup_sub = re.match(r"^(\d*[A-Za-z])\^\{?(\++)\}?_\{?(\d+)\}?$", clean)
    if m_sup_sub:
        return f"{m_sup_sub.group(1)}{m_sup_sub.group(3)}^{m_sup_sub.group(2)}"
    m_sub_sup = re.match(
        r"^(\d*[A-Za-z])_\{?(\d+)\}?(?:\^\{?(\++)\}?)?$", clean
    )
    if m_sub_sup:
        sup = f"^{m_sub_sup.group(3)}" if m_sub_sup.group(3) else ""
        return f"{m_sub_sup.group(1)}{m_sub_sup.group(2)}{sup}"
    return clean


def _parse_fjls_raw(raw_fjls: str) -> tuple[str, str, int, bool, int]:
    """Parse a raw FJLS TikZ slice string into clean FJLS and physics metadata.

    Args:
        raw_fjls (str): Raw slice token from Fu--Juteau--Levy--Sommers
            (arXiv:1502.05770, Section 14).

    Returns:
        tuple[str, str, int, bool, int]: Tuple
        `(fjls_slice, canonical_slice, expected_dim_c, is_normal_slice,
        branches)`.
    """
    is_norm = "(" not in raw_fjls and raw_fjls not in ("m", "m'", "\\mu")
    special_fjls = {
        "\\tau": "tau",
        "\\chi": "chi",
        "\\mu": "mu",
        "m": "m",
        "m'": "m'",
        "a_2/\\mathfrak{S}_2": "a2/S2",
    }
    if raw_fjls in special_fjls:
        fjls_lbl = special_fjls[raw_fjls]
    else:
        tmp = raw_fjls.replace(" ", "")
        tmp = re.sub(
            r"([A-Za-z])\^\{(\++)\}_\{?(\d+)\}?",
            r"\1\3^\2",
            tmp,
        )
        tmp = re.sub(r"_\{?(\d+)\}?", r"\1", tmp)
        tmp = re.sub(r"\^\{(\++)\}", r"^\1", tmp)
        fjls_lbl = tmp

    canon_lbl = _canonical_slice_label(raw_fjls)
    exp_dim_c = _slice_expected_dim_c(canon_lbl)
    m_mult = re.match(r"^(\d+)[A-Za-z]", canon_lbl)
    branches = int(m_mult.group(1)) if m_mult else 1
    return fjls_lbl, canon_lbl, exp_dim_c, is_norm, branches


_EXCEPTIONAL_CLOSURE_GRAPHS: dict[str, nx.DiGraph] = {}


def _get_exceptional_closure_graph(canon_algebra: str) -> nx.DiGraph:
    """Return cached transitive-reduction closure Hasse diagram for G2..E8.

    Args:
        canon_algebra (str): Canonical exceptional Lie algebra label (`"G2"`,
            `"F4"`, `"E6"`, `"E7"`, or `"E8"`).

    Returns:
        nx.DiGraph: Directed closure Hasse diagram with edges `(u, v)` from
        higher-dimensional orbit `u` to covered orbit `v` carrying `slice`,
        `fjls_slice`, `slice_dim_h`, `is_normal_slice`, and `slice_branches`.

    Raises:
        ValueError: If a tabulated FJLS slice dimension does not match the
            complex orbit dimension difference.
    """
    cached = _EXCEPTIONAL_CLOSURE_GRAPHS.get(canon_algebra)
    if cached is not None:
        return cached

    g = nx.DiGraph()
    for orb in NilpotentOrbitCatalog.get_orbits(canon_algebra):
        g.add_node(orb.label, dim=orb.dim, orbit=orb)
    for u_lbl, v_lbl, raw_fjls in _EXCEPTIONAL_FJLS_RAW.get(
        canon_algebra, ()
    ):
        fjls_lbl, sl_lbl, exp_dc, is_norm, branches = _parse_fjls_raw(raw_fjls)
        du = int(g.nodes[u_lbl]["dim"])
        dv = int(g.nodes[v_lbl]["dim"])
        if du - dv != exp_dc:
            raise ValueError(
                f"FJLS slice dimension mismatch in {canon_algebra} on "
                f"({u_lbl!r} -> {v_lbl!r}): delta_dim_c={du - dv} != "
                f"expected {exp_dc} for {raw_fjls!r}."
            )
        g.add_edge(
            u_lbl,
            v_lbl,
            slice=sl_lbl,
            fjls_slice=fjls_lbl,
            slice_dim_h=(du - dv) // 2,
            is_normal_slice=is_norm,
            slice_branches=branches,
        )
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
        except (ValueError, TypeError, SyntaxError) as err:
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
    from ..generation.t_rho_sigma import _validate_partition

    part_list = (
        list(partition) if isinstance(partition, (list, tuple)) else partition
    )
    _validate_partition(part_list, name="partition")
    tot = sum(part_list)
    canon = _resolve_classical_orbit_algebra(algebra, total=tot)
    fam = canon[0].upper()
    try:
        rank = int(canon[1:])
    except ValueError as err:
        raise ValueError(
            f"Invalid classical algebra specification: {algebra}"
        ) from err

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
    ) -> None:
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

    def spaltenstein_dual(self) -> NilpotentOrbit:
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

    def dominates(self, other: NilpotentOrbit) -> bool:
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

    @property
    def special_piece_parent(self) -> NilpotentOrbit:
        """Return the smallest special orbit dominating `self`.

        Equals `self` when `self.is_special` is True, and `(self^v)^v` under
        Barbasch--Vogan / Lusztig--Spaltenstein duality otherwise.

        Returns:
            NilpotentOrbit: Special parent orbit of the special piece
            containing `self`.
        """
        if self.is_special:
            return self
        return self.spaltenstein_dual().spaltenstein_dual()

    def special_piece(self) -> NilpotentOrbitList:
        """Return all orbits in `self.algebra` sharing this special piece.

        Returns:
            NilpotentOrbitList: Orbits in the special piece of `self`, sorted
            by descending complex dimension `dim`.
        """
        parent = self.special_piece_parent
        members = [
            orb
            for orb in NilpotentOrbitCatalog.get_orbits(self.algebra)
            if orb.special_piece_parent == parent
        ]
        members.sort(key=lambda o: (-o.dim, o.label))
        return NilpotentOrbitList(members, algebra=self.algebra)

    @property
    def lusztig_quotient(self) -> str:
        """Return Lusztig's canonical quotient group `A_bar(O_sp)`.

        For exceptional Lie algebras, returns `"1"`, `"S2"`, `"S3"`, `"S4"`,
        or `"S5"`. For classical Lie algebras, returns `"1"`, `"S2"`,
        `"S2xS2"`, etc., corresponding to `(S2)^k` from Sommers--Lusztig
        partition intervals.

        Returns:
            str: Canonical quotient group label of the special piece.
        """
        parent = self.special_piece_parent
        if parent.partition is None:
            return _EXCEPTIONAL_LUSZTIG_QUOTIENTS.get(self.algebra, {}).get(
                parent.label, "1"
            )
        fam = self.algebra[0].upper()
        k_val = _classical_lusztig_quotient_rank(fam, parent.partition)
        return _format_s2_power(k_val)

    @property
    def component_group(self) -> str:
        """Return the `(A(O), C(O))` subgroup pair inside the special piece.

        Follows the parabolic `S_n` special-piece subgroup conventions of
        Bennett, Hanany, and Kalveks (arXiv:2603.22433, Table 1), where the
        special parent of an `S_n` piece has `(Sn, 1)` and the minimal orbit
        in the piece has `(1, Sn)`.

        Returns:
            str: Formatted `"(A(O), C(O))"` subgroup pair string.

        Raises:
            ValueError: If a classical special-piece parent lacks a partition.
        """
        if self.partition is None:
            key = (self.algebra, self.label)
            if key in _EXCEPTIONAL_SN_SUBGROUPS:
                return _EXCEPTIONAL_SN_SUBGROUPS[key]
            lq = self.lusztig_quotient
            piece = self.special_piece()
            if len(piece) <= 1:
                return f"({lq}, 1)"
            if len(piece) == 2:
                return "(S2, 1)" if self.is_special else "(1, S2)"
            if len(piece) == 3:
                if self == piece[0]:
                    return "(S3, 1)"
                if self == piece[1]:
                    return "(1, S2)"
                return "(1, S3)"
            return f"({lq}, 1)" if self.is_special else f"(1, {lq})"

        parent = self.special_piece_parent
        if parent.partition is None:
            raise ValueError(
                f"Classical special-piece parent {parent.label!r} lacks a "
                "partition."
            )
        fam = self.algebra[0].upper()
        k_bar = _classical_lusztig_quotient_rank(fam, parent.partition)
        piece = self.special_piece()
        bits, _ = _classical_piece_bitstring(parent, piece, self)
        broken = sum(bits)
        a_pow = max(0, k_bar - broken)
        return f"({_format_s2_power(a_pow)}, {_format_s2_power(broken)})"

    @property
    def is_normal(self) -> bool:
        """Return True if the Zariski orbit closure `closure(O_e)` is normal.

        Evaluates the Kraft--Procesi (1979, 1982) and Sommers (2005) branching
        criteria for classical Lie algebras `A_r`, `B_r`, `C_r`, `D_r`, and
        tabulated Kraft / Broer / Sommers / Fu--Juteau--Levy--Sommers results
        for exceptional Lie algebras `G2`, `F4`, `E6`, `E7`, `E8`.

        Returns:
            bool: True when `closure(O_e)` is a normal algebraic variety.
        """
        if self.partition is None:
            return self.label not in _NON_NORMAL_EXCEPTIONAL_ORBITS.get(
                self.algebra, set()
            )
        fam = self.algebra[0].upper()
        if fam == "A":
            return True
        if fam == "D" and _is_very_even_d_partition(self.partition):
            return True
        if fam in ("B", "D"):
            p_ext = [*self.partition, 0, 0]
            for idx in range(len(p_ext) - 3):
                p_hi = p_ext[idx]
                p_lo = p_ext[idx + 2]
                if (
                    p_hi == p_ext[idx + 1]
                    and p_lo == p_ext[idx + 3]
                    and p_hi > p_lo
                    and p_hi % 2 == 0
                    and p_lo % 2 == 0
                ):
                    return False
            return True
        if fam == "C":
            p_c = self.partition
            for idx in range(len(p_c) - 3):
                p_hi = p_c[idx]
                p_lo = p_c[idx + 2]
                if (
                    p_hi == p_c[idx + 1]
                    and p_lo == p_c[idx + 3]
                    and p_hi > p_lo >= 1
                    and p_hi % 2 == 1
                    and p_lo % 2 == 1
                ):
                    return False
            return True
        return True

    def special_dual(
        self, *, strict: bool = False
    ) -> NilpotentOrbit | None:
        """Evaluate the special duality involution `d_SD` (arXiv:2603.22433).

        Extends Lusztig--Spaltenstein / Barbasch--Vogan duality from special
        parent orbits `(O_sp, lambda) -> (d(O_sp), lambda)` to an involution
        across dual special pieces sharing isomorphic canonical quotient
        topologies. When `self` is non-special and the dual special piece is a
        singleton without a matching subgroup slot, returns `None` (or raises
        `ValueError` when `strict=True`).

        Args:
            strict (bool, optional): If True, raise `ValueError` instead of
                returning `None` when the `d_SD` image lies outside the dual
                nilpotent cone. Defaults to `False`.

        Returns:
            NilpotentOrbit | None: Special-dual nilpotent orbit in `g^v`, or
            `None` when no image exists inside the dual nilpotent cone.

        Raises:
            ValueError: If `strict=True` and `self` has no `d_SD` image in the
                dual nilpotent cone.
        """
        if self.is_special:
            return self.spaltenstein_dual()

        parent = self.special_piece_parent
        dual_parent = parent.spaltenstein_dual()
        piece = parent.special_piece()
        dual_piece = dual_parent.special_piece()

        if len(piece) != len(dual_piece):
            if strict:
                raise ValueError(
                    f"Orbit {self.label!r} of {self.algebra} lies in a "
                    f"special piece of size {len(piece)}, whereas its dual "
                    f"parent {dual_parent.label!r} of {dual_parent.algebra} "
                    f"has special piece size {len(dual_piece)}."
                )
            return None

        if self.partition is None:
            target_cg = self.component_group
            matches = [
                orb for orb in dual_piece if orb.component_group == target_cg
            ]
            if len(matches) == 1:
                return matches[0]

        bits, m_coat = _classical_piece_bitstring(parent, piece, self)
        if m_coat > 0:
            rev_bits = tuple(reversed(bits))
            for cand in dual_piece:
                c_bits, _ = _classical_piece_bitstring(
                    dual_parent, dual_piece, cand
                )
                if c_bits == rev_bits:
                    return cand

        idx = piece.index(self)
        return dual_piece[idx]

    def closure_hasse_diagram(
        self,
        *,
        min_dim: int = 0,
        as_diagram: bool = False,
    ) -> nx.DiGraph | OrbitHasseDiagram:
        """Build the closure Hasse diagram rooted at this nilpotent orbit.

        Args:
            min_dim (int, optional): Minimum complex orbit dimension retained
                in the diagram. Defaults to `0`.
            as_diagram (bool, optional): If True, return an
                `OrbitHasseDiagram` wrapper instead of a raw `nx.DiGraph`.
                Defaults to `False`.

        Returns:
            nx.DiGraph | OrbitHasseDiagram: Closure Hasse diagram of
            `closure(self)`.
        """
        if as_diagram:
            return OrbitHasseDiagram(
                self.algebra, root_orbit=self, min_dim=min_dim
            )
        return NilpotentOrbitCatalog.closure_hasse_diagram(
            self.algebra, root_orbit=self, min_dim=min_dim
        )

    def hasse_diagram(self, *, min_dim: int = 0) -> OrbitHasseDiagram:
        """Return an `OrbitHasseDiagram` for the closure of this orbit.

        Args:
            min_dim (int, optional): Minimum complex orbit dimension retained
                in the diagram. Defaults to `0`.

        Returns:
            OrbitHasseDiagram: Diagram wrapper supporting `.plot()`,
            `.to_tikz()`, and `.summary()`.
        """
        return OrbitHasseDiagram(
            self.algebra, root_orbit=self, min_dim=min_dim
        )

    def magnetic_quiver(self, **kwargs: Any) -> Quiver:
        """Construct the 3d N=4 magnetic quiver for `closure(self)`.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to
                `slodowy_quiver` (such as `ortho_global_form`).

        Returns:
            Quiver: Magnetic quiver whose Coulomb branch realizes
            `closure(self)` (or its normalization).
        """
        from ..generation.t_rho_sigma import slodowy_quiver

        return slodowy_quiver(
            self.algebra,
            orbit_top=self,
            orbit_bottom=None,
            quiver_type="magnetic",
            **kwargs,
        )

    def slodowy_quiver(
        self,
        bottom: str | Sequence[int] | NilpotentOrbit | None = None,
        *,
        quiver_type: str = "magnetic",
        **kwargs: Any,
    ) -> Quiver:
        """Construct a magnetic or electric quiver for `S_{self, bottom}`.

        Args:
            bottom (str | Sequence[int] | NilpotentOrbit | None, optional):
                Lower nilpotent orbit defining the transverse Slodowy slice.
                Defaults to `None` (the trivial zero orbit).
            quiver_type (str, optional): `"magnetic"` or `"electric"`.
                Defaults to `"magnetic"`.
            **kwargs (Any): Optional keyword arguments forwarded to
                `slodowy_quiver`.

        Returns:
            Quiver: Constructed magnetic or electric `Quiver`.
        """
        from ..generation.t_rho_sigma import slodowy_quiver

        return slodowy_quiver(
            self.algebra,
            orbit_top=self,
            orbit_bottom=bottom,
            quiver_type=quiver_type,
            **kwargs,
        )


class NilpotentOrbitList(list):
    """List subclass holding `NilpotentOrbit` instances with tabular display."""

    def __init__(
        self, orbits: list[NilpotentOrbit] | None = None, algebra: str = ""
    ) -> None:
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
    ) -> NilpotentOrbit | NilpotentOrbitList:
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

    def by_dim(self, target_dim: int) -> NilpotentOrbitList:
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
    if n <= 0:
        raise ValueError(
            f"Matrix dimension n must be a positive integer, got {n}."
        )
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

        def generate_partitions(n: int, max_val: int) -> Iterator[list[int]]:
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
            raise ValueError(f"Unsupported Cartan family {fam!r}.")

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
            ValueError: If `algebra` is not a supported simple Lie algebra or
                canonicalizes to an unsupported Cartan family.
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

        raise ValueError(f"Unsupported Cartan family {fam!r}.")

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
            o_top: NilpotentOrbit = out.nodes[u_lbl]["orbit"]
            o_bot: NilpotentOrbit = out.nodes[v_lbl]["orbit"]
            p_top = o_top.partition
            p_bot = o_bot.partition
            dim_h = (o_top.dim - o_bot.dim) // 2
            if fam == "A":
                sl = (
                    _sl_cover_slice(p_top, p_bot)
                    if p_top is not None and p_bot is not None
                    else None
                )
                fjls_sl = (
                    _canonical_slice_label(sl) if sl is not None else None
                )
                out.add_edge(
                    u_lbl,
                    v_lbl,
                    slice=sl,
                    fjls_slice=fjls_sl,
                    slice_dim_h=dim_h,
                    is_normal_slice=True,
                    slice_branches=1,
                )
            else:
                bcd_info = (
                    _bcd_cover_slice(fam, p_top, p_bot)
                    if p_top is not None and p_bot is not None
                    else None
                )
                if bcd_info is not None:
                    sl_b, fjls_b, norm_b, br_b = bcd_info
                    out.add_edge(
                        u_lbl,
                        v_lbl,
                        slice=sl_b,
                        fjls_slice=fjls_b,
                        slice_dim_h=dim_h,
                        is_normal_slice=norm_b,
                        slice_branches=br_b,
                    )
                else:
                    out.add_edge(
                        u_lbl,
                        v_lbl,
                        slice=None,
                        fjls_slice=None,
                        slice_dim_h=dim_h,
                        is_normal_slice=True,
                        slice_branches=1,
                    )
        return out


def _first_partition_diff_index(
    p_top: Sequence[int], p_bot: Sequence[int]
) -> int:
    """Return the first index at which zero-padded `p_top` and `p_bot` differ.

    Args:
        p_top (Sequence[int]): Dominating partition.
        p_bot (Sequence[int]): Dominated partition.

    Returns:
        int: Zero-based index of the earliest differing entry.
    """
    m = max(len(p_top), len(p_bot))
    for idx in range(m):
        va = p_top[idx] if idx < len(p_top) else 0
        vb = p_bot[idx] if idx < len(p_bot) else 0
        if va != vb:
            return idx
    return m


def _classical_piece_bitstring(
    parent: NilpotentOrbit,
    piece: NilpotentOrbitList,
    orb: NilpotentOrbit,
) -> tuple[tuple[int, ...], int]:
    """Encode an orbit's position in a classical `(S2)^m` special piece.

    Args:
        parent (NilpotentOrbit): Special parent orbit at the top of `piece`.
        piece (NilpotentOrbitList): All orbits in `parent`'s special piece.
        orb (NilpotentOrbit): Target orbit inside `piece`.

    Returns:
        tuple[tuple[int, ...], int]: Pair `(bits, num_coatoms)` where `bits`
        lies in `{0, 1}^m` ordered from top to bottom of the Young diagram.
    """
    if len(piece) <= 1 or parent.partition is None:
        return (), 0
    non_top = [o for o in piece if o != parent]
    coatoms = [
        cand
        for cand in non_top
        if not any(
            other != cand and other.dominates(cand) for other in non_top
        )
    ]
    coatoms.sort(
        key=lambda c: _first_partition_diff_index(
            parent.partition or (), c.partition or ()
        )
    )
    bits = tuple(1 if c.dominates(orb) else 0 for c in coatoms)
    return bits, len(coatoms)


def _bcd_cover_slice(
    fam: str,
    p_top: Sequence[int],
    p_bot: Sequence[int],
) -> tuple[str, str, bool, int] | None:
    """Compute the Kraft--Procesi slice for a `B_r`, `C_r`, or `D_r` cover.

    Implements Kraft and Procesi's row/column cancellation theorem
    (*Comment. Math. Helv.* 57, 1982, Sections 3.3--3.4; Cabrera and Hanany,
    arXiv:1711.02378, Section 4) to classify minimal degenerations into
    Kleinian surface singularities (`A_{2k-1}`, `D_k`, `2A_{2k-1}`) and
    minimal nilpotent orbit singularities (`b_n`, `c_n`, `d_n`).

    Args:
        fam (str): Classical Cartan family (`"B"`, `"C"`, or `"D"`).
        p_top (Sequence[int]): Non-increasing partition of the upper orbit.
        p_bot (Sequence[int]): Non-increasing partition of the covered orbit.

    Returns:
        tuple[str, str, bool, int] | None: Tuple
        `(slice_label, fjls_slice, is_normal_slice, branches)`, or `None` if
        `(p_top, p_bot)` is not an elementary covering degeneration.
    """
    m = max(len(p_top), len(p_bot))
    a = [*p_top, *([0] * (m - len(p_top)))]
    b = [*p_bot, *([0] * (m - len(p_bot)))]
    diffs = [idx for idx in range(m) if a[idx] != b[idx]]
    if len(diffs) < 2:
        return None

    i0, j0 = diffs[0], diffs[-1]
    bar_a = a[i0 : j0 + 1]
    bar_b = b[i0 : j0 + 1]
    length = len(bar_b)
    if length < 2 or bar_b[-1] <= bar_a[-1] or bar_a[-1] < 0:
        return None

    col_shift = bar_a[-1]
    if col_shift > 0:
        bar_a = [x - col_shift for x in bar_a]
        bar_b = [x - col_shift for x in bar_b]

    eps_0 = 1 if fam in ("B", "D") else -1
    eps = eps_0 if (col_shift % 2 == 0) else -eps_0

    if length == 2 and eps == -1:
        if bar_a == [2, 0] and bar_b == [1, 1]:
            return ("A1", "A1", True, 1)
        if (
            bar_a[1] == 0
            and bar_a[0] >= 4
            and bar_a[0] % 2 == 0
            and bar_b == [bar_a[0] - 2, 2]
        ):
            n_val = bar_a[0] // 2
            lbl = f"D{n_val + 1}"
            return (lbl, lbl, True, 1)

    if (
        length == 3
        and eps == 1
        and bar_a[1] == 0
        and bar_a[2] == 0
        and bar_a[0] >= 3
        and bar_a[0] % 2 == 1
        and bar_b == [bar_a[0] - 2, 1, 1]
    ):
        n_val = (bar_a[0] - 1) // 2
        lbl = f"A{2 * n_val - 1}"
        return (lbl, lbl, True, 1)

    if (
        length == 3
        and eps == -1
        and bar_a[2] == 0
        and bar_a[0] == bar_a[1] >= 3
        and bar_a[0] % 2 == 1
        and bar_b == [bar_a[0] - 1, bar_a[0] - 1, 2]
    ):
        k_val = (bar_a[0] + 1) // 2
        lbl = f"A{2 * k_val - 3}"
        return (lbl, lbl, True, 1)

    if (
        length == 4
        and eps == 1
        and bar_a[2] == 0
        and bar_a[3] == 0
        and bar_a[0] == bar_a[1] >= 2
        and bar_a[0] % 2 == 0
        and bar_b == [bar_a[0] - 1, bar_a[0] - 1, 1, 1]
    ):
        k_val = bar_a[0] // 2
        base_a = f"A{2 * k_val - 1}"
        if fam == "D" and _is_very_even_d_partition(list(p_top)):
            return (base_a, base_a, True, 1)
        return (f"2{base_a}", f"[2{base_a}]^+", True, 2)

    if (
        length >= 4
        and length % 2 == 0
        and eps == -1
        and bar_a == [2, *([1] * (length - 2)), 0]
        and bar_b == [1] * length
    ):
        n_val = length // 2
        lbl = f"c{n_val}"
        return (lbl, lbl, True, 1)

    if (
        length >= 5
        and eps == 1
        and bar_a == [2, 2, *([1] * (length - 4)), 0, 0]
        and bar_b == [1] * length
    ):
        lbl = (
            f"b{(length - 1) // 2}"
            if length % 2 == 1
            else f"d{length // 2}"
        )
        return (lbl, lbl, True, 1)

    return None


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


def _format_orbit_label_latex(label: str) -> str:
    """Format a Bala--Carter or partition orbit label for LaTeX math mode.

    Args:
        label (str): Raw orbit label (e.g. `"~A2+A1"`, `"E8(b5)"`,
            `"(3A1)''"`, `"[4, 4]^II"`).

    Returns:
        str: LaTeX math-mode token with braced subscripts and superscripts.
    """
    if label == "0":
        return "0"
    m_part = re.match(r"^(\[.*?\])(?:\^(I|II))?$", label)
    if m_part:
        base_p = m_part.group(1)
        sp_p = m_part.group(2)
        if sp_p:
            return f"{base_p}^{{\\mathrm{{{sp_p}}}}}"
        return base_p

    out = re.sub(r"~([A-G])", r"\\tilde{\1}", label)
    out = re.sub(r"([A-Za-z])(\d+)", r"\1_{\2}", out)
    return out


def _format_slice_label_latex(label: str) -> str:
    """Format a transverse slice singularity label for LaTeX math mode.

    Args:
        label (str): Canonical or FJLS slice label (e.g. `"a2^+"`, `"a2/S2"`,
            `"A1^(1)"`, `"[3A1]^++"`, `"tau"`, `"4G2"`).

    Returns:
        str: LaTeX math-mode representation of `label`.
    """
    s = label.strip()
    greek_map = {
        "tau": "\\tau",
        "chi": "\\chi",
        "mu": "\\mu",
        "m": "m",
        "m'": "m'",
        "a2/S2": "a_{2}/\\mathfrak{S}_{2}",
    }
    if s in greek_map:
        return greek_map[s]
    m_aff = re.match(r"^([A-Za-z]+)(\d+)\^\((\d+)\)$", s)
    if m_aff:
        return f"{m_aff.group(1)}_{{{m_aff.group(2)}}}^{{({m_aff.group(3)})}}"
    m_br = re.match(r"^\[(\d+)([A-Za-z])(\d+)\]\^(\++)$", s)
    if m_br:
        return (
            f"[{m_br.group(1)}{m_br.group(2)}_{{{m_br.group(3)}}}]"
            f"^{{{m_br.group(4)}}}"
        )
    m_par_sup = re.match(r"^(\d*)\(([A-Za-z])(\d+)(?:\^(\++))?\)$", s)
    if m_par_sup:
        pre = m_par_sup.group(1)
        sup = f"^{{{m_par_sup.group(4)}}}" if m_par_sup.group(4) else ""
        return (
            f"{pre}({m_par_sup.group(2)}_{{{m_par_sup.group(3)}}}{sup})"
        )
    m_std = re.match(r"^(\d*)([A-Za-z])(\d+)(?:\^(\++))?$", s)
    if m_std:
        pre = m_std.group(1)
        sup = f"^{{{m_std.group(4)}}}" if m_std.group(4) else ""
        return f"{pre}{m_std.group(2)}_{{{m_std.group(3)}}}{sup}"
    return s


class OrbitHasseDiagram(BaseDiagram):
    """Diagram container for nilpotent orbit closure Hasse diagrams.

    Wraps `NilpotentOrbitCatalog.closure_hasse_diagram` in a `BaseDiagram`
    interface supporting `.plot()`, `.to_tikz()`, `.to_latex()`, `.summary()`,
    `len(ohd)`, `.orbits`, and `.edges`.
    """

    def __init__(
        self,
        algebra: str | RootSpace,
        *,
        root_orbit: str | Sequence[int] | NilpotentOrbit | None = None,
        min_dim: int = 0,
        auto_build: bool = True,
    ) -> None:
        """Initialize an `OrbitHasseDiagram` for `algebra`.

        Args:
            algebra (str | RootSpace): Classical or exceptional Lie algebra
                identifier.
            root_orbit (str | Sequence[int] | NilpotentOrbit | None, optional):
                Optional upper-bound nilpotent orbit restricting the diagram
                to `closure(root_orbit)`. Defaults to `None`.
            min_dim (int, optional): Minimum complex orbit dimension retained
                in the diagram. Defaults to `0`.
            auto_build (bool, optional): If True, build the closure poset upon
                initialization. Defaults to `True`.
        """
        super().__init__(Quiver([]), auto_build=False)
        self.algebra = _canonicalize_orbit_algebra(algebra)
        self.root_orbit_spec = root_orbit
        self.min_dim = int(min_dim)
        self._orbits: NilpotentOrbitList = NilpotentOrbitList(
            [], algebra=self.algebra
        )
        if auto_build:
            self.build()

    def _ensure_built(self) -> None:
        """Build the orbit closure Hasse diagram lazily if unbuilt."""
        if not self._built:
            self.build()

    def build(self, **kwargs: Any) -> OrbitHasseDiagram:
        """Construct the transitive-reduction closure Hasse diagram.

        Args:
            **kwargs (Any): Optional overrides (`root_orbit`, `min_dim`).

        Returns:
            OrbitHasseDiagram: `self` with populated `graph` and `orbits`.
        """
        root_spec = kwargs.get("root_orbit", self.root_orbit_spec)
        min_d = int(kwargs.get("min_dim", self.min_dim))
        self.root_orbit_spec = root_spec
        self.min_dim = min_d

        dag = NilpotentOrbitCatalog.closure_hasse_diagram(
            self.algebra,
            root_orbit=root_spec,
            min_dim=min_d,
        )
        self.graph = dag
        orb_items = [
            data["orbit"]
            for _, data in dag.nodes(data=True)
            if "orbit" in data
        ]
        orb_items.sort(key=lambda o: (-o.dim, o.label))
        self._orbits = NilpotentOrbitList(orb_items, algebra=self.algebra)
        self._built = True
        return self

    @property
    def dag(self) -> nx.DiGraph:
        """Return the underlying `nx.DiGraph` closure Hasse diagram.

        Returns:
            nx.DiGraph: Directed acyclic covering graph keyed by orbit label.
        """
        self._ensure_built()
        return self.graph

    @property
    def orbits(self) -> NilpotentOrbitList:
        """Return all `NilpotentOrbit` vertices ordered by descending `dim`.

        Returns:
            NilpotentOrbitList: Orbits present in the Hasse diagram.
        """
        self._ensure_built()
        return self._orbits

    @property
    def theories(self) -> dict[str, NilpotentOrbit]:
        """Mapping from orbit labels to `NilpotentOrbit` objects.

        Returns:
            dict[str, NilpotentOrbit]: Dictionary of orbits keyed by label.
        """
        self._ensure_built()
        return {orb.label: orb for orb in self._orbits}

    def get_minimal_theories(self) -> list[str]:
        """Return the labels of minimal nilpotent orbits in the diagram.

        A minimal orbit has no outgoing closure degenerations (`out_degree`
        equal to `0`).

        Returns:
            list[str]: Minimal orbit label strings ordered by descending
            complex dimension.
        """
        self._ensure_built()
        return [
            orb.label
            for orb in self._orbits
            if self.graph.out_degree(orb.label) == 0
        ]

    def get_maximal_theories(self) -> list[str]:
        """Return the labels of maximal nilpotent orbits in the diagram.

        A maximal orbit has no incoming closure degenerations (`in_degree`
        equal to `0`).

        Returns:
            list[str]: Maximal orbit label strings ordered by descending
            complex dimension.
        """
        self._ensure_built()
        return [
            orb.label
            for orb in self._orbits
            if self.graph.in_degree(orb.label) == 0
        ]

    @property
    def nodes(self) -> list[Any]:
        """Return orbit labels in the diagram ordered by descending `dim`.

        Returns:
            list[str]: Ordered Bala--Carter or partition orbit labels.
        """
        self._ensure_built()
        return [orb.label for orb in self._orbits]

    @property
    def edges(
        self,
    ) -> list[tuple[Any, Any, Any]]:
        """Return covering edges `(u_label, v_label, slice_label)`.

        Returns:
            list[tuple[str, str, str | None]]: Covering degenerations ordered
            by descending source and target orbit dimension.
        """
        self._ensure_built()
        dim_by_lbl = {o.label: o.dim for o in self._orbits}
        raw_edges = [
            (str(u), str(v), d.get("slice"))
            for u, v, d in self.graph.edges(data=True)
        ]
        raw_edges.sort(
            key=lambda item: (
                -dim_by_lbl.get(item[0], 0),
                item[0],
                -dim_by_lbl.get(item[1], 0),
                item[1],
            )
        )
        return raw_edges

    @property
    def edge_data(self) -> list[tuple[str, str, dict[str, Any]]]:
        """Return covering edges `(u_label, v_label, metadata_dict)`.

        Returns:
            list[tuple[str, str, dict[str, Any]]]: Covering edges with full
            slice metadata dictionaries.
        """
        self._ensure_built()
        return [
            (str(u), str(v), dict(d))
            for u, v, d in self.graph.edges(data=True)
        ]

    def __len__(self) -> int:
        """Return the number of nilpotent orbits in the diagram.

        Returns:
            int: Orbit vertex count.
        """
        self._ensure_built()
        return len(self._orbits)

    def __iter__(self) -> Iterator[Any]:
        """Iterate over `NilpotentOrbit` instances in descending dimension.

        Returns:
            Iterator[NilpotentOrbit]: Orbit iterator.
        """
        self._ensure_built()
        return iter(self._orbits)

    def __contains__(self, key: object) -> bool:
        """Check whether an orbit, label, or partition is in the diagram.

        Args:
            key (object): `NilpotentOrbit`, Bala--Carter label, or partition.

        Returns:
            bool: True if present in `self.orbits`.
        """
        self._ensure_built()
        return key in self._orbits

    def __getitem__(
        self, key: int | slice | str | list[int] | tuple[int, ...]
    ) -> Any:
        """Retrieve an orbit by index, slice, Bala--Carter label, or partition.

        Args:
            key (int | slice | str | list[int] | tuple[int, ...]): Orbit
                lookup key.

        Returns:
            NilpotentOrbit | NilpotentOrbitList: Matched orbit or sub-list.
        """
        self._ensure_built()
        return self._orbits[key]

    def _compute_orbit_positions(
        self, layout: str = "dimension"
    ) -> dict[str, tuple[float, float]]:
        """Compute 2D `(x, y)` coordinates for each orbit vertex.

        Args:
            layout (str, optional): Layout mode (`"dimension"`, `"dim"`,
                `"dim_cb"`, `"hierarchical"`, `"circular"`, or `"spring"`).
                Defaults to `"dimension"`.

        Returns:
            dict[str, tuple[float, float]]: Coordinates keyed by orbit label.

        Raises:
            ValueError: If `layout` is not recognized.
        """
        self._ensure_built()
        if not self._orbits:
            return {}

        mode = layout.strip().lower()
        if mode in ("dimension", "dim", "dim_c", "dim_h", "dim_cb"):
            dim_groups: dict[int, list[str]] = {}
            for orb in self._orbits:
                dim_groups.setdefault(orb.dim, []).append(orb.label)
            sorted_dims = sorted(dim_groups.keys())
            n_strata = len(sorted_dims)
            span = max(sorted_dims[-1] - sorted_dims[0], 1)
            y_by_dim: dict[int, float] = {}
            if n_strata <= 1:
                for dv in sorted_dims:
                    y_by_dim[dv] = 0.5
            else:
                y_by_dim[sorted_dims[0]] = 0.0
                acc = 0.0
                for idx_s in range(1, n_strata):
                    delta_d = sorted_dims[idx_s] - sorted_dims[idx_s - 1]
                    acc += 0.68 / (n_strata - 1) + 0.32 * (delta_d / span)
                    y_by_dim[sorted_dims[idx_s]] = acc
                top_v = y_by_dim[sorted_dims[-1]]
                if top_v > 0.0:
                    for dv in sorted_dims[1:-1]:
                        y_by_dim[dv] = y_by_dim[dv] / top_v
                y_by_dim[sorted_dims[-1]] = 1.0
            pos: dict[str, tuple[float, float]] = {}
            for dv, lbls in dim_groups.items():
                yv = y_by_dim[dv]
                w = len(lbls)
                for idx_x, lbl in enumerate(lbls):
                    xv = (idx_x + 0.5) / w if w > 1 else 0.5
                    pos[lbl] = (xv, yv)
            return pos

        if mode == "hierarchical":
            levels: dict[str, int] = {}
            for node_l in nx.topological_sort(self.graph):
                preds = list(self.graph.predecessors(node_l))
                levels[node_l] = (
                    max(levels[p] for p in preds) + 1 if preds else 0
                )
            max_lv = max(levels.values(), default=0)
            lv_groups: dict[int, list[str]] = {}
            for lbl, lv in levels.items():
                lv_groups.setdefault(lv, []).append(lbl)
            pos_h: dict[str, tuple[float, float]] = {}
            for lv, lbls in lv_groups.items():
                yv = 1.0 - (lv / max_lv if max_lv > 0 else 0.0)
                w = len(lbls)
                for idx_x, lbl in enumerate(sorted(lbls)):
                    xv = (idx_x + 0.5) / w if w > 1 else 0.5
                    pos_h[lbl] = (xv, yv)
            return pos_h

        if mode == "circular":
            raw_c = nx.circular_layout(self.graph)
            return {
                str(k): (float(v[0]), float(v[1])) for k, v in raw_c.items()
            }

        if mode == "spring":
            try:
                raw_s = nx.spring_layout(self.graph, seed=42)
            except ImportError:
                # Fall back to circular layout if optional SciPy backend is
                # absent.
                raw_s = nx.circular_layout(self.graph)
            return {
                str(k): (float(v[0]), float(v[1])) for k, v in raw_s.items()
            }

        raise ValueError(
            f"Unsupported OrbitHasseDiagram layout {layout!r}. Expected "
            "'dimension', 'hierarchical', 'circular', or 'spring'."
        )

    def to_tikz(
        self,
        filename: str | None = None,
        *,
        layout: str = "dimension",
        scale: float = 1.0,
        show_dim: bool = True,
        use_fjls_labels: bool = False,
        include_preamble: bool = False,
        baseline: str = "current bounding box.center",
        font: str = r"\small",
        node_color: Any = None,
    ) -> str:
        """Export the nilpotent orbit closure Hasse diagram to LaTeX TikZ.

        Args:
            filename (str | None, optional): Optional destination `.tex` file
                path. Defaults to `None`.
            layout (str, optional): Vertex placement mode (`"dimension"`,
                `"hierarchical"`, `"circular"`, or `"spring"`). Defaults to
                `"dimension"`.
            scale (float, optional): Coordinate scaling factor. Defaults to
                `1.0`.
            show_dim (bool, optional): Include complex orbit dimension `dim_C`
                inside each vertex box. Defaults to `True`.
            use_fjls_labels (bool, optional): Render `fjls_slice` instead of
                `slice` on covering edges. Defaults to `False`.
            include_preamble (bool, optional): Prepend `tikz` package
                preamble helpers. Defaults to `False`.
            baseline (str, optional): TikZ `baseline=...` option. Defaults to
                `"current bounding box.center"`.
            font (str, optional): TikZ `font=...` size macro option.
                Defaults to small math font.
            node_color (Any, optional): Uniform fill color or per-label color
                mapping. Defaults to `None` (`"cyan!10"` for special orbits
                and `"gray!12"` for non-special orbits).

        Returns:
            str: Complete TikZ `tikzpicture` source string.
        """
        from ..utils import tikz_preamble

        self._ensure_built()
        raw_pos = self._compute_orbit_positions(layout=layout)
        n_strata = max(
            len({round(xy[1], 4) for xy in raw_pos.values()}),
            2,
        )
        max_row = max(
            (
                sum(1 for xy in raw_pos.values() if abs(xy[1] - yv) < 1e-3)
                for yv in {round(xy[1], 4) for xy in raw_pos.values()}
            ),
            default=1,
        )
        w_span = max(4.0, 2.8 * max_row) * float(scale)
        h_span = max(4.5, 1.45 * n_strata) * float(scale)
        pos_scaled = {
            lbl: (
                round((xy[0] - 0.5) * w_span, 3),
                round(xy[1] * h_span, 3),
            )
            for lbl, xy in raw_pos.items()
        }

        header = rf"\begin{{tikzpicture}}[baseline={baseline},font={font}]"
        definecolor_lines: list[str] = []

        def _reg_col(spec_v: Any, cname: str) -> str:
            """Resolve a color specification to a TikZ color identifier.

            Args:
                spec_v (Any): Color specification string or RGB tuple.
                cname (str): Scoped HTML color name when hex registration is
                    required.

            Returns:
                str: TikZ fill color token.
            """
            rgba_ov, tikz_direct = _parse_color_spec(spec_v)
            if tikz_direct is not None:
                return tikz_direct
            hex_c = (
                f"{round(rgba_ov[0] * 255):02X}"
                f"{round(rgba_ov[1] * 255):02X}"
                f"{round(rgba_ov[2] * 255):02X}"
            )
            definecolor_lines.append(
                f"    \\definecolor{{{cname}}}{{HTML}}{{{hex_c}}}"
            )
            return cname

        nid_by_lbl = {
            orb.label: f"N{idx}" for idx, orb in enumerate(self._orbits)
        }
        fill_by_lbl: dict[str, str] = {}
        if node_color is None:
            for orb in self._orbits:
                fill_by_lbl[orb.label] = (
                    "cyan!10" if orb.is_special else "gray!12"
                )
        elif isinstance(node_color, str) or _is_numeric_color_seq(node_color):
            tok = _reg_col(node_color, "mqorbcol")
            for orb in self._orbits:
                fill_by_lbl[orb.label] = tok
        elif isinstance(node_color, Mapping):
            def_tok = (
                _reg_col(node_color["default"], "mqorbcoldef")
                if "default" in node_color
                else "cyan!10"
            )
            for idx, orb in enumerate(self._orbits):
                col_ov = node_color.get(orb.label)
                if col_ov is not None:
                    fill_by_lbl[orb.label] = _reg_col(
                        col_ov, f"mqorbcol{idx}"
                    )
                else:
                    fill_by_lbl[orb.label] = def_tok
        else:
            for orb in self._orbits:
                fill_by_lbl[orb.label] = "cyan!10"

        lines: list[str] = [header, *definecolor_lines]
        for orb in self._orbits:
            if orb.label not in pos_scaled:
                continue
            xv, yv = pos_scaled[orb.label]
            nid = nid_by_lbl[orb.label]
            o_tex = _format_orbit_label_latex(orb.label)
            if show_dim:
                cell_tex = f"${o_tex}\\; (d={orb.dim})$"
            else:
                cell_tex = f"${o_tex}$"
            border_st = "thick" if orb.is_normal else "thick, dashed"
            lines.append(
                f"    \\node[draw=black, {border_st}, rounded corners=3pt, "
                f"fill={fill_by_lbl[orb.label]}, inner sep=3pt] "
                f"({nid}) at ({xv}, {yv}) {{{cell_tex}}};"
            )

        slice_key = "fjls_slice" if use_fjls_labels else "slice"
        for u_lbl, v_lbl, d in self.edge_data:
            if u_lbl not in pos_scaled or v_lbl not in pos_scaled:
                continue
            u_id = nid_by_lbl[u_lbl]
            v_id = nid_by_lbl[v_lbl]
            xu, yu = pos_scaled[u_lbl]
            xv, yv = pos_scaled[v_lbl]
            is_norm_sl = bool(d.get("is_normal_slice", True))
            st_edge = (
                "->, >=stealth, thick"
                if is_norm_sl
                else "->, >=stealth, thick, dashed"
            )
            collinear_skip = abs(xu - xv) < 1e-6 and any(
                w_lbl not in (u_lbl, v_lbl)
                and abs(pos_scaled[w_lbl][0] - xu) < 1e-6
                and min(yu, yv) + 1e-6
                < pos_scaled[w_lbl][1]
                < max(yu, yv) - 1e-6
                for w_lbl in pos_scaled
            )
            if collinear_skip:
                st_edge = f"{st_edge}, bend right=30"
                side = "left"
                conn = "to"
            else:
                side = "left" if xv < xu - 1e-6 else "right"
                conn = "--"
            raw_sl = d.get(slice_key) or d.get("slice")
            if raw_sl:
                sl_tex = _format_slice_label_latex(str(raw_sl))
                lines.append(
                    f"    \\draw[{st_edge}] ({u_id}) {conn} "
                    f"node[midway, {side}] "
                    f"{{$\\scriptstyle {sl_tex}$}} ({v_id});"
                )
            else:
                lines.append(
                    f"    \\draw[{st_edge}] ({u_id}) {conn} ({v_id});"
                )

        lines.append(r"\end{tikzpicture}")
        tikz_code = "\n".join(lines)
        if include_preamble:
            tikz_code = tikz_preamble() + "\n\n" + tikz_code
        if filename is not None:
            with open(filename, "w", encoding="utf-8") as fh:
                fh.write(tikz_code + "\n")
        return tikz_code

    def plot(
        self,
        filename: str | None = None,
        layout: str = "dimension",
        *,
        show_dim: bool = True,
        use_fjls_labels: bool = False,
        title: str | None = None,
        node_color: Any = "#E0F2FE",
        nonspecial_node_color: Any = "#F1F5F9",
        ax: Any = None,
        figsize: tuple[float, float] | None = None,
        save_to: str | None = None,
        dpi: int = 300,
        show: bool = True,
        return_fig: bool = False,
        node_size: int = 1100,
        **kwargs: Any,
    ) -> Figure | None:
        """Plot the nilpotent orbit closure Hasse diagram with slice labels.

        Args:
            filename (str | None, optional): Optional destination image path.
                Defaults to `None`.
            layout (str, optional): Vertex placement mode (`"dimension"`,
                `"hierarchical"`, `"circular"`, or `"spring"`). Defaults to
                `"dimension"`.
            show_dim (bool, optional): Display complex orbit dimension `dim_C`
                under each orbit label. Defaults to `True`.
            use_fjls_labels (bool, optional): Display `fjls_slice` instead of
                `slice` on edges. Defaults to `False`.
            title (str | None, optional): Plot title. Defaults to
                `f"{self.algebra} Nilpotent Orbit Hasse Diagram"`.
            node_color (Any, optional): Fill color for special orbit vertices.
                Defaults to `"#E0F2FE"`.
            nonspecial_node_color (Any, optional): Fill color for non-special
                orbit vertices. Defaults to `"#F1F5F9"`.
            ax (Any, optional): Target Matplotlib `Axes`. Defaults to `None`.
            figsize (tuple[float, float] | None, optional): Figure dimensions
                `(width, height)` in inches. Defaults to auto-scaled size.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                `None`.
            dpi (int, optional): Export resolution in dots per inch. Defaults
                to `300`.
            show (bool, optional): Call `plt.show()` when displaying
                interactively. Defaults to `True`.
            return_fig (bool, optional): If True, return the Matplotlib
                `Figure`. Defaults to `False`.
            node_size (int, optional): Marker area in `pt^2`. Defaults to
                `1100`.
            **kwargs (Any): Optional `BaseDiagram.plot` compatibility keyword
                arguments.

        Returns:
            Figure | None: Matplotlib `Figure` when `return_fig=True`, else
            `None`.
        """
        _ = kwargs
        if filename is None and save_to is not None:
            filename = save_to
        self._ensure_built()
        pos = self._compute_orbit_positions(layout=layout)

        created_fig = ax is None
        if created_fig:
            y_levels = sorted({round(xy[1], 4) for xy in pos.values()})
            max_row = max(
                (
                    sum(1 for xy in pos.values() if abs(xy[1] - yv) < 1e-3)
                    for yv in y_levels
                ),
                default=1,
            )
            eff_figsize = figsize or (
                min(max(7.5, 2.4 * max_row), 18.0),
                min(max(6.5, 1.15 * max(len(y_levels), 2)), 22.0),
            )
            fig, ax = plt.subplots(figsize=eff_figsize)
        else:
            fig = ax.figure

        if pos:
            xs = [xy[0] for xy in pos.values()]
            ys = [xy[1] for xy in pos.values()]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            if x_max - x_min < 0.25:
                xm = 0.5 * (x_min + x_max)
                ax.set_xlim(xm - 0.55, xm + 0.55)
            else:
                x_sp = x_max - x_min
                ax.set_xlim(x_min - 0.24 * x_sp, x_max + 0.24 * x_sp)
            if y_max - y_min < 1e-6:
                ax.set_ylim(y_min - 0.5, y_max + 0.5)
            else:
                y_sp = y_max - y_min
                ax.set_ylim(y_min - 0.12 * y_sp, y_max + 0.12 * y_sp)

        sp_hex = mcolors.to_hex(_parse_color_spec(node_color)[0])
        ns_hex = mcolors.to_hex(_parse_color_spec(nonspecial_node_color)[0])
        orb_by_lbl = {o.label: o for o in self._orbits}
        nodelist = [o.label for o in self._orbits if o.label in pos]
        colors = [
            sp_hex if orb_by_lbl[lbl].is_special else ns_hex
            for lbl in nodelist
        ]

        n_coll = nx.draw_networkx_nodes(
            self.graph,
            pos,
            nodelist=nodelist,
            node_size=node_size,
            node_color=colors,
            edgecolors="#1E293B",
            linewidths=1.2,
            ax=ax,
        )
        if n_coll is not None:
            n_coll.set_zorder(3)

        labels_map = {
            lbl: (
                f"{lbl}\n(d={orb_by_lbl[lbl].dim})"
                if show_dim
                else lbl
            )
            for lbl in nodelist
        }
        txt_map = nx.draw_networkx_labels(
            self.graph,
            pos,
            labels=labels_map,
            font_size=8.5,
            ax=ax,
        )
        for t_obj in txt_map.values():
            t_obj.set_zorder(4)

        solid_edges = [
            (u, v)
            for u, v, d in self.edge_data
            if d.get("is_normal_slice", True)
        ]
        dashed_edges = [
            (u, v)
            for u, v, d in self.edge_data
            if not d.get("is_normal_slice", True)
        ]
        if solid_edges:
            nx.draw_networkx_edges(
                self.graph,
                pos,
                edgelist=solid_edges,
                arrows=True,
                arrowsize=14,
                node_size=node_size,
                edge_color="#334155",
                width=1.2,
                ax=ax,
            )
        if dashed_edges:
            nx.draw_networkx_edges(
                self.graph,
                pos,
                edgelist=dashed_edges,
                style="dashed",
                arrows=True,
                arrowsize=14,
                node_size=node_size,
                edge_color="#64748B",
                width=1.2,
                ax=ax,
            )

        px_pos = {
            lbl: tuple(float(v) for v in ax.transData.transform(xy))
            for lbl, xy in pos.items()
        }
        slice_key = "fjls_slice" if use_fjls_labels else "slice"
        for u_lbl, v_lbl, d in self.edge_data:
            if u_lbl not in pos or v_lbl not in pos:
                continue
            sl_txt = d.get(slice_key) or d.get("slice")
            if not sl_txt:
                continue
            mx = 0.5 * (pos[u_lbl][0] + pos[v_lbl][0])
            my = 0.5 * (pos[u_lbl][1] + pos[v_lbl][1])
            dx_px = px_pos[v_lbl][0] - px_pos[u_lbl][0]
            dy_px = px_pos[v_lbl][1] - px_pos[u_lbl][1]
            ox, oy, ha_s, va_s = _short_diagonal_pill_offset(dx_px, dy_px)
            ax.annotate(
                str(sl_txt),
                xy=(mx, my),
                xytext=(ox, oy),
                textcoords="offset points",
                ha=ha_s,
                va=va_s,
                fontsize=8.0,
                color="#0F172A",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "fc": "white",
                    "ec": "#CBD5E1",
                    "lw": 0.7,
                    "alpha": 0.92,
                },
                zorder=5,
            )

        eff_title = (
            f"{self.algebra} Nilpotent Orbit Hasse Diagram"
            if title is None
            else title
        )
        if eff_title:
            ax.set_title(eff_title, fontsize=11, pad=10)
        ax.set_axis_off()

        if filename is not None:
            fig.savefig(filename, dpi=dpi, bbox_inches="tight")
            if created_fig and not return_fig:
                plt.close(fig)
        elif show and created_fig:
            _safe_plt_show()
        return fig if return_fig else None

    def __repr__(self) -> str:
        """Return a concise single-line developer representation.

        Returns:
            str: Single-line summary string.
        """
        if not self._built:
            return (
                f"OrbitHasseDiagram(algebra={self.algebra!r}, built=False)"
            )
        return (
            f"OrbitHasseDiagram(algebra={self.algebra!r}, "
            f"orbits={len(self._orbits)}, "
            f"transitions={self.graph.number_of_edges()})"
        )

    def __str__(self) -> str:
        """Return a multi-line text summary of the orbit closure poset.

        Returns:
            str: Formatted multi-line summary.
        """
        self._ensure_built()
        n_orbs = len(self._orbits)
        e_list = self.edges
        top_lbls = [
            o.label
            for o in self._orbits
            if self.graph.in_degree(o.label) == 0
        ]
        bot_lbls = [
            o.label
            for o in self._orbits
            if self.graph.out_degree(o.label) == 0
        ]
        lines = [
            f"OrbitHasseDiagram({self.algebra}): {n_orbs} orbits, "
            f"{len(e_list)} covering transitions",
            f"Maximal orbits: {', '.join(top_lbls) or 'none'}",
            f"Minimal leaves: {', '.join(bot_lbls) or 'none'}",
        ]
        if e_list:
            t_strs = [
                f"{u} -> {v} [{sl or '?'}]" for u, v, sl in e_list
            ]
            lines.append("Transitions: " + "; ".join(t_strs))
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Render an HTML table summary for Jupyter notebooks.

        Returns:
            str: HTML table markup.
        """
        self._ensure_built()
        rows = []
        for orb in self._orbits:
            outs = ", ".join(
                f"{v} ({self.graph.edges[orb.label, v].get('slice') or '?'})"
                for v in self.graph.successors(orb.label)
            )
            rows.append(
                f"<tr><td><code>{orb.label}</code></td>"
                f"<td>{orb.dim}</td>"
                f"<td>{'Yes' if orb.is_special else 'No'}</td>"
                f"<td>{'Yes' if orb.is_normal else 'No'}</td>"
                f"<td><code>{orb.component_group}</code></td>"
                f"<td>{outs or '-'}</td></tr>"
            )
        return (
            f"<div><strong>OrbitHasseDiagram({self.algebra})</strong> "
            f"({len(self._orbits)} orbits, "
            f"{self.graph.number_of_edges()} transitions)"
            "<table><thead><tr><th>Orbit</th><th>Dim</th><th>Special</th>"
            "<th>Normal</th><th>(A, C)</th><th>Covers</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>"
        )


def nilpotent_orbit_hasse_diagram(
    algebra: str | RootSpace,
    *,
    root_orbit: str | Sequence[int] | NilpotentOrbit | None = None,
    min_dim: int = 0,
) -> OrbitHasseDiagram:
    """Build an `OrbitHasseDiagram` for the nilpotent cone of `algebra`.

    Args:
        algebra (str | RootSpace): Classical or exceptional Lie algebra
            identifier.
        root_orbit (str | Sequence[int] | NilpotentOrbit | None, optional):
            Optional upper-bound nilpotent orbit restricting the diagram to
            `closure(root_orbit)`. Defaults to `None`.
        min_dim (int, optional): Minimum complex orbit dimension retained in
            the diagram. Defaults to `0`.

    Returns:
        OrbitHasseDiagram: Built nilpotent orbit closure Hasse diagram.
    """
    return OrbitHasseDiagram(
        algebra,
        root_orbit=root_orbit,
        min_dim=min_dim,
        auto_build=True,
    )
