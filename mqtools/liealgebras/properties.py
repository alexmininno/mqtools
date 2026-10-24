"""General Lie algebra classification, dimensions, and Dynkin conversions.

This module provides foundational algorithms for canonicalizing Lie algebra
names, evaluating adjoint dimensions and ranks, identifying algebras
matching given dimensions, and converting Dynkin labels between Bourbaki
and Slansky conventions.
"""

import contextlib
import math
import re
from typing import Any


__all__ = [
    "canonicalize_algebra",
    "dim_of",
    "dimension_of",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_lie_algebras_by_dimension",
    "get_slansky_permutation",
    "rank_of",
]


def canonicalize_algebra(algebra: str | Any) -> str:
    r"""Normalizes Lie algebra or physics group identifiers to Cartan strings.

    Accepts Cartan labels (case-insensitive, with optional underscores such as
    `"a2"` or `"e_6"`), physics group strings (`"SU(N)"`, `"SL(N)"`,
    `"U(1)"`, `"U(N)"`, `"SO(M)"`, `"USp(2N)"`, `"Sp(2N)"`), or a
    `RootSpace` instance. Semisimple and reductive direct sums separated by
    `"+"` or `"\\oplus"` are canonicalized component-wise.

    Args:
        algebra (str | Any): Algebra identifier string or `RootSpace` object.

    Returns:
        str: Canonical Cartan string (e.g., `"A2"`, `"C2"`, `"A2 + U1"`).

    Raises:
        ValueError: If a physics group specification has an invalid rank or
            parity.
    """
    if hasattr(algebra, "algebra_id"):
        return canonicalize_algebra(algebra.algebra_id)
    if not isinstance(algebra, str):
        raise ValueError(
            f"Expected algebra string or RootSpace, got {algebra!r}"
        )

    normalized = algebra.replace(r"\oplus", "+").replace("⊕", "+")
    if "+" in normalized:
        comps = [s.strip() for s in normalized.split("+") if s.strip()]
        res = []
        for c in comps:
            canon = canonicalize_algebra(c)
            if " + " in canon:
                res.extend([x.strip() for x in canon.split("+") if x.strip()])
            else:
                res.append(canon)
        return " + ".join(res)

    c = normalized.strip()
    if not c:
        raise ValueError("Empty algebra specification.")

    m_su = re.match(r"^(?:SU|SL)\s*\(\s*(\d+)\s*\)$", c, re.IGNORECASE)
    if m_su:
        n = int(m_su.group(1))
        if n < 1:
            raise ValueError(f"Invalid group rank in {algebra!r}.")
        if n == 1:
            return "U1"
        return f"A{n - 1}"

    m_u = re.match(r"^U\s*\(\s*(\d+)\s*\)$", c, re.IGNORECASE)
    if m_u:
        n = int(m_u.group(1))
        if n < 1:
            raise ValueError(f"Invalid group rank in {algebra!r}.")
        if n == 1:
            return "U1"
        return f"A{n - 1} + U1"

    m_so = re.match(r"^SO\s*\(\s*(\d+)\s*\)$", c, re.IGNORECASE)
    if m_so:
        m_val = int(m_so.group(1))
        if m_val < 2:
            raise ValueError(
                f"Orthogonal group {algebra!r} requires dimension >= 2."
            )
        if m_val == 2:
            return "U1"
        if m_val % 2 == 1:
            return canonicalize_algebra(f"B{(m_val - 1) // 2}")
        return canonicalize_algebra(f"D{m_val // 2}")

    m_sp = re.match(r"^(?:USp|Sp)\s*\(\s*(\d+)\s*\)$", c, re.IGNORECASE)
    if m_sp:
        m_val = int(m_sp.group(1))
        if m_val < 2 or m_val % 2 != 0:
            raise ValueError(
                f"Symplectic group {algebra!r} requires an even dimension 2N."
            )
        return canonicalize_algebra(f"C{m_val // 2}")

    m_cartan = re.match(r"^([A-Za-z])_?(\d+)$", c)
    if m_cartan:
        fam = m_cartan.group(1).upper()
        rk = int(m_cartan.group(2))
        if fam == "U" and rk == 1:
            return "U1"
        c = f"{fam}{rk}"

    if c in ["B1", "C1"]:
        return "A1"
    if c == "D1":
        return "U1"
    return c


def dim_of(algebra: str | Any) -> int:
    """Return the adjoint dimension of the specified Lie algebra.

    Args:
        algebra (str | Any): Lie algebra identifier, direct-sum string (e.g.
            `"A2 + U1"`), or sequence of component labels.

    Returns:
        int: Total dimension of the adjoint representation.

    Raises:
        ValueError: If `algebra` cannot be parsed as a recognized classical,
            exceptional, or abelian Lie algebra.
    """
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        return sum(dim_of(c) for c in algebra.split(" + "))

    if algebra == "U1":
        return 1
    fam = algebra[0]
    n = None
    with contextlib.suppress(ValueError):
        n = int(algebra[1:])
    if n is not None and n >= 1:
        if fam == "A":
            return n * (n + 2)
        if fam in ("B", "C"):
            return n * (2 * n + 1)
        if fam == "D" and n >= 2:
            return n * (2 * n - 1)
    if algebra == "G2":
        return 14
    if algebra == "F4":
        return 52
    if algebra == "E6":
        return 78
    if algebra == "E7":
        return 133
    if algebra == "E8":
        return 248
    raise ValueError(f"Unknown algebra: {algebra}")


def dimension_of(algebra: str | Any) -> int:
    """Return the adjoint dimension of a Lie algebra (alias for `dim_of`).

    Args:
        algebra (str | Any): Lie algebra identifier, direct-sum string, or
            sequence of component labels.

    Returns:
        int: Total dimension of the adjoint representation.
    """
    return dim_of(algebra)


def rank_of(algebra: str | Any) -> int:
    """Return the rank of a Lie algebra or direct sum of Lie algebras.

    Args:
        algebra (str | Any): Lie algebra identifier, direct-sum string, or
            sequence of component labels.

    Returns:
        int: Total rank of the Lie algebra.

    Raises:
        ValueError: If `algebra` is not a recognized Lie algebra identifier.
    """
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        return sum(rank_of(a) for a in algebra.split(" + "))

    if algebra == "U1":
        return 1
    if algebra in ["G2", "F4", "E6", "E7", "E8"]:
        return int(algebra[1])
    if len(algebra) >= 2 and algebra[0] in ("A", "B", "C", "D"):
        with contextlib.suppress(ValueError):
            rk = int(algebra[1:])
            if rk >= 1:
                return rk
    raise ValueError(f"Unknown algebra: {algebra}")


def dynkin_bourbaki_to_slansky(
    algebra: str | Any, highest_weight: tuple | list
) -> tuple:
    """Convert a tuple of Dynkin labels from Bourbaki to Slansky numbering.

    While identical for the classical algebras (`A_n`, `B_n`, `C_n`, `D_n`)
    and `F_4`, the function maps the specific permutations required for the
    exceptional algebras `E_6`, `E_7`, `E_8`, and `G_2`. Supports composite
    direct-sum algebras (`" + "`) with either flat or nested component weight
    tuples.

    Args:
        algebra (str | Any): Simple or composite Lie algebra identifier.
        highest_weight (tuple | list): Dynkin label tuple in Bourbaki ordering.

    Returns:
        tuple: Dynkin label tuple in Slansky ordering.
    """
    if isinstance(highest_weight, list):
        highest_weight = tuple(highest_weight)

    alg = canonicalize_algebra(algebra)
    if " + " in alg:
        comps = [c.strip() for c in alg.split("+") if c.strip()]
        if len(highest_weight) == len(comps) and all(
            isinstance(x, (tuple, list)) for x in highest_weight
        ):
            return tuple(
                dynkin_bourbaki_to_slansky(c, w)
                for c, w in zip(comps, highest_weight, strict=True)
            )
        out: list[int] = []
        offset = 0
        for c in comps:
            rk = rank_of(c)
            sub_w = highest_weight[offset : offset + rk]
            out.extend(dynkin_bourbaki_to_slansky(c, sub_w))
            offset += rk
        return tuple(out)

    if alg == "E6":
        # Bourbaki: 1-3-4-5-6 with 2 attached to 3
        # Slansky: 1-2-3-4-5 with 6 attached to 3
        # Map B -> S: B1->S1, B3->S2, B4->S3, B5->S4, B6->S5, B2->S6
        # So S = (B1, B3, B4, B5, B6, B2)
        return (
            highest_weight[0],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
            highest_weight[5],
            highest_weight[1],
        )
    elif alg == "E7":
        # Bourbaki: 1-3-4-5-6-7 with 2 attached to 3
        # Slansky: 1-2-3-4-5-6 with 7 attached to 3
        return (
            highest_weight[0],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
            highest_weight[5],
            highest_weight[6],
            highest_weight[1],
        )
    elif alg == "E8":
        # Bourbaki: 1-3-4-5-6-7-8 with 2 attached to 3
        # Slansky: 1-2-3-4-5-6-7 with 8 attached to 3
        return (
            highest_weight[0],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
            highest_weight[5],
            highest_weight[6],
            highest_weight[7],
            highest_weight[1],
        )
    elif alg == "G2":
        # Bourbaki: 1 is short, 2 is long
        # Slansky: 1 is long, 2 is short
        return (highest_weight[1], highest_weight[0])
    return highest_weight


def dynkin_slansky_to_bourbaki(
    algebra: str | Any, highest_weight: tuple | list
) -> tuple:
    """Convert a tuple of Dynkin labels from Slansky to Bourbaki numbering.

    Applies the inverse permutation to restore standard Bourbaki ordering.
    Supports composite direct-sum algebras (`" + "`) with either flat or nested
    component weight tuples.

    Args:
        algebra (str | Any): Simple or composite Lie algebra identifier.
        highest_weight (tuple | list): Dynkin label tuple in Slansky ordering.

    Returns:
        tuple: Dynkin label tuple in Bourbaki ordering.
    """
    if isinstance(highest_weight, list):
        highest_weight = tuple(highest_weight)

    alg = canonicalize_algebra(algebra)
    if " + " in alg:
        comps = [c.strip() for c in alg.split("+") if c.strip()]
        if len(highest_weight) == len(comps) and all(
            isinstance(x, (tuple, list)) for x in highest_weight
        ):
            return tuple(
                dynkin_slansky_to_bourbaki(c, w)
                for c, w in zip(comps, highest_weight, strict=True)
            )
        out: list[int] = []
        offset = 0
        for c in comps:
            rk = rank_of(c)
            sub_w = highest_weight[offset : offset + rk]
            out.extend(dynkin_slansky_to_bourbaki(c, sub_w))
            offset += rk
        return tuple(out)

    if alg == "E6":
        # Inverse of B -> S
        # B = (S1, S6, S2, S3, S4, S5)
        return (
            highest_weight[0],
            highest_weight[5],
            highest_weight[1],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
        )
    elif alg == "E7":
        return (
            highest_weight[0],
            highest_weight[6],
            highest_weight[1],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
            highest_weight[5],
        )
    elif alg == "E8":
        return (
            highest_weight[0],
            highest_weight[7],
            highest_weight[1],
            highest_weight[2],
            highest_weight[3],
            highest_weight[4],
            highest_weight[5],
            highest_weight[6],
        )
    elif alg == "G2":
        return (highest_weight[1], highest_weight[0])
    return highest_weight


def find_lie_algebras_by_dimension(
    target_dim: int,
    target_rank: int | None = None,
    include_u1: bool = False,
    allow_combinations: bool = True,
    max_rank: int | None = None,
    max_u1: int | None = None,
    max_factors: int | None = None,
) -> list[str]:
    """Identify Lie algebra combinations of dimension `target_dim`.

    Args:
        target_dim (int): Target total adjoint dimension.
        target_rank (int | None, optional): Optional exact constraint on the
            total rank. Defaults to None.
        include_u1 (bool, optional): Whether to include `u(1)`
            factors. Defaults to False.
        allow_combinations (bool, optional): If False, restricts results to
            single simple (or `u(1)`) Lie algebras. Defaults to True.
        max_rank (int | None, optional): Optional upper bound on the total
            rank. Defaults to None.
        max_u1 (int | None, optional): Optional upper bound on the number of
            `u(1)` factors when `include_u1=True`. Defaults to None.
        max_factors (int | None, optional): Optional upper bound on the total
            number of simple and `u(1)` summands. Defaults to None.

    Returns:
        list[str]: Formatted semisimple/reductive Lie algebra strings matching
        `target_dim` and the specified rank and factor constraints.
    """
    if target_dim <= 0:
        return []

    effective_max_rank = target_rank if target_rank is not None else max_rank
    if effective_max_rank is not None and effective_max_rank <= 0:
        return []
    if target_rank is not None and target_rank > target_dim:
        return []
    if (
        target_rank is not None
        and include_u1
        and (target_dim - target_rank) % 2 != 0
    ):
        return []

    non_abelian: list[str] = []
    for n in range(1, math.floor(math.sqrt(target_dim + 1)) + 1):
        if n * (n + 2) <= target_dim:
            non_abelian.append(f"A{n}")
    for n in range(2, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n + 1) <= target_dim:
            non_abelian.append(f"B{n}")
    for n in range(3, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n + 1) <= target_dim:
            non_abelian.append(f"C{n}")
    for n in range(2, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n - 1) <= target_dim:
            non_abelian.append(f"D{n}")
    for exc in ["G2", "F4", "E6", "E7", "E8"]:
        if dim_of(exc) <= target_dim:
            non_abelian.append(exc)

    if effective_max_rank is not None:
        non_abelian = [
            a for a in non_abelian if rank_of(a) <= effective_max_rank
        ]

    if not allow_combinations:
        valid_single = (["U1"] if include_u1 else []) + non_abelian
        return sorted(
            a
            for a in valid_single
            if dim_of(a) == target_dim
            and (target_rank is None or rank_of(a) == target_rank)
            and (max_rank is None or rank_of(a) <= max_rank)
            and (max_u1 is None or (1 if a == "U1" else 0) <= max_u1)
            and (max_factors is None or max_factors >= 1)
        )

    # Sort non-abelian algebras by descending dimension for early pruning
    non_abelian.sort(key=lambda a: (-dim_of(a), -rank_of(a), a))
    dims = [dim_of(a) for a in non_abelian]
    rks = [rank_of(a) for a in non_abelian]
    roots = [d - r for d, r in zip(dims, rks, strict=False)]

    max_u1_allowed = (
        0
        if not include_u1
        else (target_dim if max_u1 is None else min(target_dim, max_u1))
    )
    if max_u1_allowed < 0:
        return []

    target_roots = (
        target_dim - target_rank
        if (target_rank is not None and include_u1)
        else None
    )

    sols: list[tuple[list[int], int]] = []

    def _record_if_valid(
        current_dim_sum: int,
        current_rank_sum: int,
        current_factors: int,
        current_mults: list[int],
    ) -> None:
        """Validate and record a leaf configuration with analytic `U1` fill.

        Args:
            current_dim_sum (int): Accumulated non-abelian dimension sum.
            current_rank_sum (int): Accumulated non-abelian rank sum.
            current_factors (int): Accumulated non-abelian factor count.
            current_mults (list[int]): Assigned non-abelian multiplicities.
        """
        u1_mult = target_dim - current_dim_sum
        if u1_mult < 0 or u1_mult > max_u1_allowed:
            return
        total_rank = current_rank_sum + u1_mult
        if target_rank is not None and total_rank != target_rank:
            return
        if max_rank is not None and total_rank > max_rank:
            return
        if max_factors is not None and current_factors + u1_mult > max_factors:
            return
        full_mults = current_mults + [0] * (
            len(non_abelian) - len(current_mults)
        )
        sols.append((full_mults, u1_mult))

    def find_combinations(
        idx: int,
        current_dim_sum: int,
        current_rank_sum: int,
        current_roots_sum: int,
        current_factors: int,
        current_mults: list[int],
    ) -> None:
        """Recursively enumerate non-abelian multiplicities with pruning.

        Args:
            idx (int): Current index into `non_abelian`.
            current_dim_sum (int): Accumulated non-abelian dimension sum.
            current_rank_sum (int): Accumulated non-abelian rank sum.
            current_roots_sum (int): Accumulated root count `dim - rank`.
            current_factors (int): Accumulated non-abelian factor count.
            current_mults (list[int]): Multiplicity counts assigned to
                algebras up to `idx - 1`.
        """
        if (
            target_roots is not None and current_roots_sum == target_roots
        ) or current_dim_sum == target_dim:
            _record_if_valid(
                current_dim_sum,
                current_rank_sum,
                current_factors,
                current_mults,
            )
            return

        if idx >= len(non_abelian):
            _record_if_valid(
                current_dim_sum,
                current_rank_sum,
                current_factors,
                current_mults,
            )
            return

        dim = dims[idx]
        rk = rks[idx]
        rt = roots[idx]
        max_mult = (target_dim - current_dim_sum) // dim
        if effective_max_rank is not None:
            max_mult = min(
                max_mult, (effective_max_rank - current_rank_sum) // rk
            )
        if target_roots is not None:
            max_mult = min(max_mult, (target_roots - current_roots_sum) // rt)
        if max_factors is not None:
            max_mult = min(max_mult, max_factors - current_factors)

        for m in range(max_mult, -1, -1):
            find_combinations(
                idx + 1,
                current_dim_sum + m * dim,
                current_rank_sum + m * rk,
                current_roots_sum + m * rt,
                current_factors + m,
                current_mults + [m],
            )

    find_combinations(0, 0, 0, 0, 0, [])

    if not sols:
        return []
    configs = []
    for sol_mults, u1_mult in sols:
        config_list = []
        for a, count in zip(non_abelian, sol_mults, strict=False):
            if count:
                config_list.extend([a] * count)
        if u1_mult:
            config_list.extend(["U1"] * u1_mult)
        config_list.sort()
        configs.append(" + ".join(config_list))

    # Unique and sort by complexity
    configs = sorted(set(configs), key=lambda x: (len(x.split(" + ")), x))
    return configs


def get_slansky_permutation(comps: list | str | Any) -> list:
    """Return index permutation P mapping Slansky nodes to Bourbaki indices.

    `P[i]` is the Bourbaki index corresponding to the `i`-th Slansky node.
    Handles product algebras by shifting the indices of each component.

    Args:
        comps (list | str | Any): Simple or direct-sum algebra string,
            `RootSpace`, or ordered list of component algebra labels.

    Returns:
        list: Zero-based permutation indices mapping Slansky order to Bourbaki
        order.
    """
    if hasattr(comps, "algebra_id") or isinstance(comps, str):
        canon = canonicalize_algebra(comps)
        comps = [s.strip() for s in canon.split("+") if s.strip()]
    else:
        normalized_comps = []
        for c in comps:
            canon = canonicalize_algebra(c)
            normalized_comps.extend(
                [s.strip() for s in canon.split("+") if s.strip()]
            )
        comps = normalized_comps

    perm = []
    offset = 0
    for c in comps:
        if c == "U1":
            r = 1
            p_comp = [0]
        else:
            r = rank_of(c)
            p_comp = list(dynkin_bourbaki_to_slansky(c, tuple(range(r))))
        perm.extend([x + offset for x in p_comp])
        offset += r
    return perm
