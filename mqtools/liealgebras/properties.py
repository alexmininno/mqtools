"""General Lie algebra classification, dimensions, and Dynkin conversions.

This module provides foundational algorithms for canonicalizing Lie algebra
names, evaluating adjoint dimensions and ranks, identifying algebras
matching given dimensions, and converting Dynkin labels between Bourbaki
and Slansky conventions.
"""

import contextlib
import math


__all__ = [
    "canonicalize_algebra",
    "dim_of",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_lie_algebras_by_dimension",
    "get_slansky_permutation",
    "rank_of",
]


def canonicalize_algebra(algebra: str) -> str:
    """Normalizes isomorphic Lie algebra aliases to canonical representations.

    Automatically handles product algebras by canonicalizing each component.
    """
    if " + " in algebra:
        comps = [s.strip() for s in algebra.split("+") if s.strip()]
        res = []
        for c in comps:
            canon = canonicalize_algebra(c)
            if " + " in canon:
                res.extend([x.strip() for x in canon.split("+")])
            else:
                res.append(canon)
        return " + ".join(res)

    c = algebra.strip()
    if c in ["B1", "C1"]:
        return "A1"
    if c == "D1":
        return "U1"
    if c == "B2":
        return "C2"
    if c == "D3":
        return "A3"
    return c


def dim_of(algebra: str) -> int:
    """Returns the adjoint dimension of the specified Lie algebra."""
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        return sum(dim_of(c) for c in algebra.split(" + "))

    if algebra == "U1":
        return 1
    fam = algebra[0]
    with contextlib.suppress(ValueError):
        n = int(algebra[1:])
    if fam == "A":
        return n * (n + 2)
    elif fam == "B" or fam == "C":
        return n * (2 * n + 1)
    elif fam == "D":
        return n * (2 * n - 1)
    elif algebra == "G2":
        return 14
    elif algebra == "F4":
        return 52
    elif algebra == "E6":
        return 78
    elif algebra == "E7":
        return 133
    elif algebra == "E8":
        return 248
    raise ValueError(f"Unknown algebra: {algebra}")


def rank_of(algebra: str) -> int:
    """Returns the rank of a Lie algebra or direct sum of Lie algebras."""
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        return sum(rank_of(a) for a in algebra.split(" + "))

    if algebra == "U1":
        return 1
    if algebra in ["G2", "F4", "E6", "E7", "E8"]:
        return int(algebra[1])
    return int(algebra[1:])


def dynkin_bourbaki_to_slansky(algebra: str, highest_weight: tuple) -> tuple:
    """Converts a tuple of Dynkin labels from Bourbaki to Slansky numbering.

    While identical for the classical algebras (A, B, C, D) and F4,
    the function correctly maps the specific permutations required for
    the exceptional algebras $E_6$, $E_7$, $E_8$, and $G_2$.
    """
    if isinstance(highest_weight, list):
        highest_weight = tuple(highest_weight)

    alg = canonicalize_algebra(algebra)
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


def dynkin_slansky_to_bourbaki(algebra: str, highest_weight: tuple) -> tuple:
    """Converts a tuple of Dynkin labels from Slansky to Bourbaki numbering.

    Applies the inverse permutation to restore standard Bourbaki ordering.
    """
    if isinstance(highest_weight, list):
        highest_weight = tuple(highest_weight)

    alg = canonicalize_algebra(algebra)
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
):
    r"""Identifies Lie algebra combinations of dimension `target_dim`.

    Args:
        target_dim (int): Target total adjoint dimension.
        target_rank (int | None, optional): Optional constraint on the total
            rank. Defaults to None.
        include_u1 (bool, optional): Whether to include $\mathfrak{u}(1)$
            factors. Defaults to False.

    Returns:
        list[str]: Formatted semisimple/reductive Lie algebra strings matching
            `target_dim` and `target_rank`.
    """
    valid_algebras = []
    if include_u1:
        valid_algebras.append("U1")
    for n in range(1, math.floor(math.sqrt(target_dim + 1)) + 1):
        if n * (n + 2) <= target_dim:
            valid_algebras.append(f"A{n}")
    for n in range(2, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n + 1) <= target_dim:
            valid_algebras.append(f"B{n}")
    for n in range(3, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n + 1) <= target_dim:
            valid_algebras.append(f"C{n}")
    for n in range(2, math.floor(math.sqrt(target_dim / 2) + 1) + 1):
        if n * (2 * n - 1) <= target_dim:
            valid_algebras.append(f"D{n}")
    for exc in ["G2", "F4", "E6", "E7", "E8"]:
        if dim_of(exc) <= target_dim:
            valid_algebras.append(exc)

    dims = [dim_of(a) for a in valid_algebras]
    rks = [rank_of(a) for a in valid_algebras]

    sols = []

    # Recursive backtracking to find combinations that exactly sum to target_dim
    def find_combinations(
        idx, current_dim_sum, current_rank_sum, current_mults
    ):
        if current_dim_sum == target_dim:
            if target_rank is None or current_rank_sum == target_rank:
                full_mults = current_mults + [0] * (
                    len(valid_algebras) - len(current_mults)
                )
                sols.append(full_mults)
            return

        if idx >= len(valid_algebras) or current_dim_sum > target_dim:
            return

        dim = dims[idx]
        rk = rks[idx]
        max_mult = (target_dim - current_dim_sum) // dim

        for m in range(max_mult + 1):
            find_combinations(
                idx + 1,
                current_dim_sum + m * dim,
                current_rank_sum + m * rk,
                current_mults + [m],
            )

    find_combinations(0, 0, 0, [])

    if not sols:
        return []
    configs = []
    for sol in sols:
        config_list = []
        for a, count in zip(valid_algebras, sol, strict=False):
            config_list.extend([a] * count)
        config_list.sort()
        configs.append(" + ".join(config_list))

    # Unique and sort by complexity
    configs = sorted(set(configs), key=lambda x: (len(x.split(" + ")), x))
    return configs


def get_slansky_permutation(comps: list) -> list:
    """Returns index permutation P mapping Slansky nodes to Bourbaki indices.

    `P[i]` is the Bourbaki index corresponding to the i-th Slansky node.
    Correctly handles product algebras by shifting the indices of each
    component.
    """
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
