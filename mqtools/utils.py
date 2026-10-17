r"""General utility routines for sorting and formatting algebra labels.

Provides canonical sorting functions for classical and exceptional Lie algebra
series according to standard classification precedence.
"""

import re
from collections.abc import Sequence
from typing import Any

import sympy as sp


def symbols(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any:
    r"""Constructs SymPy symbolic variables for grading and fugacities.

    Variables are instantiated with ``positive=True`` by default to match the
    positivity convention used for topological and flavor fugacities
    $z_i, x_i \in \mathbb{R}_{>0}$ across Hilbert series and Weyl character
    evaluations.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications (e.g. ``"z0:3"``), or a sequence of strings.
        positive (bool, optional): If True, assigns ``positive=True`` unless
            conflicting sign assumptions are specified in ``assumptions``. If
            False, omits the positivity constraint. Defaults to True.
        assumptions (Any): Keyword assumptions forwarded to ``sympy.symbols``.

    Returns:
        sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]: The instantiated
            SymPy symbol or collection of symbols.
    """
    eff_assumptions = dict(assumptions)
    if positive and not any(
        eff_assumptions.get(k) is True
        for k in ("negative", "nonpositive", "zero", "imaginary")
    ):
        eff_assumptions.setdefault("positive", True)
    return sp.symbols(names, **eff_assumptions)


def var(
    names: str | Sequence[str],
    positive: bool = True,
    **assumptions: Any,
) -> Any:
    r"""Constructs SymPy symbolic variables (alias for ``symbols``).

    Instantiates symbolic grading variables or fugacities with ``positive=True``
    by default without mutating the caller's global namespace.

    Args:
        names (str | Sequence[str]): Space- or comma-delimited symbol names,
            range specifications, or a sequence of strings.
        positive (bool, optional): If True, assigns ``positive=True`` to the
            generated symbols. Defaults to True.
        assumptions (Any): Keyword assumptions forwarded to ``sympy.symbols``.

    Returns:
        sp.Symbol | tuple[sp.Symbol, ...] | list[sp.Symbol]: The instantiated
            SymPy symbol or collection of symbols.
    """
    return symbols(names, positive=positive, **assumptions)


def sort_algebra_labels(labels: list[str]) -> list[str]:
    """Sorts algebra labels (e.g., A1, D4, E6^(1)) based on standard priority.

    The priority order is: A, D, E, C, B, F, G.

    Sorting key criteria:
        1. Algebra Priority (A=1, D=2, E=3, C=4, B=5, F=6, G=7)
        2. Finite before Affine (Finite=0, Affine=1)
        3. Lexicographical string sorting for labels (e.g., A1, A2...)

    Args:
        labels (List[str]): A list of algebra labels to sort.

    Returns:
        List[str]: The sorted list of algebra labels.
    """
    priority = {"A": 1, "D": 2, "E": 3, "C": 4, "B": 5, "F": 6, "G": 7}

    def get_key(label):
        match = re.search(r"^([A-G])", label)
        if match:
            alg = match.group(1)
            p = priority.get(alg, 8)
            is_affine = 1 if "^(1)" in label else 0
            return (p, is_affine, label)
        return (10, 0, label)

    return sorted(labels, key=get_key)


def dual_partition(partition: list[int]) -> list[int]:
    r"""Computes the transpose partition $\lambda^T$ of a partition $\lambda$.

    For a non-increasing partition $\lambda = [\lambda_1, \dots, \lambda_k]$
    with $\lambda_1 \ge \dots \ge \lambda_k > 0$, the dual partition
    $\lambda^T = [\lambda_1^T, \dots, \lambda_{\lambda_1}^T]$ has parts
    $\lambda_j^T = |\{i \mid \lambda_i \ge j\}|$ for $1 \le j \le \lambda_1$.

    Args:
        partition (list[int]): Input integer partition $\lambda$. Zero parts
            are ignored and non-zero parts are sorted in descending order
            before transposition.

    Returns:
        list[int]: The transpose partition $\lambda^T$ in non-increasing order.
    """
    p = sorted([x for x in partition if x > 0], reverse=True)
    if not p:
        return []
    return [sum(1 for x in p if x >= i) for i in range(1, p[0] + 1)]


__all__ = [
    "dual_partition",
    "sort_algebra_labels",
    "symbols",
    "var",
]

