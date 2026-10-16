r"""General utility routines for sorting and formatting algebra labels.

Provides canonical sorting functions for classical and exceptional Lie algebra
series according to standard classification precedence.
"""

import re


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
]

