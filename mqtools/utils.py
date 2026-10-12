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
