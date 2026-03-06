import re
from typing import List


def sort_algebra_labels(labels: List[str]) -> List[str]:
    """
    Sorts algebra labels (A1, D4, E6^(1), etc.) based on standard priority:
    A, D, E, C, B, F, G.

    Sorting key:
    1. Algebra Priority (A=1, D=2, E=3, C=4, B=5, F=6, G=7)
    2. Finite before Affine (Finite=0, Affine=1)
    3. Label string (A1, A2...)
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
