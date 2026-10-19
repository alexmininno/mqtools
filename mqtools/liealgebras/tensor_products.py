"""Tensor products and representation sums for Lie algebras.

This module provides data structures and algorithms for formal direct sums
of representations (`RepSum`) and Clebsch-Gordan series decomposition
of tensor products (`decompose_product`) via Klimyk's formula.
"""

from typing import TYPE_CHECKING

import numpy as np

from .properties import dynkin_bourbaki_to_slansky, rank_of


if TYPE_CHECKING:
    from .representations import Representation


class RepSum(dict):
    """Formal sum of irreducible representations of a semi-simple Lie algebra.

    The `RepSum` class models a formal direct sum of irreducible
    representations, functioning as a dictionary mapping each highest weight
    tuple to its integer multiplicity. Standard algebraic operations
    including scalar multiplication, addition, and subtraction are supported.
    """

    def __init__(self, root_space=None, *args, **kwargs):
        """Initializes the formal representation sum over a root space.

        Args:
            root_space (RootSpace | str | dict | None): Root space instance,
                algebra string, or mapping dictionary ``{weight: mult}``.
            *args: Positional arguments forwarded to `dict.__init__`.
            **kwargs: Keyword arguments forwarded to `dict.__init__`.
        """
        if isinstance(root_space, dict):
            super().__init__(root_space, *args, **kwargs)
            self.root_space = None
        else:
            super().__init__(*args, **kwargs)
            if isinstance(root_space, str):
                from .root_space import RootSpace

                self.root_space = RootSpace(root_space)
            else:
                self.root_space = root_space

    def __add__(self, other):
        """Add two representation sums sharing the same root space."""
        if not isinstance(other, RepSum):
            raise TypeError("Can only add RepSum to RepSum.")
        if self.root_space.algebra != other.root_space.algebra:
            raise ValueError("Root spaces must match.")
        res = RepSum(self.root_space)
        for w, m in self.items():
            res[w] = m
        for w, m in other.items():
            res[w] = res.get(w, 0) + m
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __sub__(self, other):
        """Subtract one representation sum from another."""
        if not isinstance(other, RepSum):
            raise TypeError("Can only subtract RepSum from RepSum.")
        if self.root_space.algebra != other.root_space.algebra:
            raise ValueError("Root spaces must match.")
        res = RepSum(self.root_space)
        for w, m in self.items():
            res[w] = m
        for w, m in other.items():
            res[w] = res.get(w, 0) - m
        for w in list(res.keys()):
            if res[w] == 0:
                del res[w]
        return res

    def __rmul__(self, scalar):
        """Scale representation multiplicities by an integer scalar."""
        if not isinstance(scalar, int):
            raise TypeError("Scalar multiplication must be an integer.")
        res = RepSum(self.root_space)
        for w, m in self.items():
            res[w] = m * scalar
        return res

    def __mul__(self, scalar):
        """Scale representation multiplicities by an integer scalar."""
        return self.__rmul__(scalar)

    def __str__(self):
        """Return LaTeX string representation of the direct sum."""
        terms = []
        for w, m in sorted(self.items(), key=lambda x: (-sum(x[0]), x[0])):
            w_str = f"[{', '.join(map(str, w))}]"
            if m == 1:
                terms.append(w_str)
            else:
                terms.append(f"{m} \\times {w_str}")
        if not terms:
            return "$0$"
        return "$" + " \\oplus ".join(terms) + "$"

    def __repr__(self):
        """Return LaTeX string representation of the direct sum."""
        return self.__str__()


def _repsum_to_slansky(irrep_sum: RepSum) -> RepSum:
    """Maps keys of a RepSum from Bourbaki to Slansky convention.

    Args:
        irrep_sum (RepSum): Formal direct sum of irreducible representations
            keyed by Bourbaki Dynkin labels.

    Returns:
        RepSum: Formal direct sum with keys converted to Slansky ordering.
    """
    rs = irrep_sum.root_space
    comps = [s.strip() for s in rs.algebra.split("+") if s.strip()]
    ranks = [1 if comp == "U1" else rank_of(comp) for comp in comps]

    new_res = RepSum(rs)
    for w, m in irrep_sum.items():
        chunked_w = []
        curr = 0
        for comp, r in zip(comps, ranks, strict=False):
            chunk = w[curr : curr + r]
            if comp != "U1":
                chunk = dynkin_bourbaki_to_slansky(comp, chunk)
            chunked_w.extend(chunk)
            curr += r
        new_res[tuple(chunked_w)] = m
    return new_res


def decompose_product(
    irrep1: "Representation", irrep2: "Representation", slansky: bool = False
) -> RepSum:
    """Computes Clebsch--Gordan decomposition via Klimyk's formula.

    Shifts the full weight system of the first representation by the Weyl vector
    and the highest weight of the second representation.
    The algorithm reflects each resulting weight into the dominant Weyl chamber,
    tracking the parity of the number of reflections to adjust the multiplicity.

    Args:
        irrep1 (Representation): First irreducible representation factor.
        irrep2 (Representation): Second irreducible representation factor.
        slansky (bool): If True, converts the resulting `RepSum` keys to the
            Slansky convention.

    Returns:
        RepSum: Direct sum decomposition of the tensor product.
    """
    if irrep1.root_space.algebra != irrep2.root_space.algebra:
        raise ValueError("Representations must belong to the same root space.")

    rs = irrep1.root_space
    system1 = irrep1.generate_full_weight_system()
    hw2 = np.array(irrep2.highest_weight)
    rho = np.ones(rs.rank, dtype=int)

    result = RepSum(rs)

    for w, m in system1:
        xi = np.array(w) + hw2 + rho

        curr = tuple(xi)
        num_refl = 0

        while not all(x >= 0 for x in curr):
            for i in range(rs.rank):
                if curr[i] < 0:
                    curr = rs.weyl_reflect(curr, i)
                    num_refl += 1
                    break

        if any(x == 0 for x in curr):
            continue

        dom_weight = tuple(x - 1 for x in curr)

        contribution = m * ((-1) ** num_refl)
        result[dom_weight] = result.get(dom_weight, 0) + contribution

    for w in list(result.keys()):
        if result[w] == 0:
            del result[w]

    if slansky:
        result = _repsum_to_slansky(result)

    return result


__all__ = [
    "RepSum",
    "_repsum_to_slansky",
    "decompose_product",
]
