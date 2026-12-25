"""Root systems, Cartan matrices, Weyl reflections, and weight orbits.

This module provides the core algebraic groundwork for semi-simple Lie algebras,
encapsulating their root systems, metric tensors, Weyl group actions, and orbit
generation.
"""

import collections
import numbers
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import sympy as sp

from .properties import (
    canonicalize_algebra,
    coxeter_number,
    dim_of,
    dual_coxeter_number,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    get_slansky_permutation,
    kac_marks,
    valid_affine_twists,
)


__all__ = [
    "RootSpace",
    "dim_orbit",
    "lowest_orbit",
    "orbit",
    "parse_algebra",
]


def _require_int(value: Any, name: str) -> int:
    """Validate that `value` is a true integer (rejecting `bool` and `float`).

    Args:
        value (Any): Candidate integer value.
        name (str): Parameter name for error diagnostics.

    Returns:
        int: Coerced Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or non-integral object.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}: {value!r}."
        )
    return int(value)


def _extract_bound_weight_info(
    weight: Any,
) -> tuple[str | None, bool | None, tuple[int, ...] | None]:
    """Extract `(algebra, slansky, coords)` when `weight` is a bound rep/weight.

    Args:
        weight (Any): Candidate weight or representation object.

    Returns:
        tuple[str | None, bool | None, tuple[int, ...] | None]: Bound algebra,
        Slansky flag, and coordinate tuple if `weight` is a `Representation` or
        bound `HighestWeight`, else `(None, None, None)`.
    """
    if hasattr(weight, "root_space") and hasattr(weight, "highest_weight"):
        rs_w = weight.root_space
        if isinstance(rs_w, RootSpace):
            return (
                rs_w.algebra,
                rs_w.slansky,
                tuple(int(x) for x in weight.highest_weight),
            )
    if isinstance(weight, tuple) and getattr(weight, "algebra", ""):
        return (
            str(weight.algebra),
            bool(getattr(weight, "_slansky", False)),
            tuple(int(x) for x in weight),
        )
    return None, None, None


def _coerce_root_space(
    rs_or_str: "RootSpace | str", slansky: bool | None = None
) -> "RootSpace":
    """Coerces an algebra string or RootSpace instance into a RootSpace.

    Args:
        rs_or_str (RootSpace | str): Algebra specification string or
            `RootSpace` instance.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits `rs_or_str.slansky` if `rs_or_str` is a
            `RootSpace`, else defaults to `False`. Defaults to None.

    Returns:
        RootSpace: Coerced `RootSpace` instance.
    """
    if isinstance(rs_or_str, RootSpace):
        if slansky is None or bool(slansky) == rs_or_str.slansky:
            return rs_or_str
        return RootSpace(rs_or_str.algebra, slansky=bool(slansky))
    return RootSpace(
        rs_or_str, slansky=bool(slansky) if slansky is not None else False
    )


class RootSpace:
    """Provides algebraic structure of semi-simple Lie algebras.

    Encapsulates their Cartan matrix, simple roots, positive roots, and
    Weyl reflections.
    """

    def __init__(
        self, algebra: "RootSpace | str", slansky: bool | None = None
    ) -> None:
        """Initializes the root space of a semi-simple Lie algebra.

        Constructs its Cartan matrix natively using Bourbaki conventions.
        Supports product algebras separated by ' + ' (e.g. 'A2 + U1').

        Args:
            algebra (RootSpace | str): Simple or direct-sum Lie algebra
                identifier (e.g., `"A2"`, `"E6"`, `"A2 + U1"`) or
                existing `RootSpace`.
            slansky (bool | None, optional): Numbering convention override.
                When `None`, inherits `algebra.slansky` if `algebra` is a
                `RootSpace`, else defaults to `False`. Defaults to None.

        Raises:
            ValueError: If `algebra` has an unsupported Lie family or rank.
        """
        if isinstance(algebra, RootSpace):
            self.algebra = algebra.algebra
            self.algebra_id = self.algebra
            self.slansky = algebra.slansky if slansky is None else bool(slansky)
        else:
            self.algebra = canonicalize_algebra(algebra)
            self.algebra_id = self.algebra
            self.slansky = bool(slansky) if slansky is not None else False

        if " + " in self.algebra:
            components = self.algebra.split(" + ")
            sub_spaces = [
                RootSpace(comp, slansky=self.slansky) for comp in components
            ]
            self.rank = sum(s.rank for s in sub_spaces)
            self.cartan_matrix = np.zeros((self.rank, self.rank), dtype=int)
            idx = 0
            for s in sub_spaces:
                r = s.rank
                if r > 0:
                    self.cartan_matrix[idx : idx + r, idx : idx + r] = (
                        s.cartan_matrix
                    )
                    idx += r
        else:
            fam = self.algebra[0]

            if self.algebra == "A0":
                self.rank = 0
                self.cartan_matrix = np.zeros((0, 0), dtype=int)
            elif self.algebra == "U1":
                self.rank = 1
                self.cartan_matrix = np.array([[0]], dtype=int)
            elif self.algebra == "D2":
                self.rank = 2
                self.cartan_matrix = np.array([[2, 0], [0, 2]], dtype=int)
            else:
                self.rank = int(self.algebra[1:])
                n = self.rank
                cartan = np.zeros((n, n), dtype=int)
                np.fill_diagonal(cartan, 2)

                if fam == "A" and n >= 1:
                    for i in range(n - 1):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                elif fam == "B" and n >= 2:
                    for i in range(n - 2):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                    cartan[n - 2, n - 1] = -2  # Node n-1 is long
                    cartan[n - 1, n - 2] = -1  # Node n is short
                elif fam == "C" and n >= 2:
                    for i in range(n - 2):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                    cartan[n - 2, n - 1] = -1  # Node n-1 is short
                    cartan[n - 1, n - 2] = -2  # Node n is long
                elif fam == "D" and n >= 3:
                    cartan = np.zeros((n, n), dtype=int)
                    np.fill_diagonal(cartan, 2)
                    for i in range(n - 2):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                    # Node n-2 (index n-3) connects to n-1 (index n-2) and
                    # n (index n-1)
                    cartan[n - 3, n - 2] = -1
                    cartan[n - 2, n - 3] = -1
                    cartan[n - 3, n - 1] = -1
                    cartan[n - 1, n - 3] = -1
                elif fam == "E" and n in (6, 7, 8):
                    # E6, E7, E8
                    # 1 - 3 - 4 - 5 - 6 (- 7 - 8)
                    #         |
                    #         2
                    edges = [(0, 2), (2, 3), (3, 4), (1, 3)]
                    if n >= 6:
                        edges.append((4, 5))
                    if n >= 7:
                        edges.append((5, 6))
                    if n >= 8:
                        edges.append((6, 7))
                    for u, v in edges:
                        cartan[u, v] = -1
                        cartan[v, u] = -1
                elif self.algebra == "F4":
                    # 1 - 2 => 3 - 4 (1,2 long, 3,4 short)
                    cartan = np.array(
                        [
                            [2, -1, 0, 0],
                            [-1, 2, -2, 0],
                            [0, -1, 2, -1],
                            [0, 0, -1, 2],
                        ],
                        dtype=int,
                    )
                elif self.algebra == "G2":
                    # 1 => 2 (1 short, 2 long)
                    cartan = np.array([[2, -1], [-3, 2]], dtype=int)
                else:
                    raise ValueError(
                        "Unknown simple Lie algebra identifier: "
                        f"{self.algebra!r}."
                    )

                if self.slansky:
                    perm = dynkin_bourbaki_to_slansky(
                        self.algebra, tuple(range(self.rank))
                    )
                    cartan = cartan[np.ix_(perm, perm)]

                self.cartan_matrix = cartan

        # Special handling for rank-0 and U1 factors (singular Cartan matrix)
        if self.rank == 0:
            self.cartan_matrix_inv = np.zeros((0, 0), dtype=float)
        else:
            try:
                self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
            except np.linalg.LinAlgError:
                self.cartan_matrix_inv = np.linalg.pinv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None
        self.D_int = self._compute_diagonal_metric()

    def _compute_diagonal_metric(self) -> np.ndarray:
        """Evaluates diagonal scaling matrix `D` for symmetrized metric `G`.

        Maps `G = A^(-1) D` independently on each connected simple component so
        short roots satisfy `(alpha_short, alpha_short) = 2` on every ideal.

        Returns:
            np.ndarray: Integer diagonal entries of the symmetrizing matrix
                `D`.
        """
        n = self.rank
        cartan = self.cartan_matrix
        if n == 0:
            return np.array([], dtype=int)
        d_int = np.ones(n, dtype=int)
        unvisited = set(range(n))
        while unvisited:
            start = min(unvisited)
            unvisited.remove(start)
            comp_nodes = [start]
            d_comp: dict[int, Fraction] = {start: Fraction(1, 1)}
            queue = [start]
            while queue:
                i = queue.pop(0)
                for j in range(n):
                    if cartan[i, j] != 0 and j in unvisited:
                        d_comp[j] = d_comp[i] * Fraction(
                            int(cartan[j, i]), int(cartan[i, j])
                        )
                        unvisited.remove(j)
                        comp_nodes.append(j)
                        queue.append(j)
            comp_lcm = int(
                np.lcm.reduce([d_comp[idx].denominator for idx in comp_nodes])
            )
            for idx in comp_nodes:
                d_int[idx] = int(d_comp[idx] * comp_lcm)
        return d_int

    def get_positive_roots_simple(self) -> list[tuple[int, ...]]:
        """Constructs positive roots expressed in the basis of simple roots.

        Iteratively adds simple roots and verifies containment within the root
        system.

        Returns:
            list[tuple[int, ...]]: Positive root vectors in the simple root
                (`alpha`) basis.
        """
        if self._positive_roots_simple is not None:
            return self._positive_roots_simple

        positive_roots = set()
        for i in range(self.rank):
            if self.cartan_matrix[i, i] != 0:
                root = tuple(1 if j == i else 0 for j in range(self.rank))
                positive_roots.add(root)

        queue = collections.deque(positive_roots)

        while queue:
            r = queue.popleft()
            for i in range(self.rank):
                c_dot_a_col_i = sum(
                    r[j] * self.cartan_matrix[j, i] for j in range(self.rank)
                )
                new_r = list(r)
                new_r[i] -= c_dot_a_col_i

                if all(x >= 0 for x in new_r) and any(x > 0 for x in new_r):
                    rtup = tuple(new_r)
                    if rtup not in positive_roots:
                        positive_roots.add(rtup)
                        queue.append(rtup)

        self._positive_roots_simple = list(positive_roots)
        return self._positive_roots_simple

    def get_positive_roots_dynkin(self) -> list[tuple[int, ...]]:
        """Constructs positive roots expressed in Dynkin labels.

        Computes labels via the inner product with the simple coroots.

        Returns:
            list[tuple[int, ...]]: Positive root vectors in the Dynkin
                (`omega`) basis.
        """
        if self._positive_roots_dynkin is not None:
            return self._positive_roots_dynkin

        roots_simple = self.get_positive_roots_simple()
        roots_dynkin = []
        for r in roots_simple:
            # Dynkin label is evaluated on simple coroots
            dynkin = tuple(
                int(
                    sum(
                        r[j] * self.cartan_matrix[j, i]
                        for j in range(self.rank)
                    )
                )
                for i in range(self.rank)
            )
            if any(x != 0 for x in dynkin):
                roots_dynkin.append(dynkin)

        self._positive_roots_dynkin = roots_dynkin
        return self._positive_roots_dynkin

    def weyl_reflect(
        self,
        weight: tuple[int, ...] | list[int],
        i: int,
        slansky: bool | None = None,
    ) -> tuple[int, ...]:
        """Applies the `i`-th simple Weyl reflection to a Dynkin weight.

        Reflection corresponds to the `i`-th simple root.

        Args:
            weight (tuple[int, ...] | list[int]): Weight vector in Dynkin
                labels.
            i (int): Zero-indexed simple root index `0 <= i < rank`.
            slansky (bool | None, optional): Convention for `weight`, root
                index `i`, and returned tuple. When `None`, inherits
                `self.slansky`. Defaults to None.

        Returns:
            tuple[int, ...]: Reflected weight vector `w - w_i A_{i,*}`
                in Dynkin labels.

        Raises:
            TypeError: If `i` is not an integer.
            ValueError: If `i` is out of `[0, rank)` or `weight` has the wrong
                length.
        """
        i = _require_int(i, "i")
        w_alg, w_sl, w_coords = _extract_bound_weight_info(weight)
        if w_alg is not None and w_alg != self.algebra:
            raise ValueError(
                f"Weight algebra {w_alg!r} does not match {self.algebra!r}."
            )
        use_slansky = self.slansky if slansky is None else bool(slansky)
        if w_coords is not None:
            if w_sl != use_slansky and self.algebra not in ("U1", "A0"):
                weight = (
                    dynkin_bourbaki_to_slansky(self.algebra, w_coords)
                    if use_slansky
                    else dynkin_slansky_to_bourbaki(self.algebra, w_coords)
                )
            else:
                weight = w_coords
        if not (0 <= i < self.rank):
            raise ValueError(
                f"Simple root index i={i} out of range for rank {self.rank} "
                f"({self.algebra!r})."
            )
        if len(weight) != self.rank:
            raise ValueError(
                f"Expected {self.rank} Dynkin labels for {self.algebra!r}, "
                f"got {len(weight)}: {weight!r}."
            )

        i_eff = i
        if use_slansky != self.slansky:
            perm = get_slansky_permutation(self.algebra)
            if use_slansky:
                weight = dynkin_slansky_to_bourbaki(self.algebra, weight)
                i_eff = perm[i]
            else:
                weight = dynkin_bourbaki_to_slansky(self.algebra, weight)
                i_eff = perm.index(i)

        w = np.array(weight)
        res = w - w[i_eff] * self.cartan_matrix[i_eff]
        res_tup = tuple(res.tolist())

        if use_slansky != self.slansky:
            if use_slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.algebra, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.algebra, res_tup)
        return res_tup

    def dominant_weight_system(
        self,
        highest_weight: tuple[int, ...] | list[int],
        slansky: bool | None = None,
    ) -> list[tuple[int, ...]]:
        """Constructs system of dominant weights bounded by a highest weight.

        Iteratively subtracts positive roots.

        Args:
            highest_weight (tuple[int, ...] | list[int]): Dominant highest
                weight in Dynkin labels.
            slansky (bool | None, optional): Convention for input and output
                weights. When `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            list[tuple[int, ...]]: Dominant weights in the weight system of
                `highest_weight`.

        Raises:
            ValueError: If `highest_weight` has a mismatched bound algebra or
                invalid Dynkin coordinates.
        """
        w_alg, w_sl, w_coords = _extract_bound_weight_info(highest_weight)
        if w_alg is not None and w_alg != self.algebra:
            raise ValueError(
                f"Weight algebra {w_alg!r} does not match {self.algebra!r}."
            )
        use_slansky = self.slansky if slansky is None else bool(slansky)
        if w_coords is not None:
            if w_sl != use_slansky and self.algebra not in ("U1", "A0"):
                highest_weight = (
                    dynkin_bourbaki_to_slansky(self.algebra, w_coords)
                    if use_slansky
                    else dynkin_slansky_to_bourbaki(self.algebra, w_coords)
                )
            else:
                highest_weight = w_coords
        if use_slansky != self.slansky:
            if use_slansky:
                highest_weight = dynkin_slansky_to_bourbaki(
                    self.algebra, highest_weight
                )
            else:
                highest_weight = dynkin_bourbaki_to_slansky(
                    self.algebra, highest_weight
                )
        pos_roots_d = self.get_positive_roots_dynkin()
        dominant_weights = {tuple(highest_weight)}
        queue = collections.deque([tuple(highest_weight)])

        while queue:
            w = queue.popleft()
            for r in pos_roots_d:
                new_w = tuple(w[i] - r[i] for i in range(self.rank))
                if (
                    all(
                        new_w[i] >= 0
                        for i in range(self.rank)
                        if self.cartan_matrix[i, i] > 0
                    )
                    and new_w not in dominant_weights
                ):
                    dominant_weights.add(new_w)
                    queue.append(new_w)
        res = list(dominant_weights)
        if use_slansky != self.slansky:
            if use_slansky:
                res = [dynkin_bourbaki_to_slansky(self.algebra, w) for w in res]
            else:
                res = [dynkin_slansky_to_bourbaki(self.algebra, w) for w in res]
        return res

    def get_orthogonal_simple_roots(self) -> sp.Matrix:
        """Constructs matrix of simple roots in an orthogonal basis.

        Returns:
            sp.Matrix: Matrix whose rows are the simple roots (or 1D `U(1)`
            Euclidean generators) in an orthogonal Euclidean basis, assembled
            as a block-diagonal direct sum on composite Lie algebras.

        Raises:
            NotImplementedError: If the orthogonal basis is not implemented
                for the algebra.
        """
        if self.algebra == "A0":
            return sp.zeros(0, 0)
        if self.algebra == "U1":
            return sp.Matrix([[1]])
        if " + " in self.algebra:
            sub_mats = [
                RootSpace(
                    comp, slansky=self.slansky
                ).get_orthogonal_simple_roots()
                for comp in self.algebra.split(" + ")
                if comp != "A0"
            ]
            if not sub_mats:
                return sp.zeros(0, 0)
            return sp.diag(*sub_mats)

        n = self.rank
        alg = self.algebra[0]

        if alg == "A":
            roots = sp.zeros(n, n + 1)
            for i in range(n):
                roots[i, i] = 1
                roots[i, i + 1] = -1
            return roots
        elif alg == "B":
            roots = sp.zeros(n, n)
            for i in range(n - 1):
                roots[i, i] = 1
                roots[i, i + 1] = -1
            roots[n - 1, n - 1] = 1
            return roots
        elif alg == "C":
            roots = sp.zeros(n, n)
            for i in range(n - 1):
                roots[i, i] = 1
                roots[i, i + 1] = -1
            roots[n - 1, n - 1] = 2
            return roots
        elif self.algebra == "G2":
            roots = sp.Matrix([[1, -1, 0], [-2, 1, 1]])
        elif alg == "D":
            roots = sp.zeros(n, n)
            for i in range(n - 1):
                roots[i, i] = 1
                roots[i, i + 1] = -1
            roots[n - 1, n - 2] = 1
            roots[n - 1, n - 1] = 1
            return roots
        elif self.algebra == "F4":
            roots = sp.Matrix(
                [
                    [1, -1, 0, 0],
                    [0, 1, -1, 0],
                    [0, 0, 1, 0],
                    [
                        -sp.Rational(1, 2),
                        -sp.Rational(1, 2),
                        -sp.Rational(1, 2),
                        -sp.Rational(1, 2),
                    ],
                ]
            )
        elif alg == "E" and n in (6, 7, 8):
            roots = sp.zeros(n, n)
            for i in range(n - 1):
                roots[0, i] = -sp.Rational(1, 2)
            roots[0, 0] = sp.Rational(1, 2)

            if n == 6:
                roots[0, 5] = sp.sqrt(3) / 2
            elif n == 7:
                roots[0, 6] = sp.sqrt(2) / 2
            elif n == 8:
                roots[0, 7] = sp.Rational(1, 2)

            roots[1, 0] = 1
            roots[1, 1] = 1

            for i in range(3, n + 1):
                roots[i - 1, i - 2] = 1
                roots[i - 1, i - 3] = -1
        else:
            raise NotImplementedError(
                f"Orthogonal basis for {self.algebra} not implemented."
            )

        if self.slansky:
            perm = dynkin_bourbaki_to_slansky(
                self.algebra, tuple(range(self.rank))
            )
            roots = sp.Matrix([roots.row(i) for i in perm])
        return roots

    def to_alpha_basis(self, weight, slansky: bool | None = None):
        """Converts a weight from Dynkin basis to alpha-basis.

        Converts Omega-basis into a linear combination of simple roots.

        Args:
            weight (tuple): The weight in Dynkin labels.
            slansky (bool | None, optional): Whether the input weight and
                output basis use Slansky numbering. When `None`, inherits
                `self.slansky`. Defaults to None.

        Returns:
            tuple: The weight coordinates in the alpha-basis.

        Raises:
            ValueError: If `weight` has a mismatched bound algebra or invalid
                length.
        """
        w_alg, w_sl, w_coords = _extract_bound_weight_info(weight)
        if w_alg is not None and w_alg != self.algebra:
            raise ValueError(
                f"Weight algebra {w_alg!r} does not match {self.algebra!r}."
            )
        use_slansky = self.slansky if slansky is None else bool(slansky)
        if w_coords is not None:
            if w_sl != use_slansky and self.algebra not in ("U1", "A0"):
                weight = (
                    dynkin_bourbaki_to_slansky(self.algebra, w_coords)
                    if use_slansky
                    else dynkin_slansky_to_bourbaki(self.algebra, w_coords)
                )
            else:
                weight = w_coords
        if use_slansky != self.slansky:
            if use_slansky:
                weight = dynkin_slansky_to_bourbaki(self.algebra, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.algebra, weight)

        w = np.array(weight)
        res = np.dot(w, self.cartan_matrix_inv)
        res_tup = tuple(res.tolist())

        if use_slansky != self.slansky:
            if use_slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.algebra, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.algebra, res_tup)
        return res_tup

    def to_omega_basis(self, root, slansky: bool | None = None):
        """Converts a root from alpha-basis into Dynkin basis (Omega-basis).

        Args:
            root (tuple): The root in alpha-basis coordinates.
            slansky (bool | None, optional): Whether the input root and output
                labels use Slansky numbering. When `None`, inherits
                `self.slansky`. Defaults to None.

        Returns:
            tuple: The root coordinates in the Dynkin basis (Omega-basis).
        """
        use_slansky = self.slansky if slansky is None else bool(slansky)
        if use_slansky != self.slansky:
            if use_slansky:
                root = dynkin_slansky_to_bourbaki(self.algebra, root)
            else:
                root = dynkin_bourbaki_to_slansky(self.algebra, root)

        r = np.array(root)
        res = np.dot(r, self.cartan_matrix)
        res_tup = tuple(res.tolist())

        if use_slansky != self.slansky:
            if use_slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.algebra, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.algebra, res_tup)
        return res_tup

    def get_omega_matrix(self) -> sp.Matrix:
        """Computes the Omega matrix for the root space.

        Maps weights from the Dynkin basis to the orthogonal basis.

        Returns:
            sp.Matrix: Fundamental weight matrix `Omega` mapping Dynkin
                labels to orthogonal coordinates.
        """
        roots = self.get_orthogonal_simple_roots()
        n = self.rank
        if n == 0:
            return sp.zeros(0, 0)
        coroots = sp.zeros(roots.rows, roots.cols)
        for i in range(n):
            row = roots.row(i)
            norm_sq = sum(x**2 for x in row)
            factor = 2 if self.cartan_matrix[i, i] != 0 else 1
            coroots[i, :] = factor * row / norm_sq
        return coroots.pinv().T

    def get_orthogonal_positive_roots(self) -> list[tuple[sp.Expr, ...]]:
        """Returns positive roots evaluated in the orthogonal basis.

        Returns:
            list[tuple[sp.Expr, ...]]: Positive root vectors evaluated in the
                orthogonal basis.
        """
        pos_simple = self.get_positive_roots_simple()
        if not pos_simple:
            return []
        simple_ort = self.get_orthogonal_simple_roots()
        roots_ort = []
        for r in pos_simple:
            c = sp.Matrix(r).T
            root = c * simple_ort
            roots_ort.append(tuple(root.tolist()[0]))
        return roots_ort

    @property
    def dim(self) -> int:
        """Returns the adjoint dimension of the Lie algebra.

        Returns:
            int: Adjoint dimension of the Lie algebra.
        """
        return dim_of(self.algebra)

    @property
    def dimension(self) -> int:
        """Alias for `dim` returning the adjoint dimension of the algebra.

        Returns:
            int: Adjoint dimension of the Lie algebra.
        """
        return self.dim

    @property
    def positive_roots(self) -> list[tuple[int, ...]]:
        """Returns positive roots expressed in Dynkin labels.

        Returns:
            list[tuple[int, ...]]: Positive root vectors in Dynkin labels.
        """
        return self.get_positive_roots_dynkin()

    @property
    def simple_roots(self) -> list[tuple[int, ...]]:
        """Returns simple roots expressed in Dynkin labels (rows of Cartan).

        Returns:
            list[tuple[int, ...]]: Simple root vectors in Dynkin labels.
        """
        return [
            tuple(int(x) for x in self.cartan_matrix[i])
            for i in range(self.rank)
        ]

    @property
    def omega_matrix(self) -> sp.Matrix:
        """Returns the Omega matrix mapping Dynkin to orthogonal basis.

        Returns:
            sp.Matrix: Fundamental weight matrix `Omega`.
        """
        return self.get_omega_matrix()

    @property
    def orthogonal_simple_roots(self) -> sp.Matrix:
        """Returns simple roots in the Euclidean orthogonal basis.

        Returns:
            sp.Matrix: Matrix whose rows are the simple roots in the Euclidean
                orthogonal basis.
        """
        return self.get_orthogonal_simple_roots()

    @property
    def orthogonal_positive_roots(self) -> list[tuple[sp.Expr, ...]]:
        """Returns positive roots evaluated in the orthogonal basis.

        Returns:
            list[tuple[sp.Expr, ...]]: Positive root vectors in the orthogonal
                basis.
        """
        return self.get_orthogonal_positive_roots()

    def irrep(
        self,
        spec: tuple[int, ...] | list[int] | str | int,
        slansky: bool | None = None,
    ):
        """Instantiate an irreducible `Representation` on this root space.

        Args:
            spec (tuple[int, ...] | list[int] | str | int): Highest weight
                Dynkin tuple, dimensional label (e.g. `"27"`, `"8_s"`), or
                alias (`"fund"`, `"adj"`, `"trivial"`).
            slansky (bool | None, optional): Numbering convention for `spec`.
                If `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            Representation: Instantiated `Representation` bound to `self`.
        """
        from .representations import Representation

        use_slansky = self.slansky if slansky is None else slansky
        return Representation(self, spec, slansky=use_slansky)

    def representation(
        self,
        spec: tuple[int, ...] | list[int] | str | int,
        slansky: bool | None = None,
    ):
        """Alias for `irrep` instantiating a `Representation` on `self`.

        Args:
            spec (tuple[int, ...] | list[int] | str | int): Highest weight
                Dynkin tuple, dimensional label, or alias.
            slansky (bool | None, optional): Numbering convention for `spec`.
                If `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            Representation: Instantiated `Representation` bound to `self`.
        """
        return self.irrep(spec, slansky=slansky)

    def orbit(
        self,
        weight: tuple[int, ...] | list[int] | str | int,
        slansky: bool | None = None,
    ) -> list:
        """Generate the complete Weyl orbit of a weight on this root space.

        Args:
            weight (tuple[int, ...] | list[int] | str | int): Weight vector in
                Dynkin labels or representation label/dimension.
            slansky (bool | None, optional): Convention for input/output
                weights. If `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            list: Weight tuples in the orbit in descending lexicographic order.
        """
        use_slansky = self.slansky if slansky is None else slansky
        return orbit(self, weight, slansky=use_slansky)

    def dim_orbit(
        self,
        weight: tuple[int, ...] | list[int] | str | int,
        slansky: bool | None = None,
    ) -> int:
        """Return the cardinality of the Weyl orbit for `weight`.

        Args:
            weight (tuple[int, ...] | list[int] | str | int): Weight vector in
                Dynkin labels or representation label/dimension.
            slansky (bool | None, optional): Convention for input `weight`.
                If `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            int: Number of distinct weights in the Weyl orbit.
        """
        use_slansky = self.slansky if slansky is None else slansky
        return dim_orbit(self, weight, slansky=use_slansky)

    def lowest_orbit(
        self,
        weight: tuple[int, ...] | list[int] | str | int | None = None,
        slansky: bool | None = None,
    ) -> list:
        """Return the Weyl orbit of the minimal representation or `weight`.

        Args:
            weight (tuple[int, ...] | list[int] | str | int | None, optional):
                Optional weight or representation label. If `None`, uses the
                minimal nontrivial representation of `self`. Defaults to None.
            slansky (bool | None, optional): Convention for input/output
                weights. If `None`, inherits `self.slansky`. Defaults to None.

        Returns:
            list: Weight tuples of the minimal (or specified) Weyl orbit in
            descending lexicographic order.
        """
        use_slansky = self.slansky if slansky is None else slansky
        return lowest_orbit(self, weight=weight, slansky=use_slansky)

    def subalgebras(
        self,
        include_details: bool = False,
        include_types: (
            list[str] | tuple[str, ...] | set[str] | str | None
        ) = None,
    ) -> list:
        """Return maximal subalgebras of this Lie algebra.

        Args:
            include_details (bool, optional): If True, returns detailed
                dictionaries with keys `"target"`, `"projection_matrix"`,
                `"projection"`, and `"type"` ordered according to
                `self.slansky` instead of unique target subalgebra strings.
                Defaults to False.
            include_types (Sequence[str] | set[str] | str | None, optional):
                Optional filter for embedding types (`"R"`/`"regular"`,
                `"S"`/`"special"`, `"D"`/`"diagonal"`). Defaults to None.

        Returns:
            list: Sorted list of maximal subalgebra names, or detailed
            dictionaries when `include_details=True`.
        """
        from .branching_rules import get_subalgebras

        return get_subalgebras(
            self.algebra,
            include_details=include_details,
            include_types=include_types,
            slansky=self.slansky,
        )

    def projection_matrix(
        self,
        target_algebra: "RootSpace | str",
        embedding_index: int = 0,
        embedding_type: str | None = None,
        return_all: bool = False,
        slansky: bool | None = None,
    ):
        """Compute weight projection matrix from `self` to `target_algebra`.

        Args:
            target_algebra (RootSpace | str): Target subalgebra specification.
            embedding_index (int, optional): Zero-based index selecting among
                inequivalent embeddings. Defaults to 0.
            embedding_type (str | None, optional): Optional filter (`"R"`,
                `"S"`, `"D"`, `"regular"`, `"special"`, `"diagonal"`).
                Defaults to None.
            return_all (bool, optional): If True, returns all discovered
                projection matrices. Defaults to False.
            slansky (bool | None, optional): Convention for rows and columns of
                the returned matrix. If `None`, inherits `self.slansky`.
                Defaults to None.

        Returns:
            np.ndarray | list[np.ndarray]: Weight projection matrix or list of
            projection matrices.
        """
        from .branching_rules import projection_matrix

        use_slansky = self.slansky if slansky is None else slansky
        return projection_matrix(
            self.algebra,
            target_algebra,
            embedding_index=embedding_index,
            embedding_type=embedding_type,
            return_all=return_all,
            slansky=use_slansky,
        )

    def decompose_irrep(
        self,
        target_algebra: "RootSpace | str | Sequence[RootSpace | str]",
        highest_weight: tuple[int, ...] | list[int] | str | int | Any,
        embedding_type: str | Sequence[str | None] | None = None,
        embedding_index: int | Sequence[int] = 0,
        slansky: bool | None = None,
        *,
        chain: bool | None = None,
        factor: int | None = None,
    ):
        """Branch a representation of `self` into `target_algebra`.

        Args:
            target_algebra (RootSpace | str | Sequence[RootSpace | str]):
                Target subalgebra specification or sequential chain.
            highest_weight (tuple[int, ...] | list[int] | str | int | Any):
                Source irreducible representation or `RepSum` specification.
            embedding_type (str | Sequence[str | None] | None, optional):
                Optional filter (`"R"`, `"S"`, `"D"`, `"regular"`,
                `"special"`, `"diagonal"`), scalar or per-step sequence.
                Defaults to None.
            embedding_index (int | Sequence[int], optional): Zero-based index
                selecting among inequivalent embeddings, scalar or per-step
                sequence. Defaults to 0.
            slansky (bool | None, optional): Convention for input/output
                weights. If `None`, inherits `self.slansky`. Defaults to None.
            chain (bool | None, optional): Explicit override distinguishing a
                sequential branching chain (`True`) from a direct-sum sequence
                (`False`). Auto-detected when `None`. Defaults to None.
            factor (int | None, optional): Zero-based factor index in a
                composite source algebra `G_0 + G_1 + ...` to branch while
                leaving spectator factors unchanged. Defaults to None.

        Returns:
            RepSum: Branched representation sum in `target_algebra`.
        """
        from .branching_rules import decompose_irrep

        use_slansky = self.slansky if slansky is None else slansky
        return decompose_irrep(
            self,
            target_algebra,
            highest_weight,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
            slansky=use_slansky,
            chain=chain,
            factor=factor,
        )

    @property
    def highest_root_simple(self) -> tuple[int, ...]:
        """Return the highest root `theta` in the simple-root (`alpha`) basis.

        Returns:
            tuple[int, ...]: Expansion coefficients `(a_1, ..., a_r)` such that
            `theta = sum_{i=1..r} a_i alpha_i` in the active numbering
            convention of `self`.

        Raises:
            ValueError: If `self.algebra` is not a simple Lie algebra.
        """
        return kac_marks(
            self.algebra,
            dual=False,
            include_affine=False,
            slansky=self.slansky,
        )

    @property
    def highest_root(self) -> tuple[int, ...]:
        """Return the highest root `theta` in Dynkin (`omega`) coordinates.

        Returns:
            tuple[int, ...]: Dynkin coordinates `(theta, alpha_j^v)` of the
            highest root in the active numbering convention of `self`.

        Raises:
            ValueError: If `self.algebra` is not a simple Lie algebra.
        """
        a_vec = np.array(self.highest_root_simple, dtype=int)
        dyn = a_vec @ self.cartan_matrix
        return tuple(int(v) for v in dyn.tolist())

    def kac_marks(
        self,
        *,
        twist: int = 1,
        dual: bool = False,
        include_affine: bool = True,
    ) -> tuple[int, ...]:
        """Return the Kac marks or dual Kac comarks of `self^(twist)`.

        Args:
            twist (int, optional): Kac-Moody twist order `ell` in `{1, 2, 3}`.
                Defaults to 1.
            dual (bool, optional): If True, return dual Kac comarks `a_i^v`
                instead of Kac marks `a_i`. Defaults to False.
            include_affine (bool, optional): If True, include node `0` at
                index `0`. Defaults to True.

        Returns:
            tuple[int, ...]: Kac marks or dual comarks ordered according to
            `self.slansky` (for `twist=1`) or canonical folded order (for
            `twist > 1`).
        """
        tw_int = _require_int(twist, "twist")
        return kac_marks(
            self.algebra,
            twist=tw_int,
            dual=dual,
            include_affine=include_affine,
            slansky=self.slansky,
        )

    @property
    def coxeter_number(self) -> int:
        """Return the Coxeter number `h = sum_{i=0..r} a_i` of `self`.

        Returns:
            int: Coxeter number `h` of the simple Lie algebra.
        """
        return coxeter_number(self.algebra)

    @property
    def dual_coxeter_number(self) -> int:
        """Return the dual Coxeter number `h^v = sum_{i=0..r} a_i^v` of `self`.

        Returns:
            int: Dual Coxeter number `h^v` of the simple Lie algebra.
        """
        return dual_coxeter_number(self.algebra)

    def affine_cartan_matrix(self, twist: int = 1) -> np.ndarray:
        """Return the generalized Cartan matrix of `self^(twist)`.

        Constructs `tilde_A^(ell)` under the convention `A[i, j] = 2 (alpha_i,
        alpha_j) / (alpha_j, alpha_j)` so the Kac marks satisfy `a @
        tilde_A^(ell) = 0` and the dual comarks satisfy `tilde_A^(ell) @ a^v =
        0`. For `twist=1`, row and column `0` represent `alpha_0 = delta -
        theta` and rows `1..r` match `self.cartan_matrix`. For `twist in
        {2, 3}`, deleting node `0` yields the finite Cartan matrix of the
        pinned outer-automorphism fixed-point subalgebra `g^vartheta`.

        Args:
            twist (int, optional): Kac-Moody twist order `ell` in `{1, 2, 3}`.
                Defaults to 1.

        Returns:
            np.ndarray: Integer `(m + 1) x (m + 1)` affine Cartan matrix of
            `g^(twist)`.

        Raises:
            TypeError: If `twist` is not an integer.
            ValueError: If `self.algebra` is not a simple Lie algebra or if
                `twist` is unsupported for `self.algebra`.
        """
        ell = _require_int(twist, "twist")
        allowed = valid_affine_twists(self.algebra)
        if ell not in allowed:
            raise ValueError(
                f"Twist order {ell} is not defined for simple Lie algebra "
                f"{self.algebra!r}; admissible twists are {allowed}."
            )
        if ell == 1:
            theta_dyn = self.highest_root
            r = self.rank
            ext = np.zeros((r + 1, r + 1), dtype=int)
            ext[0, 0] = 2
            ext[1:, 1:] = self.cartan_matrix
            d_max = int(np.max(self.D_int))
            for j in range(r):
                c_0j = -int(theta_dyn[j])
                ext[0, j + 1] = c_0j
                ext[j + 1, 0] = (c_0j * int(self.D_int[j])) // d_max
            return ext

        fam = self.algebra[0]
        rk = self.rank
        if ell == 2:
            if fam == "A" and rk % 2 == 0:
                k = rk // 2
                mat = np.eye(k + 1, dtype=int) * 2
                if k == 1:
                    mat[0, 1] = -4
                    mat[1, 0] = -1
                else:
                    mat[0, 1] = -2
                    mat[1, 0] = -1
                    for i in range(1, k - 1):
                        mat[i, i + 1] = -1
                        mat[i + 1, i] = -1
                    mat[k - 1, k] = -2
                    mat[k, k - 1] = -1
                return mat
            if fam == "A" and rk % 2 == 1:
                k = (rk + 1) // 2
                mat = np.eye(k + 1, dtype=int) * 2
                if k == 2:
                    mat[0, 2] = -1
                    mat[2, 0] = -2
                    mat[1, 2] = -1
                    mat[2, 1] = -2
                else:
                    mat[0, 2] = -1
                    mat[2, 0] = -1
                    mat[1, 2] = -1
                    mat[2, 1] = -1
                    for i in range(2, k - 1):
                        mat[i, i + 1] = -1
                        mat[i + 1, i] = -1
                    mat[k - 1, k] = -1
                    mat[k, k - 1] = -2
                return mat
            if fam == "D":
                k = rk - 1
                mat = np.eye(k + 1, dtype=int) * 2
                mat[0, 1] = -1
                mat[1, 0] = -2
                for i in range(1, k - 1):
                    mat[i, i + 1] = -1
                    mat[i + 1, i] = -1
                mat[k - 1, k] = -2
                mat[k, k - 1] = -1
                return mat
            if self.algebra == "E6":
                return np.array(
                    [
                        [2, -1, 0, 0, 0],
                        [-1, 2, -1, 0, 0],
                        [0, -1, 2, -1, 0],
                        [0, 0, -2, 2, -1],
                        [0, 0, 0, -1, 2],
                    ],
                    dtype=int,
                )

        if ell == 3 and self.algebra == "D4":
            return np.array(
                [
                    [2, -1, 0],
                    [-1, 2, -1],
                    [0, -3, 2],
                ],
                dtype=int,
            )

        raise ValueError(
            f"Unsupported twisted affine specification: "
            f"{self.algebra!r}^({ell})."
        )

    def plot_dynkin(
        self,
        *,
        affine: bool = False,
        twist: int | None = None,
        slansky: bool | None = None,
        show_indices: bool = False,
        marks: bool | str = False,
        weights: tuple[int, ...] | list[int] | None = None,
        removed_nodes: int | list[int] | tuple[int, ...] | None = None,
        **kwargs: Any,
    ) -> Any:
        """Plot the finite or affine Dynkin diagram of `self`.

        Args:
            affine (bool, optional): If True, render the affine extension
                `g^(twist)`. Automatically enabled when `twist` is in `{2, 3}`.
                Defaults to False.
            twist (int | None, optional): Kac-Moody twist order `ell` in
                `{1, 2, 3}` when rendering an affine diagram. Defaults to None.
            slansky (bool | None, optional): Node-numbering convention. When
                `None`, inherits `self.slansky`. Defaults to None.
            show_indices (bool, optional): If True, display 1-based textbook
                node indices (`0` for `alpha_0`, `1..m` for `alpha_1..alpha_m`)
                inside the node circles. Defaults to False.
            marks (bool | str, optional): If `True` or `"marks"`, display Kac
                marks `a_i` outside the node circles; if `"comarks"` or
                `"dual"`, display dual Kac comarks `a_i^v`. Defaults to False.
            weights (tuple[int, ...] | list[int] | None, optional): Explicit
                per-node weight or Kac labels displayed outside the node
                circles. Defaults to None.
            removed_nodes (int | list[int] | tuple[int, ...] | None, optional):
                1-based node index or indices (`0` for the affine node) to mark
                as deleted in Borel-de Siebenthal subalgebra diagrams. Defaults
                to None.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_dynkin`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_dynkin

        use_slansky = self.slansky if slansky is None else slansky
        return plot_dynkin(
            self,
            affine=affine,
            twist=twist,
            slansky=use_slansky,
            show_indices=show_indices,
            marks=marks,
            weights=weights,
            removed_nodes=removed_nodes,
            **kwargs,
        )

    def plot_roots(
        self,
        *,
        slansky: bool | None = None,
        show_simple: bool = True,
        show_highest: bool = True,
        show_fundamental_weights: bool = False,
        show_chamber: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Plot the root system of `self` in 2D Euclidean or Coxeter space.

        Args:
            slansky (bool | None, optional): Numbering convention for simple
                root labels. When `None`, inherits `self.slansky`. Defaults to
                None.
            show_simple (bool, optional): Highlight and label the simple roots
                `alpha_i`. Defaults to True.
            show_highest (bool, optional): Highlight the highest root `theta`.
                Defaults to True.
            show_fundamental_weights (bool, optional): Overlay fundamental
                weight vectors `omega_i` on rank-2 plots. Defaults to False.
            show_chamber (bool, optional): Shade the fundamental Weyl chamber
                on rank-2 plots. Defaults to False.
            **kwargs (Any): Additional styling arguments forwarded to
                `plot_roots`.

        Returns:
            Any: Matplotlib `Figure` when `return_fig=True`, otherwise `None`.
        """
        from .plotting import plot_roots

        use_slansky = self.slansky if slansky is None else slansky
        return plot_roots(
            self,
            slansky=use_slansky,
            show_simple=show_simple,
            show_highest=show_highest,
            show_fundamental_weights=show_fundamental_weights,
            show_chamber=show_chamber,
            **kwargs,
        )

    def center(self) -> Any:
        """Return the universal-cover center `LieGroupCenter` of `self`.

        Returns:
            LieGroupCenter: Center lattice `Z(G_sc) ~= P^v / Q^v` inheriting
            `self.slansky`.
        """
        from .groups import center_of

        return center_of(self, slansky=self.slansky)

    def global_forms(
        self,
        *,
        up_to_isomorphism: bool = False,
    ) -> list[Any]:
        """Enumerate connected global Lie group forms `G_sc / Z_quot` of `self`.

        Args:
            up_to_isomorphism (bool, optional): If True, retain one
                representative per abstract Lie-group isomorphism class.
                Defaults to False.

        Returns:
            list[GlobalLieGroup]: Global Lie group forms inheriting
            `self.slansky`.
        """
        from .groups import global_forms

        return global_forms(
            self,
            up_to_isomorphism=up_to_isomorphism,
            slansky=self.slansky,
        )

    def kac_automorphisms(
        self,
        order: int,
        **kwargs: Any,
    ) -> list[Any]:
        """Classify finite-order Kac automorphisms of `self`.

        Args:
            order (int): Positive cyclic period `N >= 1`.
            **kwargs (Any): Keyword arguments forwarded to
                `mqtools.kac_automorphisms`.

        Returns:
            list[KacAutomorphism]: Canonical Kac automorphism representatives.
        """
        from .automorphisms import kac_automorphisms

        kwargs.setdefault("slansky", self.slansky)
        return kac_automorphisms(self, order, **kwargs)

    def canonical_automorphism_lift(
        self,
        *,
        allow_factor_permutations: bool = True,
    ) -> Any:
        """Return the Chevalley lift `AffineDiagramHomomorphism`.

        Args:
            allow_factor_permutations (bool, optional): Whether diagram
                symmetries permuting isomorphic simple ideals are included.
                Defaults to True.

        Returns:
            AffineDiagramHomomorphism: Exact integer Chevalley lift object.
        """
        from .automorphisms import canonical_automorphism_lift

        return canonical_automorphism_lift(
            self,
            allow_factor_permutations=allow_factor_permutations,
            slansky=self.slansky,
        )

    def __repr__(self) -> str:
        """Returns developer string representation of the RootSpace.

        Returns:
            str: Unambiguous string representation.
        """
        slansky_str = f", slansky={self.slansky}" if self.slansky else ""
        return (
            f"RootSpace({self.algebra!r}, rank={self.rank}, "
            f"dim={self.dim}{slansky_str})"
        )

    def __str__(self) -> str:
        """Returns human-readable string representation of the RootSpace.

        Returns:
            str: String representation of the `RootSpace`.
        """
        return self.__repr__()

    def _repr_latex_(self) -> str:
        """Returns LaTeX representation of the RootSpace and Cartan matrix.

        Returns:
            str: Inline LaTeX representation string.
        """
        mat_latex = sp.latex(sp.Matrix(self.cartan_matrix.tolist()))
        return (
            rf"$\text{{RootSpace}}({self.algebra}, \text{{rank}}={self.rank}, "
            rf"\dim={self.dim}), \quad C = {mat_latex}$"
        )

    def _repr_html_(self) -> str:
        """Returns HTML summary table of the RootSpace for Jupyter notebooks.

        Returns:
            str: HTML representation string.
        """
        mat_rows = "".join(
            "<tr>"
            + "".join(
                f"<td style='padding:2px 6px;text-align:right'>{int(val)}</td>"
                for val in row
            )
            + "</tr>"
            for row in self.cartan_matrix
        )
        return (
            "<div>"
            f"<strong>RootSpace({self.algebra})</strong> "
            f"(rank = {self.rank}, dim = {self.dim}, "
            f"positive roots = {len(self.positive_roots)})"
            "<div style='margin-top:4px'>Cartan Matrix:</div>"
            f"<table style='border-collapse:collapse'>{mat_rows}</table>"
            "</div>"
        )


def parse_algebra(
    algebra: str | RootSpace, slansky: bool | None = None
) -> RootSpace:
    """Instantiate or coerce a `RootSpace` given an algebra specification.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (Cartan string,
            physics group string, or direct sum) or `RootSpace` instance.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits `algebra.slansky` if `algebra` is a `RootSpace`,
            else defaults to `False`. Defaults to None.

    Returns:
        RootSpace: Instantiated `RootSpace`.
    """
    return _coerce_root_space(algebra, slansky=slansky)


def orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool | None = None,
) -> list:
    """Generates the complete Weyl orbit of a weight.

    Iterative application of simple Weyl reflections constructs the set of
    weights generated by the Weyl group.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        weight (tuple | list): Weight vector in Dynkin labels (or
            representation label/dimension).
        slansky (bool | None, optional): Convention for input and output
            weights. When `None`, inherits `root_space.slansky` if
            `root_space` is a `RootSpace`, else defaults to `False`.
            Defaults to None.

    Returns:
        list: Orbit weight tuples in descending lexicographic order.

    Raises:
        ValueError: If `weight` does not match the rank of `root_space`.
    """
    w_alg, w_sl, w_coords = _extract_bound_weight_info(weight)
    if slansky is not None:
        use_slansky = bool(slansky)
    elif isinstance(root_space, RootSpace):
        use_slansky = root_space.slansky
    elif w_sl is not None:
        use_slansky = w_sl
    else:
        use_slansky = False
    rs = _coerce_root_space(root_space, slansky=use_slansky)
    if w_alg is not None:
        if w_alg != rs.algebra:
            raise ValueError(
                f"Weight algebra {w_alg!r} does not match {rs.algebra!r}."
            )
        assert w_coords is not None
        if w_sl != use_slansky and rs.algebra not in ("U1", "A0"):
            weight = (
                dynkin_bourbaki_to_slansky(rs.algebra, w_coords)
                if use_slansky
                else dynkin_slansky_to_bourbaki(rs.algebra, w_coords)
            )
        else:
            weight = w_coords
    elif isinstance(weight, (str, int)) and not isinstance(weight, bool):
        from .representations import resolve_representation

        weight = resolve_representation(rs, weight, slansky=use_slansky)
    if len(weight) != rs.rank:
        raise ValueError(
            f"Expected {rs.rank} Dynkin labels for {rs.algebra!r}, "
            f"got {len(weight)}: {weight!r}."
        )
    orbit_set = {tuple(int(x) for x in weight)}
    queue = collections.deque(orbit_set)

    while queue:
        w = queue.popleft()
        for i in range(rs.rank):
            if rs.cartan_matrix[i, i] > 0 and w[i] != 0:
                new_w = rs.weyl_reflect(w, i, slansky=rs.slansky)
                if new_w not in orbit_set:
                    orbit_set.add(new_w)
                    queue.append(new_w)

    return sorted(orbit_set, reverse=True)


def dim_orbit(
    root_space: RootSpace | str,
    weight: tuple | list,
    slansky: bool | None = None,
) -> int:
    """Returns the cardinality of the Weyl orbit for a specified weight.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        weight (tuple | list): Weight vector in Dynkin labels (or
            representation label/dimension).
        slansky (bool | None, optional): Convention for `weight`. When `None`,
            inherits `root_space.slansky` if `root_space` is a `RootSpace`,
            else defaults to `False`. Defaults to None.

    Returns:
        int: Number of distinct weights in the Weyl orbit.
    """
    return len(orbit(root_space, weight, slansky=slansky))


def lowest_orbit(
    root_space: RootSpace | str,
    weight: tuple | list | str | int | None = None,
    slansky: bool | None = None,
) -> list:
    """Constructs Weyl orbit of highest weight of minimal representation.

    When `weight` is omitted, constructs the smallest non-trivial Weyl orbit
    (`(1, 0, ..., 0)` for `A_n, B_{n>=3}, C_n, D_{n>=4}, E_6, G_2`, `(0, 1)`
    for `B_2`, `(1, 0)` for `D_2`, `(0, 1, 0)` for `D_3`, and `(0, ..., 0, 1)`
    for `E_7, E_8, F_4` in Bourbaki ordering). When `weight` is provided,
    delegates to `orbit(root_space, weight, slansky=slansky)`.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        weight (tuple | list | str | int | None, optional): Optional weight
            or representation label. Defaults to None.
        slansky (bool | None, optional): Convention for returned orbit weights.
            When `None`, inherits `root_space.slansky` if `root_space` is a
            `RootSpace`, else defaults to `False`. Defaults to None.

    Returns:
        list: Weyl orbit of the minimal representation highest weight (or
        specified `weight`).

    Raises:
        ValueError: If `weight` is omitted on a composite direct-sum algebra.
    """
    if isinstance(weight, bool):
        slansky = weight
        weight = None
    _, w_sl, _ = _extract_bound_weight_info(weight)
    if slansky is not None:
        use_slansky = bool(slansky)
    elif isinstance(root_space, RootSpace):
        use_slansky = root_space.slansky
    elif w_sl is not None:
        use_slansky = w_sl
    else:
        use_slansky = False
    rs = _coerce_root_space(root_space, slansky=use_slansky)
    if weight is not None:
        return orbit(rs, weight, slansky=use_slansky)

    if rs.algebra == "A0":
        return [()]
    if " + " in rs.algebra:
        raise ValueError(
            "lowest_orbit without an explicit weight requires a single "
            f"Lie algebra factor, got composite {rs.algebra!r}."
        )

    alg = rs.algebra[0]
    n = rs.rank
    hw = [0] * n

    if alg in ("A", "C") or rs.algebra in ("G2", "U1"):
        hw[0] = 1
    elif alg == "B":
        if n == 2:
            hw[-1] = 1
        else:
            hw[0] = 1
    elif alg == "D":
        if n == 2 or n >= 4:
            hw[0] = 1
        else:
            # D3 ~= A3: chiral spinor (0, 1, 0) has orbit size 4 < vector 6
            hw[1] = 1
    elif alg == "E":
        if n == 6:
            hw[0] = 1
        elif n == 7:
            hw[6] = 1
        elif n == 8:
            hw[7] = 1
    elif alg == "F":
        hw[3] = 1

    hw_tup = tuple(hw)
    if use_slansky:
        hw_tup = dynkin_bourbaki_to_slansky(rs.algebra, hw_tup)
    return orbit(rs, hw_tup, slansky=use_slansky)
