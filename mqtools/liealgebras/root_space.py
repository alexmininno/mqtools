"""Root systems, Cartan matrices, Weyl reflections, and weight orbits.

This module provides the core algebraic groundwork for semi-simple Lie algebras,
encapsulating their root systems, metric tensors, Weyl group actions, and orbit
generation.
"""

import collections
from fractions import Fraction

import numpy as np
import sympy as sp

from .properties import (
    canonicalize_algebra,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
)


__all__ = [
    "RootSpace",
    "dim_orbit",
    "lowest_orbit",
    "orbit",
    "parse_algebra",
]


class RootSpace:
    """Provides algebraic structure of semi-simple Lie algebras.

    Encapsulates their Cartan matrix, simple roots, positive roots, and
    Weyl reflections.
    """

    def __init__(self, algebra, slansky: bool = False):
        """Initializes the root space of a semi-simple Lie algebra.

        Constructs its Cartan matrix natively using Bourbaki conventions.
        Supports product algebras separated by ' + ' (e.g. 'A2 + U1').
        """
        self.alg_str = canonicalize_algebra(algebra)
        self.slansky = slansky

        if " + " in self.alg_str:
            components = self.alg_str.split(" + ")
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
            fam = self.alg_str[0]

            if self.alg_str == "U1":
                self.rank = 1
                self.cartan_matrix = np.array([[0]], dtype=int)
            elif self.alg_str == "D2":
                self.rank = 2
                self.cartan_matrix = np.array([[2, 0], [0, 2]], dtype=int)
            else:
                self.rank = int(self.alg_str[1:])
                n = self.rank
                cartan = np.zeros((n, n), dtype=int)
                np.fill_diagonal(cartan, 2)

                if fam == "A":
                    for i in range(n - 1):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                elif fam == "B":
                    for i in range(n - 2):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                    cartan[n - 2, n - 1] = -2  # Node n-1 is long
                    cartan[n - 1, n - 2] = -1  # Node n is short
                elif fam == "C":
                    for i in range(n - 2):
                        cartan[i, i + 1] = -1
                        cartan[i + 1, i] = -1
                    cartan[n - 2, n - 1] = -1  # Node n-1 is short
                    cartan[n - 1, n - 2] = -2  # Node n is long
                elif fam == "D":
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
                elif fam == "E":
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
                elif self.alg_str == "F4":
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
                elif self.alg_str == "G2":
                    # 1 => 2 (1 short, 2 long)
                    cartan = np.array([[2, -1], [-3, 2]], dtype=int)

                if self.slansky:
                    perm = dynkin_bourbaki_to_slansky(
                        self.alg_str, tuple(range(self.rank))
                    )
                    cartan = cartan[np.ix_(perm, perm)]

                self.cartan_matrix = cartan

        # Special handling for U1 factors (singular Cartan matrix)
        try:
            self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
        except np.linalg.LinAlgError:
            self.cartan_matrix_inv = np.linalg.pinv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None
        self.D_int = self._compute_diagonal_metric()

    def _compute_diagonal_metric(self):
        r"""Evaluates diagonal scaling matrix $D$ for symmetrized metric $G$.

        Maps $G = A^{-1} D$ to ensure exact rational arithmetic for
        non-simply laced root lengths.
        """
        n = self.rank
        cartan = self.cartan_matrix
        if n == 0:
            return np.array([], dtype=int)
        d_diag = [Fraction(1, 1)] * n
        unvisited = set(range(n))
        while unvisited:
            start = unvisited.pop()
            queue = [start]
            while queue:
                i = queue.pop(0)
                for j in range(n):
                    if cartan[i, j] != 0 and j in unvisited:
                        d_diag[j] = d_diag[i] * Fraction(
                            int(cartan[j, i]), int(cartan[i, j])
                        )
                        unvisited.remove(j)
                        queue.append(j)

        lcm = np.lcm.reduce([x.denominator for x in d_diag])
        return np.array([int(x * lcm) for x in d_diag], dtype=int)

    def get_positive_roots_simple(self):
        """Constructs positive roots expressed in the basis of simple roots.

        Iteratively adds simple roots and verifies containment within the root
        system.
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

    def get_positive_roots_dynkin(self):
        """Constructs positive roots expressed in Dynkin labels.

        Computes labels via the inner product with the simple coroots.
        """
        if self._positive_roots_dynkin is not None:
            return self._positive_roots_dynkin

        roots_simple = self.get_positive_roots_simple()
        roots_dynkin = []
        for r in roots_simple:
            # Dynkin label is evaluated on simple coroots
            dynkin = tuple(
                sum(r[j] * self.cartan_matrix[j, i] for j in range(self.rank))
                for i in range(self.rank)
            )
            if any(x != 0 for x in dynkin):
                roots_dynkin.append(dynkin)

        self._positive_roots_dynkin = roots_dynkin
        return self._positive_roots_dynkin

    def weyl_reflect(self, weight, i, slansky: bool = False):
        """Applies the i-th simple Weyl reflection to a weight in Dynkin labels.

        Reflection corresponds to the i-th simple root.
        """
        if slansky != self.slansky:
            if slansky:
                weight = dynkin_slansky_to_bourbaki(self.alg_str, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.alg_str, weight)

        w = np.array(weight)
        res = w - w[i] * self.cartan_matrix[i]
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.alg_str, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.alg_str, res_tup)
        return res_tup

    def dominant_weight_system(self, highest_weight, slansky: bool = False):
        """Constructs system of dominant weights bounded by a highest weight.

        Iteratively subtracts positive roots.
        """
        if slansky != self.slansky:
            if slansky:
                highest_weight = dynkin_slansky_to_bourbaki(
                    self.alg_str, highest_weight
                )
            else:
                highest_weight = dynkin_bourbaki_to_slansky(
                    self.alg_str, highest_weight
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
        if slansky != self.slansky:
            if slansky:
                res = [dynkin_bourbaki_to_slansky(self.alg_str, w) for w in res]
            else:
                res = [dynkin_slansky_to_bourbaki(self.alg_str, w) for w in res]
        return res

    def get_orthogonal_simple_roots(self):
        """Constructs matrix of simple roots in an orthogonal basis."""
        n = self.rank
        alg = self.alg_str[0]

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
        elif self.alg_str == "G2":
            return sp.Matrix([[1, -1, 0], [-2, 1, 1]])
        elif alg == "D":
            roots = sp.zeros(n, n)
            for i in range(n - 1):
                roots[i, i] = 1
                roots[i, i + 1] = -1
            roots[n - 1, n - 2] = 1
            roots[n - 1, n - 1] = 1
            return roots
        elif self.alg_str == "F4":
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
        elif alg == "E":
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
                f"Orthogonal basis for {self.alg_str} not implemented."
            )

        if self.slansky:
            perm = dynkin_bourbaki_to_slansky(
                self.alg_str, tuple(range(self.rank))
            )
            roots = sp.Matrix([roots.row(i) for i in perm])
        return roots

    def to_alpha_basis(self, weight, slansky: bool = False):
        """Converts a weight from Dynkin basis to alpha-basis.

        Converts Omega-basis into a linear combination of simple roots.

        Args:
            weight (tuple): The weight in Dynkin labels.
            slansky (bool): Whether the input weight and output basis use
                Slansky numbering.

        Returns:
            tuple: The weight coordinates in the alpha-basis.
        """
        if slansky != self.slansky:
            if slansky:
                weight = dynkin_slansky_to_bourbaki(self.alg_str, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.alg_str, weight)

        w = np.array(weight)
        res = np.dot(w, self.cartan_matrix_inv)
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.alg_str, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.alg_str, res_tup)
        return res_tup

    def to_omega_basis(self, root, slansky: bool = False):
        """Converts a root from alpha-basis into Dynkin basis (Omega-basis).

        Args:
            root (tuple): The root in alpha-basis coordinates.
            slansky (bool): Whether the input root and output labels use
                Slansky numbering.

        Returns:
            tuple: The root coordinates in the Dynkin basis (Omega-basis).
        """
        if slansky != self.slansky:
            if slansky:
                root = dynkin_slansky_to_bourbaki(self.alg_str, root)
            else:
                root = dynkin_bourbaki_to_slansky(self.alg_str, root)

        r = np.array(root)
        res = np.dot(r, self.cartan_matrix)
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.alg_str, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.alg_str, res_tup)
        return res_tup

    def get_omega_matrix(self):
        """Computes the Omega matrix for the root space.

        Maps weights from the Dynkin basis to the orthogonal basis.
        """
        roots = self.get_orthogonal_simple_roots()
        n = self.rank
        coroots = sp.zeros(roots.rows, roots.cols)
        for i in range(n):
            row = roots.row(i)
            norm_sq = sum(x**2 for x in row)
            coroots[i, :] = 2 * row / norm_sq
        return coroots.pinv().T

    def get_orthogonal_positive_roots(self):
        """Returns positive roots evaluated in the orthogonal basis."""
        pos_simple = self.get_positive_roots_simple()
        simple_ort = self.get_orthogonal_simple_roots()
        roots_ort = []
        for r in pos_simple:
            c = sp.Matrix(r).T
            root = c * simple_ort
            roots_ort.append(tuple(root.tolist()[0]))
        return roots_ort


def parse_algebra(algebra):
    """Instantiates a RootSpace given standard algebra name."""
    algebra = canonicalize_algebra(algebra)
    if algebra == "U1":
        return None  # U1 handler
    return RootSpace(algebra)


def orbit(root_space: RootSpace, weight: tuple, slansky: bool = False) -> list:
    """Generates the complete Weyl orbit of a weight.

    Iterative application of simple Weyl reflections constructs the set of
    weights generated by the Weyl group.
    """
    if slansky != root_space.slansky:
        if slansky:
            weight = dynkin_slansky_to_bourbaki(root_space.alg_str, weight)
        else:
            weight = dynkin_bourbaki_to_slansky(root_space.alg_str, weight)
    orbit_set = {tuple(weight)}
    queue = collections.deque([tuple(weight)])

    while queue:
        w = queue.popleft()
        for i in range(root_space.rank):
            if w[i] != 0:
                new_w = root_space.weyl_reflect(
                    w, i, slansky=root_space.slansky
                )
                if new_w not in orbit_set:
                    orbit_set.add(new_w)
                    queue.append(new_w)

    # Sort lexicographically for deterministic output
    res = sorted(orbit_set, reverse=True)
    if slansky != root_space.slansky:
        if slansky:
            return [
                dynkin_bourbaki_to_slansky(root_space.alg_str, w) for w in res
            ]
        else:
            return [
                dynkin_slansky_to_bourbaki(root_space.alg_str, w) for w in res
            ]
    return res


def dim_orbit(
    root_space: RootSpace, weight: tuple, slansky: bool = False
) -> int:
    """Returns the cardinality of the Weyl orbit for a specified weight."""
    if slansky != root_space.slansky:
        if slansky:
            weight = dynkin_slansky_to_bourbaki(root_space.alg_str, weight)
        else:
            weight = dynkin_bourbaki_to_slansky(root_space.alg_str, weight)
    return len(orbit(root_space, weight, slansky=root_space.slansky))


def lowest_orbit(root_space: RootSpace, slansky: bool = False) -> list:
    """Constructs Weyl orbit of highest weight of minimal representation.

    The choice of Dynkin node strictly follows the Bourbaki convention.
    """
    alg = root_space.alg_str[0]
    n = root_space.rank
    hw = [0] * n

    if alg in ["A", "C"]:
        hw[0] = 1
    elif alg in ["B", "D"]:
        hw[-1] = 1
    elif alg == "E":
        if n == 6:
            hw[0] = 1
        elif n == 7:
            hw[5] = 1
        elif n == 8:
            hw[6] = 1
    elif alg == "F":
        hw[3] = 1
    elif alg == "G":
        hw[0] = 1

    return orbit(root_space, tuple(hw), slansky=slansky)
