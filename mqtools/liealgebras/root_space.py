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
    dim_of,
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


def _coerce_root_space(
    rs_or_str: "RootSpace | str", slansky: bool = False
) -> "RootSpace":
    """Coerces an algebra string or RootSpace instance into a RootSpace.

    Args:
        rs_or_str (RootSpace | str): Algebra specification string or
            `RootSpace` instance.
        slansky (bool, optional): If True, uses the Slansky numbering
            convention when instantiating a new `RootSpace`. Defaults to False.

    Returns:
        RootSpace: Coerced `RootSpace` instance.
    """
    if isinstance(rs_or_str, RootSpace):
        return rs_or_str
    return RootSpace(rs_or_str, slansky=slansky)


class RootSpace:
    """Provides algebraic structure of semi-simple Lie algebras.

    Encapsulates their Cartan matrix, simple roots, positive roots, and
    Weyl reflections.
    """

    def __init__(
        self, algebra: "RootSpace | str", slansky: bool = False
    ) -> None:
        """Initializes the root space of a semi-simple Lie algebra.

        Constructs its Cartan matrix natively using Bourbaki conventions.
        Supports product algebras separated by ' + ' (e.g. 'A2 + U1').

        Args:
            algebra (RootSpace | str): Simple or direct-sum Lie algebra
                identifier (e.g., `"A2"`, `"E6"`, `"A2 + U1"`) or
                existing `RootSpace`.
            slansky (bool, optional): If True, permutes the Cartan matrix into
                the Slansky convention. Defaults to False.

        Raises:
            ValueError: If `algebra` has an unsupported Lie family or rank.
        """
        if isinstance(algebra, RootSpace):
            self.algebra = algebra.algebra
            self.algebra_id = self.algebra
            self.slansky = slansky if slansky else algebra.slansky
        else:
            self.algebra = canonicalize_algebra(algebra)
            self.algebra_id = self.algebra
            self.slansky = slansky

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

            if self.algebra == "U1":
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

        # Special handling for U1 factors (singular Cartan matrix)
        try:
            self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
        except np.linalg.LinAlgError:
            self.cartan_matrix_inv = np.linalg.pinv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None
        self.D_int = self._compute_diagonal_metric()

    def _compute_diagonal_metric(self) -> np.ndarray:
        """Evaluates diagonal scaling matrix `D` for symmetrized metric `G`.

        Maps `G = A^(-1) D` to ensure exact rational arithmetic for
        non-simply laced root lengths.

        Returns:
            np.ndarray: Integer diagonal entries of the symmetrizing matrix
                `D`.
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
                sum(r[j] * self.cartan_matrix[j, i] for j in range(self.rank))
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
        slansky: bool = False,
    ) -> tuple[int, ...]:
        """Applies the `i`-th simple Weyl reflection to a Dynkin weight.

        Reflection corresponds to the `i`-th simple root.

        Args:
            weight (tuple[int, ...] | list[int]): Weight vector in Dynkin
                labels.
            i (int): Zero-indexed simple root index `0 <= i < rank`.
            slansky (bool, optional): If True, interprets input and formats
                output in the Slansky convention. Defaults to False.

        Returns:
            tuple[int, ...]: Reflected weight vector `w - w_i A_{i,*}`
                in Dynkin labels.
        """
        if slansky != self.slansky:
            if slansky:
                weight = dynkin_slansky_to_bourbaki(self.algebra, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.algebra, weight)

        w = np.array(weight)
        res = w - w[i] * self.cartan_matrix[i]
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.algebra, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.algebra, res_tup)
        return res_tup

    def dominant_weight_system(
        self,
        highest_weight: tuple[int, ...] | list[int],
        slansky: bool = False,
    ) -> list[tuple[int, ...]]:
        """Constructs system of dominant weights bounded by a highest weight.

        Iteratively subtracts positive roots.

        Args:
            highest_weight (tuple[int, ...] | list[int]): Dominant highest
                weight in Dynkin labels.
            slansky (bool, optional): If True, interprets input and formats
                output in the Slansky convention. Defaults to False.

        Returns:
            list[tuple[int, ...]]: Dominant weights in the weight system of
                `highest_weight`.
        """
        if slansky != self.slansky:
            if slansky:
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
        if slansky != self.slansky:
            if slansky:
                res = [dynkin_bourbaki_to_slansky(self.algebra, w) for w in res]
            else:
                res = [dynkin_slansky_to_bourbaki(self.algebra, w) for w in res]
        return res

    def get_orthogonal_simple_roots(self) -> sp.Matrix:
        """Constructs matrix of simple roots in an orthogonal basis.

        Returns:
            sp.Matrix: Matrix whose rows are the simple roots in the Euclidean
                orthogonal basis.

        Raises:
            NotImplementedError: If the orthogonal basis is not implemented
                for the algebra.
        """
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
            return sp.Matrix([[1, -1, 0], [-2, 1, 1]])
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
                f"Orthogonal basis for {self.algebra} not implemented."
            )

        if self.slansky:
            perm = dynkin_bourbaki_to_slansky(
                self.algebra, tuple(range(self.rank))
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
                weight = dynkin_slansky_to_bourbaki(self.algebra, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.algebra, weight)

        w = np.array(weight)
        res = np.dot(w, self.cartan_matrix_inv)
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
                res_tup = dynkin_bourbaki_to_slansky(self.algebra, res_tup)
            else:
                res_tup = dynkin_slansky_to_bourbaki(self.algebra, res_tup)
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
                root = dynkin_slansky_to_bourbaki(self.algebra, root)
            else:
                root = dynkin_bourbaki_to_slansky(self.algebra, root)

        r = np.array(root)
        res = np.dot(r, self.cartan_matrix)
        res_tup = tuple(res.tolist())

        if slansky != self.slansky:
            if slansky:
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
        coroots = sp.zeros(roots.rows, roots.cols)
        for i in range(n):
            row = roots.row(i)
            norm_sq = sum(x**2 for x in row)
            coroots[i, :] = 2 * row / norm_sq
        return coroots.pinv().T

    def get_orthogonal_positive_roots(self) -> list[tuple[sp.Expr, ...]]:
        """Returns positive roots evaluated in the orthogonal basis.

        Returns:
            list[tuple[sp.Expr, ...]]: Positive root vectors evaluated in the
                orthogonal basis.
        """
        pos_simple = self.get_positive_roots_simple()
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


def parse_algebra(algebra: str | RootSpace) -> RootSpace | None:
    """Instantiates a RootSpace given standard algebra name.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`
            instance.

    Returns:
        RootSpace | None: Instantiated `RootSpace`, or `None` if `algebra`
            is `"U1"`.
    """
    algebra = canonicalize_algebra(algebra)
    if algebra == "U1":
        return None  # U1 handler
    return RootSpace(algebra)


def orbit(
    root_space: RootSpace | str, weight: tuple | list, slansky: bool = False
) -> list:
    """Generates the complete Weyl orbit of a weight.

    Iterative application of simple Weyl reflections constructs the set of
    weights generated by the Weyl group.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        weight (tuple | list): Weight vector in Dynkin labels (or
            representation label/dimension).
        slansky (bool, optional): If True, interprets input and formats output
            in the Slansky convention. Defaults to False.

    Returns:
        list: Lexicographically sorted list of weight tuples in the Weyl orbit.
    """
    root_space = _coerce_root_space(root_space, slansky=slansky)
    if isinstance(weight, (str, int)):
        from .representations import resolve_representation

        weight = resolve_representation(root_space, weight, slansky=slansky)
    if slansky != root_space.slansky:
        if slansky:
            weight = dynkin_slansky_to_bourbaki(root_space.algebra, weight)
        else:
            weight = dynkin_bourbaki_to_slansky(root_space.algebra, weight)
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
                dynkin_bourbaki_to_slansky(root_space.algebra, w) for w in res
            ]
        else:
            return [
                dynkin_slansky_to_bourbaki(root_space.algebra, w) for w in res
            ]
    return res


def dim_orbit(
    root_space: RootSpace | str, weight: tuple | list, slansky: bool = False
) -> int:
    """Returns the cardinality of the Weyl orbit for a specified weight.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        weight (tuple | list): Weight vector in Dynkin labels (or
            representation label/dimension).
        slansky (bool, optional): If True, interprets `weight` in the Slansky
            convention. Defaults to False.

    Returns:
        int: Number of distinct weights in the Weyl orbit.
    """
    root_space = _coerce_root_space(root_space, slansky=slansky)
    if isinstance(weight, (str, int)):
        from .representations import resolve_representation

        weight = resolve_representation(root_space, weight, slansky=slansky)
    if slansky != root_space.slansky:
        if slansky:
            weight = dynkin_slansky_to_bourbaki(root_space.algebra, weight)
        else:
            weight = dynkin_bourbaki_to_slansky(root_space.algebra, weight)
    return len(orbit(root_space, weight, slansky=root_space.slansky))


def lowest_orbit(root_space: RootSpace | str, slansky: bool = False) -> list:
    """Constructs Weyl orbit of highest weight of minimal representation.

    The choice of Dynkin node strictly follows the Bourbaki convention.

    Args:
        root_space (RootSpace | str): Target `RootSpace` or algebra string.
        slansky (bool, optional): If True, formats the returned orbit weights
            in the Slansky convention. Defaults to False.

    Returns:
        list: Weyl orbit of the minimal representation highest weight.
    """
    root_space = _coerce_root_space(root_space, slansky=slansky)
    alg = root_space.algebra[0]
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
