"""
Lie algebra and representation theory toolkit.

This module implements root systems, Weyl reflections, weight generation, and
character computation for semi-simple Lie algebras. It mirrors much of the
functionality found in the Mathematica LieART package.
"""

import numpy as np
import collections
import sympy as sp
import itertools
from fractions import Fraction
from typing import Union


# --- Math Groundwork ---


class RootSpace:
    """
    Provides the algebraic structure of semi-simple Lie algebras, encapsulating
    their Cartan matrix, simple roots, positive roots, and Weyl reflections.
    """

    def __init__(self, alg_str):
        """
        Initializes the root space of a semi-simple Lie algebra specified by a
        Cartan type string, constructing its Cartan matrix natively using Bourbaki
        conventions. Supports product algebras separated by ' + ' (e.g. 'A2 + U1').
        """
        self.alg_str = alg_str

        if " + " in alg_str:
            components = alg_str.split(" + ")
            sub_spaces = [RootSpace(comp) for comp in components]
            self.rank = sum(s.rank for s in sub_spaces)
            self.cartan_matrix = np.zeros((self.rank, self.rank), dtype=int)
            idx = 0
            for s in sub_spaces:
                r = s.rank
                if r > 0:
                    self.cartan_matrix[idx : idx + r, idx : idx + r] = s.cartan_matrix
                    idx += r
        else:
            fam = alg_str[0]

            if alg_str == "D2":
                self.rank = 2
                self.cartan_matrix = np.array([[2, 0], [0, 2]], dtype=int)
            elif alg_str == "D1" or alg_str in ["A1", "B1", "C1"]:
                self.rank = 1
                self.cartan_matrix = np.array([[2]], dtype=int)
            elif alg_str == "U1":
                self.rank = 1
                self.cartan_matrix = np.array([[0]], dtype=int)
            elif alg_str == "D3":
                # Isomorphic to A3
                self.rank = 3
                self.cartan_matrix = np.array(
                    [[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=int
                )
            else:
                self.rank = int(alg_str[1:])
                n = self.rank
                A = np.zeros((n, n), dtype=int)
                np.fill_diagonal(A, 2)

                if fam == "A":
                    for i in range(n - 1):
                        A[i, i + 1] = -1
                        A[i + 1, i] = -1
                elif fam == "B":
                    for i in range(n - 2):
                        A[i, i + 1] = -1
                        A[i + 1, i] = -1
                    A[n - 2, n - 1] = -2  # Node n-1 is long
                    A[n - 1, n - 2] = -1  # Node n is short
                elif fam == "C":
                    for i in range(n - 2):
                        A[i, i + 1] = -1
                        A[i + 1, i] = -1
                    A[n - 2, n - 1] = -1  # Node n-1 is short
                    A[n - 1, n - 2] = -2  # Node n is long
                elif fam == "D":
                    A = np.zeros((n, n), dtype=int)
                    np.fill_diagonal(A, 2)
                    for i in range(n - 2):
                        A[i, i + 1] = -1
                        A[i + 1, i] = -1
                    # Node n-2 (index n-3) connects to n-1 (index n-2) and n (index n-1)
                    A[n - 3, n - 2] = -1
                    A[n - 2, n - 3] = -1
                    A[n - 3, n - 1] = -1
                    A[n - 1, n - 3] = -1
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
                        A[u, v] = -1
                        A[v, u] = -1
                elif alg_str == "F4":
                    # 1 - 2 => 3 - 4 (1,2 long, 3,4 short)
                    A = np.array(
                        [[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]],
                        dtype=int,
                    )
                elif alg_str == "G2":
                    # 1 => 2 (1 short, 2 long)
                    A = np.array([[2, -1], [-3, 2]], dtype=int)

                self.cartan_matrix = A

        # Special handling for U1 factors (singular Cartan matrix)
        try:
            self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
        except np.linalg.LinAlgError:
            self.cartan_matrix_inv = np.linalg.pinv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None
        self.D_int = self._compute_D_int()

    def _compute_D_int(self):
        from fractions import Fraction

        n = self.rank
        A = self.cartan_matrix
        if n == 0:
            return np.array([], dtype=int)
        D_diag = [Fraction(1, 1)] * n
        unvisited = set(range(n))
        while unvisited:
            start = unvisited.pop()
            queue = [start]
            while queue:
                i = queue.pop(0)
                for j in range(n):
                    if A[i, j] != 0 and j in unvisited:
                        D_diag[j] = D_diag[i] * Fraction(int(A[j, i]), int(A[i, j]))
                        unvisited.remove(j)
                        queue.append(j)

        lcm = np.lcm.reduce([x.denominator for x in D_diag])
        return np.array([int(x * lcm) for x in D_diag], dtype=int)

    def get_positive_roots_simple(self):
        """
        Constructs the positive roots expressed in the basis of simple roots by
        iteratively adding simple roots and verifying containment within the root system.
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
                c_dot_A_col_i = sum(
                    r[j] * self.cartan_matrix[j, i] for j in range(self.rank)
                )
                new_r = list(r)
                new_r[i] -= c_dot_A_col_i

                if all(x >= 0 for x in new_r) and any(x > 0 for x in new_r):
                    rtup = tuple(new_r)
                    if rtup not in positive_roots:
                        positive_roots.add(rtup)
                        queue.append(rtup)

        self._positive_roots_simple = list(positive_roots)
        return self._positive_roots_simple

    def get_positive_roots_dynkin(self):
        """
        Constructs the positive roots expressed in Dynkin labels via the inner product
        with the simple coroots.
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

    def weyl_reflect(self, weight, i):
        """
        Applies the Weyl reflection corresponding to the i-th simple root on a given
        weight represented in Dynkin labels.
        """
        w = np.array(weight)
        res = w - w[i] * self.cartan_matrix[i]
        return tuple(res.tolist())

    def dominant_weight_system(self, highest_weight):
        """
        Constructs the system of dominant weights bounded by a highest weight by
        iteratively subtracting positive roots.
        """
        pos_roots_d = self.get_positive_roots_dynkin()
        dominant_weights = {tuple(highest_weight)}
        queue = collections.deque([tuple(highest_weight)])

        while queue:
            w = queue.popleft()
            for r in pos_roots_d:
                new_w = tuple(w[i] - r[i] for i in range(self.rank))
                if all(
                    new_w[i] >= 0
                    for i in range(self.rank)
                    if self.cartan_matrix[i, i] > 0
                ):
                    if new_w not in dominant_weights:
                        dominant_weights.add(new_w)
                        queue.append(new_w)

        return list(dominant_weights)

    def get_orthogonal_simple_roots(self):
        """
        Constructs an explicit matrix of simple roots embedded in an orthogonal basis.
        """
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
            return sp.Matrix(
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
        else:
            raise NotImplementedError(
                f"Orthogonal basis for {self.alg_str} not implemented."
            )

    def get_omega_matrix(self):
        """
        Computes the Omega matrix mapping weights from the Dynkin basis to the
        orthogonal basis.
        """
        roots = self.get_orthogonal_simple_roots()
        n = self.rank
        coroots = sp.zeros(roots.rows, roots.cols)
        for i in range(n):
            row = roots.row(i)
            norm_sq = sum(x**2 for x in row)
            coroots[i, :] = 2 * row / norm_sq
        # OmegaMatrix = Transpose(PseudoInverse(Transpose(coroots)))
        return coroots.pinv().T

    def get_orthogonal_positive_roots(self):
        """
        Returns the set of positive roots evaluated in the orthogonal basis.
        """
        pos_simple = self.get_positive_roots_simple()
        simple_ort = self.get_orthogonal_simple_roots()
        roots_ort = []
        for r in pos_simple:
            c = sp.Matrix(r).T
            root = c * simple_ort
            roots_ort.append(tuple(root.tolist()[0]))
        return roots_ort


class Representation:
    """
    Implements the computation of weights and their multiplicities for a
    finite-dimensional representation of a Lie algebra.
    """

    def __init__(self, root_space: RootSpace, highest_weight: list):
        """
        Initializes a representation defined by its highest weight, constructing
        the associated inner product metric.
        """
        self.rs = root_space
        self.highest_weight = tuple(highest_weight)
        self._multiplicities = {}
        self._build_G_matrix()

        self.dominant_weights = self.rs.dominant_weight_system(self.highest_weight)

        def level(w):
            diff_dynkin = np.array(self.highest_weight) - np.array(w)
            c = np.dot(diff_dynkin, self.rs.cartan_matrix_inv)
            return round(sum(c))

        self.dominant_weights.sort(key=level)

    def _build_G_matrix(self):
        A = self.rs.cartan_matrix
        n = self.rs.rank
        D_diag = [Fraction(1, 1)] * n
        unvisited = set(range(n))

        while unvisited:
            start = unvisited.pop()
            queue = [start]

            while queue:
                i = queue.pop(0)
                for j in range(n):
                    if A[i, j] != 0 and j in unvisited:
                        D_diag[j] = D_diag[i] * Fraction(int(A[j, i]), int(A[i, j]))
                        unvisited.remove(j)
                        queue.append(j)

        lcm = np.lcm.reduce([x.denominator for x in D_diag])
        D_diag_int = [int(x * lcm) for x in D_diag]

        A_sp = sp.Matrix(A.tolist())
        D_sp = sp.diag(*D_diag_int)

        try:
            self.G_sp = A_sp.inv() * D_sp
            self.G = np.array(self.G_sp.tolist(), dtype=float)
        except ValueError:
            self.G_sp = A_sp.pinv() * D_sp
            self.G = np.array(self.G_sp.tolist(), dtype=float)

    def inner_product(self, w1, w2):
        """
        Computes the inner product between two weights in the Dynkin basis using
        the Cartan metric (floating point for performance).
        """
        v1 = np.array(w1, dtype=float)
        v2 = np.array(w2, dtype=float)
        return float(np.dot(v1, np.dot(self.G, v2)))

    def exact_inner_product(self, w1, w2):
        """
        Computes the exact rational inner product between two weights in the Dynkin basis
        using the exact SymPy Cartan metric.
        """
        v1 = sp.Matrix(w1).T
        v2 = sp.Matrix(w2)
        return (v1 * self.G_sp * v2)[0, 0]

    def reflect_to_dominant(self, w):
        """
        Sequentially applies Weyl reflections on coordinates with negative Dynkin
        labels until the resulting weight lies in the dominant Weyl chamber.
        """
        curr = tuple(w)
        while not all(
            curr[i] >= 0 for i in range(self.rs.rank) if self.rs.cartan_matrix[i, i] > 0
        ):
            for i in range(self.rs.rank):
                if self.rs.cartan_matrix[i, i] > 0 and curr[i] < 0:
                    curr = self.rs.weyl_reflect(curr, i)
        return curr

    def weight_multiplicity_dominant(self, dom_w):
        """
        Computes the multiplicity of a dominant weight using Freudenthal's
        multiplicity formula evaluated recursively.
        """
        if dom_w in self._multiplicities:
            return self._multiplicities[dom_w]

        if dom_w == self.highest_weight:
            self._multiplicities[dom_w] = sp.Rational(1)
            return sp.Rational(1)

        rho = tuple([1] * self.rs.rank)
        lambda_rho = tuple(x + y for x, y in zip(self.highest_weight, rho))
        mu_rho = tuple(x + y for x, y in zip(dom_w, rho))

        denom = self.inner_product(lambda_rho, lambda_rho) - self.inner_product(
            mu_rho, mu_rho
        )
        if denom == 0:
            return sp.Rational(0)

        total = sp.Rational(0)
        pos_roots_d = self.rs.get_positive_roots_dynkin()

        for alpha in pos_roots_d:
            k = 1
            while True:
                w_k = tuple(dom_w[i] + k * alpha[i] for i in range(self.rs.rank))
                ref_w_k = self.reflect_to_dominant(w_k)
                if ref_w_k not in self.dominant_weights:
                    break
                m_wk = self.weight_multiplicity_dominant(ref_w_k)
                if m_wk == 0:
                    break
                term = m_wk * self.inner_product(w_k, alpha)
                total += term
                k += 1

        mult = int(round((2 * total) / denom))
        self._multiplicities[dom_w] = mult
        return mult

    def generate_full_weight_system(self):
        """
        Generates the complete set of weights and their associated multiplicities
        by constructing the full Weyl orbits of the dominant weights.
        """
        system = []
        for dom_w in self.dominant_weights:
            m = self.weight_multiplicity_dominant(dom_w)
            if m > 0:
                orbit = {dom_w}
                queue = collections.deque([dom_w])
                while queue:
                    w = queue.popleft()
                    for i in range(self.rs.rank):
                        if w[i] != 0:
                            new_w = self.rs.weyl_reflect(w, i)
                            if new_w not in orbit:
                                orbit.add(new_w)
                                queue.append(new_w)
                for w in orbit:
                    system.append((w, m))
        return system

    def generate_orthogonal_weight_system(self):
        """
        Maps the full weight system from the Dynkin basis to the orthogonal basis
        using the Omega matrix.
        """
        system = self.generate_full_weight_system()
        omega = self.rs.get_omega_matrix()
        ort_system = []
        for w, m in system:
            c = sp.Matrix(w).T
            w_ort = c * omega
            ort_system.append((tuple(w_ort.tolist()[0]), m))
        return ort_system

    def __mul__(self, other):
        if isinstance(other, Representation):
            return decompose_product(self, other)
        return NotImplemented


# --- LieART Logic Functions ---


def weyl_dimension(root_space: RootSpace, highest_weight: tuple) -> int:
    """
    Computes the dimension of the irreducible representation specified by a
    highest weight $\lambda$ via the Weyl dimension formula. The implementation
    scales the inner products by the diagonal Cartan metric to account for
    non-simply laced root systems, computing the product over all positive roots natively.
    """
    rho = np.ones(root_space.rank, dtype=int)
    hw_rho = np.array(highest_weight) + rho
    pos_roots_simple = root_space.get_positive_roots_simple()

    if not pos_roots_simple:
        return 1

    pos_roots_matrix = np.array(pos_roots_simple)  # shape: (num_roots, n)
    D_int = root_space.D_int
    hw_rho_scaled = hw_rho * D_int
    rho_scaled = rho * D_int

    num_dots = np.dot(pos_roots_matrix, hw_rho_scaled).astype(object)
    den_dots = np.dot(pos_roots_matrix, rho_scaled).astype(object)

    num = np.prod(num_dots)
    den = np.prod(den_dots)
    return int(num // den)


def casimir_invariant(root_space: RootSpace, highest_weight: tuple) -> sp.Rational:
    """
    Computes the quadratic Casimir invariant $C_2(\lambda)$ for the representation
    with highest weight $\lambda$. Evaluates the inner product
    $\\frac{1}{2}\\langle \\lambda, \\lambda+2\\rho\\rangle$ in the Dynkin basis
    using the Cartan metric $G$.
    """
    rep = Representation(root_space, highest_weight)
    rho = tuple([1] * root_space.rank)
    highest_weight_plus_2rho = tuple(
        highest_weight[i] + 2 * rho[i] for i in range(root_space.rank)
    )
    val = rep.exact_inner_product(highest_weight, highest_weight_plus_2rho)
    return sp.Rational(val, 2)


def index_of(root_space: RootSpace, highest_weight: tuple) -> int:
    """
    Computes the Dynkin index of an irreducible representation,
    $I = \\frac{\\dim(\\lambda)}{\\dim(G)} 2 C_2(\\lambda)$.
    """
    dim = weyl_dimension(root_space, highest_weight)
    casimir = casimir_invariant(root_space, highest_weight)
    dim_adj = dim_of(root_space.alg_str)

    idx = (dim * casimir * 2) / dim_adj
    return int(idx)


def orbit(root_space: RootSpace, weight: tuple) -> list:
    """
    Generates the complete Weyl orbit of a weight. Iterative application of
    simple Weyl reflections constructs the set of weights generated by the Weyl group.
    """
    orbit_set = {tuple(weight)}
    queue = collections.deque([tuple(weight)])

    while queue:
        w = queue.popleft()
        for i in range(root_space.rank):
            if w[i] != 0:
                new_w = root_space.weyl_reflect(w, i)
                if new_w not in orbit_set:
                    orbit_set.add(new_w)
                    queue.append(new_w)

    # Sort lexicographically for deterministic output
    return sorted(list(orbit_set), reverse=True)


def dim_orbit(root_space: RootSpace, weight: tuple) -> int:
    """
    Returns the cardinality of the Weyl orbit for a specified weight.
    """
    return len(orbit(root_space, weight))


def lowest_orbit(root_space: RootSpace) -> list:
    """
    Constructs the Weyl orbit of the highest weight defining the minimal-dimensional
    representation. The choice of Dynkin node strictly follows the Bourbaki convention.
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

    return orbit(root_space, tuple(hw))


def parse_algebra(alg_str):
    """
    Instantiates a RootSpace object given the standard string name of the algebra.
    """
    if alg_str == "U1":
        return None  # U1 handler
    return RootSpace(alg_str)


def dim_of(algebra_name: str) -> int:
    """
    Returns the adjoint dimension of the specified Lie algebra.
    """
    import math

    if algebra_name == "U1":
        return 1
    fam = algebra_name[0]
    try:
        n = int(algebra_name[1:])
    except ValueError:
        pass
    if fam == "A":
        return n * (n + 2)
    elif fam == "B":
        return n * (2 * n + 1)
    elif fam == "C":
        return n * (2 * n + 1)
    elif fam == "D":
        return n * (2 * n - 1)
    elif algebra_name == "G2":
        return 14
    elif algebra_name == "F4":
        return 52
    elif algebra_name == "E6":
        return 78
    elif algebra_name == "E7":
        return 133
    elif algebra_name == "E8":
        return 248
    raise ValueError(f"Unknown algebra: {algebra_name}")


def rank_of(algebra_name: str) -> int:
    """
    Returns the rank of the specified Lie algebra or a direct sum of Lie algebras.
    """
    if algebra_name == "U1":
        return 1
    if algebra_name in ["G2", "F4", "E6", "E7", "E8"]:
        return int(algebra_name[1])
    # Handle composite representation e.g. "A1 + A1"
    if " + " in algebra_name:
        return sum(rank_of(a) for a in algebra_name.split(" + "))
    return int(algebra_name[1:])


def dynkin_bourbaki_to_slansky(algebra_name: str, labels: tuple) -> tuple:
    """
    Converts a tuple of Dynkin labels from the standard Bourbaki numbering convention
    to the Slansky numbering convention. While identical for the classical algebras
    (A, B, C, D) and F4, the function correctly maps the specific permutations required
    for the exceptional algebras $E_6$, $E_7$, $E_8$, and $G_2$.
    """
    if isinstance(labels, list):
        labels = tuple(labels)

    alg = algebra_name.strip()
    if alg == "E6":
        # Bourbaki: 1-3-4-5-6 with 2 attached to 3
        # Slansky: 1-2-3-4-5 with 6 attached to 3
        # Map B -> S: B1->S1, B3->S2, B4->S3, B5->S4, B6->S5, B2->S6
        # So S = (B1, B3, B4, B5, B6, B2)
        return (labels[0], labels[2], labels[3], labels[4], labels[5], labels[1])
    elif alg == "E7":
        # Bourbaki: 1-3-4-5-6-7 with 2 attached to 3
        # Slansky: 1-2-3-4-5-6 with 7 attached to 3
        return (
            labels[0],
            labels[2],
            labels[3],
            labels[4],
            labels[5],
            labels[6],
            labels[1],
        )
    elif alg == "E8":
        # Bourbaki: 1-3-4-5-6-7-8 with 2 attached to 3
        # Slansky: 1-2-3-4-5-6-7 with 8 attached to 3
        return (
            labels[0],
            labels[2],
            labels[3],
            labels[4],
            labels[5],
            labels[6],
            labels[7],
            labels[1],
        )
    elif alg == "G2":
        # Bourbaki: 1 is short, 2 is long
        # Slansky: 1 is long, 2 is short
        return (labels[1], labels[0])
    return labels


def dynkin_slansky_to_bourbaki(algebra_name: str, labels: tuple) -> tuple:
    """
    Converts a tuple of Dynkin labels from the Slansky numbering convention
    to the standard Bourbaki numbering convention.
    """
    if isinstance(labels, list):
        labels = tuple(labels)

    alg = algebra_name.strip()
    if alg == "E6":
        # Inverse of B -> S
        # B = (S1, S6, S2, S3, S4, S5)
        return (labels[0], labels[5], labels[1], labels[2], labels[3], labels[4])
    elif alg == "E7":
        return (
            labels[0],
            labels[6],
            labels[1],
            labels[2],
            labels[3],
            labels[4],
            labels[5],
        )
    elif alg == "E8":
        return (
            labels[0],
            labels[7],
            labels[1],
            labels[2],
            labels[3],
            labels[4],
            labels[5],
            labels[6],
        )
    elif alg == "G2":
        return (labels[1], labels[0])
    return labels


def find_lie_algebras_by_dimension(d: int, r: int = None, include_u1: bool = False):
    """
    Identifies combinations of semi-simple Lie algebras (and optionally u(1) factors)
    such that their total adjoint dimension equals the target d.
    """
    import math

    valid_algebras = []
    if include_u1:
        valid_algebras.append("U1")
    for n in range(1, math.floor(math.sqrt(d + 1)) + 1):
        if n * (n + 2) <= d:
            valid_algebras.append(f"A{n}")
    for n in range(2, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n + 1) <= d:
            valid_algebras.append(f"B{n}")
    for n in range(3, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n + 1) <= d:
            valid_algebras.append(f"C{n}")
    for n in range(2, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n - 1) <= d:
            valid_algebras.append(f"D{n}")
    for exc in ["G2", "F4", "E6", "E7", "E8"]:
        if dim_of(exc) <= d:
            valid_algebras.append(exc)

    dims = [dim_of(a) for a in valid_algebras]
    rks = [rank_of(a) for a in valid_algebras]

    sols = []

    # Recursive backtracking to find combinations that exactly sum to d
    def find_combinations(idx, current_dim_sum, current_rank_sum, current_mults):
        if current_dim_sum == d:
            if r is None or current_rank_sum == r:
                # We reached the end of valid_algebras but found a valid sum earlier
                # Pad the rest with 0s
                full_mults = current_mults + [0] * (
                    len(valid_algebras) - len(current_mults)
                )
                sols.append(full_mults)
            return

        if idx >= len(valid_algebras) or current_dim_sum > d:
            return

        dim = dims[idx]
        rk = rks[idx]
        max_mult = (d - current_dim_sum) // dim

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
        for a, count in zip(valid_algebras, sol):
            config_list.extend([a] * count)
        # Check if D3 is present, if so, we can also suggest A3 and vice-versa
        # But for now we just sort and join
        config_list.sort()
        configs.append(" + ".join(config_list))

    # Unique and sort by complexity
    configs = sorted(list(set(configs)), key=lambda x: (len(x.split(" + ")), x))
    return configs


class RepSum(dict):
    """
    The `RepSum` class models a formal sum of irreducible representations of a semi-simple Lie algebra, functioning as a dictionary that maps the highest weight of each irreducible representation to its integer multiplicity. Standard algebraic operations such as scalar multiplication and addition are natively supported, and the string formatting provides a strict LaTeX representation while remaining fully compatible with dictionary methods for programmatic evaluation.
    """

    def __init__(self, root_space, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.root_space = root_space

    def __add__(self, other):
        if not isinstance(other, RepSum):
            raise TypeError("Can only add RepSum to RepSum.")
        if self.root_space.alg_str != other.root_space.alg_str:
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
        if not isinstance(other, RepSum):
            raise TypeError("Can only subtract RepSum from RepSum.")
        if self.root_space.alg_str != other.root_space.alg_str:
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
        if not isinstance(scalar, int):
            raise TypeError("Scalar multiplication must be an integer.")
        res = RepSum(self.root_space)
        for w, m in self.items():
            res[w] = m * scalar
        return res

    def __mul__(self, scalar):
        return self.__rmul__(scalar)

    def __str__(self):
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
        return self.__str__()


def decompose_product(rep1: Representation, rep2: Representation) -> RepSum:
    """
    Computes the Clebsch--Gordan decomposition of a tensor product of two irreducible
    representations via Klimyk's formula. Shifts the full weight system of the first
    representation by the Weyl vector and the highest weight of the second representation.
    The algorithm reflects each resulting weight into the dominant Weyl chamber, tracking
    the parity of the number of reflections to adjust the multiplicity.
    """
    if rep1.rs.alg_str != rep2.rs.alg_str:
        raise ValueError("Representations must belong to the same root space.")

    rs = rep1.rs
    system1 = rep1.generate_full_weight_system()
    hw2 = np.array(rep2.highest_weight)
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

    return result


def decompose_irrep(
    rep: Representation, target_root_space: RootSpace, projection_matrix: np.ndarray
) -> RepSum:
    """
    Branches an irreducible representation of a Lie algebra into a regular subalgebra.
    Projects the full weight system of the representation using the specified projection
    matrix. Iteratively identifies the highest weight in the projected system and subtracts
    the full weight system of the corresponding subalgebra representation.
    """
    mapped_hw = tuple(
        int(round(x)) for x in np.dot(projection_matrix, rep.highest_weight)
    )
    W = np.eye(target_root_space.rank, dtype=int)
    curr = list(mapped_hw)
    while True:
        changed = False
        for i in range(target_root_space.rank):
            if curr[i] < 0 and target_root_space.cartan_matrix[i, i] > 0:
                R = np.eye(target_root_space.rank, dtype=int)
                R[:, i] -= target_root_space.cartan_matrix[i, :]
                W = np.dot(R, W)
                curr = target_root_space.weyl_reflect(curr, i)
                changed = True
        if not changed:
            break

    projection_matrix = np.dot(W, projection_matrix)

    system = rep.generate_full_weight_system()
    projected_counts = collections.Counter()

    for w, m in system:
        w_proj = tuple(int(round(x)) for x in np.dot(projection_matrix, w))
        projected_counts[w_proj] += m

    result = RepSum(target_root_space)

    while projected_counts:
        dominant_weights = [
            w
            for w, count in projected_counts.items()
            if count > 0
            and all(
                w[i] >= 0
                for i in range(len(w))
                if target_root_space.cartan_matrix[i, i] > 0
            )
        ]
        if not dominant_weights:
            break

        def level(w):
            return sum(np.dot(w, target_root_space.cartan_matrix_inv))

        dominant_weights.sort(key=level, reverse=True)
        hw = dominant_weights[0]
        mult = projected_counts[hw]

        # print(f"Peeling {hw} with mult {mult}")
        result[hw] = result.get(hw, 0) + mult

        sub_rep = Representation(target_root_space, hw)
        sub_system = sub_rep.generate_full_weight_system()

        for sw, sm in sub_system:
            projected_counts[sw] -= sm * mult
            if projected_counts[sw] == 0:
                del projected_counts[sw]

    return result


def decompose_representation(
    origin_algebra: str,
    target_algebra: str,
    dynkin_label: tuple,
    slanski: bool = False,
    embedding_type: str = None,
    embedding_index: int = 0,
) -> dict:
    r"""
    Computes the branching rule of an irreducible representation of a Lie algebra $\mathfrak{g}$ into representations of a regular or special maximal subalgebra $\mathfrak{h}$ via the peeling algorithm.

    Given a highest weight $\Lambda_{\mathfrak{g}}$, the algorithm evaluates the full weight system of the representation by computing Weyl orbits and Freudenthal multiplicities. A projection matrix $P$ maps every origin weight $w$ to a projected weight $P w$ in the weight space of $\mathfrak{h}$.

    Isolating the direct sum components of $\mathfrak{h}$ requires iteratively identifying the highest weight in the projected pool, generating its full target weight system, and subtracting these weights with their multiplicities from the pool until exhaustion. The procedure returns a dictionary mapping the highest weights of the extracted $\mathfrak{h}$-representations to their multiplicities. For product subalgebras $\mathfrak{h}_1 \oplus \mathfrak{h}_2$, the keys are partitioned into nested tuples corresponding to each semisimple factor. Any $U(1)$ factors are explicitly separated as 1-tuples representing the $U(1)$ charge.

    Setting `slanski=True` interprets the input highest weight and formats the output Dynkin labels according to the Slansky numbering convention. All internal algebraic evaluations strictly adhere to the Bourbaki convention.
    """
    if slanski:
        dynkin_label = dynkin_slansky_to_bourbaki(origin_algebra, dynkin_label)

    orig_rs = RootSpace(origin_algebra)
    orig_rep = Representation(orig_rs, dynkin_label)

    targ_rs = RootSpace(target_algebra)
    proj_mat = projection_matrix(
        origin_algebra,
        target_algebra,
        embedding_type=embedding_type,
        embedding_index=embedding_index,
    )

    rep_sum = decompose_irrep(orig_rep, targ_rs, proj_mat)

    comps = [s.strip() for s in target_algebra.split("+") if s.strip()]
    ranks = []
    for comp in comps:
        if comp == "U1":
            ranks.append(1)
        else:
            ranks.append(rank_of(comp))

    result = {}
    for w, m in rep_sum.items():
        chunked_w = []
        curr = 0
        for comp, r in zip(comps, ranks):
            chunk = w[curr : curr + r]
            if slanski and comp != "U1":
                chunk = dynkin_bourbaki_to_slansky(comp, chunk)
            chunked_w.append(tuple(int(x) for x in chunk))
            curr += r

        if len(chunked_w) == 1:
            final_key = chunked_w[0]
        else:
            final_key = tuple(chunked_w)

        result[final_key] = m

    return result


def get_conjugate_weight(weight: tuple, algebra_name: str) -> tuple:
    """
    Computes the highest weight of the conjugate representation $\\bar{\\lambda}$
    corresponding to the irreducible representation defined by the highest weight $\\lambda$.
    The conjugation automorphism is explicitly applied onto the Dynkin labels, operating
    natively within the Bourbaki convention.
    """
    if algebra_name == "U1":
        return tuple(-x for x in weight)

    fam = algebra_name[0]
    n = int(algebra_name[1:]) if len(algebra_name) > 1 else 0

    if fam == "A":
        return tuple(weight[::-1])
    elif fam == "D" and n % 2 != 0:
        return tuple(list(weight[:-2]) + [weight[-1], weight[-2]])
    elif fam == "E" and n == 6:
        # Bourbaki E6 conjugation swaps nodes 1 <-> 6, 3 <-> 5
        return (weight[5], weight[1], weight[4], weight[3], weight[2], weight[0])

    # B, C, F, G, E7, E8, and even-n D are self-conjugate
    return tuple(weight)


def get_conjugate_irrep(
    rep: Union[tuple, "RepSum"], algebra_name: str = None
) -> Union[tuple, "RepSum"]:
    """
    Evaluates the conjugation transformation over a representation structure, serving as the
    LieART equivalent to `Bar` and `ConjugateIrrep`. Maps the conjugation automorphism across
    the entire weight space, translating the keys $\\lambda \\to \\bar{\\lambda}$ while
    preserving the multiplicities.
    """
    if isinstance(rep, RepSum):
        result = RepSum(rep.root_space)
        alg = rep.root_space.alg_str
        for w, m in rep.items():
            result[get_conjugate_weight(w, alg)] = m
        return result
    else:
        if algebra_name is None:
            raise ValueError("algebra_name must be provided for tuple weights.")
        return get_conjugate_weight(rep, algebra_name)


def is_real_irrep(weight: tuple, algebra_name: str) -> bool:
    """
    Assesses whether an irreducible representation is real (or pseudo-real) by verifying
    if it is invariant under the conjugation automorphism $\\bar{\\lambda} = \\lambda$.
    """
    return tuple(weight) == get_conjugate_weight(weight, algebra_name)


def is_complex_irrep(weight: tuple, algebra_name: str) -> bool:
    """
    Assesses whether an irreducible representation is complex by verifying if it transforms
    under the conjugation automorphism $\\bar{\\lambda} \\neq \\lambda$.
    """
    return tuple(weight) != get_conjugate_weight(weight, algebra_name)


def adjoint_highest_weight(alg_str: str) -> tuple:
    """
    Returns the Dynkin labels of the highest weight of the adjoint representation
    for a given algebra, strictly adhering to the Bourbaki convention.
    """
    if alg_str == "U1":
        return (0,)
    fam = alg_str[0]
    n = rank_of(alg_str)
    hw = [0] * n
    if fam == "A":
        if n == 1:
            hw[0] = 2
        else:
            hw[0] = 1
            hw[-1] = 1
    elif fam == "B":
        if n == 2:
            hw[1] = 2
        else:
            hw[1] = 1
    elif fam == "C":
        hw[0] = 2
    elif fam == "D":
        if n == 2:
            hw[0] = 2
        else:
            hw[1] = 1
    elif fam == "E":
        if n == 6:
            hw[1] = 1
        elif n == 7:
            hw[0] = 1
        elif n == 8:
            hw[7] = 1
    elif fam == "F":
        hw[0] = 1
    elif fam == "G":
        hw[1] = 1
    return tuple(hw)


class _ParametrizedSpecialEmbeddings:
    r"""
    Encodes the infinite parameterized families of maximal special embeddings (S-subalgebras)
    for classical Lie algebras. It generates the topological mapping matrices across families
    such as $A_{2k} \supset B_k$ and $C_t \supset C_m \oplus D_s$.
    """

    @staticmethod
    def generate(algebra_str):
        import re
        import numpy as np

        match = re.match(r"^([A-G])(\d+)$", algebra_str)
        if not match:
            return []
        family = match.group(1)
        rank = int(match.group(2))

        class SafeList(list):
            def append(self, item):
                try:
                    name, mat = item
                    _ = np.array(mat)
                    super().append((name, np.array(mat)))
                except Exception as e:
                    print(f"FAILED {name}: {e}")
                    raise e

        results = SafeList()

        if family == "A":
            # A_{2k} -> B_k (and C_2 for k=2 since B_2 = C_2, A1 for k=1 since B_1 = A_1)
            if rank % 2 == 0:
                k = rank // 2
                if k >= 1:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.extend([0, 0])
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 1) + [2, 2] + [0] * (k - 1))

                    if k == 1:
                        # B1 is isomorphic to A1
                        results.append(("A1", p))
                    elif k == 2:
                        # B2 is isomorphic to C2, but the paper lists it as C2.
                        # The Dynkin labels for C2 are swapped relative to B2: (spinor, vector) instead of (vector, spinor).
                        # We swap the rows of the projection matrix to yield C2 labels directly.
                        p = [p[1], p[0]]
                        results.append(("C2", p))
                    else:
                        results.append((f"B{k}", p))
            # A_{2k-1} -> C_k and D_k
            if rank % 2 == 1:
                k = (rank + 1) // 2
                if k >= 2:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.append(0)
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 1) + [1] + [0] * (k - 1))
                    results.append((f"C{k}", p))
                if k >= 4:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.append(0)
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 2) + [1, 2, 1] + [0] * (k - 2))
                    results.append((f"D{k}", p))
            # A_{st+s+t} -> A_s + A_t
            for s in range(1, rank):
                for t in range(1, s + 1):
                    if rank == s * t + s + t:
                        mat = np.eye(s, dtype=int).tolist()
                        for _ in range(2, t + 2):
                            for row in mat:
                                row.append(0)
                            id_s = np.eye(s, dtype=int).tolist()
                            for j, row in enumerate(mat):
                                row.extend(id_s[j])
                        for i in range(1, t + 1):
                            row = [0] * ((i - 1) * (s + 1))
                            row.extend(list(range(1, s + 2)))
                            row.extend(list(range(s, 0, -1)))
                            row.extend(
                                [0] * (s * t + s + t - (2 * s + 1) - (i - 1) * (s + 1))
                            )
                            mat.append(row)
                        results.append((f"A{s} + A{t}", mat))

        elif family == "B":
            # B_n -> A_1
            if rank >= 4:
                mat = [k * (2 * rank - k + 1) for k in range(1, rank)]
                mat.append(rank * (rank + 1) // 2)
                results.append(("A1", [mat]))
            # B_{5s+2} -> B_s + C_2 (and C_2 + B_s)
            if (rank - 2) % 5 == 0:
                s = (rank - 2) // 5
                if s >= 3:
                    m, n = 2 * s + 1, 5
                    n_3_2 = (n - 3) // 2
                    q = np.eye(n_3_2, dtype=int).tolist()
                    for row in q:
                        row.extend([0, 0])
                    rev_id = np.fliplr(np.eye(n_3_2, dtype=int)).tolist()
                    for i, row in enumerate(q):
                        row.extend(rev_id[i])
                    q.append([0] * n_3_2 + [2, 2] + [0] * n_3_2)
                    for row in q:
                        row.append(0)

                    b = np.eye(n_3_2, dtype=int).tolist()
                    for row in b:
                        row.append(0)
                    b.append([0] * n_3_2 + [1])

                    bottom = [list(row) for row in q]
                    for _ in range(2, (m - 1) // 2 + 1):
                        for i in range(len(bottom)):
                            bottom[i].extend(q[i])
                    for i in range(len(bottom)):
                        bottom[i].extend(b[i])

                    mat = []
                    for row_idx in range(1, (m - 1) // 2):
                        r = (
                            [0] * (n * (row_idx - 1))
                            + list(range(1, n + 1))
                            + list(range(n - 1, 0, -1))
                        )
                        r.extend(
                            [0] * ((m * n - 1) // 2 - n * (row_idx - 1) - (2 * n - 1))
                        )
                        mat.append(r)

                    last_row = [0] * ((m * n - 1) // 2 - n - (n - 1) // 2)
                    last_row.extend(list(range(2, 2 * n - 1, 2)))
                    last_row.extend([2 * n] * ((n - 1) // 2))
                    last_row.append(n)
                    mat.append(last_row)
                    mat.extend(bottom)
                    results.append((f"B{s} + C2", mat))
                    results.append((f"C2 + B{s}", mat[s:] + mat[:s]))

            # B_{2st+s+t} -> B_s + B_t (and B_t + B_s)
            for s in range(3, rank):
                for t in range(2, s + 1):
                    if rank == 2 * s * t + s + t:
                        m, n = 2 * s + 1, 2 * t + 1
                        n_3_2 = (n - 3) // 2
                        q = np.eye(n_3_2, dtype=int).tolist()
                        for row in q:
                            row.extend([0, 0])
                        rev_id = np.fliplr(np.eye(n_3_2, dtype=int)).tolist()
                        for i, row in enumerate(q):
                            row.extend(rev_id[i])
                        q.append([0] * n_3_2 + [2, 2] + [0] * n_3_2)
                        for row in q:
                            row.append(0)

                        b = np.eye(n_3_2, dtype=int).tolist()
                        for row in b:
                            row.append(0)
                        b.append([0] * n_3_2 + [1])

                        bottom = [list(row) for row in q]
                        for _ in range(2, (m - 1) // 2 + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(q[i])
                        for i in range(len(bottom)):
                            bottom[i].extend(b[i])

                        mat = []
                        for row_idx in range(1, (m - 1) // 2):
                            r = (
                                [0] * (n * (row_idx - 1))
                                + list(range(1, n + 1))
                                + list(range(n - 1, 0, -1))
                            )
                            r.extend(
                                [0]
                                * ((m * n - 1) // 2 - n * (row_idx - 1) - (2 * n - 1))
                            )
                            mat.append(r)

                        last_row = [0] * ((m * n - 1) // 2 - n - (n - 1) // 2)
                        last_row.extend(list(range(2, 2 * n - 1, 2)))
                        last_row.extend([2 * n] * ((n - 1) // 2))
                        last_row.append(n)
                        mat.append(last_row)
                        mat.extend(bottom)
                        results.append((f"B{s} + B{t}", mat))
                        if s != t:
                            results.append((f"B{t} + B{s}", mat[s:] + mat[:s]))

        elif family == "C":
            if rank % 2 == 0:
                # C_{2k} -> D_k + A_1
                k = rank // 2
                if k >= 4:
                    mat = np.zeros((k + 1, rank), dtype=int)
                    for i in range(k - 1):
                        mat[i, i] = 1
                        mat[i, i + k] = 1
                    mat[k - 1, k - 2] = 1
                    mat[k - 1, k - 1 : rank - 2] = 2
                    mat[k - 1, rank - 2] = 3
                    mat[k - 1, rank - 1] = 4
                    mat[k, :k] = np.arange(1, k + 1)
                    mat[k, k : rank - 1] = np.arange(k - 1, 0, -1)
                    mat[k, rank - 1] = 0
                    results.append((f"D{k} + A1", mat))
            else:
                # C_{2k+1} -> B_k + A_1
                k = (rank - 1) // 2
                if k >= 3:
                    mat = np.zeros((k + 1, rank), dtype=int)
                    mat[0, :] = np.arange(1, rank + 1)
                    for i in range(1, k):
                        mat[i, i - 1] = 1
                        mat[i, rank - i - 1] = 1
                    mat[k, k - 1] = 2
                    mat[k, k] = 2
                    results.append((f"A1 + B{k}", mat))
            # C_t -> C_m + D_s (and D_s + C_m)
            for m in range(3, rank):
                for s in range(2, m + 1):
                    if rank == 2 * s * m:
                        n = 2 * s
                        f = np.eye((n - 2) // 2, dtype=int).tolist()
                        for row in f:
                            row.append(0)
                        rev_id = np.fliplr(np.eye((n - 2) // 2, dtype=int)).tolist()
                        for i, row in enumerate(f):
                            row.extend(rev_id[i])
                        f.append(
                            [0] * ((n // 2) - 2) + [1, 2, 1] + [0] * ((n // 2) - 2)
                        )
                        d = []
                        for row_idx in range(1, m - 1):
                            r = (
                                [0] * (n * (row_idx - 1))
                                + list(range(1, n + 1))
                                + list(range(n - 1, 0, -1))
                            )
                            r.extend([0] * (m * n - n * (row_idx - 1) - (2 * n - 1)))
                            d.append(r)
                        e1 = list(range(1, n)) + list(range(n, -1, -1))
                        e2 = [0] * n + list(range(1, n + 1))
                        mid = [[0] * (m * n - 2 * n) + e1, [0] * (m * n - 2 * n) + e2]
                        bottom = [list(row) for row in f]
                        for i in range(len(bottom)):
                            bottom[i].append(0)
                        for _ in range(2, m + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(f[i])
                                bottom[i].append(0)
                        mat = d + mid + bottom
                        results.append((f"C{m} + D{s}", mat))
                        results.append((f"D{s} + C{m}", mat[m:] + mat[:m]))
            # C_n -> A_1 (Principal embedding)
            results.append(("A1", [[k * (2 * rank - k) for k in range(1, rank + 1)]]))

            # C_t -> B_s + C_m (and C_m + B_s)
            for m in range(2, rank):
                for s in range(2, rank):
                    if rank == m * (2 * s + 1):
                        n = m
                        m_var = 2 * s + 1
                        d = []
                        for row in range(1, s):
                            r = (
                                [0] * (2 * n * (row - 1))
                                + list(range(1, 2 * n + 1))
                                + list(range(2 * n - 1, 0, -1))
                            )
                            r.extend(
                                [0] * (m_var * n - 2 * n * (row - 1) - (4 * n - 1))
                            )
                            d.append(r)

                        p = np.eye(n - 1, dtype=int).tolist()
                        for row in p:
                            row.append(0)
                        rev_id = np.fliplr(np.eye(n - 1, dtype=int)).tolist()
                        for i, row in enumerate(p):
                            row.extend(rev_id[i])
                        p.append([0] * (n - 1) + [1] + [0] * (n - 1))
                        for row in p:
                            row.append(0)

                        t_mat = np.eye(n - 1, dtype=int).tolist()
                        for row in t_mat:
                            row.append(0)
                        t_mat.append([0] * (n - 1) + [1])

                        bottom = [list(x) for x in p]
                        for _ in range(2, s + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(p[i])
                        for i in range(len(bottom)):
                            bottom[i].extend(t_mat[i])

                        mat_d = list(d)
                        mid_row = (
                            [0] * (m_var * n - 3 * n)
                            + list(range(2, 4 * n + 1, 2))
                            + [4 * n] * n
                        )
                        mat_d.append(mid_row)
                        mat_d.extend(bottom)
                        results.append((f"B{s} + C{m}", mat_d))
                        results.append((f"C{m} + B{s}", mat_d[s:] + mat_d[:s]))

        elif family == "D":
            # D_{m+1} -> B_m
            m = rank - 1
            if rank >= 3 and m >= 2:
                mat = []
                if rank > 2:
                    mat = np.eye(rank - 2, dtype=int).tolist()
                mat.append([0] * (rank - 2))
                mat.append([0] * (rank - 2))
                rightSide = [0] * (rank - 2) + [1, 1]
                for i, row in enumerate(mat):
                    row.append(rightSide[i])
                results.append((f"B{m}", np.array(mat).T))
            # D_{m+2} -> A_1 + B_m
            m = rank - 2
            if rank >= 5:
                mat = np.zeros((m + 1, rank), dtype=int)
                mat[0, :-2] = 2
                mat[0, -2:] = 1
                mat[1:m, 1:m] = np.eye(m - 1, dtype=int)
                mat[m, -2:] = 1
                results.append((f"A1 + B{m}", mat))
            # D_{m+3} -> C_2 + B_m
            m = rank - 3
            if rank >= 6:
                mat = np.zeros((rank - 1, rank), dtype=int)
                mat[0, 1 : rank - 2] = 2
                mat[0, rank - 2 :] = 1
                mat[1, 0] = 1
                if m > 1:
                    mat[2 : rank - 2, 3 : rank - 1] = np.eye(rank - 4, dtype=int)
                mat[-1, -2:] = [-1, 1]
                results.append((f"C2 + B{m}", mat))
            # D_{m} -> C_n + A_1 (m = 2n)
            if rank % 2 == 0:
                n = rank // 2
                if n >= 2:
                    mat = np.zeros((n + 1, rank), dtype=int)
                    for i in range(n - 1):
                        mat[i, i] = 1
                        mat[i, rank - i - 2] = 1
                    mat[n - 1, n - 1] = 1
                    mat[n, : rank - 2] = np.arange(1, rank - 1)
                    mat[n, rank - 2] = n - 1
                    mat[n, rank - 1] = n
                    results.append((f"C{n} + A1", mat))
            # D_{st} -> C_s + C_t
            for m in range(3, rank):
                for n_c in range(2, m + 1):
                    if m % 2 == 0 and n_c % 2 == 0 and rank == 2 * m * n_c:
                        d = []
                        for row_idx in range(1, m - 1):
                            r = (
                                [0] * (2 * n_c * (row_idx - 1))
                                + list(range(1, 2 * n_c + 1))
                                + list(range(2 * n_c - 1, 0, -1))
                            )
                            r.extend(
                                [0]
                                * (
                                    2 * m * n_c
                                    - 2 * n_c * (row_idx - 1)
                                    - (4 * n_c - 1)
                                )
                            )
                            d.append(r)
                        j1 = (
                            list(range(0, 2 * n_c + 1))
                            + list(range(2 * n_c - 1, 0, -1))
                            + [0]
                        )
                        j2 = (
                            [0] * (2 * n_c + 1)
                            + list(range(1, 2 * n_c - 1))
                            + [n_c - 1, n_c]
                        )
                        mid = [
                            [0] * (2 * m * n_c - 4 * n_c - 1) + j1,
                            [0] * (2 * m * n_c - 4 * n_c - 1) + j2,
                        ]
                        k = np.eye(n_c - 1, dtype=int).tolist()
                        for row in k:
                            row.append(0)
                        rev_id = np.fliplr(np.eye(n_c - 1, dtype=int)).tolist()
                        for i, row in enumerate(k):
                            row.extend(rev_id[i])
                        k.append([0] * (n_c - 1) + [1] + [0] * (n_c - 1))
                        for row in k:
                            row.append(0)
                        bottom = [list(row) for row in k]
                        for _ in range(2, m + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(k[i])
                        results.append((f"C{m} + C{n_c}", d + mid + bottom))
            # D_{r+s+1} -> B_r + B_s
            for r in range(3, rank - 1):
                s = rank - r - 1
                if s > 2:
                    mat_array = (
                        np.vstack(
                            [
                                np.eye(r - 1, dtype=int),
                                np.zeros((rank - r + 1, r - 1), dtype=int),
                            ]
                        )
                        if r > 1
                        else np.zeros((rank, 0), dtype=int)
                    )
                    mid = [0] * (r - 1) + [2] * (rank - r - 1) + [1, 1]
                    mat_array = np.hstack([mat_array, np.array(mid).reshape(-1, 1)])
                    if rank - r - 1 != 0:
                        right = np.vstack(
                            [
                                np.zeros((r, rank - r - 1), dtype=int),
                                np.eye(rank - r - 1, dtype=int),
                                np.zeros((1, rank - r - 1), dtype=int),
                            ]
                        )
                        right[-1, -1] = 1
                        mat_array = np.hstack([mat_array, right])
                    results.append((f"B{r} + B{s}", mat_array.T))

        return results


class BranchingEngine:
    """
    Computes maximal regular and special subalgebras $\mathfrak{h} \subset \mathfrak{g}$ and their corresponding projection matrices.

    The projection matrix $P$ maps the weight space of the origin algebra $\mathfrak{g}$ to the target subalgebra $\mathfrak{h}$.
    For a given representation $R_{\mathfrak{g}}$ with highest weight $\Lambda_{\mathfrak{g}}$, the branching rule decomposes
    $R_{\mathfrak{g}} = \bigoplus (R_{\mathfrak{h}})$, where the target highest weights $\Lambda_{\mathfrak{h}}$ are given by evaluating
    $\Lambda_{\mathfrak{h}} = P \cdot \Lambda_{\mathfrak{g}}$ and recursively subtracting simple roots of $\mathfrak{h}$.

    This class supports exhaustive classification of both regular maximal subalgebras (via extended Dynkin diagram folding
    and node deletion) and special maximal embeddings (S-subalgebras) parametrized across infinite classical families
    and sporadic exceptional embeddings, mapping LieART algorithms strictly into the Bourbaki basis.
    """

    @staticmethod
    def _get_bourbaki_to_slansky_matrix(algebra_str: str) -> np.ndarray:
        algebras = [a.strip() for a in algebra_str.split("+")]
        matrices = []
        import scipy.linalg

        for alg in algebras:
            r = rank_of(alg)
            if alg == "U1":
                matrices.append(np.eye(1, dtype=int))
                continue

            M = np.zeros((r, r), dtype=int)
            for i in range(r):
                v = [0] * r
                v[i] = 1
                v_S = dynkin_bourbaki_to_slansky(alg, tuple(v))
                for j in range(r):
                    M[j, i] = v_S[j]
            matrices.append(M)
        return scipy.linalg.block_diag(*matrices)

    @staticmethod
    def _slansky_to_bourbaki(
        origin_alg: str, target_alg: str, M_slansky: np.ndarray
    ) -> np.ndarray:
        """
        Translates a projection matrix from Slansky convention to Bourbaki convention.
        """
        P_orig = BranchingEngine._get_bourbaki_to_slansky_matrix(origin_alg)
        P_targ = BranchingEngine._get_bourbaki_to_slansky_matrix(target_alg)
        P_targ_inv = P_targ.T
        return P_targ_inv @ M_slansky @ P_orig

    @staticmethod
    def _apply_permutation(matrix: list, cycles: list) -> list:
        """
        Applies 1-indexed cycles like [[1, 2]] (swaps row 1 and 2) to the matrix.
        """
        M = np.array(matrix)
        for cycle in cycles:
            for i in range(len(cycle) - 1):
                idx1, idx2 = cycle[i] - 1, cycle[i + 1] - 1
                M[[idx1, idx2]] = M[[idx2, idx1]]
        return M.tolist()

    @staticmethod
    def _discover_special_subalgebras(algebra: str) -> list:
        """
        Extracts maximal special embeddings (S-subalgebras) by evaluating the origin algebra against
        hardcoded sporadic exceptional embeddings and parameterized infinite classical families.
        It translates all extracted Slansky projection matrices natively into the Bourbaki convention.
        """
        import copy

        special_branchings = []

        # Hardcoded Exceptional embeddings (from LieART Special (Type S) Embeddings)
        # B-Series
        if algebra == "B3":
            # B3 -> A3: Permute[SemiSimpleSubalgebra[origin, 3],Cycles[{{2,3}}]]
            # SemiSimpleSubalgebra drops node 3 from extended B3.
            pass  # Parametrized or derived from regular?
            # We will rely on the static dictionaries here.

        dict_specials = {
            "A5": [
                ("A3", [[0, 1, 0, 1, 0], [1, 0, 0, 0, 1], [0, 1, 2, 1, 0]]),
                ("A2", [[0, 1, 0, 2, 2], [2, 2, 3, 1, 0]]),
            ],
            "A9": [
                ("A2", [[3, 4, 3, 5, 2, 2, 0, 1, 0], [0, 1, 3, 2, 5, 5, 6, 4, 3]]),
                (
                    "A3",
                    [
                        [2, 2, 3, 1, 0, 1, 1, 0, 0],
                        [0, 1, 0, 2, 2, 2, 0, 1, 0],
                        [0, 0, 1, 1, 2, 1, 3, 2, 2],
                    ],
                ),
                (
                    "A4",
                    [
                        [0, 1, 0, 1, 0, 1, 1, 0, 0],
                        [1, 0, 0, 0, 1, 1, 0, 1, 0],
                        [0, 1, 2, 1, 0, 0, 0, 0, 1],
                        [0, 0, 0, 1, 2, 1, 2, 1, 0],
                    ],
                ),
                ("C2", [[2, 2, 4, 2, 2, 2, 4, 2, 2], [0, 1, 0, 2, 2, 2, 0, 1, 0]]),
            ],
            "A14": [
                (
                    "A2",
                    [
                        [2, 5, 5, 6, 7, 5, 7, 6, 5, 5, 5, 2, 3, 1],
                        [1, 0, 2, 2, 2, 5, 3, 4, 5, 4, 3, 5, 2, 2],
                    ],
                ),
                (
                    "A4",
                    [
                        [2, 2, 3, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0],
                        [0, 1, 0, 2, 2, 2, 3, 3, 1, 0, 1, 0, 0, 0],
                        [0, 0, 1, 1, 2, 1, 0, 0, 2, 2, 2, 3, 1, 0],
                        [0, 0, 0, 0, 0, 1, 2, 1, 1, 2, 1, 0, 2, 2],
                    ],
                ),
                (
                    "A5",
                    [
                        [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0],
                        [1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0],
                        [0, 1, 2, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0],
                        [0, 0, 0, 1, 2, 1, 2, 1, 1, 0, 0, 0, 0, 1],
                        [0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 1, 2, 1, 0],
                    ],
                ),
            ],
            "A15": [
                (
                    "D5",
                    [
                        [0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 0, 1, 2, 1, 1, 0, 0, 0, 1, 1, 2, 1, 0, 0],
                        [0, 1, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 1, 0],
                        [0, 0, 1, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 1],
                        [1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0, 1, 0, 0],
                    ],
                )
            ],
            "A26": [
                (
                    "E6",
                    [
                        [
                            1,
                            0,
                            -1,
                            -2,
                            -3,
                            -4,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -5,
                            -4,
                            -3,
                            -2,
                            -1,
                        ],
                        [
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            3,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            3,
                            2,
                            1,
                            0,
                            0,
                        ],
                        [
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                        ],
                        [
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            1,
                            0,
                            0,
                        ],
                        [
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                            1,
                            0,
                            1,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                        ],
                        [
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            1,
                            2,
                            2,
                            3,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                        ],
                    ],
                )
            ],
            "B3": [("G2", [[2, 1, 0], [-1, -1, 0]])],
            "B4": [("A1 + A1", [[2, 4, 6, 3], [2, 2, 0, 1]])],
            "B5": [
                (
                    "A3 + C2",
                    [
                        [1, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0],
                        [-1, -2, -2, -2, -1],
                        [0, 0, 0, 0, 1],
                        [0, 0, 0, 1, 0],
                    ],
                )
            ],
            "B7": [
                (
                    "A3",
                    [
                        [1, 0, 1, 0, 0, 2, 1],
                        [0, 1, 2, 4, 3, 2, 1],
                        [1, 2, 1, 0, 2, 2, 1],
                    ],
                ),
                (
                    "A1 + C2",
                    [
                        [2, 4, 6, 8, 10, 10, 5],
                        [0, 2, 2, 0, 0, 0, 1],
                        [1, 0, 0, 1, 0, 1, 0],
                    ],
                ),
            ],
            "B10": [
                (
                    "A1 + B3",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 14, 14, 7],
                        [1, 0, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
                        [0, 0, 2, 2, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "B3",
                    [
                        [0, 1, 0, 1, 0, 1, 0, 0, 2, 1],
                        [1, 0, 0, 0, 1, 2, 4, 3, 2, 1],
                        [0, 2, 4, 4, 4, 2, 0, 2, 2, 1],
                    ],
                ),
                (
                    "C3",
                    [
                        [2, 2, 0, 1, 0, 1, 0, 2, 2, 1],
                        [0, 1, 3, 2, 2, 3, 5, 4, 2, 1],
                        [0, 0, 0, 1, 2, 1, 0, 0, 2, 1],
                    ],
                ),
            ],
            "B12": [
                (
                    "C2 + C2",
                    [
                        [0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 10, 5],
                        [1, 2, 3, 4, 5, 4, 3, 2, 1, 0, 0, 0],
                        [0, 2, 2, 0, 0, 0, 2, 2, 0, 0, 0, 1],
                        [1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0],
                    ],
                )
            ],
            "B13": [
                (
                    "A2",
                    [
                        [2, 5, 5, 9, 7, 8, 9, 11, 13, 12, 11, 14, 7],
                        [2, 2, 5, 3, 7, 8, 9, 8, 7, 9, 11, 8, 4],
                    ],
                ),
                (
                    "B3",
                    [
                        [2, 2, 3, 1, 2, 1, 2, 1, 1, 3, 2, 2, 1],
                        [0, 1, 0, 2, 2, 2, 3, 4, 2, 1, 3, 2, 1],
                        [0, 0, 2, 2, 2, 4, 2, 2, 6, 6, 4, 6, 3],
                    ],
                ),
                (
                    "A1 + B4",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 18, 18, 18, 18, 9],
                        [1, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "C4",
                    [
                        [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 2, 1],
                        [1, 0, 0, 0, 1, 1, 0, 1, 2, 1, 3, 2, 1],
                        [0, 1, 2, 1, 0, 1, 1, 2, 1, 3, 2, 2, 1],
                        [0, 0, 0, 1, 2, 1, 2, 1, 1, 0, 0, 0, 0],
                    ],
                ),
            ],
            "C2": [("A1 + A1", [[1, 1], [0, 1]])],
            "C3": [("A1 + A1", [[2, 4, 4], [1, 0, 1]])],
            "C4": [("A1 + A1 + A1", [[1, 2, 3, 4], [1, 0, 1, 0], [1, 2, 1, 0]])],
            "C6": [
                (
                    "A1 + A3",
                    [
                        [1, 2, 3, 4, 5, 6],
                        [0, 1, 0, 1, 0, 0],
                        [1, 0, 0, 0, 1, 0],
                        [0, 1, 2, 1, 0, 0],
                    ],
                ),
                (
                    "A1 + C2",
                    [[2, 4, 6, 8, 8, 8], [1, 0, 1, 0, 1, 0], [0, 1, 0, 0, 0, 1]],
                ),
            ],
            "C7": [
                (
                    "A1 + B3",
                    [
                        [1, 2, 3, 4, 5, 6, 7],
                        [1, 0, 0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 1, 0, 0],
                        [0, 0, 2, 2, 0, 0, 0],
                    ],
                ),
                (
                    "C3",
                    [
                        [0, 0, 1, 0, 2, 2, 4],
                        [0, 2, 2, 3, 1, 0, 0],
                        [1, 0, 0, 0, 1, 2, 1],
                    ],
                ),
            ],
            "C9": [
                (
                    "A1 + B4",
                    [
                        [1, 2, 3, 4, 5, 6, 7, 8, 9],
                        [1, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 1, 0, 0, 0],
                        [0, 0, 0, 2, 2, 0, 0, 0, 0],
                    ],
                ),
                (
                    "A1 + C3",
                    [
                        [2, 4, 6, 8, 10, 12, 12, 12, 12],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1],
                    ],
                ),
            ],
            "C10": [
                (
                    "A5",
                    [
                        [0, 0, 1, 1, 0, 1, 1, 0, 1, 2],
                        [0, 1, 0, 1, 1, 0, 1, 1, 1, 0],
                        [1, 0, 0, 0, 0, 1, 1, 2, 1, 2],
                        [0, 1, 2, 1, 2, 1, 1, 0, 0, 0],
                        [0, 0, 0, 1, 1, 2, 1, 2, 3, 2],
                    ],
                ),
                (
                    "C2 + C2",
                    [
                        [1, 2, 3, 4, 5, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 1, 2, 3, 4, 5],
                        [0, 2, 2, 0, 0, 0, 2, 2, 0, 0],
                        [1, 0, 0, 1, 0, 1, 0, 0, 1, 0],
                    ],
                ),
            ],
            "C28": [
                (
                    "E7",
                    [
                        [
                            1,
                            0,
                            -1,
                            -2,
                            -3,
                            -4,
                            -5,
                            -6,
                            -7,
                            -8,
                            -9,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                            -10,
                        ],
                        [
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            5,
                            4,
                            3,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        [
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            3,
                            4,
                            3,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                        ],
                        [
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            3,
                            2,
                            1,
                            0,
                            0,
                            0,
                            0,
                        ],
                        [
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            1,
                            2,
                            1,
                            0,
                            0,
                        ],
                        [
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                            0,
                            1,
                            0,
                            0,
                            0,
                            1,
                            0,
                        ],
                        [
                            -1,
                            -1,
                            -1,
                            -1,
                            -1,
                            -2,
                            -1,
                            -1,
                            -1,
                            -1,
                            -1,
                            -2,
                            -1,
                            -1,
                            -1,
                            -1,
                            -1,
                            -2,
                            -1,
                            0,
                            1,
                            1,
                            2,
                            3,
                            3,
                            4,
                            4,
                            4,
                        ],
                    ],
                )
            ],
            "C12": [
                (
                    "A3 + C2",
                    [
                        [0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                    ],
                ),
                (
                    "A1 + A1 + C3",
                    [
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                    ],
                ),
                (
                    "A1 + C4",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 16, 16, 16, 16],
                        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
            ],
            "C15": [
                (
                    "C2 + C3",
                    [
                        [0, 0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 12, 12, 12, 12],
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "A1 + C5",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20, 20, 20, 20, 20],
                        [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
            ],
            "D4": [
                (
                    "A1 + A1 + A1 + A1",
                    [[1, 0, 0, 0], [-1, -2, -1, -1], [0, 0, 1, 0], [0, 0, 0, 1]],
                ),
                ("A2", [[1, 3, 1, 1], [1, 0, 1, 1]]),
            ],
            "D5": [
                ("C2", [[2, 2, 4, 1, 1], [0, 1, 0, 1, 1]]),
                (
                    "C2 + C2",
                    [
                        [0, 2, 2, 1, 1],
                        [1, 0, 0, 0, 0],
                        [0, 0, 0, -1, 1],
                        [0, 0, 0, 1, 0],
                    ],
                ),
            ],
            "D6": [
                (
                    "A3 + A3",
                    [
                        [1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0],
                        [-1, -2, -2, -2, -1, -1],
                        [0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "A1 + A1 + A1",
                    [[2, 4, 6, 8, 4, 4], [1, 2, 1, 0, 0, 1], [1, 0, 1, 0, 1, 0]],
                ),
            ],
            "D7": [
                ("C2", [[0, 2, 6, 6, 8, 3, 3], [2, 2, 0, 1, 0, 1, 1]]),
                (
                    "C3",
                    [
                        [0, 1, 0, 1, 0, 1, 1],
                        [1, 0, 0, 1, 3, 1, 1],
                        [0, 1, 2, 1, 0, 0, 0],
                    ],
                ),
                ("G2", [[1, 0, 0, 1, 0, 1, 1], [0, 3, 4, 3, 5, 1, 1]]),
            ],
            "D8": [
                (
                    "B4",
                    [
                        [0, 0, 0, 1, 1, 0, 1, 0],
                        [0, 0, 1, 0, 1, 1, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 1],
                        [1, 0, 1, 2, 1, 2, 1, 0],
                    ],
                ),
                (
                    "C2 + C2",
                    [
                        [1, 2, 3, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 1, 2, 1, 2],
                        [1, 0, 1, 0, 1, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0],
                    ],
                ),
            ],
            "D9": [
                (
                    "A1 + A3",
                    [
                        [2, 4, 6, 8, 10, 12, 12, 6, 6],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 1, 2, 1, 0, 0, 0, 0, 1],
                    ],
                )
            ],
            "D10": [
                (
                    "A3",
                    [
                        [0, 1, 0, 2, 3, 3, 2, 4, 1, 1],
                        [2, 2, 3, 1, 2, 1, 3, 2, 1, 1],
                        [0, 1, 2, 4, 3, 5, 4, 4, 3, 3],
                    ],
                ),
                (
                    "A1 + A1 + C2",
                    [
                        [1, 2, 3, 4, 5, 6, 7, 8, 4, 5],
                        [1, 2, 3, 4, 5, 4, 3, 2, 1, 0],
                        [0, 2, 2, 0, 0, 0, 2, 2, 0, 0],
                        [1, 0, 0, 1, 0, 1, 0, 0, 1, 0],
                    ],
                ),
            ],
            "D12": [
                (
                    "C3 + C2",
                    [
                        [1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 2],
                        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                    ],
                ),
                (
                    "A1 + D4",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 16, 16, 8, 8],
                        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "A4",
                    [
                        [1, 2, 1, 0, 0, 1, 3, 2, 2, 2, 1, 1],
                        [0, 0, 1, 2, 1, 2, 1, 3, 2, 2, 1, 1],
                        [0, 1, 1, 2, 3, 2, 2, 1, 3, 2, 1, 1],
                        [1, 0, 1, 0, 1, 1, 1, 1, 0, 2, 1, 1],
                    ],
                ),
            ],
            "D13": [
                (
                    "F4",
                    [
                        [0, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0],
                        [0, 1, 0, 1, 2, 1, 0, 0, 1, 1, 0, 1, 1],
                        [1, 0, 0, 0, 0, 1, 2, 1, 2, 1, 3, 1, 1],
                    ],
                )
            ],
            "D14": [
                (
                    "A1 + A1 + B3",
                    [
                        [1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 6, 7],
                        [1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0],
                        [0, 0, 2, 2, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0],
                    ],
                ),
                (
                    "D4",
                    [
                        [0, 1, 0, 1, 2, 1, 0, 1, 1, 1, 3, 2, 1, 1],
                        [1, 0, 0, 0, 0, 1, 2, 3, 2, 1, 0, 2, 1, 1],
                        [0, 1, 2, 1, 2, 1, 2, 1, 1, 3, 3, 2, 1, 1],
                        [0, 1, 2, 3, 2, 3, 2, 1, 3, 3, 3, 2, 1, 1],
                    ],
                )
            ],
            "D15": [
                (
                    "A1 + D5",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 20, 20, 20, 10, 10],
                        [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "C2 + A3",
                    [
                        [0, 0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 12, 12, 6, 6],
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 1, 2, 1, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 1],
                    ],
                ),
            ],
            "D16": [
                (
                    "A1 + A1 + D4",
                    [
                        [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 7, 8],
                        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0],
                    ],
                )
            ],
            "E6": [
                ("A2", [[2, 2, 5, 2, 2, 1], [2, 5, 5, 5, 2, 4]]),
                ("G2", [[0, 1, 0, 1, 0, 1], [2, 2, 5, 2, 2, 1]]),
                (
                    "C4",
                    [
                        [0, 1, 0, 1, 0, 0],
                        [1, 0, 0, 0, 1, 0],
                        [0, 1, 2, 1, 0, 0],
                        [0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "F4",
                    [
                        [0, 0, 0, 0, 0, 1],
                        [0, 0, 1, 0, 0, 0],
                        [0, 1, 0, 1, 0, 0],
                        [1, 0, 0, 0, 1, 0],
                    ],
                ),
                (
                    "A2 + G2",
                    [
                        [1, 2, 1, 0, 0, 1],
                        [0, 0, 1, 2, 1, 1],
                        [0, 1, 1, 1, 0, 0],
                        [1, 0, 1, 0, 1, 1],
                    ],
                ),
            ],
            "E7": [
                ("A1", [[34, 66, 96, 75, 52, 27, 49]]),
                ("A2", [[4, 6, 11, 7, 6, 0, 4], [4, 9, 11, 10, 6, 6, 7]]),
                ("A1 + A1", [[8, 16, 24, 18, 12, 6, 12], [2, 2, 0, 3, 4, 3, 1]]),
                (
                    "A1 + G2",
                    [
                        [2, 4, 4, 5, 4, 1, 3],
                        [0, 1, 1, 0, 1, 1, 1],
                        [2, 2, 4, 4, 1, 0, 1],
                    ],
                ),
                (
                    "F4 + A1",
                    [
                        [0, 0, 0, 0, 0, 0, 1],
                        [0, 0, 1, 0, 0, 0, 0],
                        [0, 1, 0, 1, 0, 0, 0],
                        [1, 0, 0, 0, 1, 0, 0],
                        [2, 4, 6, 5, 4, 3, 3],
                    ],
                ),
                (
                    "G2 + C3",
                    [
                        [0, 0, 1, 1, 0, 0, 1],
                        [1, 2, 1, 1, 2, 1, 0],
                        [0, 1, 1, 1, 0, 1, 0],
                        [1, 0, 1, 1, 1, 0, 0],
                        [0, 1, 1, 0, 0, 0, 1],
                    ],
                ),
            ],
            "E8": [
                ("A1", [[72, 142, 210, 172, 132, 90, 46, 106]]),
                (
                    "G2 + F4",
                    [
                        [0, 0, 1, 1, 0, 0, 0, 1],
                        [1, 2, 1, 1, 2, 1, 1, 0],
                        [0, 0, 0, 1, 1, 1, 0, 0],
                        [0, 1, 1, 0, 0, 0, 0, 1],
                        [1, 0, 1, 1, 1, 0, 0, 0],
                        [0, 1, 1, 1, 0, 1, 1, 0],
                    ],
                ),
                (
                    "A1 + A2",
                    [
                        [8, 16, 22, 16, 14, 10, 6, 12],
                        [2, 4, 8, 6, 4, 4, 1, 3],
                        [2, 4, 5, 6, 4, 1, 1, 3],
                    ],
                ),
                ("C2", [[4, 8, 16, 12, 8, 8, 2, 6], [4, 8, 9, 8, 7, 3, 3, 6]]),
            ],
            "F4": [
                ("B4", [[-2, -3, -2, -1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]),
                (
                    "A1 + C3",
                    [[-2, -3, -2, -1], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]],
                ),
                ("A1", [[22, 42, 30, 16]]),
                ("A1 + G2", [[4, 8, 6, 4], [0, 1, 0, 0], [1, 0, 1, 0]]),
            ],
            "A19": [
                (
                    "A3",
                    [
                        [0, 1, 1, 0, 1, 2, 1, 0, 1, 3, 2, 4, 4, 4, 4, 4, 2, 3, 1],
                        [1, 0, 2, 2, 2, 2, 3, 4, 5, 3, 5, 4, 3, 2, 2, 2, 2, 0, 1],
                        [1, 3, 2, 4, 4, 4, 4, 4, 2, 3, 1, 0, 1, 2, 1, 0, 1, 1, 0],
                    ],
                ),
                (
                    "A3",
                    [
                        [0, 0, 0, 1, 1, 2, 1, 2, 1, 3, 2, 2, 4, 2, 2, 5, 3, 4, 3],
                        [0, 1, 3, 2, 5, 5, 5, 6, 7, 5, 7, 6, 5, 5, 5, 2, 3, 1, 0],
                        [3, 4, 3, 5, 2, 2, 4, 2, 2, 3, 1, 2, 1, 2, 1, 1, 0, 0, 0],
                    ],
                ),
            ],
            "A20": [
                (
                    "A2",
                    [
                        [
                            0,
                            1,
                            3,
                            2,
                            5,
                            5,
                            9,
                            10,
                            8,
                            13,
                            15,
                            14,
                            11,
                            11,
                            14,
                            12,
                            13,
                            9,
                            8,
                            5,
                        ],
                        [
                            5,
                            8,
                            9,
                            13,
                            12,
                            14,
                            11,
                            11,
                            14,
                            9,
                            7,
                            8,
                            10,
                            9,
                            5,
                            5,
                            2,
                            3,
                            1,
                            0,
                        ],
                    ],
                ),
                (
                    "A5",
                    [
                        [2, 2, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 1, 3, 2, 2, 2, 0, 1, 1, 0, 1, 1, 2, 1, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 1, 2, 1, 3, 2, 2, 2, 2, 2, 2, 3, 1, 2, 1, 0, 0, 0],
                        [0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 1, 1, 1, 0, 2, 2, 2, 3, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 1, 0, 1, 1, 0, 1, 0, 2, 2],
                    ],
                ),
                (
                    "A6",
                    [
                        [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 2, 1, 1, 0, 0, 0, 0, 0],
                        [0, 1, 2, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 1, 2, 1, 0, 0, 0],
                        [0, 0, 0, 1, 2, 1, 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2, 1, 0],
                        [0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 1, 0, 1, 1, 0, 1, 0, 1, 0],
                    ],
                ),
            ],
            "B16": [
                (
                    "A1 + B5",
                    [
                        [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 22, 22, 22, 22, 11],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                )
            ],
            "B17": [
                (
                    "A5",
                    [
                        [1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 2, 2, 1],
                        [0, 1, 1, 0, 1, 1, 1, 0, 1, 2, 2, 2, 1, 3, 2, 2, 1],
                        [0, 0, 0, 1, 1, 2, 1, 2, 3, 2, 2, 1, 3, 2, 2, 2, 1],
                        [0, 0, 1, 1, 2, 1, 2, 3, 2, 2, 1, 3, 2, 2, 2, 2, 1],
                        [1, 2, 1, 2, 1, 1, 2, 1, 1, 1, 3, 2, 2, 2, 2, 2, 1],
                    ],
                ),
                (
                    "B3",
                    [
                        [0, 0, 0, 1, 2, 3, 2, 3, 5, 4, 3, 5, 4, 4, 4, 2, 1],
                        [0, 1, 3, 2, 2, 2, 2, 3, 1, 2, 3, 2, 4, 3, 2, 2, 1],
                        [2, 2, 0, 2, 2, 2, 4, 2, 4, 4, 4, 4, 2, 4, 6, 8, 4],
                    ],
                ),
                (
                    "D4",
                    [
                        [2, 2, 0, 1, 0, 1, 2, 2, 1, 0, 1, 1, 1, 3, 2, 2, 1],
                        [0, 1, 3, 2, 2, 2, 2, 0, 1, 2, 3, 2, 1, 0, 2, 2, 1],
                        [0, 0, 0, 1, 2, 1, 2, 4, 3, 4, 3, 3, 5, 5, 4, 2, 1],
                        [0, 0, 0, 1, 2, 3, 2, 4, 5, 4, 3, 5, 5, 5, 4, 6, 3],
                    ],
                ),
            ],
            "B19": [
                (
                    "A1 + B6",
                    [
                        [
                            2,
                            4,
                            6,
                            8,
                            10,
                            12,
                            14,
                            16,
                            18,
                            20,
                            22,
                            24,
                            26,
                            26,
                            26,
                            26,
                            26,
                            26,
                            13,
                        ],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                )
            ],
            "C16": [
                (
                    "D4 + C2",
                    [
                        [1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                    ],
                ),
                (
                    "D6",
                    [
                        [0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 2],
                        [0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0],
                        [0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1, 2, 1, 2],
                        [0, 1, 0, 0, 0, 0, 1, 1, 2, 1, 2, 1, 1, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 3, 2],
                        [0, 0, 1, 2, 1, 2, 1, 2, 1, 1, 0, 0, 0, 0, 0, 0],
                    ],
                ),
            ],
            "C18": [
                (
                    "A3 + C3",
                    [
                        [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                    ],
                ),
                (
                    "A1 + C6",
                    [
                        [
                            2,
                            4,
                            6,
                            8,
                            10,
                            12,
                            14,
                            16,
                            18,
                            20,
                            22,
                            24,
                            24,
                            24,
                            24,
                            24,
                            24,
                            24,
                        ],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
            ],
            "C20": [
                (
                    "D5 + C2",
                    [
                        [1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8],
                        [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                    ],
                ),
                (
                    "C2 + C4",
                    [
                        [
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            2,
                            4,
                            6,
                            8,
                            10,
                            12,
                            14,
                            16,
                            16,
                            16,
                            16,
                            16,
                        ],
                        [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "C2",
                    [
                        [
                            1,
                            4,
                            3,
                            8,
                            9,
                            10,
                            13,
                            16,
                            15,
                            14,
                            19,
                            20,
                            21,
                            22,
                            19,
                            22,
                            25,
                            24,
                            23,
                            22,
                        ],
                        [2, 2, 5, 3, 4, 5, 4, 3, 5, 7, 4, 4, 4, 4, 7, 5, 3, 4, 5, 6],
                    ],
                ),
            ],
            "C5": [("A1 + C2", [[1, 2, 3, 4, 5], [0, 2, 2, 0, 0], [1, 0, 0, 1, 0]])],
            "C8": [("C2", [[1, 0, 3, 4, 5, 4, 3, 0], [1, 3, 2, 2, 2, 3, 4, 6]])],
            "D18": [
                (
                    "A1 + D6",
                    [
                        [
                            2,
                            4,
                            6,
                            8,
                            10,
                            12,
                            14,
                            16,
                            18,
                            20,
                            22,
                            24,
                            24,
                            24,
                            24,
                            24,
                            12,
                            12,
                        ],
                        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0],
                        [0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "A3 + A3",
                    [
                        [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0],
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 5, 6],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 1, 2, 1, 0, 0, 0, 1, 2, 1, 0, 0, 0, 1, 2, 1, 0, 0],
                    ],
                ),
                (
                    "C3 + C3",
                    [
                        [1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0],
                        [0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 2, 3],
                        [1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                        [0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                    ],
                ),
                (
                    "B4",
                    [
                        [0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 2, 1, 1],
                        [1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 2, 1, 1, 3, 2, 1, 1],
                        [0, 1, 2, 1, 0, 0, 0, 0, 1, 2, 3, 2, 4, 3, 2, 2, 1, 1],
                        [0, 0, 0, 2, 4, 4, 6, 6, 4, 4, 2, 2, 0, 2, 2, 2, 1, 1],
                    ],
                ),
                (
                    "C4",
                    [
                        [2, 2, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 2, 1, 1],
                        [0, 1, 3, 2, 2, 2, 0, 1, 1, 0, 1, 2, 2, 1, 3, 2, 1, 1],
                        [0, 0, 0, 1, 2, 1, 3, 2, 3, 3, 4, 3, 1, 3, 2, 2, 1, 1],
                        [0, 0, 0, 0, 0, 1, 1, 2, 1, 2, 1, 1, 3, 2, 2, 2, 1, 1],
                    ],
                ),
            ],
            "D20": [
                (
                    "C2 + D4",
                    [
                        [
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            0,
                            2,
                            4,
                            6,
                            8,
                            10,
                            12,
                            14,
                            16,
                            16,
                            16,
                            8,
                            8,
                        ],
                        [1, 2, 3, 4, 5, 6, 7, 8, 7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0],
                        [1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0],
                        [0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 1, 0],
                        [0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 1, 2, 1, 0, 0, 0, 0, 0, 0, 1],
                    ],
                ),
                (
                    "C2 + C5",
                    [
                        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
                        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 4, 5],
                        [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
                        [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
                        [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
                        [0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0],
                        [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                    ],
                ),
            ],
        }

        if algebra in dict_specials:
            for target_alg, matrix in dict_specials[algebra]:
                M_slansky = np.array(matrix, dtype=int)
                M_bourbaki = BranchingEngine._slansky_to_bourbaki(
                    algebra, target_alg, M_slansky
                )
                special_branchings.append((target_alg, M_bourbaki))

        # Parametrized Infinite Classical Families
        for target_alg, matrix in _ParametrizedSpecialEmbeddings.generate(algebra):
            try:
                M_slansky = np.array(matrix, dtype=int)
                M_bourbaki = BranchingEngine._slansky_to_bourbaki(
                    algebra, target_alg, M_slansky
                )
                special_branchings.append((target_alg, M_bourbaki))
            except Exception:
                pass

        return special_branchings

    @staticmethod
    def _get_standard_cartan(alg: str) -> np.ndarray:
        return RootSpace(alg).cartan_matrix

    @staticmethod
    def _cartan_to_digraph(A: np.ndarray):
        import networkx as nx

        G = nx.DiGraph()
        n = A.shape[0]
        for i in range(n):
            G.add_node(i)
        for i in range(n):
            for j in range(n):
                if i != j and A[i, j] != 0:
                    G.add_edge(i, j, weight=A[i, j])
        return G

    @staticmethod
    def _identify_component(A_sub: np.ndarray):
        import networkx as nx

        G_sub = BranchingEngine._cartan_to_digraph(A_sub)

        # Build Standard Digraphs dynamically up to max target rank
        STANDARD_DIGRAPHS = {}
        r_target = A_sub.shape[0]
        for fam in ["A", "B", "C", "D"]:
            if fam == "D" and r_target < 4:
                continue
            if fam == "B" and r_target < 3:
                continue
            if fam == "C" and r_target < 2:
                continue
            alg = f"{fam}{r_target}"
            STANDARD_DIGRAPHS[alg] = BranchingEngine._cartan_to_digraph(
                BranchingEngine._get_standard_cartan(alg)
            )
        if r_target in [2, 4, 6, 7, 8]:
            for alg in ["G2", "F4", "E6", "E7", "E8"]:
                if int(alg[1]) == r_target:
                    STANDARD_DIGRAPHS[alg] = BranchingEngine._cartan_to_digraph(
                        BranchingEngine._get_standard_cartan(alg)
                    )

        def canonical_name(alg):
            if alg == "B2" or alg == "C2":
                return "C2"
            if alg == "A3" or alg == "D3":
                return "A3"
            return alg

        def edge_match(e1, e2):
            return e1["weight"] == e2["weight"]

        for alg, G_std in STANDARD_DIGRAPHS.items():
            matcher = nx.algorithms.isomorphism.DiGraphMatcher(
                G_sub, G_std, edge_match=edge_match
            )
            if matcher.is_isomorphic():
                mapping = matcher.mapping
                inv_map = {v: k for k, v in mapping.items()}
                perm = [inv_map[i] for i in range(len(G_std.nodes))]
                return canonical_name(alg), perm
        return None, None

    @staticmethod
    def _get_extended_cartan_and_projection(alg_str: str):
        """
        Constructs the extended Cartan matrix $A^{(1)}$ for a given simple Lie algebra by adjoining
        the affine node associated with the adjoint representation's highest weight. It simultaneously
        computes the canonical projection matrix $P$ that maps the extended root system back to the
        finite algebra.
        """
        rs = RootSpace(alg_str)
        A = rs.cartan_matrix
        n = rs.rank

        from fractions import Fraction

        D_diag = [Fraction(1, 1)] * n
        queue = [0]
        visited = {0}
        while queue:
            i = queue.pop(0)
            for j in range(n):
                if A[i, j] != 0 and j not in visited:
                    D_diag[j] = D_diag[i] * Fraction(int(A[j, i]), int(A[i, j]))
                    visited.add(j)
                    queue.append(j)
        lcm = np.lcm.reduce([x.denominator for x in D_diag])
        D_int = np.array([int(x * lcm) for x in D_diag], dtype=int)
        max_D = np.max(D_int)

        hw = np.array(adjoint_highest_weight(alg_str), dtype=int)
        c = np.linalg.solve(A.T, hw)
        c = np.round(c).astype(int)

        A_ext = np.zeros((n + 1, n + 1), dtype=int)
        A_ext[1:, 1:] = A
        A_ext[0, 0] = 2
        for i in range(n):
            A_ext[0, i + 1] = -hw[i]
            A_ext[i + 1, 0] = int(round(-hw[i] * D_int[i] / max_D))

        M_full = np.zeros((n + 1, n), dtype=int)
        M_full[1:, :] = np.eye(n, dtype=int)
        for j in range(n):
            M_full[0, j] = int(round(-c[j] * D_int[j] / max_D))

        return A_ext, M_full

    @staticmethod
    def _discover_regular_subalgebras(algebra: str) -> list:
        """
        Extracts maximal regular subalgebras $\\mathfrak{h} \\subset \\mathfrak{g}$ by systematically
        deleting nodes from the extended Dynkin diagram characterized by prime Dynkin labels.
        It yields the subalgebra identifier and the corresponding Bourbaki projection matrix $P$,
        resolving the $U(1)$ charge vectors for non-semisimple targets by enforcing Weyl group invariance.
        """
        import networkx as nx

        A_ext, M_full = BranchingEngine._get_extended_cartan_and_projection(algebra)
        n = A_ext.shape[0] - 1
        branchings = []

        rs = RootSpace(algebra)
        hw = adjoint_highest_weight(algebra)
        c = np.linalg.solve(rs.cartan_matrix.T, hw)
        c_labels = [1] + [int(round(x)) for x in c]

        def is_prime(num):
            if num <= 1:
                return False
            for i in range(2, int(num**0.5) + 1):
                if num % i == 0:
                    return False
            return True

        for drop_idx in range(n + 1):
            if not is_prime(c_labels[drop_idx]):
                continue

            keep_idxs = [i for i in range(n + 1) if i != drop_idx]
            A_sub = A_ext[np.ix_(keep_idxs, keep_idxs)]
            G_sub = BranchingEngine._cartan_to_digraph(A_sub)
            components = list(nx.weakly_connected_components(G_sub))

            comp_algs = []
            valid = True
            for comp in components:
                comp_nodes = sorted(list(comp))
                A_comp = A_sub[np.ix_(comp_nodes, comp_nodes)]
                if len(comp_nodes) == 1:
                    if A_comp[0, 0] == 2:
                        comp_algs.append(("A1", [keep_idxs[comp_nodes[0]]]))
                    continue

                alg_name, perm = BranchingEngine._identify_component(A_comp)
                if alg_name:
                    global_perm = [keep_idxs[comp_nodes[p]] for p in perm]
                    comp_algs.append((alg_name, global_perm))
                else:
                    valid = False
                    break

            if not valid:
                continue

            comp_algs.sort(key=lambda x: x[0])
            final_alg_name = " + ".join([x[0] for x in comp_algs])

            final_rows = []
            for _, p in comp_algs:
                final_rows.extend(p)

            Proj = M_full[final_rows, :]

            target_rs = RootSpace(final_alg_name)
            mapped_hw = np.dot(Proj, hw)

            W = np.eye(target_rs.rank, dtype=int)
            curr = list(mapped_hw)
            while True:
                changed = False
                for i in range(target_rs.rank):
                    if curr[i] < 0 and target_rs.cartan_matrix[i, i] > 0:
                        R = np.eye(target_rs.rank, dtype=int)
                        R[:, i] -= target_rs.cartan_matrix[i, :]
                        W = np.dot(R, W)
                        curr = target_rs.weyl_reflect(curr, i)
                        changed = True
                if not changed:
                    break

            Proj = np.dot(W, Proj)
            branchings.append((final_alg_name, Proj))

        for drop_idx in range(1, n + 1):
            keep_idxs = [i for i in range(1, n + 1) if i != drop_idx]
            if len(keep_idxs) == 0:
                # The U(1) charge vector must be invariant under the Weyl group of the regular subalgebra.
                # This requires A * v to be non-zero only at drop_idx.
                inv_A = np.linalg.inv(rs.cartan_matrix)
                u1_row = inv_A[:, drop_idx - 1]
                # Scale to coprime integers
                from fractions import Fraction

                fracs = [Fraction(x).limit_denominator(1000) for x in u1_row]
                lcm = np.lcm.reduce([f.denominator for f in fracs])
                u1_int = np.array([int(round(x * lcm)) for x in u1_row], dtype=int)
                gcd = np.gcd.reduce(u1_int)
                if gcd > 0:
                    u1_int = u1_int // gcd
                branchings.append(("U1", u1_int.reshape(1, n)))
                continue

            A_sub = rs.cartan_matrix[
                np.ix_([k - 1 for k in keep_idxs], [k - 1 for k in keep_idxs])
            ]
            G_sub = BranchingEngine._cartan_to_digraph(A_sub)
            components = list(nx.weakly_connected_components(G_sub))

            comp_algs = []
            valid = True
            for comp in components:
                comp_nodes = sorted(list(comp))
                A_comp = A_sub[np.ix_(comp_nodes, comp_nodes)]
                if len(comp_nodes) == 1:
                    if A_comp[0, 0] == 2:
                        comp_algs.append(("A1", [keep_idxs[comp_nodes[0]]]))
                    continue

                alg_name, perm = BranchingEngine._identify_component(A_comp)
                if alg_name:
                    global_perm = [keep_idxs[comp_nodes[p]] for p in perm]
                    comp_algs.append((alg_name, global_perm))
                else:
                    valid = False
                    break

            if not valid:
                continue

            comp_algs.sort(key=lambda x: x[0])
            final_alg_name = " + ".join([x[0] for x in comp_algs]) + " + U1"

            final_rows = []
            for _, p in comp_algs:
                final_rows.extend(p)

            Proj = M_full[final_rows, :]

            # The U(1) charge vector must be invariant under the Weyl group of the regular subalgebra.
            inv_A = np.linalg.inv(rs.cartan_matrix)
            u1_row = inv_A[:, drop_idx - 1]
            from fractions import Fraction

            fracs = [Fraction(x).limit_denominator(1000) for x in u1_row]
            lcm = np.lcm.reduce([f.denominator for f in fracs])
            u1_int = np.array([int(round(x * lcm)) for x in u1_row], dtype=int)
            gcd = np.gcd.reduce(u1_int)
            if gcd > 0:
                u1_int = u1_int // gcd

            Proj = np.vstack([Proj, u1_int])

            target_rs = RootSpace(final_alg_name)
            mapped_hw = np.dot(Proj, hw)

            W = np.eye(target_rs.rank, dtype=int)
            curr = list(mapped_hw)
            while True:
                changed = False
                for i in range(target_rs.rank):
                    if curr[i] < 0 and target_rs.cartan_matrix[i, i] > 0:
                        R = np.eye(target_rs.rank, dtype=int)
                        R[:, i] -= target_rs.cartan_matrix[i, :]
                        W = np.dot(R, W)
                        curr = target_rs.weyl_reflect(curr, i)
                        changed = True
                if not changed:
                    break

            Proj = np.dot(W, Proj)
            branchings.append((final_alg_name, Proj))

        unique_branchings = []
        seen = set()
        for target, proj in branchings:
            if target not in seen:
                seen.add(target)
                unique_branchings.append((target, proj))

        return unique_branchings

    @staticmethod
    def get_subalgebras(algebra: str) -> list:
        """
        Extracts the complete set of maximal subalgebras $\\mathfrak{h} \\subset \\mathfrak{g}$ for a given simple Lie algebra $\\mathfrak{g}$.

        This includes both regular subalgebras---obtained via node deletion of the extended Dynkin diagram---and special S-subalgebras. The function yields the projection matrix $P$ in the Bourbaki convention. $P$ dictates the linear map from the weight space of $\\mathfrak{g}$ to that of $\\mathfrak{h}$.
        """
        import json
        import os
        import numpy as np

        cache_file = os.path.join(os.path.dirname(__file__), "branching_cache.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r") as f:
                    cache = json.load(f)
                if algebra in cache:
                    return [
                        (
                            entry["target"],
                            np.array(entry["projection_matrix"]),
                            entry.get("type", "R"),
                        )
                        for entry in cache[algebra]
                    ]
            except Exception:
                pass

        regular = BranchingEngine._discover_regular_subalgebras(algebra)
        special = BranchingEngine._discover_special_subalgebras(algebra)

        all_branchings = []
        for name, mat in regular:
            all_branchings.append((name, mat, "R"))
        for name, mat in special:
            all_branchings.append((name, mat, "S"))

        return all_branchings


def projection_matrix(
    origin: str,
    target: Union[str, list],
    embedding_type: str = None,
    embedding_index: int = 0,
) -> np.ndarray:
    """
    Computes or retrieves the linear projection matrix $P$ mapping the weight space of the origin algebra
    $\\mathfrak{g}$ to the weight space of the target subalgebra $\\mathfrak{h}$.

    The returned projection matrix is strictly expressed in the Bourbaki convention.
    It evaluates branchings via `BranchingEngine.get_subalgebras()`, which hits a high-speed JSON cache
    for ranks $\\le 30$. If the origin is uncached, it dynamically generates the maximal embeddings by
    deleting nodes from the extended Dynkin diagram (regular subalgebras) or applying parameterized matrix
    rules (special S-subalgebras).

    The function acts invariantly under permutations of the target's direct product components. The target
    subalgebra may be provided either as a string sum (e.g., ``"A1 + A5"``) or a list of components
    (e.g., ``["A5", "A1"]``). The resulting matrix rows are automatically permuted to guarantee precise
    alignment with the user's requested component ordering.

    Args:
        origin (str): The origin Lie algebra $\\mathfrak{g}$ (e.g., ``"E6"``).
        target (Union[str, list]): The target maximal subalgebra $\\mathfrak{h}$ (e.g., ``"A1 + A5"`` or ``["A5", "A1"]``).
        embedding_type (str, optional): 'R' for Regular or 'S' for Special embedding.
        embedding_index (int, optional): In case of multiple embeddings of the same type to the same target algebra, specify which one to pick (0-indexed).

    Returns:
        np.ndarray: An integer-valued projection matrix $P$ mapping weights $w_{\\mathfrak{h}} = P w_{\\mathfrak{g}}$.

    Raises:
        ValueError: If the target $\\mathfrak{h}$ does not constitute a valid maximal embedding within $\\mathfrak{g}$.
    """
    import numpy as np

    def get_comps(t):
        if isinstance(t, str):
            return [s.strip() for s in t.split("+") if s.strip()]
        return list(t)

    user_comps = get_comps(target)
    sorted_user_comps = sorted(user_comps)

    all_branchings = BranchingEngine.get_subalgebras(origin)

    def search_branchings(branchings):
        match_count = 0
        for c_target, c_proj, c_type in branchings:
            if embedding_type is not None and c_type != embedding_type:
                continue
            c_comps = get_comps(c_target)
            if sorted(c_comps) == sorted_user_comps:
                if match_count == embedding_index:
                    used_cached = set()
                    row_mapping = []

                    cached_ranges = []
                    curr = 0
                    for comp in c_comps:
                        r = rank_of(comp)
                        cached_ranges.append((comp, list(range(curr, curr + r))))
                        curr += r

                    for u_comp in user_comps:
                        for idx, (c_comp, c_range) in enumerate(cached_ranges):
                            if c_comp == u_comp and idx not in used_cached:
                                used_cached.add(idx)
                                row_mapping.extend(c_range)
                                break

                    return c_proj[row_mapping, :]
                match_count += 1
        return None

    # Step 1: Try the cache (or dynamic list if cache didn't have the origin algebra)
    all_branchings = BranchingEngine.get_subalgebras(origin)
    result = search_branchings(all_branchings)
    if result is not None:
        return result

    # Step 2: If the origin WAS in the cache, but the specific target was missing
    # (e.g. an incomplete cache file), we force a dynamic generation fallback.
    regular = BranchingEngine._discover_regular_subalgebras(origin)
    special = BranchingEngine._discover_special_subalgebras(origin)
    dynamic_branchings = [(name, mat, "R") for name, mat in regular] + [
        (name, mat, "S") for name, mat in special
    ]

    result = search_branchings(dynamic_branchings)
    if result is not None:
        return result

    raise ValueError(
        f"Target subalgebra '{target}' not found as a maximal embedding in '{origin}'."
    )
