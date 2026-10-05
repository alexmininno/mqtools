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
        conventions.
        """
        self.alg_str = alg_str
        fam = alg_str[0]
        
        if alg_str == "D2":
            self.rank = 2
            self.cartan_matrix = np.array([[2, 0], [0, 2]], dtype=int)
        elif alg_str == "D1" or alg_str in ["A1", "B1", "C1"]:
            self.rank = 1
            self.cartan_matrix = np.array([[2]], dtype=int)

        elif alg_str == "D3":
            # Isomorphic to A3
            self.rank = 3
            self.cartan_matrix = np.array([[2, -1, 0], [-1, 2, -1], [0, -1, 2]], dtype=int)
        else:
            self.rank = int(alg_str[1:])
            n = self.rank
            A = np.zeros((n, n), dtype=int)
            np.fill_diagonal(A, 2)
            
            if fam == "A":
                for i in range(n - 1):
                    A[i, i+1] = -1
                    A[i+1, i] = -1
            elif fam == "B":
                for i in range(n - 2):
                    A[i, i+1] = -1
                    A[i+1, i] = -1
                A[n-2, n-1] = -2  # Node n-1 is long
                A[n-1, n-2] = -1  # Node n is short
            elif fam == "C":
                for i in range(n - 2):
                    A[i, i+1] = -1
                    A[i+1, i] = -1
                A[n-2, n-1] = -1  # Node n-1 is short
                A[n-1, n-2] = -2  # Node n is long
            elif fam == "D":
                A = np.zeros((n, n), dtype=int)
                np.fill_diagonal(A, 2)
                for i in range(n - 2):
                    A[i, i+1] = -1
                    A[i+1, i] = -1
                # Node n-2 (index n-3) connects to n-1 (index n-2) and n (index n-1)
                A[n-3, n-2] = -1; A[n-2, n-3] = -1
                A[n-3, n-1] = -1; A[n-1, n-3] = -1
            elif fam == "E":
                # E6, E7, E8
                # 1 - 3 - 4 - 5 - 6 (- 7 - 8)
                #         |
                #         2
                edges = [(0, 2), (2, 3), (3, 4), (1, 3)]
                if n >= 6: edges.append((4, 5))
                if n >= 7: edges.append((5, 6))
                if n >= 8: edges.append((6, 7))
                for u, v in edges:
                    A[u, v] = -1
                    A[v, u] = -1
            elif alg_str == "F4":
                # 1 - 2 => 3 - 4 (1,2 long, 3,4 short)
                A = np.array([
                    [ 2, -1,  0,  0],
                    [-1,  2, -2,  0],
                    [ 0, -1,  2, -1],
                    [ 0,  0, -1,  2]
                ], dtype=int)
            elif alg_str == "G2":
                # 1 => 2 (1 short, 2 long)
                A = np.array([
                    [ 2, -1],
                    [-3,  2]
                ], dtype=int)
            
            self.cartan_matrix = A

        self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None

    def get_positive_roots_simple(self):
        """
        Constructs the positive roots expressed in the basis of simple roots by 
        iteratively adding simple roots and verifying containment within the root system.
        """
        if self._positive_roots_simple is not None:
            return self._positive_roots_simple

        positive_roots = set()
        for i in range(self.rank):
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
                if all(x >= 0 for x in new_w):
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
            c = np.linalg.solve(self.rs.cartan_matrix, diff_dynkin)
            return round(sum(c))

        self.dominant_weights.sort(key=level)

    def _build_G_matrix(self):
        A = self.rs.cartan_matrix
        n = self.rs.rank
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
        D_diag_int = [int(x * lcm) for x in D_diag]

        A_sp = sp.Matrix(A.tolist())
        D_sp = sp.diag(*D_diag_int)
        self.G = A_sp.inv() * D_sp

    def inner_product(self, w1, w2):
        """
        Computes the inner product between two weights in the Dynkin basis using 
        the Cartan metric.
        """
        v1 = sp.Matrix(w1).T
        v2 = sp.Matrix(w2)
        return (v1 * self.G * v2)[0, 0]

    def reflect_to_dominant(self, w):
        """
        Sequentially applies Weyl reflections on coordinates with negative Dynkin 
        labels until the resulting weight lies in the dominant Weyl chamber.
        """
        curr = tuple(w)
        while not all(x >= 0 for x in curr):
            for i in range(self.rs.rank):
                if curr[i] < 0:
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

        mult = (2 * total) / denom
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


# --- LieART Logic Functions ---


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
    Converts Dynkin labels from Bourbaki convention to Slansky convention.
    The primary differences are in E6, E7, E8, and G2. 
    Other algebras (A, B, C, D, F4) are identical in both conventions.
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
        return (labels[0], labels[2], labels[3], labels[4], labels[5], labels[6], labels[1])
    elif alg == "E8":
        # Bourbaki: 1-3-4-5-6-7-8 with 2 attached to 3
        # Slansky: 1-2-3-4-5-6-7 with 8 attached to 3
        return (labels[0], labels[2], labels[3], labels[4], labels[5], labels[6], labels[7], labels[1])
    elif alg == "G2":
        # Bourbaki: 1 is short, 2 is long
        # Slansky: 1 is long, 2 is short
        return (labels[1], labels[0])
    return labels


def dynkin_slansky_to_bourbaki(algebra_name: str, labels: tuple) -> tuple:
    """
    Converts Dynkin labels from Slansky convention to Bourbaki convention.
    """
    if isinstance(labels, list):
        labels = tuple(labels)
        
    alg = algebra_name.strip()
    if alg == "E6":
        # Inverse of B -> S
        # B = (S1, S6, S2, S3, S4, S5)
        return (labels[0], labels[5], labels[1], labels[2], labels[3], labels[4])
    elif alg == "E7":
        return (labels[0], labels[6], labels[1], labels[2], labels[3], labels[4], labels[5])
    elif alg == "E8":
        return (labels[0], labels[7], labels[1], labels[2], labels[3], labels[4], labels[5], labels[6])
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
                full_mults = current_mults + [0] * (len(valid_algebras) - len(current_mults))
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
                current_mults + [m]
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


