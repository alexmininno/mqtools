import numpy as np
import collections
import sympy as sp
import itertools
from fractions import Fraction
from sympy.liealgebras.cartan_type import CartanType

# --- Math Groundwork ---


class RootSpace:
    def __init__(self, alg_str):
        self.alg_str = alg_str
        self.c = sp.liealgebras.cartan_type.CartanType(alg_str)
        self.rank = self.c.rank()

        if self.alg_str == "A1":
            self.cartan_matrix = np.array([[2]], dtype=int)
        else:
            self.cartan_matrix = np.array(self.c.cartan_matrix().tolist(), dtype=int)

        self.cartan_matrix_inv = np.linalg.inv(self.cartan_matrix)
        self._positive_roots_simple = None
        self._positive_roots_dynkin = None

    def get_positive_roots_simple(self):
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
        w = np.array(weight)
        res = w - w[i] * self.cartan_matrix[i]
        return tuple(res.tolist())

    def dominant_weight_system(self, highest_weight):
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
        elif self.alg_str == "G2":
            return sp.Matrix([[1, -1, 0], [-2, 1, 1]])
        else:
            raise NotImplementedError(
                f"Orthogonal basis for {self.alg_str} not implemented."
            )

    def get_omega_matrix(self):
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
        pos_simple = self.get_positive_roots_simple()
        simple_ort = self.get_orthogonal_simple_roots()
        roots_ort = []
        for r in pos_simple:
            c = sp.Matrix(r).T
            root = c * simple_ort
            roots_ort.append(tuple(root.tolist()[0]))
        return roots_ort


class Representation:
    def __init__(self, root_space: RootSpace, highest_weight: list):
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
        v1 = sp.Matrix(w1).T
        v2 = sp.Matrix(w2)
        return (v1 * self.G * v2)[0, 0]

    def reflect_to_dominant(self, w):
        curr = tuple(w)
        while not all(x >= 0 for x in curr):
            for i in range(self.rs.rank):
                if curr[i] < 0:
                    curr = self.rs.weyl_reflect(curr, i)
        return curr

    def weight_multiplicity_dominant(self, dom_w):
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
    """E.g. A2 -> RootSpace("A2")"""
    if alg_str == "U1":
        return None  # U1 handler
    return RootSpace(alg_str)


def StarProduct(A_matrix, T_vars):
    """
    Computes Inner[Power, T, #, Times] & /@ A
    Basically, for each row in A (which is a root or a weight),
    computes the product T_i^A_i.
    Returns a list of these products.
    """
    if not isinstance(T_vars, (list, tuple)):
        T_vars = [T_vars]

    result = []
    for row in A_matrix:
        term = 1
        for i, val in enumerate(row):
            term *= T_vars[i] ** val
        result.append(term)
    return result


def FugRoots(G, x_vars):
    r"""
    Computes \sum_{\alpha \in \Phi} \prod x_i^{\alpha_i}
    excluding the Cartan elements (which evaluate to 1).
    Matches Mathematica: DeleteCases[StarProduct[roots, fug], 1]
    """
    if isinstance(G, str):
        if G == "U1":
            return 0
        rs = RootSpace(G)
    else:
        rs = G

    pos_roots = rs.get_positive_roots_dynkin()
    all_roots = pos_roots + [tuple(-x for x in r) for r in pos_roots]

    star_prod = StarProduct(all_roots, x_vars)
    # DeleteCases[..., 1]
    filtered = [term for term in star_prod if term != 1]

    return sum(filtered)


def FugRep(G, dynkin, x_vars):
    if isinstance(G, str):
        if G == "U1":
            charge = dynkin[0]
            return [x_vars[0] ** charge]
        if G == "A0":
            return [1]
        rs = RootSpace(G)
    else:
        rs = G

    rep = Representation(rs, dynkin)
    sys = rep.generate_full_weight_system()

    # Expand the weights by their multiplicity to match List@@@WeightSystem
    weights = []
    for w, m in sys:
        for _ in range(int(m)):
            weights.append(w)

    return StarProduct(weights, x_vars)


def TFRep(G, dynkin, x_vars):
    return sum(FugRep(G, dynkin, x_vars))


def GetAdjointChar(alg_str, x_vars):
    if alg_str == "U1":
        return 1
    rs = RootSpace(alg_str)
    # Adjoint = FugRoots + rank (Cartans)
    return FugRoots(rs, x_vars) + rs.rank


def MakeItCharacter(configs, vars_list):
    """
    Takes configs e.g. ["A2 + B2", "G2"]
    and a list of sympy variables, flat.
    Returns composite polynomial string/expr.
    """
    results = []
    for config in configs:
        alg_strings = config.split(" + ")
        char = 0
        var_idx = 0
        for alg in alg_strings:
            if alg == "U1":
                r = 1
            else:
                r = RootSpace(alg).rank
            sub_vars = vars_list[var_idx : var_idx + r]
            char += GetAdjointChar(alg, sub_vars)
            var_idx += r
        results.append(char)
    return results


def dim_of(algebra_name: str) -> int:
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
    if algebra_name == "U1":
        return 1
    if algebra_name in ["G2", "F4", "E6", "E7", "E8"]:
        return int(algebra_name[1])
    return int(algebra_name[1:])


def find_lie_algebras_by_dimension(d: int, r: int = None, include_u1: bool = False):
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
    for n in range(4, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n - 1) <= d:
            valid_algebras.append(f"D{n}")
    for exc in ["G2", "F4", "E6", "E7", "E8"]:
        if dim_of(exc) <= d:
            valid_algebras.append(exc)

    dims = [dim_of(a) for a in valid_algebras]
    bounds = [range(d // dim + 1) for dim in dims]
    sols = []
    for test_mults in itertools.product(*bounds):
        if sum(m * dim for m, dim in zip(test_mults, dims)) == d:
            if (
                r is None
                or sum(
                    m * rk
                    for m, rk in zip(test_mults, [rank_of(a) for a in valid_algebras])
                )
                == r
            ):
                sols.append(test_mults)

    if not sols:
        return []
    configs = []
    for sol in sols:
        config = []
        for a, count in zip(valid_algebras, sol):
            config.extend([a] * count)
        configs.append(config)
    configs.sort(key=lambda x: (len(x), " + ".join(x)))
    return [" + ".join(c) for c in configs]


def FindWeylMapping(poly_src, vars_src, poly_tgt, vars_tgt):
    """
    Finds a mapping from vars_src to vars_tgt that equates poly_src to poly_tgt.
    This reconstructs the exponent matrices and simple root bases to find permutations.
    """
    poly_src = sp.expand(poly_src)
    poly_tgt = sp.expand(poly_tgt)

    def extract_exponents(poly, variables):
        if poly.is_Add:
            terms = poly.args
        else:
            terms = [poly]

        exps = []
        for term in terms:
            # We filter out constant terms (cartan elements)
            is_const = True
            e = []
            for v in variables:
                deg = sp.degree(term, v)
                if deg != 0:
                    is_const = False
                e.append(int(deg))
            if not is_const:
                exps.append(e)
        # Remove duplicates
        unique_exps = []
        for e in exps:
            if e not in unique_exps:
                unique_exps.append(e)
        return np.array(unique_exps)

    exps_src = extract_exponents(poly_src, vars_src)
    exps_tgt = extract_exponents(poly_tgt, vars_tgt)

    if len(exps_src) == 0 or len(exps_src) != len(exps_tgt):
        return None

    tgt_sorted = sorted([tuple(x) for x in exps_tgt])

    def get_simple_roots_heuristic(roots_matrix, n_vars):
        # We try random hyperplanes until we find a set of positive roots
        # Then we find the simple roots
        roots = roots_matrix
        for _ in range(100):
            t = np.random.uniform(-1, 1, size=(n_vars,))
            dots = roots.dot(t)
            if np.min(np.abs(dots)) > 1e-5:
                pos_roots = roots[dots > 0]
                # Filter out those that can be written as sum of others
                simple = []
                for p in pos_roots:
                    # check if p = a + b where a, b in pos_roots
                    is_sum = False
                    for a in pos_roots:
                        if not np.array_equal(a, p):
                            diff = p - a
                            if any(np.array_equal(diff, r) for r in pos_roots):
                                is_sum = True
                                break
                    if not is_sum:
                        simple.append(p)
                if len(simple) == n_vars:
                    return np.array(simple)
        return None

    basis_x = get_simple_roots_heuristic(exps_src, len(vars_src))
    basis_y = get_simple_roots_heuristic(exps_tgt, len(vars_tgt))

    if basis_x is None or basis_y is None:
        return None

    final_M = None
    import itertools

    for p in itertools.permutations(range(len(vars_src))):
        basis_y_perm = basis_y[list(p)]
        # basis_x * M = basis_y_perm => M = inv(basis_x) * basis_y_perm
        try:
            M = np.linalg.solve(basis_x, basis_y_perm)
            # check if M has integer entries and maps correctly
            if np.allclose(M, np.round(M)):
                M_int = np.round(M).astype(int)
                # verify full mapping
                mapped = exps_src.dot(M_int)
                mapped_sorted = sorted([tuple(x) for x in mapped])
                if mapped_sorted == tgt_sorted:
                    final_M = M_int
                    break
        except np.linalg.LinAlgError:
            pass

    if final_M is None:
        return None

    # Construct rules: vars_src[i] -> prod vars_tgt[j] ** M[i, j]
    rules = {}
    for i in range(len(vars_src)):
        val = 1
        for j in range(len(vars_tgt)):
            val *= vars_tgt[j] ** int(final_M[i, j])
        rules[vars_src[i]] = val
    return rules


def IdentifyAndMap(poly, vars_source, vars_target):
    poly = sp.expand(poly)
    r = len(vars_source)
    # Dimension is poly evaluated at 1
    d = int(poly.subs({v: 1 for v in vars_source}))

    print(f"Input Rank: {r} | Input Dimension: {d}")
    candidates = find_lie_algebras_by_dimension(d, r=r)
    if not candidates:
        return "No candidate algebras found."

    print(f"Testing {len(candidates)} semisimple configurations...")
    for cand_str in candidates:
        print(f"-> Testing: {cand_str}")
        tgt_chars = MakeItCharacter([cand_str], vars_target)
        if tgt_chars:
            tgt_char = tgt_chars[0]
            mapping = FindWeylMapping(poly, vars_source, tgt_char, vars_target)
            if mapping is not None:
                print("Match Found!")
                return {"config": cand_str, "mapping": mapping}
    return "No isomorphic mapping found."
