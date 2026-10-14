"""Irreducible representations, weight systems, invariants, and conjugation.

This module focuses on individual irreducible representations (irreps) of
Lie algebras. It provides algorithms for evaluating weight systems and
multiplicities via Freudenthal's recursion formula, computing algebraic
invariants (Weyl dimension, quadratic Casimir, Dynkin index), testing
representation reality/complexity, and finding canonical names.

Note:
    For formal direct sums of representations and Clebsch–Gordan tensor product
    decompositions, see `mqtools.liealgebras.tensor_products`.
"""

import collections
import warnings
from fractions import Fraction

import numpy as np
import sympy as sp

from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    rank_of,
)
from .root_space import RootSpace


__all__ = [
    "Representation",
    "adjoint_highest_weight",
    "casimir_invariant",
    "find_highest_weights_by_dimension",
    "find_name_by_highest_weights",
    "get_conjugate_irrep",
    "get_conjugate_weight",
    "index_of",
    "is_complex_irrep",
    "is_real_irrep",
    "weyl_dimension",
]


class Representation:
    """Computes weights and multiplicities for Lie algebra representations.

    Implements the computation of weights and their multiplicities for a
    finite-dimensional representation of a Lie algebra.
    """

    def __init__(
        self, root_space: RootSpace, highest_weight: list, slansky: bool = False
    ):
        """Initializes a representation defined by its highest weight.

        Constructs the associated inner product metric.
        """
        if slansky != root_space.slansky:
            if slansky:
                highest_weight = dynkin_slansky_to_bourbaki(
                    root_space.alg_str, highest_weight
                )
            else:
                highest_weight = dynkin_bourbaki_to_slansky(
                    root_space.alg_str, highest_weight
                )
        self.rs = root_space
        self.highest_weight = tuple(highest_weight)
        self._multiplicities = {}
        self._build_metric_matrix()

        self.dominant_weights = self.rs.dominant_weight_system(
            self.highest_weight, slansky=self.rs.slansky
        )

        def level(weight):
            diff_dynkin = np.array(self.highest_weight) - np.array(weight)
            c = np.dot(diff_dynkin, self.rs.cartan_matrix_inv)
            return round(sum(c))

        self.dominant_weights.sort(key=level)

    def _build_metric_matrix(self):
        r"""Constructs the symmetric inner product metric $G$.

        Evaluates scalar products $(\lambda, \mu)$ across the dominant weight
        lattice.
        """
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
                        D_diag[j] = D_diag[i] * Fraction(
                            int(A[j, i]), int(A[i, j])
                        )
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

    def inner_product(self, weight1, weight2, slansky: bool = False):
        """Computes inner product between two weights using Cartan metric.

        Evaluates the inner product in the Dynkin basis (floating point for
        performance).
        """
        if slansky != self.rs.slansky:
            if slansky:
                weight1 = dynkin_slansky_to_bourbaki(self.rs.alg_str, weight1)
                weight2 = dynkin_slansky_to_bourbaki(self.rs.alg_str, weight2)
            else:
                weight1 = dynkin_bourbaki_to_slansky(self.rs.alg_str, weight1)
                weight2 = dynkin_bourbaki_to_slansky(self.rs.alg_str, weight2)
        v1 = np.array(weight1, dtype=float)
        v2 = np.array(weight2, dtype=float)
        return float(np.dot(v1, np.dot(self.G, v2)))

    def exact_inner_product(self, weight1, weight2, slansky: bool = False):
        """Computes exact rational inner product between two weights.

        Uses the exact SymPy Cartan metric in the Dynkin basis.
        """
        if slansky != self.rs.slansky:
            if slansky:
                weight1 = dynkin_slansky_to_bourbaki(self.rs.alg_str, weight1)
                weight2 = dynkin_slansky_to_bourbaki(self.rs.alg_str, weight2)
            else:
                weight1 = dynkin_bourbaki_to_slansky(self.rs.alg_str, weight1)
                weight2 = dynkin_bourbaki_to_slansky(self.rs.alg_str, weight2)
        v1 = sp.Matrix(weight1).T
        v2 = sp.Matrix(weight2)
        return (v1 * self.G_sp * v2)[0, 0]

    def reflect_to_dominant(self, weight, slansky: bool = False):
        """Reflects a weight into the dominant Weyl chamber.

        Sequentially applies Weyl reflections on coordinates with negative
        Dynkin labels until the resulting weight lies in the dominant chamber.
        """
        if slansky != self.rs.slansky:
            if slansky:
                weight = dynkin_slansky_to_bourbaki(self.rs.alg_str, weight)
            else:
                weight = dynkin_bourbaki_to_slansky(self.rs.alg_str, weight)
        curr = tuple(weight)
        while not all(
            curr[i] >= 0
            for i in range(self.rs.rank)
            if self.rs.cartan_matrix[i, i] > 0
        ):
            for i in range(self.rs.rank):
                if self.rs.cartan_matrix[i, i] > 0 and curr[i] < 0:
                    curr = self.rs.weyl_reflect(
                        curr, i, slansky=self.rs.slansky
                    )
        if slansky != self.rs.slansky:
            if slansky:
                curr = dynkin_bourbaki_to_slansky(self.rs.alg_str, curr)
            else:
                curr = dynkin_slansky_to_bourbaki(self.rs.alg_str, curr)
        return curr

    def weight_multiplicity_dominant(
        self, dominant_weight, slansky: bool = False
    ):
        """Computes multiplicity of a dominant weight via Freudenthal's formula.

        Evaluates Freudenthal's multiplicity formula recursively.
        """
        if slansky != self.rs.slansky:
            if slansky:
                dominant_weight = dynkin_slansky_to_bourbaki(
                    self.rs.alg_str, dominant_weight
                )
            else:
                dominant_weight = dynkin_bourbaki_to_slansky(
                    self.rs.alg_str, dominant_weight
                )

        if dominant_weight in self._multiplicities:
            return self._multiplicities[dominant_weight]

        if dominant_weight == self.highest_weight:
            self._multiplicities[dominant_weight] = sp.Rational(1)
            return sp.Rational(1)

        rho = tuple([1] * self.rs.rank)
        lambda_rho = tuple(
            x + y for x, y in zip(self.highest_weight, rho, strict=False)
        )
        mu_rho = tuple(
            x + y for x, y in zip(dominant_weight, rho, strict=False)
        )

        denom = self.inner_product(
            lambda_rho, lambda_rho, slansky=self.rs.slansky
        ) - self.inner_product(mu_rho, mu_rho, slansky=self.rs.slansky)
        if denom == 0:
            return sp.Rational(0)

        total = sp.Rational(0)
        pos_roots_d = self.rs.get_positive_roots_dynkin()

        for alpha in pos_roots_d:
            k = 1
            while True:
                w_k = tuple(
                    dominant_weight[i] + k * alpha[i]
                    for i in range(self.rs.rank)
                )
                ref_w_k = self.reflect_to_dominant(w_k, slansky=self.rs.slansky)
                if ref_w_k not in self.dominant_weights:
                    break
                m_wk = self.weight_multiplicity_dominant(
                    ref_w_k, slansky=self.rs.slansky
                )
                if m_wk == 0:
                    break
                term = m_wk * self.inner_product(
                    w_k, alpha, slansky=self.rs.slansky
                )
                total += term
                k += 1

        mult = round((2 * total) / denom)
        self._multiplicities[dominant_weight] = mult
        return mult

    def generate_full_weight_system(self, slansky: bool = False):
        """Generates complete set of weights and multiplicities.

        Constructs the full Weyl orbits of the dominant weights.
        """
        system = []
        for dom_w in self.dominant_weights:
            m = self.weight_multiplicity_dominant(
                dom_w, slansky=self.rs.slansky
            )
            if m > 0:
                orbit = {dom_w}
                queue = collections.deque([dom_w])
                while queue:
                    w = queue.popleft()
                    for i in range(self.rs.rank):
                        if w[i] != 0:
                            new_w = self.rs.weyl_reflect(
                                w, i, slansky=self.rs.slansky
                            )
                            if new_w not in orbit:
                                orbit.add(new_w)
                                queue.append(new_w)
                for w in orbit:
                    if slansky != self.rs.slansky:
                        if slansky:
                            w = dynkin_bourbaki_to_slansky(self.rs.alg_str, w)
                        else:
                            w = dynkin_slansky_to_bourbaki(self.rs.alg_str, w)
                    system.append((w, m))
        return system

    def generate_orthogonal_weight_system(self):
        """Maps full weight system from Dynkin basis to orthogonal basis.

        Uses the Omega matrix for coordinate transformation.
        """
        system = self.generate_full_weight_system(slansky=self.rs.slansky)
        omega = self.rs.get_omega_matrix()
        ort_system = []
        for w, m in system:
            c = sp.Matrix(w).T
            w_ort = c * omega
            ort_system.append((tuple(w_ort.tolist()[0]), m))
        return ort_system

    def __mul__(self, other):
        """Compute tensor product decomposition with another representation."""
        if isinstance(other, Representation):
            from .tensor_products import decompose_product

            return decompose_product(self, other)
        return NotImplemented


def weyl_dimension(
    root_space: RootSpace, highest_weight: tuple, slansky: bool = False
) -> int:
    r"""Computes dimension of an irrep via the Weyl dimension formula.

    Scales inner products by the diagonal Cartan metric to account for
    non-simply laced root systems, computing the product over all positive
    roots natively.
    """
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.alg_str, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.alg_str, highest_weight
            )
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


def find_highest_weights_by_dimension(
    algebra: str | RootSpace, target_dim: int, slansky: bool = False
) -> list[tuple]:
    r"""Finds highest weights corresponding to a specified dimension.

    Uses a breadth-first search across the highest weight lattice. Since the
    Weyl dimension formula is strictly monotonically increasing with respect
    to the addition of any fundamental weight, the search is mathematically
    guaranteed to safely terminate once the evaluated dimensions exceed the
    `target_dim` without needing arbitrary combinatorial bounds.
    """
    if isinstance(algebra, str):
        algebra = canonicalize_algebra(algebra)
        root_space = RootSpace(algebra, slansky=slansky)
    else:
        root_space = algebra

    rank = root_space.rank

    if target_dim == 1:
        res = [tuple([0] * rank)]
        if slansky:
            res = [
                dynkin_bourbaki_to_slansky(root_space.alg_str, w) for w in res
            ]
        return res

    results = []
    visited = set()
    queue = [tuple([0] * rank)]

    while queue:
        current_w = queue.pop(0)

        for i in range(rank):
            new_w = list(current_w)
            new_w[i] += 1
            new_w = tuple(new_w)

            if new_w not in visited:
                visited.add(new_w)
                dim = weyl_dimension(
                    root_space, new_w, slansky=root_space.slansky
                )

                if dim == target_dim:
                    results.append(new_w)
                elif dim < target_dim:
                    queue.append(new_w)

    if slansky != root_space.slansky:
        if slansky:
            results = [
                dynkin_bourbaki_to_slansky(root_space.alg_str, w)
                for w in results
            ]
        else:
            results = [
                dynkin_slansky_to_bourbaki(root_space.alg_str, w)
                for w in results
            ]
    return results


def find_name_by_highest_weights(
    algebra: str | RootSpace, highest_weight: tuple, slansky: bool = False
) -> str:
    r"""Generates canonical LaTeX string for a given highest weight.

    Enforces LieART/Slansky naming and sorting conventions
    (e.g., \overline{16}_s, 105').
    """
    alg_str = algebra if isinstance(algebra, str) else algebra.alg_str
    rs_slansky = slansky if isinstance(algebra, str) else algebra.slansky
    if slansky != rs_slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(alg_str, highest_weight)
        else:
            highest_weight = dynkin_bourbaki_to_slansky(alg_str, highest_weight)

    if isinstance(algebra, str):
        algebra = canonicalize_algebra(algebra)
        root_space = RootSpace(algebra, slansky=slansky)
    else:
        root_space = algebra

    highest_weight = tuple(highest_weight)
    dim = weyl_dimension(root_space, highest_weight, slansky=root_space.slansky)

    # Check for special orthogonal subscripts (v, s, c)
    subscript = ""
    alg_fam = root_space.alg_str[0]
    n = root_space.rank
    if alg_fam in ["B", "D"]:
        hw_v = tuple([1] + [0] * (n - 1))
        hw_s = (
            tuple([0] * (n - 2) + [1, 0])
            if alg_fam == "D"
            else tuple([0] * (n - 1) + [1])
        )
        hw_c = tuple([0] * (n - 1) + [1]) if alg_fam == "D" else None

        if highest_weight == hw_v:
            subscript = "v"
        elif highest_weight == hw_s:
            subscript = "s"
        elif hw_c is not None and highest_weight == hw_c:
            subscript = "c"

    # Evaluate complex conjugation mapping
    w_conj = get_conjugate_weight(root_space.alg_str, highest_weight)
    is_barred = False

    def is_unbarred(highest_weight):
        wc = get_conjugate_weight(root_space.alg_str, highest_weight)
        return tuple(reversed(highest_weight)) <= tuple(reversed(wc))

    if highest_weight != w_conj and not is_unbarred(highest_weight):
        is_barred = True

    # Assign primes based on dimension degeneracies
    if subscript:
        primes = ""
    else:
        all_w = find_highest_weights_by_dimension(
            root_space, dim, slansky=root_space.slansky
        )
        unbarred_w = [w for w in all_w if is_unbarred(w)]

        def get_subscript(highest_weight):
            if alg_fam in ["B", "D"]:
                if highest_weight == hw_v:
                    return "v"
                if highest_weight == hw_s:
                    return "s"
                if hw_c is not None and highest_weight == hw_c:
                    return "c"
            return ""

        unbarred_w = [w for w in unbarred_w if not get_subscript(w)]

        def sort_key(highest_weight):
            c2 = casimir_invariant(
                root_space, highest_weight, slansky=root_space.slansky
            )
            return (c2, tuple(reversed(highest_weight)))

        unbarred_w.sort(key=sort_key)
        rep_unbarred = highest_weight if not is_barred else w_conj

        try:
            prime_idx = unbarred_w.index(rep_unbarred)
        except ValueError:
            prime_idx = 0

        primes = "'" * prime_idx

    # Assemble the LaTeX string
    base_dim = str(dim)
    if is_barred:
        base_dim = rf"\overline{{{base_dim}}}"

    name = f"{base_dim}{primes}"
    if subscript:
        name += f"_{{{subscript}}}"

    return name


def casimir_invariant(
    root_space: RootSpace, highest_weight: tuple, slansky: bool = False
) -> sp.Rational:
    r"""Computes quadratic Casimir $C_2(\lambda)$ for a representation.

    Evaluates inner product $\frac{1}{2}\langle \lambda, \lambda+2\rho\rangle$
    in the Dynkin basis using the Cartan metric $G$.
    """
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.alg_str, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.alg_str, highest_weight
            )
    rep = Representation(root_space, highest_weight, slansky=root_space.slansky)
    rho = tuple([1] * root_space.rank)
    highest_weight_plus_2rho = tuple(
        highest_weight[i] + 2 * rho[i] for i in range(root_space.rank)
    )
    val = rep.exact_inner_product(
        highest_weight, highest_weight_plus_2rho, slansky=root_space.slansky
    )
    return sp.Rational(val, 2)


def index_of(
    root_space: RootSpace, highest_weight: tuple, slansky: bool = False
) -> int:
    r"""Computes the Dynkin index of an irreducible representation.

    $I = \frac{\dim(\lambda)}{\dim(G)} 2 C_2(\lambda)$.
    """
    if slansky != root_space.slansky:
        if slansky:
            highest_weight = dynkin_slansky_to_bourbaki(
                root_space.alg_str, highest_weight
            )
        else:
            highest_weight = dynkin_bourbaki_to_slansky(
                root_space.alg_str, highest_weight
            )
    dim = weyl_dimension(root_space, highest_weight, slansky=root_space.slansky)
    casimir = casimir_invariant(root_space, highest_weight)
    dim_adj = dim_of(root_space.alg_str)

    idx = (dim * casimir * 2) / dim_adj
    return int(idx)


def get_conjugate_weight(
    algebra: str, highest_weight: tuple, slansky: bool = False
) -> tuple:
    r"""Computes highest weight of conjugate representation $\bar{\lambda}$.

    The conjugation automorphism is explicitly applied onto the Dynkin labels,
    operating natively within the Bourbaki convention.
    """
    if isinstance(algebra, (tuple, list)):
        warnings.warn(
            "Passing (highest_weight, algebra) to get_conjugate_weight is "
            "deprecated; use (algebra, highest_weight) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        algebra, highest_weight = highest_weight, algebra

    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        raise ValueError("Products not supported in get_conjugate_weight")

    if slansky:
        highest_weight = dynkin_slansky_to_bourbaki(algebra, highest_weight)

    if algebra == "U1":
        res = tuple(-x for x in highest_weight)
    else:
        fam = algebra[0]
        n = int(algebra[1:]) if len(algebra) > 1 else 0

        if fam == "A":
            res = tuple(highest_weight[::-1])
        elif fam == "D" and n % 2 != 0:
            res = tuple(
                list(highest_weight[:-2])
                + [highest_weight[-1], highest_weight[-2]]
            )
        elif fam == "E" and n == 6:
            # Bourbaki E6 conjugation swaps nodes 1 <-> 6, 3 <-> 5
            res = (
                highest_weight[5],
                highest_weight[1],
                highest_weight[4],
                highest_weight[3],
                highest_weight[2],
                highest_weight[0],
            )
        else:
            # B, C, F, G, E7, E8, and even-n D are self-conjugate
            res = tuple(highest_weight)

    if slansky and algebra != "U1":
        res = dynkin_bourbaki_to_slansky(algebra, res)
    return res


def get_conjugate_irrep(
    algebra: str | object,
    irrep: tuple | object | None = None,
    slansky: bool = False,
) -> tuple | object:
    r"""Evaluates conjugation transformation over a representation structure.

    Serves as the LieART equivalent to `Bar` and `ConjugateIrrep`. Maps the
    conjugation automorphism across the entire weight space, translating
    keys $\lambda \to \bar{\lambda}$ while preserving multiplicities.

    Args:
        algebra (str | object): Cartan algebra string or self-contained
            `RepSum` instance.
        irrep (tuple | object | None): Highest-weight Dynkin tuple or `RepSum`
            instance when `algebra` is a string.
        slansky (bool): If True, interprets and returns Dynkin labels in the
            Slansky convention.

    Returns:
        tuple | object: Conjugated highest-weight tuple or `RepSum` instance.
    """
    if hasattr(algebra, "root_space") and isinstance(algebra, dict):
        rep_obj = algebra
        result = type(rep_obj)(rep_obj.root_space)
        alg = rep_obj.root_space.alg_str
        for w, m in rep_obj.items():
            result[get_conjugate_weight(alg, w)] = m
        return result
    if hasattr(irrep, "root_space") and isinstance(irrep, dict):
        result = type(irrep)(irrep.root_space)
        alg = irrep.root_space.alg_str
        for w, m in irrep.items():
            result[get_conjugate_weight(alg, w)] = m
        return result
    if isinstance(algebra, (tuple, list)):
        if irrep is None:
            raise ValueError("algebra must be provided for tuple weights.")
        warnings.warn(
            "Passing (irrep, algebra) to get_conjugate_irrep is deprecated; "
            "use (algebra, irrep) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        algebra, irrep = irrep, algebra
    if irrep is None:
        raise ValueError("irrep must be provided when algebra is a string.")
    return get_conjugate_weight(algebra, irrep, slansky=slansky)


def is_real_irrep(
    algebra: str, highest_weight: tuple, slansky: bool = False
) -> bool:
    r"""Assesses whether an irreducible representation is real or pseudo-real.

    Verifies if it is invariant under conjugation $\bar{\lambda} = \lambda$.
    """
    if isinstance(algebra, (tuple, list)):
        warnings.warn(
            "Passing (highest_weight, algebra) to is_real_irrep is "
            "deprecated; use (algebra, highest_weight) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        algebra, highest_weight = highest_weight, algebra
    return tuple(highest_weight) == get_conjugate_weight(
        algebra, highest_weight, slansky=slansky
    )


def is_complex_irrep(
    algebra: str, highest_weight: tuple, slansky: bool = False
) -> bool:
    r"""Assesses whether an irreducible representation is complex.

    Verifies if it transforms under conjugation $\bar{\lambda} \neq \lambda$.
    """
    if isinstance(algebra, (tuple, list)):
        warnings.warn(
            "Passing (highest_weight, algebra) to is_complex_irrep is "
            "deprecated; use (algebra, highest_weight) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        algebra, highest_weight = highest_weight, algebra
    if slansky:
        highest_weight = dynkin_slansky_to_bourbaki(algebra, highest_weight)
    return tuple(highest_weight) != get_conjugate_weight(
        algebra, highest_weight
    )


def adjoint_highest_weight(algebra: str, slansky: bool = False) -> tuple:
    """Returns Dynkin labels of highest weight of adjoint representation.

    Strictly adheres to the Bourbaki convention for a given algebra.
    """
    algebra = canonicalize_algebra(algebra)
    if " + " in algebra:
        raise ValueError("Products not supported in adjoint_highest_weight")

    if algebra == "U1":
        return (0,)
    fam = algebra[0]
    n = rank_of(algebra)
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

    res = tuple(hw)
    if slansky:
        res = dynkin_bourbaki_to_slansky(algebra, res)
    return res
