"""Lie algebra characters, weight systems, Haar measure, and representations."""

import itertools
import random
from collections import deque

import numpy as np
import sympy as sp

from .branching_rules import BranchingEngine
from .properties import (
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_lie_algebras_by_dimension,
    rank_of,
)
from .representations import Representation
from .root_space import RootSpace


__all__ = [
    # Canonical API
    "adjoint_character",
    "character_decomposition",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_fugacities_mapping",
    "find_fugacity_mapping",
    "find_lie_algebras_by_dimension",
    "haar_measure",
    "highest_weights_from",
    "identify_algebra",
    "irrep_character",
    "make_character",
    "monomial_coefficient",
    "star_product",
    # Backward compatibility (deprecated, will be removed in a future release)
    "FindWeylMapping",
    "FugRep",
    "FugRoots",
    "GetAdjointChar",
    "IdentifyAndMap",
    "MakeItCharacter",
    "StarProduct",
    "TFRep",
]


def star_product(matrix, fugacities):
    r"""Evaluate monomial product along weight or root matrix rows.

    Given a matrix or iterable `matrix` where each row corresponds to a root or
    weight vector $\alpha$, this function computes the Laurent monomial
    $\prod_i x_i^{\alpha_i}$ for each row, mapping lattice coordinates to
    monomials in the specified fugacities.

    Args:
        matrix (Iterable[Sequence[int | float]]): Matrix or iterable of
            weight/root vectors, where each row represents integer or rational
            coordinates $(\alpha_1, \dots, \alpha_r)$.
        fugacities (Sequence[sp.Expr | sp.Symbol] | sp.Expr): Fugacity
            variables $(x_1, \dots, x_r)$. If a single variable or symbol is
            provided, it is treated as a single-element list.

    Returns:
        list[sp.Expr]: List of symbolic monomials $\prod_i x_i^{\alpha_i}$
        evaluated for each row in `matrix`.
    """
    if not isinstance(fugacities, (list, tuple)):
        fugacities = [fugacities]

    result = []
    for row in matrix:
        term = 1
        for i, val in enumerate(row):
            term *= fugacities[i] ** val
        result.append(term)
    return result


def _fug_roots(algebra, fugacities, slansky: bool = False):
    r"""Evaluate non-zero root fugacity sum for a Lie algebra.

    Evaluates the sum over all non-zero roots $\alpha \in \Phi$ of the
    corresponding fugacity monomials $\prod_i x_i^{\alpha_i}$.
    Cartan elements (which evaluate to 1) are explicitly excluded from the
    summation.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "E6") or
            an existing `RootSpace` instance.
        fugacities (Sequence[sp.Expr | sp.Symbol]): Ordered list of fugacity
            variables $(x_1, \dots, x_r)$ matching the rank of the algebra.
        slansky (bool, optional): If True, permutes the Dynkin root coordinates
            to match the Slansky Dynkin labeling convention rather than
            Bourbaki. Defaults to False.

    Returns:
        sp.Expr: Symbolic sum
        $\sum_{\alpha \in \Phi \setminus \{0\}} \prod_i x_i^{\alpha_i}$.
    """
    if isinstance(algebra, str):
        if algebra == "U1":
            return 0
        rs = RootSpace(algebra)
        alg_str = algebra
    else:
        rs = algebra
        alg_str = rs.alg_str

    pos_roots = rs.get_positive_roots_dynkin()
    if slansky:
        pos_roots = [
            tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
            for r in pos_roots
        ]

    all_roots = pos_roots + [tuple(-x for x in r) for r in pos_roots]

    star_prod = star_product(all_roots, fugacities)
    # DeleteCases[..., 1]
    filtered = [term for term in star_prod if term != 1]

    return sp.Add(*filtered) if filtered else 0


def _fug_rep(algebra, highest_weight, fugacities, slansky: bool = False):
    r"""Generate weight monomials for a Lie algebra representation.

    Generates the list of weight monomials $\prod_i x_i^{w_i}$ for a
    representation of the Lie algebra characterized by the highest
    weight `highest_weight`. Weights are expanded according to their
    multiplicities.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "D4") or
            an existing `RootSpace` instance.
        highest_weight (Sequence[int]): Highest weight Dynkin labels specifying
            the irreducible representation.
        fugacities (Sequence[sp.Expr | sp.Symbol]): Ordered list of fugacity
            variables $(x_1, \dots, x_r)$ matching the rank of the algebra.
        slansky (bool, optional): If True, interprets and processes Dynkin
            labels in the Slansky convention rather than Bourbaki. Defaults
            to False.

    Returns:
        list[sp.Expr]: List of weight monomials $\prod_i x_i^{w_i}$ with
        elements duplicated according to their weight multiplicities.
    """
    if isinstance(algebra, str):
        if algebra == "U1":
            charge = highest_weight[0]
            return [fugacities[0] ** charge]
        if algebra == "A0":
            return [1]
        rs = RootSpace(algebra)
    else:
        rs = algebra

    rep = Representation(rs, highest_weight, slansky=slansky)
    sys = rep.generate_full_weight_system(slansky=slansky)

    # Expand the weights by their multiplicity to match List@@@WeightSystem
    weights = []
    for w, m in sys:
        for _ in range(int(m)):
            weights.append(w)

    return star_product(weights, fugacities)


def irrep_character(
    algebra, highest_weight, fugacities=None, slansky: bool = False
):
    r"""Compute representation character polynomial.

    Computes the character $\chi_R = \sum_{w \in R} m_w \prod_i z_i^{w_i}$ of
    the irreducible representation $R$ of the Lie algebra characterized by the
    highest weight `highest_weight`. If no fugacity variables are provided,
    generic symbols $z_1, \dots, z_r$ are generated.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "E6") or
            an existing `RootSpace` instance.
        highest_weight (Sequence[int]): Highest weight Dynkin labels specifying
            the irreducible representation.
        fugacities (Sequence[sp.Expr | sp.Symbol], optional): Ordered list of
            fugacity variables $(z_1, \dots, z_r)$. If None, variables
            `z1, z2, ...` are dynamically constructed. Defaults to None.
        slansky (bool, optional): If True, interprets and evaluates the Dynkin
            labels in the Slansky convention rather than Bourbaki. Defaults
            to False.

    Returns:
        sp.Expr: Character polynomial $\chi_R(z)$ as a SymPy expression.
    """
    if fugacities is None:
        rank = len(highest_weight)
        fugacities = [sp.Symbol(f"z{i + 1}") for i in range(rank)]
    return sp.Add(
        *_fug_rep(algebra, highest_weight, fugacities, slansky=slansky)
    )


def adjoint_character(algebra, fugacities=None, slansky: bool = False):
    r"""Compute adjoint representation character for Lie algebra configurations.

    Evaluates the character $\chi_{\mathrm{adj}}(z)$ of the adjoint
    representation for the simple Lie algebra or composite direct sum specified
    by `algebra` (e.g., "A2", "E6", "U1", or "A1 + A2").

    For direct product configurations delimited by " + ", the fugacities
    sequence is partitioned sequentially according to the rank of each
    constituent factor, and their individual adjoint characters are summed.

    Args:
        algebra (str | RootSpace): Lie algebra identifier, direct product
            sum string, or a `RootSpace` instance.
        fugacities (Sequence[sp.Expr | sp.Symbol] | None, optional): Ordered
            list of fugacity variables matching the total rank of the algebra.
            If None, variables `z1, z2, ...` are dynamically generated. Defaults
            to None.
        slansky (bool, optional): If True, evaluates in the Slansky Dynkin
            labeling convention rather than Bourbaki. Defaults to False.

    Returns:
        sp.Expr: Adjoint representation character polynomial as a SymPy
        expression.
    """
    if isinstance(algebra, str) and " + " in algebra:
        alg_strings = algebra.split(" + ")
        total_rank = sum(
            1 if alg == "U1" else RootSpace(alg).rank for alg in alg_strings
        )
        if fugacities is None:
            fugacities = [sp.Symbol(f"z{i + 1}") for i in range(total_rank)]
        char_val = sp.Integer(0)
        var_idx = 0
        for alg in alg_strings:
            r = 1 if alg == "U1" else RootSpace(alg).rank
            sub_vars = fugacities[var_idx : var_idx + r]
            char_val += adjoint_character(alg, sub_vars, slansky=slansky)
            var_idx += r
        return char_val

    if isinstance(algebra, str):
        if algebra == "U1":
            return sp.Integer(1)
        rs = RootSpace(algebra)
    else:
        rs = algebra

    if fugacities is None:
        fugacities = [sp.Symbol(f"z{i + 1}") for i in range(rs.rank)]

    return _fug_roots(rs, fugacities, slansky=slansky) + rs.rank


def make_character(configs, fugacities, slansky: bool = False):
    r"""Evaluate composite adjoint characters for multiple configurations.

    Args:
        configs (Iterable[str]): Algebra configuration strings (e.g.
            `["A2 + U1", "B2"]`).
        fugacities (Sequence[sp.Expr | sp.Symbol]): Fugacity variables matching
            the total rank of each configuration.
        slansky (bool, optional): If True, uses the Slansky convention. Defaults
            to False.

    Returns:
        list[sp.Expr]: List of adjoint character polynomials.
    """
    return [
        adjoint_character(cfg, fugacities, slansky=slansky)
        for cfg in configs
    ]


def haar_measure(
    algebra: str,
    rank: int,
    epsilon: int = 0,
    fugacity_prefix: str = "z",
    slansky: bool = False,
):
    """Return Haar measure and variables for the specified algebra.

    Implementation matches LieART positive roots mapping.

    Args:
        algebra: "U", "SU", "USp", "SO", "E", "F", "G" (case insensitive).
        rank: Rank of the algebra (N).
        epsilon: 0 for SO(2N), 1 for SO(2N+1). Ignored for other algebras.
        fugacity_prefix: Prefix for the fugacities (default 'z').
        slansky: If True, evaluates the Haar measure in the Slansky basis.

    Returns:
        (measure_expr, variables_list)
    """
    algebra = "USp" if algebra.upper() == "USP" else algebra.upper()

    if algebra == "U" or algebra == "SU":
        # Create variables z_1 ... z_N
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        # U(N) and SU(N) both have an SU(N) factor which corresponds to A_{N-1}.
        su_rank = rank - 1

        if su_rank == 0:
            # U(1) case, one variable
            return 1, vars_list

        alg_str = f"A{su_rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]

        # We need su_rank variables for the Haar measure
        su_vars = vars_list[:su_rank]

        # fugroots = star_product[roots, fug]
        fugroots = star_product(pos_roots, su_vars)

        # result = Product[1 - fugroots[[i]]]
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    elif algebra == "USp":
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0:
            return 1, vars_list

        alg_str = f"C{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]

        fugroots = star_product(pos_roots, vars_list)

        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    elif algebra == "SO":
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0:
            return 1, vars_list

        alg_fam = "B" if epsilon == 1 else "D"
        alg_str = f"{alg_fam}{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]

        fugroots = star_product(pos_roots, vars_list)

        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    elif algebra in ("E", "F", "G"):
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0:
            return 1, vars_list

        alg_str = f"{algebra}{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]

        fugroots = star_product(pos_roots, vars_list)

        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    raise NotImplementedError(
        f"Haar measure for {algebra} not yet supported in this way."
    )


def monomial_coefficient(expr, fugacities, exponents):
    r"""Extract coefficient of monomial from a polynomial expression.

    Extracts the coefficient of the monomial
    $\prod_i \text{fugacities}_i^{\text{exponents}_i}$ from the polynomial
    expression `expr`.

    Args:
        expr (sp.Expr): Multivariate polynomial expression.
        fugacities (Sequence[sp.Symbol]): Ordered sequence of fugacity
            variables.
        exponents (Sequence[int]): Target exponent tuple matching `fugacities`.

    Returns:
        sp.Expr: Extracted coefficient of the target monomial.
    """
    if len(fugacities) != len(exponents):
        raise ValueError(
            f"Length of variables ({len(fugacities)}) and "
            f"exponents ({len(exponents)}) do not match."
        )

    res = expr
    for v, n in zip(fugacities, exponents, strict=False):
        res = res.coeff(v, n)
    return res


def highest_weights_from(expr, fugacities, algebra="A", slansky: bool = False):
    r"""Identify highest weights of character polynomial for a Lie algebra.

    Identifies the highest weights of the character polynomial `expr` for the
    specified `algebra`. It extracts all weight vectors and determines the
    maximal elements under the partial ordering induced by the simple roots.

    Args:
        expr (sp.Expr): Character polynomial expanded in `fugacities`.
        fugacities (Sequence[sp.Symbol]): Fugacity variables of the character.
        algebra (str | RootSpace, optional): Target Lie algebra. Defaults to
            "A".
        slansky (bool, optional): If True, uses the Slansky convention.
            Defaults to False.

    Returns:
        list[tuple[int, ...]]: Dominant highest-weight Dynkin tuples.
    """
    return list(
        character_decomposition(
            expr, fugacities, algebra, slansky=slansky
        ).keys()
    )


def character_decomposition(
    expr, fugacities, algebra="A", max_iter=30, slansky: bool = False
):
    r"""Decompose polynomial into a sum of irreducible characters.

    Decomposes a polynomial `expr` into a sum of irreducible characters of the
    specified `algebra`. It iteratively identifies highest weights, extracts
    their coefficients, and subtracts the corresponding irreducible characters.
    Returns a dictionary mapping highest weights to their multiplicities.

    Args:
        expr (sp.Expr): Character polynomial expanded in `fugacities`.
        fugacities (Sequence[sp.Symbol]): Fugacity variables of the character.
        algebra (str | RootSpace, optional): Target Lie algebra. Defaults to
            "A".
        max_iter (int, optional): Maximum peeling iterations. Defaults to 30.
        slansky (bool, optional): If True, uses the Slansky convention.
            Defaults to False.

    Returns:
        dict[tuple[int, ...], sp.Expr]: Mapping from highest weights to
            multiplicities.
    """
    rs = RootSpace(algebra) if isinstance(algebra, str) else algebra
    inv_cartan = rs.cartan_matrix_inv

    expr, reps = sp.posify(expr)
    expr = sp.expand(expr).subs(reps)
    chars = {}

    poly_dict = {}
    if expr != 0:
        terms = expr.args if expr.is_Add else [expr]
        for term in terms:
            powers = term.as_powers_dict()
            w = tuple(int(powers.get(v, 0)) for v in fugacities)
            c = term
            for v, p in zip(fugacities, w, strict=False):
                if p != 0:
                    c = sp.cancel(c / (v**p))
            poly_dict[w] = poly_dict.get(w, 0) + c

    poly_dict = {
        w: sp.simplify(c)
        for w, c in poly_dict.items()
        if sp.simplify(c) != 0
    }

    iteration = 0
    while poly_dict and iteration < max_iter:
        dom_ws = [w for w in poly_dict if all(x >= 0 for x in w)]
        if not dom_ws:
            break

        # O(N) Highest Weight Search
        def get_level(weight):
            w_b = (
                dynkin_slansky_to_bourbaki(rs.alg_str, weight)
                if slansky
                else weight
            )
            return sum(np.array(w_b) @ inv_cartan)

        highest_w = max(dom_ws, key=get_level)
        coef = poly_dict.get(highest_w, 0)

        if coef == 0:
            break

        w_tuple = tuple(highest_w)
        chars[w_tuple] = chars.get(w_tuple, 0) + coef

        # O(1) Dictionary Subtraction
        rep = Representation(rs, highest_w, slansky=slansky)
        for weight, mult in rep.generate_full_weight_system(slansky=slansky):
            poly_dict[weight] = sp.simplify(
                poly_dict.get(weight, 0) - coef * mult
            )
            if poly_dict[weight] == 0:
                del poly_dict[weight]

        iteration += 1

    return chars


def find_fugacity_mapping(
    source_expr, source_fugacities, target_expr, target_fugacities
):
    r"""Determine variable transformation mapping source character to target.

    Determines the variable transformation from `source_fugacities` to
    `target_fugacities` that maps the character polynomial `source_expr` to
    `target_expr`. It extracts the exponent matrices for both polynomials and
    reconstructs the corresponding simple root bases to identify the
    permutation matrix.

    Args:
        source_expr: Source character polynomial in ``source_fugacities``.
        source_fugacities: Sequence of source fugacity symbols.
        target_expr: Target character polynomial in ``target_fugacities``.
        target_fugacities: Sequence of target fugacity symbols.

    Returns:
        dict or None: Mapping from each symbol in ``source_fugacities`` to a
        monomial in ``target_fugacities``, or ``None`` if no isomorphism is
        found.
    """
    source_expr = sp.expand(source_expr)
    target_expr = sp.expand(target_expr)

    def extract_exponents(expr, fugacities):
        terms = expr.args if expr.is_Add else [expr]

        exps = []
        for term in terms:
            e = []
            is_const = True
            powers_dict = term.as_powers_dict()
            for v in fugacities:
                p = powers_dict.get(v, 0)
                if p != 0:
                    is_const = False
                e.append(float(p))
            if not is_const:
                exps.append(e)

        # Remove duplicates
        unique_exps = []
        for e in exps:
            found = False
            for ue in unique_exps:
                if np.allclose(e, ue):
                    found = True
                    break
            if not found:
                unique_exps.append(e)
        return np.array(unique_exps)

    exps_src = extract_exponents(source_expr, source_fugacities)
    exps_tgt = extract_exponents(target_expr, target_fugacities)

    if len(exps_src) == 0 or len(exps_tgt) == 0:
        return None

    tgt_sorted = sorted([tuple(np.round(x, 6)) for x in exps_tgt])

    n_src = len(source_fugacities)
    n_tgt = len(target_fugacities)

    def get_simple_roots(roots):
        # Generate random t vector
        while True:
            t = np.array([random.uniform(-1, 1) for _ in range(roots.shape[1])])
            projs = roots.dot(t)
            if np.min(np.abs(projs)) >= 1e-5:
                break

        pos_roots = roots[projs > 0]

        # A root v is simple if it cannot be written as a sum of two
        # positive roots.
        # i.e., there is no u in pos_roots such that v - u is also in pos_roots.
        simple = []
        for v in pos_roots:
            is_simple = True
            for u in pos_roots:
                if not np.allclose(u, v):
                    diff = v - u
                    # check if diff is in pos_roots
                    for pr in pos_roots:
                        if np.allclose(diff, pr):
                            is_simple = False
                            break
                if not is_simple:
                    break
            if is_simple:
                simple.append(v)
        return np.array(simple)

    basis_x = get_simple_roots(exps_src)
    basis_y = get_simple_roots(exps_tgt)

    if len(basis_x) != len(basis_y):
        return None

    # If the number of simple roots is less than the number of variables,
    # it means there are U(1) factors (which have 0 roots).
    # We augment the basis with the null space to make the matrix square
    # and invertible.
    if len(basis_x) < n_src:
        try:
            null_x = [
                np.array(v.tolist(), dtype=float).flatten()
                for v in sp.Matrix(basis_x).nullspace()
            ]
            null_y = [
                np.array(v.tolist(), dtype=float).flatten()
                for v in sp.Matrix(basis_y).nullspace()
            ]
            if (
                len(null_x) + len(basis_x) == n_src
                and len(null_y) + len(basis_y) == n_tgt
            ):
                basis_x_aug = np.vstack([basis_x, np.array(null_x)])
                null_y_arr = np.array(null_y)
            else:
                return None
        except (ValueError, TypeError, AttributeError, IndexError):
            return None
    elif len(basis_x) == n_src and len(basis_y) == n_tgt:
        basis_x_aug = basis_x
        null_y_arr = np.empty((0, n_tgt))
    else:
        return None

    final_m = None
    num_roots = len(basis_y)
    for p_idx in itertools.permutations(range(num_roots)):
        basis_y_perm = basis_y[list(p_idx)]
        if len(null_y_arr) > 0:
            basis_y_aug = np.vstack([basis_y_perm, null_y_arr])
        else:
            basis_y_aug = basis_y_perm

        try:
            mat = np.linalg.solve(basis_x_aug, basis_y_aug)
            # check if M maps exps_src to exps_tgt
            mapped = exps_src.dot(mat)
            mapped_sorted = sorted([tuple(np.round(x, 6)) for x in mapped])
            if mapped_sorted == tgt_sorted:
                final_m = mat
                break
        except np.linalg.LinAlgError:
            continue

    if final_m is None:
        return None

    # Construct rules: source_fugacities[i] ->
    # prod target_fugacities[j] ** M[i, j]
    rules = {}
    for i in range(len(source_fugacities)):
        val = 1
        for j in range(len(target_fugacities)):
            power = final_m[i, j]
            if abs(power - round(power)) < 1e-6:
                power = round(power)
            else:
                power = sp.Rational(
                    str(np.round(power, 6))
                ).limit_denominator(100)
            val *= target_fugacities[j] ** power
        rules[source_fugacities[i]] = val
    return rules


def identify_algebra(
    expr,
    source_fugacities,
    target_fugacities=None,
    depth: int = 2,
    nodes=None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
):
    r"""Identify Lie algebra and evaluate fugacity isomorphism map.

    Identifies the Lie algebra $\mathfrak{g}$ associated with a character
    polynomial $\chi(z)$ and evaluates the isomorphism mapping from source
    fugacities $z_i$ to simple-root target fugacities $y_j$.

    The algorithm evaluates the adjoint dimension $d = \chi(1, \dots, 1)$
    and traverses up to four computational depths:
    - Depth 1: Simple Lie algebra isomorphisms where
      $\mathrm{rank}(\mathfrak{g}) = k$.
    - Depth 2: Semisimple direct sum isomorphisms with
      $\sum \mathrm{rank}(\mathfrak{g}_i) = k$.
    - Depth 3: Subalgebra branching embeddings $H \subset G$ where
      $\mathrm{rank}(G) > k$ and $\mathrm{rank}(H) = k$, discovered via
      breadth-first search of projection matrices without representation
      peeling.
    - Depth 4: Partial unrefinements mapping higher-rank representations to
      $k$ fugacities via combinatorial assignment over
      $\{z_i\} \cup \{1\} \cup \{z_i^{-1}\}$.

    Args:
        expr (sympy.Expr): Character polynomial expanded in source fugacities.
        source_fugacities (list): Sequence of symbolic or string variables
            defining the source fugacity basis.
        target_fugacities (list, optional): Sequence of target symbolic or
            string variables to receive the mapped simple root coordinates.
            Defaults to $[y_1, \dots, y_k]$.
        depth (int, optional): Search depth cutoff (1 to 4). Defaults to 2.
        nodes (int or Quiver, optional): Quiver node count or Quiver instance
            used to physically bound maximal flavor rank and $U(1)$
            multiplicity.
        allow_inverses (bool, optional): If True, admits inverse monomials
            $z_i^{-1}$ into Depth 4 unrefinement pools. Defaults to False.
        return_all (bool, optional): If True, returns a list of all matching
            configurations rather than the singular primary match. Defaults
            to False.
        verbose (bool, optional): If True, prints execution diagnostics across
            search depths. Defaults to False.

    Returns:
        dict or list[dict] or str: Match dictionary containing algebra
        classification, target coordinate mapping, and branching metadata,
        or a list of such dictionaries if `return_all=True`. Returns
        "No match found" (or empty list) if unmatched.
    """
    # 0. Input sanitization & variable extraction
    vars_source_found = [
        sp.Symbol(v) if isinstance(v, str) else v
        for v in source_fugacities
        if str(v) != "t"
    ]
    vars_source_found = sorted(vars_source_found, key=lambda x: str(x))
    k = len(vars_source_found)
    if k == 0:
        return [] if return_all else "No match found"

    # Filter auxiliary series parameter t if present
    if (
        expr.has(sp.Symbol("t"))
        and "t" not in [str(v) for v in vars_source_found]
    ):
        expr = expr.subs(sp.Symbol("t"), 1)

    expr = sp.expand(expr)
    expr = expr.xreplace(
        {
            c: int(round(float(c)))
            for c in expr.atoms(sp.Float)
            if abs(c - round(float(c))) < 1e-9
        }
    )

    # Dimension evaluation: d = chi(1, ..., 1)
    try:
        d_val = expr.subs(dict.fromkeys(vars_source_found, 1))
        if not d_val.is_number or d_val.has(sp.Symbol):
            from sympy import limit

            for v in vars_source_found:
                d_val = limit(d_val, v, 1)
        d = int(round(float(d_val)))
    except (TypeError, ValueError, AttributeError, ZeroDivisionError):
        d = 0

    if d <= 0:
        if verbose:
            print(f"Error: Evaluated dimension is non-positive (d={d}).")
        return [] if return_all else "No match found"

    if verbose:
        print(f"Input Source Rank (found): {k} | Dimension: {d}")

    # Physical rank and U(1) multiplicity bounds from quiver topology
    max_rank = None
    max_u1 = None
    if nodes is not None:
        if hasattr(nodes, "nodes"):
            q_nodes = nodes.nodes
            has_flavor = any(getattr(nd, "is_flavor", False) for nd in q_nodes)
            n_count = len(q_nodes)
            max_rank = n_count if has_flavor else max(1, n_count - 1)
        elif isinstance(nodes, (int, np.integer)):
            max_rank = max(1, int(nodes) - 1)
        max_u1 = max_rank
    else:
        max_rank = max(k + 4, 8)
        max_u1 = 4

    # Target variable normalization
    if target_fugacities is None or len(target_fugacities) == 0:
        target_syms = [sp.Symbol(f"y{i + 1}") for i in range(k)]
    else:
        target_syms = [
            sp.Symbol(v) if isinstance(v, str) else v
            for v in target_fugacities
        ]
        if len(target_syms) < k:
            target_syms = target_syms + [
                sp.Symbol(f"y{i + 1}") for i in range(len(target_syms), k)
            ]

    def _format_mapping(mapping_dict, source_fugacities, target_fugacities):
        sub_map = {
            source_fugacities[j]: target_fugacities[j]
            for j in range(len(source_fugacities))
        }
        return {
            src_var: (
                val_expr.subs(sub_map)
                if hasattr(val_expr, "subs")
                else val_expr
            )
            for src_var, val_expr in mapping_dict.items()
        }

    def _match_sort_key(m):
        d_m = m.get("depth", 4)
        cfg = m.get("config", "")
        r = rank_of(cfg)
        is_direct_parent = m.get("unrefinement", False) and (
            cfg == m.get("parent")
        )
        if d_m in (1, 2):
            tier = 0
        elif is_direct_parent:
            tier = 1
        else:
            tier = 2
        return (
            tier,
            -r,
            len(cfg.split(" + ")),
            d_m,
            cfg,
        )

    successful_matches = []

    # Depth 1: Simple Lie algebra isomorphisms
    if depth >= 1:
        if verbose:
            print(
                f"--- Depth 1: Testing simple algebras for "
                f"rank {k}, dim {d} ---"
            )
        candidates_d1 = find_lie_algebras_by_dimension(
            d, target_rank=k, include_u1=True
        )
        candidates_d1 = [c for c in candidates_d1 if " + " not in c]
        if (
            k == 3
            and d == 15
            and "A3" in candidates_d1
            and "D3" in candidates_d1
        ):
            candidates_d1 = ["D3"] + [c for c in candidates_d1 if c != "D3"]

        y_vars_k = [sp.Symbol(f"y{i + 1}") for i in range(k)]
        for cand in candidates_d1:
            if verbose:
                print(f"  -> Testing config: {cand}")
            try:
                tgt_chars = [adjoint_character(cand, y_vars_k)]
                if tgt_chars:
                    mapping = find_fugacity_mapping(
                        expr, vars_source_found, tgt_chars[0], y_vars_k
                    )
                    if mapping is not None:
                        formatted_map = _format_mapping(
                            mapping, y_vars_k, target_syms
                        )
                        match_res = {
                            "config": cand,
                            "mapping": formatted_map,
                            "depth": 1,
                        }
                        if verbose:
                            print(
                                f"Match Found with {cand}! "
                                f"Mapping: {formatted_map}"
                            )
                        successful_matches.append(match_res)
                        if not return_all:
                            return match_res
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
            ) as e:
                if verbose:
                    print(f"    Error testing {cand}: {e}")

    # Depth 2: Semisimple direct sum isomorphisms
    if depth >= 2 and (return_all or not successful_matches):
        if verbose:
            print(
                f"--- Depth 2: Testing direct product sums for "
                f"rank {k}, dim {d} ---"
            )
        candidates_d2 = [
            c
            for c in find_lie_algebras_by_dimension(
                d, target_rank=k, include_u1=True
            )
            if " + " in c
        ]
        if max_u1 is not None:
            candidates_d2 = [
                c for c in candidates_d2 if c.count("U1") <= max_u1
            ]

        y_vars_k = [sp.Symbol(f"y{i + 1}") for i in range(k)]
        for cand in candidates_d2:
            if verbose:
                print(f"  -> Testing config: {cand}")
            try:
                tgt_chars = [adjoint_character(cand, y_vars_k)]
                if tgt_chars:
                    mapping = find_fugacity_mapping(
                        expr, vars_source_found, tgt_chars[0], y_vars_k
                    )
                    if mapping is not None:
                        formatted_map = _format_mapping(
                            mapping, y_vars_k, target_syms
                        )
                        match_res = {
                            "config": cand,
                            "mapping": formatted_map,
                            "depth": 2,
                        }
                        if verbose:
                            print(
                                f"Match Found with {cand}! "
                                f"Mapping: {formatted_map}"
                            )
                        successful_matches.append(match_res)
                        if not return_all:
                            return match_res
            except (
                ValueError,
                TypeError,
                KeyError,
                AttributeError,
                IndexError,
            ) as e:
                if verbose:
                    print(f"    Error testing {cand}: {e}")

    # Depth 3: Subalgebra branching isomorphisms
    depth4_queue = []
    parents = []
    if (depth >= 3 or depth >= 4) and (return_all or not successful_matches):
        all_parents = find_lie_algebras_by_dimension(
            d, target_rank=None, include_u1=True
        )
        for p in all_parents:
            r_p = rank_of(p)
            if r_p <= k:
                continue
            if max_rank is not None and r_p > max_rank:
                continue
            if max_u1 is not None and p.count("U1") > max_u1:
                continue
            if len(p.split(" + ")) > 3:
                continue
            parents.append(p)

        def _parent_sort_key(p):
            comps = p.split(" + ")
            num_comps = len(comps)
            is_exc = num_comps == 1 and p[0] in "EFG"
            return (
                0 if is_exc else (1 if num_comps == 1 else 2),
                num_comps,
                rank_of(p),
                p,
            )

        parents.sort(key=_parent_sort_key)

    if depth >= 3 and (return_all or not successful_matches):
        if verbose:
            print(
                f"--- Depth 3: Testing branching subalgebras for parent "
                f"dimension {d} ---"
            )

        for g_alg in parents:
            if len(g_alg.split(" + ")) > 2:
                continue
            if verbose:
                print(
                    f"  -> Tracing branching tree from parent {g_alg} "
                    f"(rank {rank_of(g_alg)})..."
                )
            r_g = rank_of(g_alg)
            x_vars_g = [sp.Symbol(f"x{i + 1}") for i in range(r_g)]
            try:
                c_g = adjoint_character(g_alg, x_vars_g)
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
            ):
                continue

            bfs_queue = deque([(g_alg, np.eye(r_g, dtype=int), [g_alg])])
            visited = set()

            bfs_count = 0
            while bfs_queue and bfs_count < 35:
                curr_alg, p_acc, path = bfs_queue.popleft()
                if curr_alg in visited or len(path) > 3:
                    continue
                visited.add(curr_alg)
                bfs_count += 1

                r_h = rank_of(curr_alg)
                if k == r_h:
                    y_vars_h = [sp.Symbol(f"y{j + 1}") for j in range(r_h)]
                    rules = {}
                    for i in range(r_g):
                        term = 1
                        for j in range(r_h):
                            p_val = p_acc[j, i]
                            if abs(p_val) > 1e-6:
                                if abs(p_val - round(p_val)) < 1e-6:
                                    p_power = int(round(p_val))
                                else:
                                    p_power = sp.Rational(str(round(p_val, 6)))
                                term *= y_vars_h[j] ** p_power
                        rules[x_vars_g[i]] = term

                    try:
                        c_h = sp.expand(c_g.subs(rules))
                    except (
                        TypeError,
                        ValueError,
                        AttributeError,
                        ZeroDivisionError,
                    ):
                        continue

                    # Pre-check term count
                    n_terms_poly = len(expr.args) if expr.is_Add else 1
                    n_terms_ch = len(c_h.args) if c_h.is_Add else 1
                    if abs(n_terms_poly - n_terms_ch) <= 2:
                        try:
                            mapping = find_fugacity_mapping(
                                expr, vars_source_found, c_h, y_vars_h
                            )
                            if mapping is not None:
                                formatted_map = _format_mapping(
                                    mapping, y_vars_h, target_syms
                                )
                                branch_str = " -> ".join(path)
                                match_res = {
                                    "config": curr_alg,
                                    "parent": g_alg,
                                    "branching": branch_str,
                                    "projection_matrix": p_acc.tolist(),
                                    "mapping": formatted_map,
                                    "depth": 3,
                                }
                                if verbose:
                                    print(
                                        f"Branch Match Found: {branch_str}! "
                                        f"Mapping: {formatted_map}"
                                    )
                                if not any(
                                    m["config"] == curr_alg
                                    for m in successful_matches
                                ):
                                    successful_matches.append(match_res)
                                if not return_all and depth == 3:
                                    return match_res
                        except (
                            ValueError,
                            TypeError,
                            KeyError,
                            AttributeError,
                            IndexError,
                        ):
                            pass
                elif k < r_h:
                    if depth >= 4:
                        depth4_queue.append((g_alg, curr_alg, p_acc, path))
                    try:
                        branchings = (
                            BranchingEngine.get_subalgebras_composite(curr_alg)
                        )
                        for child_alg, p_step, _ in branchings:
                            if len(child_alg.split(" + ")) <= 3:
                                p_new = p_step @ p_acc
                                bfs_queue.append(
                                    (child_alg, p_new, path + [child_alg])
                                )
                    except (
                        ValueError,
                        KeyError,
                        IndexError,
                        TypeError,
                        AttributeError,
                    ):
                        pass

    # Depth 4: Partial unrefinements / fugacity identifications
    if depth >= 4 and (
        return_all
        or not any(
            m.get("depth") in (1, 2) for m in successful_matches
        )
    ):
        if verbose:
            print(
                f"--- Depth 4: Testing partial unrefinements down to "
                f"{k} fugacities ---"
            )
        pool_simple = [1] + list(vars_source_found)
        if allow_inverses:
            pool_simple += [1 / v for v in vars_source_found]

        pool_ext = list(pool_simple)
        for v in vars_source_found:
            pool_ext.extend([sp.sqrt(v), v**2])
        if allow_inverses:
            for v in vars_source_found:
                pool_ext.extend([1 / sp.sqrt(v), v ** (-2)])
            for i in range(k):
                for j in range(k):
                    if i != j:
                        r = vars_source_found[i] / vars_source_found[j]
                        pool_ext.extend(
                            [
                                r,
                                sp.sqrt(r),
                                vars_source_found[i] * vars_source_found[j],
                            ]
                        )

        has_thirds = any(
            abs(float(p.q)) == 3
            for atom in expr.atoms(sp.Pow)
            if (p := getattr(atom, "exp", None)) is not None and hasattr(p, "q")
        )
        if has_thirds:
            for v in vars_source_found:
                pool_ext.append(v ** sp.Rational(1, 3))
                if allow_inverses:
                    pool_ext.append(v ** sp.Rational(-1, 3))

        pool_ext_unique = []
        pool_seen = set()
        for p in pool_ext:
            p_s = sp.simplify(p)
            if p_s not in pool_seen:
                pool_seen.add(p_s)
                pool_ext_unique.append(p_s)
        pool_ext = pool_ext_unique

        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        prime_map = {
            vars_source_found[i]: primes[i % len(primes)]
            for i in range(k)
        }
        try:
            n_poly = float(expr.subs(prime_map))
        except (TypeError, ValueError, AttributeError, ZeroDivisionError):
            n_poly = None

        pool_simple_num = [
            float(p.subs(prime_map)) if hasattr(p, "subs") else float(p)
            for p in pool_simple
        ]
        pool_simple_items = list(zip(pool_simple, pool_simple_num, strict=True))

        pool_ext_num = [
            float(p.subs(prime_map)) if hasattr(p, "subs") else float(p)
            for p in pool_ext
        ]
        pool_ext_items = list(zip(pool_ext, pool_ext_num, strict=True))

        depth4_candidates = []
        for g_alg in parents:
            r_g = rank_of(g_alg)
            if k < r_g:
                y_vars_g = [sp.Symbol(f"y{j + 1}") for j in range(r_g)]
                try:
                    c_g = adjoint_character(g_alg, y_vars_g)
                    depth4_candidates.append((c_g, y_vars_g, g_alg, g_alg))
                except (
                    ValueError,
                    KeyError,
                    IndexError,
                    TypeError,
                    AttributeError,
                ):
                    pass

        for g_alg, curr_alg, p_acc, _path in depth4_queue:
            r_h = rank_of(curr_alg)
            y_vars_h = [sp.Symbol(f"y{j + 1}") for j in range(r_h)]
            r_g = rank_of(g_alg)
            x_vars_g = [sp.Symbol(f"x{i + 1}") for i in range(r_g)]
            try:
                c_g = adjoint_character(g_alg, x_vars_g)
                rules = {}
                for i in range(r_g):
                    term = 1
                    for j in range(r_h):
                        p_val = p_acc[j, i]
                        if abs(p_val) > 1e-6:
                            if abs(p_val - round(p_val)) < 1e-6:
                                p_power = int(round(p_val))
                            else:
                                p_power = sp.Rational(str(round(p_val, 6)))
                            term *= y_vars_h[j] ** p_power
                    rules[x_vars_g[i]] = term
                c_h = sp.expand(c_g.subs(rules))
                depth4_candidates.append((c_h, y_vars_h, curr_alg, g_alg))
            except (
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                AttributeError,
                ZeroDivisionError,
            ):
                pass

        depth4_candidates.sort(
            key=lambda item: (0 if item[2] == item[3] else 1, -len(item[1]))
        )
        source_set = set(vars_source_found)

        for c_cand, y_vars_cand, cand_name, parent_name in depth4_candidates:
            if any(m["config"] == cand_name for m in successful_matches):
                continue
            cand_syms = c_cand.free_symbols
            active_y = [v for v in y_vars_cand if v in cand_syms]
            inactive_y = [v for v in y_vars_cand if v not in cand_syms]
            r_active = len(active_y)
            if r_active == 0:
                continue

            tested_pools = []
            if len(pool_simple) ** r_active <= 2000000:
                tested_pools.append(pool_simple_items)
            if len(pool_ext) ** r_active <= 2000000 and len(pool_ext) > len(
                pool_simple
            ):
                tested_pools.append(pool_ext_items)
            if not tested_pools:
                continue

            try:
                f_num = sp.lambdify(active_y, c_cand, "math")
            except (
                TypeError,
                ValueError,
                AttributeError,
                NameError,
                SyntaxError,
            ):
                f_num = None

            matched_this_cand = False
            for pool_items in tested_pools:
                if matched_this_cand:
                    break
                for p_items in itertools.product(pool_items, repeat=r_active):
                    if f_num is not None and n_poly is not None:
                        num_vals = [it[1] for it in p_items]
                        try:
                            if abs(f_num(*num_vals) - n_poly) > 1e-4:
                                continue
                        except (
                            TypeError,
                            ValueError,
                            ZeroDivisionError,
                            OverflowError,
                        ):
                            pass

                    sym_vals = [it[0] for it in p_items]
                    map_symbols = set().union(
                        *[getattr(p, "free_symbols", set()) for p in sym_vals]
                    )
                    if not source_set.issubset(map_symbols):
                        continue

                    sub_map = {
                        active_y[i]: sym_vals[i] for i in range(r_active)
                    }
                    for inact in inactive_y:
                        sub_map[inact] = sp.Integer(1)

                    try:
                        diff = sp.expand(c_cand.subs(sub_map) - expr)
                        if diff == 0 or sp.expand(sp.posify(diff)[0]) == 0:
                            r_tot = len(y_vars_cand)
                            if (
                                target_fugacities
                                and len(target_fugacities) >= r_tot
                            ):
                                target_vars_r = [
                                    sp.Symbol(v) if isinstance(v, str) else v
                                    for v in target_fugacities[:r_tot]
                                ]
                                sym_map = {
                                    target_vars_r[i]: sub_map[y_vars_cand[i]]
                                    for i in range(r_tot)
                                }
                            else:
                                sym_map = sub_map

                            match_res = {
                                "config": cand_name,
                                "parent": parent_name,
                                "mapping": sym_map,
                                "depth": 4,
                                "unrefinement": True,
                            }
                            if verbose:
                                print(
                                    f"Unrefinement Match Found with "
                                    f"{cand_name}!\nMapping: {sym_map}"
                                )
                            successful_matches.append(match_res)
                            matched_this_cand = True
                            break
                    except (
                        TypeError,
                        ValueError,
                        AttributeError,
                        ZeroDivisionError,
                    ):
                        pass
            if (
                not return_all
                and matched_this_cand
                and cand_name == parent_name
            ):
                break

    if successful_matches:
        successful_matches.sort(key=_match_sort_key)
        return successful_matches if return_all else successful_matches[0]

    return [] if return_all else "No match found"


# Backward compatibility (deprecated, will be removed in a future release)
StarProduct = star_product
FugRoots = _fug_roots
FugRep = _fug_rep
TFRep = irrep_character
GetAdjointChar = adjoint_character
MakeItCharacter = make_character
find_fugacities_mapping = find_fugacity_mapping
FindWeylMapping = find_fugacity_mapping
IdentifyAndMap = identify_algebra
