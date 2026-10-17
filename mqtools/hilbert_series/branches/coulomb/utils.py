r"""Topological graph utilities for Coulomb branch Hilbert series evaluation.

Provides cut-vertex detection, branch decomposition of gauge graphs, and
fugacity coordinate mappings across disconnected subquivers.
"""

import functools
import itertools
from collections import Counter, defaultdict

import networkx as nx

# Numba imports
import numpy as np
import sympy as sp


@functools.cache
def prefactor(m_vec, grading_var=None, algebra="U"):
    """Computes the Casimir prefactor P(t, m) for a U(N) or SU(N) node.

    If m_vec breaks U(N) -> prod U(n_k),
    P(t, m) = prod_{k} P_{U(n_k)}(0) = prod_{k} prod_{j=1}^{n_k} 1/(1-t^j).
    For SU(N), one overall U(1) factor 1/(1-t) is removed.

    Args:
        m_vec: tuple of integers (fluxes), assumed sorted or not
            (Counter handles it).
        grading_var: SymPy symbol for the grading variable. Defaults to ``t``.
        algebra: Gauge algebra label (``"U"`` or ``"SU"``). Defaults to ``"U"``.

    Returns:
        Sympy expression.
    """
    if grading_var is None:
        grading_var = sp.Symbol("t")

    counts = Counter(m_vec).values()
    degrees = []
    for count in counts:
        degrees.extend(range(1, count + 1))
    if algebra == "SU" and 1 in degrees:
        degrees.remove(1)

    term = 1
    for j in degrees:
        term *= 1 - grading_var**j
    return 1 / term


def delta_contribution(quiver, m_map):
    """Computes the monopole dimension Delta(m).

    Supports Unitary (U, SU) and Orthosymplectic (SO/USp) gauge nodes,
    including epsilon parity indicators for SO(odd).

    Args:
        quiver: Quiver object.
        m_map: Dictionary mapping node_index (int) -> tuple of fluxes.
               Flavor nodes should map to tuple of 0s.

    Returns:
        Integer or Float (dimension).
    """
    total = 0

    # Iterate over all edges (including self-loops)
    for u, v, data in quiver.graph.edges(data=True):
        w = data.get("weight", 1)
        m_u = m_map[u]
        m_v = m_map[v]

        node_u = quiver.graph.nodes[u]["data"]
        node_v = quiver.graph.nodes[v]["data"]
        alg_u = node_u.algebra
        alg_v = node_v.algebra
        eps_u = getattr(node_u, "epsilon", 0)
        eps_v = getattr(node_v, "epsilon", 0)

        if u != v:
            if alg_u in ("U", "SU") and alg_v in ("U", "SU"):
                pair_sum = sum(abs(x - y) for x in m_u for y in m_v)
                total += sp.Rational(1, 2) * w * pair_sum
            else:
                pair_sum = sum(
                    abs(x - y) + abs(x + y) for x in m_u for y in m_v
                )
                term = sp.Rational(1, 2) * w * pair_sum
                if eps_u == 1:
                    term += sp.Rational(1, 2) * w * sum(abs(y) for y in m_v)
                if eps_v == 1:
                    term += sp.Rational(1, 2) * w * sum(abs(x) for x in m_u)
                total += term
        else:
            # Self-loop
            if alg_u in ("U", "SU"):
                self_sum = sum(
                    abs(m_u[a] - m_u[b])
                    for a in range(len(m_u))
                    for b in range(a + 1, len(m_u))
                )
                total += w * self_sum
            else:
                self_sum = sum(
                    abs(m_u[a] - m_u[b]) + abs(m_u[a] + m_u[b])
                    for a in range(len(m_u))
                    for b in range(a + 1, len(m_u))
                )
                term = w * self_sum
                if eps_u == 1:
                    term += w * sum(abs(x) for x in m_u)
                total += term

    # Vector multiplets
    for i in quiver.graph.nodes():
        node = quiver.graph.nodes[i]["data"]
        if node.is_flavor:
            continue

        m = m_map[i]
        alg = node.algebra
        eps = getattr(node, "epsilon", 0)

        if alg in ("U", "SU"):
            vec_sum = sum(
                abs(m[a] - m[b])
                for a in range(len(m))
                for b in range(a + 1, len(m))
            )
            total -= vec_sum
        else:
            vec_sum = sum(
                abs(m[a] - m[b]) + abs(m[a] + m[b])
                for a in range(len(m))
                for b in range(a + 1, len(m))
            )
            term = -vec_sum
            if alg == "USp":
                term -= 2 * sum(abs(x) for x in m)
            elif alg == "SO" and eps == 1:
                term -= sum(abs(x) for x in m)
            total += term

    return total


def generate_fluxes(rank, max_flux):
    """Generates Weyl-ordered flux vectors (m1 >= m2 >= ... >= mN).

    Generates vectors satisfying |mi| <= max_flux.
    """
    rev_range = range(max_flux, -max_flux - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def mixing_dim_2x(m_u, m_v, edge_weight):
    """Computes 2x rescaled mixing dimension from a bifundamental hyper.

    Evaluates the interaction term between adjacent gauge nodes $u$ and $v$
    parameterized by their respective magnetic flux vectors $m_u$ and $m_v$,
    scaled by the link multiplicity (`edge_weight`). This function isolates the
    specific pairwise sum of absolute differences.

    Args:
        m_u: Tuple of integers representing the magnetic flux at node u.
        m_v: Tuple of integers representing the magnetic flux at node v.
        edge_weight: Integer specifying the multiplicity (number of edges)
            between u and v.

    Returns:
        Integer representing the rescaled mixing dimension.
    """
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return edge_weight * pair_sum


def prefactor_series_2x(m_vec, order_2x, algebra="U", N=None):
    """Generates the Taylor expansion of Casimir prefactor $P(t, m)$ for $t^2$.

    Constructs the polynomial expansion of the residual unbroken gauge group
    contribution up to a specified truncation order `order_2x`. The algorithm
    handles varying gauge algebras (U, SU, USp, SO) and properly evaluates the
    invariant polynomials matching the unbroken symmetry dictated by the
    magnetic flux vector `m_vec`.

    Args:
        m_vec: Tuple of integers defining the magnetic fluxes.
        order_2x: Integer setting the maximum exponent in the $t^2$ series
            expansion.
        algebra: String denoting the gauge algebra ("U", "SU", "USp", or "SO").
            Defaults to "U".
        N: Integer specifying the fundamental rank/dimension for SO algebras.
            Defaults to None.

    Returns:
        Dictionary mapping the integer exponents of $t^2$ to their
        corresponding integer coefficients.
    """
    from collections import Counter

    res = {0: 1}

    if algebra in ("U", "SU"):
        counts = Counter(m_vec).values()
        degrees = []
        for count in counts:
            degrees.extend([2 * j for j in range(1, count + 1)])
        if algebra == "SU" and 2 in degrees:
            degrees.remove(2)
    elif algebra in ("USp", "SO"):
        fzeros = sum(1 for x in m_vec if x == 0)
        fnonzeros = [abs(x) for x in m_vec if x != 0]
        counts = Counter(fnonzeros).values()
        degrees = []

        if algebra == "SO" and N == 2:
            # SO(2) is abelian, Weyl group is trivial, gauge group is always
            # unbroken U(1)
            degrees.append(2)
        else:
            # Non-zero fluxes contribute U(count) factors
            for count in counts:
                degrees.extend([2 * j for j in range(1, count + 1)])

            # Zero fluxes contribute the unbroken group Z
            if algebra == "USp":
                if fzeros > 0:
                    degrees.extend([4 * j for j in range(1, fzeros + 1)])
            elif algebra == "SO" and fzeros > 0:
                if N is not None and N % 2 == 1:
                    # SO(2r+1) PB = PC
                    degrees.extend([4 * j for j in range(1, fzeros + 1)])
                else:
                    # SO(2r) PD
                    if fzeros == 1:
                        degrees.append(2)
                    else:
                        degrees.append(2 * fzeros)
                        degrees.extend([4 * j for j in range(1, fzeros)])

    for d in degrees:
        new_res = defaultdict(int)
        for t2_exp, c in res.items():
            for k in range((order_2x - t2_exp) // d + 1):
                new_res[t2_exp + k * d] += c
        res = new_res
    return res


def local_monopole_dim_2x(quiver, node_idx, m_vec, flavor_map):
    r"""Evaluates local monopole dimension at a gauge node, rescaled by 2.

    Computes the localized conformal dimension $\Delta(m_u)$ restricted to
    the topological neighborhood of the node `node_idx`. The algorithm
    aggregates the negative vector multiplet contributions (including roots of
    U, SO, USp algebras) and the positive hypermultiplet contributions arising
    from flavor nodes and self-loops.

    Args:
        quiver: The Quiver object defining the gauge theory structure.
        node_idx: Integer index of the target gauge node.
        m_vec: Tuple of integers representing the magnetic flux at node
            `node_idx`.
        flavor_map: Dictionary mapping adjacent node indices to flavor
            configurations.

    Returns:
        Integer representing the 2x rescaled local monopole dimension.
    """
    alg = getattr(quiver.graph.nodes[node_idx]["data"], "algebra", "U")
    rank = quiver.graph.nodes[node_idx]["data"].rank
    N = (
        quiver.graph.nodes[node_idx]["data"].N
        if hasattr(quiver.graph.nodes[node_idx]["data"], "N")
        else 2 * rank
    )
    if alg == "SO" and hasattr(quiver.graph.nodes[node_idx]["data"], "N"):
        N = quiver.graph.nodes[node_idx]["data"].N
    elif alg == "SO":
        # we can guess N from rank, but SO(2r) vs SO(2r+1) is tricky.
        # mqtools QuiverNode sets N.
        N = getattr(quiver.graph.nodes[node_idx]["data"], "N", 2 * rank)

    term2_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if alg in ("SO", "USp"):
                term2_2x += 2 * (
                    abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b])
                )
            else:
                term2_2x += 2 * abs(m_vec[a] - m_vec[b])

    if alg == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)
    elif alg == "SO" and (N % 2 == 1):
        term2_2x += 2 * sum(abs(x) for x in m_vec)

    term1_l_2x = 0
    for n1, n2, data in quiver.graph.edges(node_idx, data=True):
        w = data.get("weight", 1)
        if n1 == node_idx and n2 == node_idx:
            term1_l_2x += w * 2 * term2_2x
        else:
            flavor_n = (
                n2 if n2 in flavor_map else (n1 if n1 in flavor_map else None)
            )
            if flavor_n is not None:
                f_alg = getattr(
                    quiver.graph.nodes[flavor_n]["data"], "algebra", "U"
                )
                f_rank = quiver.graph.nodes[flavor_n]["data"].rank
                f_n = getattr(
                    quiver.graph.nodes[flavor_n]["data"], "N", 2 * f_rank
                )

                if alg in ("SO", "USp") or f_alg in ("SO", "USp"):
                    # Flavor contribution for orthosymplectic:
                    # (1/2) * 2 * floor(N_f / 2) * sum|m|
                    # + (1/2) * (N_f mod 2) * sum|m| = (N_f / 2) sum|m|
                    # So in 2x: N_f * sum|m| -> Wait, N_f * sum|m| in 2x units
                    # requires adding 2 * f_n * sum|m| here.
                    term1_l_2x += 2 * w * f_n * sum(abs(x) for x in m_vec)
                else:
                    # U(N) flavor: N_f * sum|m| in 2x units requires adding
                    # 2 * f_n * sum|m| here.
                    term1_l_2x += 2 * w * f_n * sum(abs(x) for x in m_vec)

    return term1_l_2x // 2 - term2_2x


def estimate_hs_complexity(
    quiver,
    max_flux: int = 10,
    force_dfs: bool = False,
    decoupling_node: int | bool | None = None,
    dp_width_threshold: int = 5,
    dp_state_threshold: int = 1000000,
) -> bool:
    """Estimates whether Coulomb Branch HS computation will use DFS or DP.

    DFS is parallelizable, whereas DP is non-parallelizable.

    Args:
        quiver (Quiver): The quiver graph representation.
        max_flux (int): Maximum monopole flux per gauge node. Defaults to 10.
        force_dfs (bool): If True, forces depth-first search summation.
            Defaults to False.
        decoupling_node (int | bool | None): Gauge node index or flag for
            decoupling the overall U(1) factor. Defaults to None.
        dp_width_threshold (int): Maximum cutwidth before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Maximum state count before switching to DFS.
            Defaults to 1000000.

    Returns:
        bool: True if it will use DFS, False if it will use DP.
    """
    if force_dfs:
        return True

    gauge_nodes = []
    has_flavor = False

    sorted_indices = sorted(quiver.graph.nodes())
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        if node_data.is_flavor:
            has_flavor = True
        else:
            gauge_nodes.append(idx)

    if decoupling_node is None:
        all_u = all(
            getattr(quiver.graph.nodes[u]["data"], "algebra", "U") == "U"
            for u in gauge_nodes
        )
        decoupling_node = (not has_flavor) and all_u

    gauge_subgraph = quiver.graph.subgraph(gauge_nodes)
    if len(gauge_nodes) > 1 and not nx.is_tree(gauge_subgraph):
        rcm_order = list(
            nx.utils.reverse_cuthill_mckee_ordering(gauge_subgraph)
        )
        gauge_nodes = rcm_order
    else:
        gauge_nodes = list(gauge_nodes)
        gauge_nodes.sort(key=lambda u: quiver.graph.nodes[u]["data"].rank)

    num_nodes = len(gauge_nodes)
    if num_nodes == 0:
        return False

    num_fluxes = []
    for i, u in enumerate(gauge_nodes):
        node_u = quiver.graph.nodes[u]["data"]
        rank = node_u.rank
        algebra = getattr(node_u, "algebra", "U")
        flux_len = node_u.N if algebra == "SU" else rank
        f_list_raw = list(
            itertools.combinations_with_replacement(
                range(max_flux, -max_flux - 1, -1), flux_len
            )
        )

        f_list = []
        for m in f_list_raw:
            if algebra == "U":
                f_list.append(m)
            elif algebra == "SU":
                if sum(m) == 0:
                    f_list.append(m)
            elif algebra == "USp":
                if m[-1] >= 0:
                    f_list.append(m)
            elif algebra == "SO":
                N = (
                    quiver.graph.nodes[u]["data"].N
                    if hasattr(quiver.graph.nodes[u]["data"], "N")
                    else 2 * rank
                )
                if N % 2 == 1:
                    if m[-1] >= 0:
                        f_list.append(m)
                else:
                    if rank == 1:
                        f_list.append(m)
                    else:
                        if m[-2] >= abs(m[-1]):
                            f_list.append(m)

        # Find the node to gauge fix: preferably a node of rank 1
        node_to_fix = 0
        if isinstance(decoupling_node, int) and not isinstance(
            decoupling_node, bool
        ):
            if decoupling_node in gauge_nodes:
                node_to_fix = gauge_nodes.index(decoupling_node)
        else:
            for idx, u_test in enumerate(gauge_nodes):
                if quiver.graph.nodes[u_test]["data"].rank == 1:
                    node_to_fix = idx
                    break

        if (
            decoupling_node is not False
            and decoupling_node is not None
            and i == node_to_fix
        ):
            f_list = [m for m in f_list if m[-1] == 0]
        num_fluxes.append(len(f_list))

    edge_u, edge_v, edge_w = [], [], []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    edge_u.append(gauge_nodes.index(u))
                    edge_v.append(gauge_nodes.index(v))
                    edge_w.append(w)

    max_width = 0
    for i in range(num_nodes):
        width = 0
        for j in range(i + 1):
            has_future = False
            for u_idx, v_idx, _ in zip(edge_u, edge_v, edge_w, strict=False):
                if (u_idx == j and v_idx > i) or (v_idx == j and u_idx > i):
                    has_future = True
                    break
            if has_future:
                width += 1
        max_width = max(max_width, width)

    avg_fluxes = sum(num_fluxes) / num_nodes if num_nodes > 0 else 0
    expected_states = avg_fluxes**max_width

    use_dfs = (expected_states > dp_state_threshold) or (
        max_width > dp_width_threshold
    )

    if use_dfs:
        return True

    total_bits = 0
    for nf in num_fluxes:
        b = int(np.ceil(np.log2(nf + 1)))
        total_bits += b

    return total_bits > 64


def _get_vector_dim_2x(m_vec, algebra, N):
    term2_2x = 0
    for a in range(len(m_vec)):
        for b in range(a + 1, len(m_vec)):
            if algebra in ("SO", "USp"):
                term2_2x += 2 * (
                    abs(m_vec[a] - m_vec[b]) + abs(m_vec[a] + m_vec[b])
                )
            else:
                term2_2x += 2 * abs(m_vec[a] - m_vec[b])
    if algebra == "USp":
        term2_2x += 2 * sum(abs(2 * x) for x in m_vec)
    elif algebra == "SO" and (N % 2 == 1):
        term2_2x += 2 * sum(abs(x) for x in m_vec)
    return term2_2x


def get_best_cut_vertex(quiver):
    """Identifies the optimal gauge node to factorize the Coulomb branch.

    Iterates through the gauge nodes to find the cut-vertex that maximizes
    the number of disconnected sub-quiver branches when removed. This
    factorization significantly reduces the complexity of the Hilbert series
    computation by exploiting the additivity of dimensions across disjoint
    sub-sectors.

    Args:
        quiver: The Quiver object to analyze.

    Returns:
        Integer representing the optimal cut-vertex node index, or None if
        no valid articulation point exists.
    """
    from mqtools.hilbert_series.utils.factorization import decompose_branches

    gauge_nodes = [
        n
        for n, d in quiver.graph.nodes(data=True)
        if not getattr(d.get("data"), "is_flavor", False)
    ]
    best_cv = None
    max_components = 0
    for u in gauge_nodes:
        branches = decompose_branches(quiver, u)
        if len(branches) > max_components:
            max_components = len(branches)
            best_cv = u
    return best_cv if max_components > 1 else None


def _truncate_poly(expr, grading_var, order):
    r"""Truncates a polynomial in ``grading_var`` to degree ``order``.

    Args:
        expr: SymPy expression to expand and truncate.
        grading_var: SymPy symbol for the grading variable.
        order: Maximum exponent of ``grading_var`` retained in the sum.

    Returns:
        SymPy expression with exponents $0 \\le k \\le \\text{order}$.
    """
    import sympy as sp

    expr = sp.expand(expr)
    if expr == 0:
        return sp.Integer(0)

    collected = sp.collect(expr, grading_var, evaluate=False)
    res = sp.Integer(0)
    for term, coeff in collected.items():
        if term == 1:
            power = 0
        elif term == grading_var:
            power = 1
        elif isinstance(term, sp.Pow) and term.base == grading_var:
            power = term.exp
        else:
            if not term.has(grading_var):
                power = 0
            else:
                continue

        if power >= 0 and power <= order:
            res += coeff * term

    return res
