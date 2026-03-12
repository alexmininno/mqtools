import sympy as sp
import itertools
import functools
from collections import Counter, defaultdict


try:
    from mqtools.quiver import Quiver
except ImportError:
    # Fallback to verify structure without package if needed,
    # or assume user will run from correct root.
    pass


@functools.lru_cache(maxsize=None)
def prefactor(m_vec, t):
    """
    Computes the Casimir prefactor P(t, m) for a single U(N) node.

    If m_vec breaks U(N) -> prod U(n_k),
    P(t, m) = prod_{k} P_{U(n_k)}(0) = prod_{k} prod_{j=1}^{n_k} 1/(1-t^j)

    Args:
        m_vec: tuple of integers (fluxes), assumed sorted or not (Counter handles it).
        t: sympy symbol.

    Returns:
        Sympy expression.
    """
    # Count multiplicities of each flux value
    counts = Counter(m_vec).values()

    res = 1
    for count in counts:
        # For each block of size 'count', we have a U(count) factor
        # Contribution is 1 / prod_{j=1}^{count} (1 - t^j)
        term = 1
        for j in range(1, count + 1):
            term *= 1 - t**j
        res *= 1 / term

    return res


def delta_contribution(quiver, m_map):
    """
    Computes the monopole dimension Delta(m).

    Delta(m) = 1/2 * sum_{edges i-j} A_ij * sum_{a,b} |m_ia - m_jb|
             - sum_{nodes i} sum_{a<b} |m_ia - m_ib|

    Args:
        quiver: Quiver object.
        m_map: Dictionary mapping node_index (int) -> tuple of fluxes.
               Flavor nodes should map to tuple of 0s.

    Returns:
        Integer or Float (dimension).
    """
    # Term 1: Bifundamentals
    term1 = 0
    # Iterate over all edges
    # quiver.graph.edges(data=True) returns (u, v, data)
    # Since graph is undirected, edges are unique.
    # Formula assumes sum over ALL roots/weights.
    # For A_ij (bifundamentals), we have fields (N_i, \bar{N_j}) + (\bar{N_i}, N_j) usually in N=4?
    # In 3d N=4, edges are hypermultiplets = bifundamental + conjugate.
    # The sum is over weights of the representation.
    # Weights are m_i_a - m_j_b and m_j_b - m_i_a.
    # |x| = |-x|, so we just sum |m_i_a - m_j_b| for all pairings.
    # Note: If graph is undirected, we process pair (u, v) once.
    # We need to sum |m_u_a - m_v_b| for all a, b.
    # A_uv is the weight of the edge (number of hypers).

    for u, v, data in quiver.graph.edges(data=True):
        weight = data.get("weight", 1)
        m_u = m_map[u]
        m_v = m_map[v]

        # Sum |m_u_a - m_v_b|
        pair_sum = 0
        for val_u in m_u:
            for val_v in m_v:
                pair_sum += abs(val_u - val_v)

        term1 += weight * pair_sum

    # Term 2: Vector multiplets (correction)
    # Sum_{nodes i} sum_{a<b} |m_ia - m_ib|
    # Note: The formula usually has a factor of 2?
    # Monopole formula: Delta = 1/2 ( Sum_Reps |rho(m)| - Sum_Roots |alpha(m)| )
    # Roots of U(N): +/- (e_a - e_b).
    # Sum |m_a - m_b| (for all a!=b) = 2 * sum_{a<b} |m_a - m_b|.
    # So 1/2 * Sum_Roots = sum_{a<b} |m_a - m_b|.
    # This matches the simplified formula: Term1 (reps) - Term2 (vectors).
    # Note: Term 1 already has factor 1/2 outside?
    # Let's check:
    # Hyper (N, N) -> weights +/-(m_a - m_b) ?? No, m_a - m'_b.
    # If standard hyper, weights are m_a - m'_b.
    # Sum |m_a - m'_b|. If self-adjoint or real, might differ.
    # Assuming standard complex bifundamental:
    # Contribution is 1/2 * Sum_{a,b} |m_a - m'_b|.
    # Since we have N=4, we have full hyper.
    # Formula in 1309.2657 Eq 2.6:
    # Delta(m) = 1/2 sum_{i,j} A_{ij} sum_{a,b} |m_{i,a} - m_{j,b}| - sum_i sum_{a<b} |m_{i,a} - m_{i,b}|
    # Confirmed.

    term2 = 0
    for i in quiver.graph.nodes():
        m_vec = m_map[i]
        # Sum |val_a - val_b| for a < b
        # m_vec is usually sorted, but abs handles any order.
        node_term = 0
        for idx_a in range(len(m_vec)):
            for idx_b in range(idx_a + 1, len(m_vec)):
                node_term += abs(m_vec[idx_a] - m_vec[idx_b])
        term2 += node_term

    # Each hypermultiplet contributes 1/2 of the sum of weights.
    return sp.Rational(1, 2) * term1 - term2



def generate_fluxes(rank, limit):
    """
    Generates Weyl-ordered flux vectors (m1 >= m2 >= ... >= mN)
    with |mi| <= limit.
    """
    # Range of values: -limit to +limit
    # We need combinations with replacement, then filter/sort?
    # Or simplified generation:
    # It's better to iterate generic tuples and filter, OR use combinations_with_replacement directly?
    # m1 >= m2 ... >= mN
    # values in range [-limit, limit].
    # equivalent to picking N values from range [-limit, limit] and sorting them descending.

    val_range = range(-limit, limit + 1)

    # combinations_with_replacement gives sorted tuples if input is sorted?
    # itertools.combinations_with_replacement(iterable, r)
    # "The combination tuples are emitted in lexicographic ordering according to the order of the input iterable."
    # If we pass reversed range (limit down to -limit), we get m1 >= m2 ...

    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def prefactor_series_2x(m_vec, order_2x):
    counts = Counter(m_vec).values()
    res = {0: 1}
    for count in counts:
        for j in range(1, count + 1):
            new_res = defaultdict(int)
            j2 = 2 * j
            for t2_exp, c in res.items():
                for k in range((order_2x - t2_exp) // j2 + 1):
                    new_res[t2_exp + k * j2] += c
            res = new_res
    return res

def local_monopole_dim_2x(quiver, u, m_vec, flavor_map):
    term2_2x = 2 * sum(
        abs(m_vec[a] - m_vec[b])
        for a in range(len(m_vec))
        for b in range(a + 1, len(m_vec))
    )
    term1_l_2x = 0
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u:
            term1_l_2x += w * 2 * term2_2x
        elif n2 in flavor_map:
            term1_l_2x += w * len(flavor_map[n2]) * 2 * sum(abs(x) for x in m_vec)
        elif n1 in flavor_map:
            term1_l_2x += w * len(flavor_map[n1]) * 2 * sum(abs(x) for x in m_vec)
    return term1_l_2x // 2 - term2_2x

def mixing_dim_2x(m_u, m_v, weight):
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return weight * pair_sum

def hilbert_series_coulomb(
    quiver,
    max_flux=2,
    t=None,
    fugacities=None,
    gauge_fix=False,
    order=10,
    as_list=False,
):
    """
    Computes the Coulomb Branch Hilbert Series summed over monopole fluxes.

    Args:
        quiver:    Quiver object.
        max_flux:  Cutoff for monopole charges |m| <= max_flux.
        t:         Sympy symbol (optional).
        fugacities: List/dict of Sympy symbols (one per gauge node) or constants.
        gauge_fix: If True, fix the last component of the first gauge node to zero.
        order:     Conformal dimension truncation limit.
        as_list:   If True, returns a list of coefficients for t^{k/2} up to `order`.

    Returns:
        If as_list=False: Sympy polynomial expression in t.
        If as_list=True:  List of coefficients of length 2*order + 1.
    """
    if t is None and not as_list:
        t = sp.Symbol("t")
        
    order_2x = 2 * order

    sorted_indices = sorted(quiver.graph.nodes())

    gauge_nodes = []
    flavor_map = {}
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
        else:
            gauge_nodes.append(idx)

    # Note: Fugacities are not currently well-supported in the dict-based fast approach
    # if they are symbolic, since the dict uses `int` or SymPy components.
    # We will assume fugacities=None for standard unrefined HS.

    # 1. Precompute node caches
    flux_lists = []
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = list(generate_fluxes(rank, max_flux))
        if gauge_fix and i == 0:
            f_list = [m for m in f_list if m[-1] == 0]
        flux_lists.append(f_list)

    from collections import defaultdict
    node_data = [] # List of (flux_list, cache_dict)
    for i, u in enumerate(gauge_nodes):
        f_list = flux_lists[i]
        cache = {}
        for m in f_list:
            d2_l = local_monopole_dim_2x(quiver, u, m, flavor_map)
            if d2_l > order_2x:
                continue
            p_dict = prefactor_series_2x(m, order_2x - d2_l)
            cache[m] = (d2_l, p_dict)
        node_data.append((f_list, cache))

    # 2. Edges mapping
    edges = []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    edges.append((gauge_nodes.index(u), gauge_nodes.index(v), w))

    # 3. DP / Iterative join approach 
    # To avoid recursion limit and slow enumeration, we iteratively build a table:
    # state[node_idx][m] = {t_exp: coeff}
    # Then we do a join sequence over the graph elimination ordering.
    
    # Actually, tree width could be large, but a simple DP combining one node at a time 
    # tracking the required cross-node variables is ideal. Here, we track exactly the 
    # assigned fluxes of previously visited nodes that have edges to FUTURE nodes.
    # We iterate over nodes 0 to N-1.
    
    active_front = set()
    states = [{(): {0: 1}}] # state is dict mapping `tuple of m_vecs for active_front` -> dict format {t2_exp: coeff}
    
    for i, u in enumerate(gauge_nodes):
        f_list, cache = node_data[i]
        
        # New active front after adding node `i`
        next_active_front = set(active_front)
        next_active_front.add(i)
        
        # Which nodes from `next_active_front` are no longer needed?
        # A node `j` (where `j <= i`) is needed if it has an edge to any `k > i`.
        needed_for_future = set()
        for j in next_active_front:
            # Does `j` have an edge to `k > i`?
            has_future_edge = False
            for v in quiver.graph.neighbors(gauge_nodes[j]):
                if v in gauge_nodes:
                    v_idx = gauge_nodes.index(v)
                    if v_idx > i:
                        has_future_edge = True
                        break
            if has_future_edge:
                needed_for_future.add(j)
                
        # To avoid bugs, we just keep all nodes the naive way but properly pruned by dimension
        # Actually doing the naive iterative is fine if dimension pruning is strong:
        # states list of dicts: `current_m_tuple -> series`
        
        new_state = defaultdict(lambda: defaultdict(int))
        
        old_state = states[-1]
        for prev_m_tuple, prev_series in old_state.items():
            for m in f_list:
                if m not in cache:
                    continue
                d2_l, p_dict = cache[m]
                
                # Mixing dim with prev_m_tuple
                extra_dim_2x = d2_l
                for u_prev_idx, v_curr_idx, w in edges:
                    if v_curr_idx == i and u_prev_idx < i:
                        extra_dim_2x += mixing_dim_2x(m, prev_m_tuple[u_prev_idx], w)
                
                # Prune if min possible exponent exceeds order
                min_e1_prev = min(prev_series.keys()) if prev_series else 0
                if min_e1_prev + extra_dim_2x > order_2x:
                    continue
                    
                new_m_tuple = prev_m_tuple + (m,)
                
                # Combine series
                combined_series = new_state[new_m_tuple]
                for e1, c1 in prev_series.items():
                    if e1 + extra_dim_2x > order_2x:
                        continue
                    for e2, c2 in p_dict.items():
                        e = e1 + e2 + extra_dim_2x
                        if e <= order_2x:
                            combined_series[e] += c1 * c2
                            
                if not combined_series:
                    del new_state[new_m_tuple]
                    
        states.append(new_state)

    total_2x = defaultdict(int)
    for m_tuple, series in states[-1].items():
        for e, c in series.items():
            total_2x[e] += c

    if gauge_fix:
        fix_res = defaultdict(int)
        for e2, c in total_2x.items():
            fix_res[e2] += c
            fix_res[e2 + 2] -= c
        total_2x = {e: c for e, c in fix_res.items() if e <= order_2x}

    if as_list:
        return [total_2x.get(i, 0) for i in range(order_2x + 1)]

    res_expr = sp.Integer(0)
    for e2, c in sorted(total_2x.items()):
        if c == 0:
            continue
        res_expr += c * (t**sp.Rational(e2, 2))
    return res_expr
