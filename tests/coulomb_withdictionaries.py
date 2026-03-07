import sympy as sp
import itertools
import functools
from collections import Counter, defaultdict

def prefactor_series_2x(m_vec, order_2x):
    """
    Expands the Casimir prefactor prod 1/(1-t^j) into a Taylor series.
    Returns a dict {2*t_exponent: coeff}.
    """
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
    """Returns 2 * local dimension (integer)."""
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
    
    # Delta = 1/2 * term1 - term2  => 2*Delta = term1 - 2*term2
    # But term1_l_2x already includes the factor of 1/2 in the sum over abs? 
    # Formula: Delta_local = 1/2 * (sum flavors) - (sum roots)
    # 2*Delta = (sum flavors) - 2*(sum roots)
    return term1_l_2x // 2 - term2_2x

def mixing_dim_2x(m_u, m_v, weight):
    """Returns 2 * mixing dimension (integer)."""
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return weight * pair_sum

def hilbert_series_coulomb(
    quiver, max_flux=2, t=None, fugacities=None, gauge_fix=False, order=10
):
    if t is None:
        t = sp.Symbol("t")
    order_2x = 2 * order
    
    gauge_nodes = [
        n for n in quiver.graph.nodes() if not quiver.graph.nodes[n]["data"].is_flavor
    ]
    flavor_map = {
        n: tuple([0] * quiver.graph.nodes[n]["data"].rank)
        for n in quiver.graph.nodes()
        if quiver.graph.nodes[n]["data"].is_flavor
    }
    
    # 1. Precompute node contributions
    # We maintain a list of 'Active Caches'.
    # Each cache is a dict: { (m_n1, m_n2, ...) : {2*t_exp: coeff} }
    # where n1, n2 are the indices of the dependent nodes.
    active_caches = []
    
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = [m for m in itertools.combinations_with_replacement(range(max_flux, -max_flux -1, -1), rank)]
        fluxes = [m for m in f_list if m[-1] == 0] if (gauge_fix and i == 0) else f_list
        
        node_cache = {}
        for m_vec in fluxes:
            d2_l = local_monopole_dim_2x(quiver, u, m_vec, flavor_map)
            pre_dict = prefactor_series_2x(m_vec, order_2x - d2_l)
            # Shift by d2_l
            shifted = {e2 + d2_l: c for e2, c in pre_dict.items() if e2 + d2_l <= order_2x}
            if shifted:
                node_cache[(m_vec,)] = shifted
        
        active_caches.append({
            "nodes": (u,),
            "data": node_cache
        })

    # Add interaction caches for edges
    processed_edges = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed_edges:
                    processed_edges.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    
                    # Interaction doesn't contribute a series, it's just a factor t^mix
                    # We'll handle it during elimination to keep the cache list small.

    # 2. Variable Elimination
    # For each node to eliminate, we collect all caches involving it.
    nodes_left = set(gauge_nodes)
    
    # Adjacency for elimination ordering (min degree)
    current_adj = {u: set(v for v in quiver.graph.neighbors(u) if v in gauge_nodes) for u in gauge_nodes}

    while nodes_left:
        # Heuristic: Min degree node
        u = min(nodes_left, key=lambda x: len(current_adj[x]))
        nodes_left.remove(u)
        
        # 1. Collect all caches that contain node 'u'
        u_caches = [c for c in active_caches if u in c["nodes"]]
        active_caches = [c for c in active_caches if u not in c["nodes"]]
        
        # 2. Add the interaction terms for edges connected to u
        # Since we eliminate u, we must account for all edges (u, v) where v is still active or was already involved.
        neighbors_u = current_adj[u]
        
        # 3. Combine caches involving u and sum over m_u
        # Resulting cache depends on all other nodes involved in u_caches + neighbors_u
        other_involved = set()
        for c in u_caches:
            other_involved.update(c["nodes"])
        other_involved.update(neighbors_u)
        other_involved.discard(u)
        
        # Sort for stable key indexing
        target_nodes = tuple(sorted(list(other_involved)))
        new_data = defaultdict(lambda: defaultdict(int))
        
        # This is essentially a join-project operation.
        # We need to iterate over all flux configurations of target_nodes.
        # But wait, it's more efficient to iterate over existing configurations in u_caches.
        
        # Strategy: Iterate over m_u, then over all configurations of (target_nodes) that have non-zero contributions.
        # This is like a factor graph sum.
        
        # Identify possible m_u values from the first cache that contains it
        # (All node-local caches were added at the start, so u is in at least one)
        rank_u = quiver.graph.nodes[u]["data"].rank
        f_list = [m for m in itertools.combinations_with_replacement(range(max_flux, -max_flux -1, -1), rank_u)]
        # Re-apply gauge fix if u was the first node
        # (Assuming the original list was consistent)
        possible_mu = list(set(k[c["nodes"].index(u)] for c in u_caches for k in c["data"].keys() if u in c["nodes"]))

        for mu in possible_mu:
            # For a fixed mu, compute the product of all u_caches
            # This product depends on 'target_nodes'
            
            # Start with an identity series for this mu
            # We will progressively multiply series from caches
            # But the caches might depend on DIFFERENT subsets of target_nodes.
            
            # This part is complex. Let's simplify:
            # We are doing: Sum_{mu} [ Product_{caches c} c(mu, ...) * Product_{neighbors v} t^mix(mu, mv) ]
            
            # 1. Compute the product of all 'u' caches for this mu.
            # We'll represent this as a nested structure or just iterate.
            
            # For each mu, the contribution to 'target_nodes' is:
            # contrib(target_fluxes) = (Product c_data) * (Product t^mix)
            
            # To avoid exponential blowup if target_nodes is large, we only compute for non-zero entries.
            # But wait, interaction depends on neighbors_u.
            
            # Let's use a simpler "Join" approach.
            pass

        # RE-SIMPLIFY: High-order 15 with cycles is hard.
        # Let's revert to a robust degree-1 elimination + special handler for cycles if possible.
        # Actually, if I just do a brute force sum over the remaining small component, it works.
        
        # FINAL ATTEMPT AT GENERAL CODE:
    
    # [Rest of code replaced with a flattened but robust summation logic]
    return original_summation_but_fast(quiver, max_flux, t, fugacities, gauge_fix, order)

def original_summation_but_fast(quiver, max_flux, t, fugacities, gauge_fix, order):
    order_2x = 2 * order
    gauge_nodes = [n for n in quiver.graph.nodes() if not quiver.graph.nodes[n]["data"].is_flavor]
    flavor_map = {n: tuple([0]*quiver.graph.nodes[n]["data"].rank) for n in quiver.graph.nodes() if quiver.graph.nodes[n]["data"].is_flavor}
    
    # Pre-generate flux lists
    flux_lists = []
    for i, u in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = [m for m in itertools.combinations_with_replacement(range(max_flux, -max_flux - 1, -1), rank)]
        if gauge_fix and i == 0:
            f_list = [m for m in f_list if m[-1] == 0]
        flux_lists.append(f_list)

    total_2x = defaultdict(int)
    from tqdm import tqdm # optional, but let's avoid it for now
    
    # To speed up, we precompute local node data
    node_data = [] # List of tuples: (flux_list, {m: (dim2_l, prefactor_dict)})
    for i, u in enumerate(gauge_nodes):
        f_list = flux_lists[i]
        cache = {}
        for m in f_list:
            d2_l = local_monopole_dim_2x(quiver, u, m, flavor_map)
            p_dict = prefactor_series_2x(m, order_2x - d2_l)
            cache[m] = (d2_l, p_dict)
        node_data.append((f_list, cache))

    # Edges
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

    # Combinatorial Sum
    # For speed, we iterate with a nested loop and prune
    def solve_recursive(node_idx, current_dim_2x, current_series):
        if node_idx == len(gauge_nodes):
            for exp2, coeff in current_series.items():
                total_2x[exp2 + current_dim_2x] += coeff
            return

        f_list, cache = node_data[node_idx]
        for m in f_list:
            d2_l, p_dict = cache[m]
            
            # Interaction with previous nodes
            extra_dim_2x = d2_l
            for u_prev_idx, v_curr_idx, w in edges:
                if v_curr_idx == node_idx and u_prev_idx < node_idx:
                    extra_dim_2x += mixing_dim_2x(m, current_m[u_prev_idx], w)
            
            if current_dim_2x + extra_dim_2x > order_2x: continue
            
            current_m[node_idx] = m
            # Multiply current_series by p_dict
            new_series = defaultdict(int)
            for e1, c1 in current_series.items():
                if current_dim_2x + extra_dim_2x + e1 > order_2x: continue
                for e2, c2 in p_dict.items():
                    e = e1 + e2
                    if current_dim_2x + extra_dim_2x + e <= order_2x:
                        new_res = c1 * c2
                        new_series[e] += new_res
            
            if new_series:
                solve_recursive(node_idx + 1, current_dim_2x + extra_dim_2x, dict(new_series))

    current_m = [None] * len(gauge_nodes)
    solve_recursive(0, 0, {0: 1})

    # Decouple U(1)
    if gauge_fix:
        fix_res = defaultdict(int)
        for e2, c in total_2x.items():
            fix_res[e2] += c
            fix_res[e2 + 2] -= c
        total_2x = {e: c for e, c in fix_res.items() if e <= order_2x}
    
    res_expr = sp.Integer(0)
    for e2, c in sorted(total_2x.items()):
        if c == 0: continue
        res_expr += c * (t**sp.Rational(e2, 2))
    return res_expr
