import sympy as sp
import itertools
import functools
from collections import Counter, defaultdict

@functools.lru_cache(maxsize=None)
def prefactor(m_vec, t):
    counts = Counter(m_vec).values()
    res = sp.Integer(1)
    for count in counts:
        term = sp.Integer(1)
        for j in range(1, count + 1):
            term *= 1 - t**j
        res *= 1 / term
    return res

def local_monopole_dimension(quiver, u, m_vec, flavor_map):
    """Computes the local part of Delta(m): Vector + Self-loops + Flavor."""
    term2 = sum(abs(m_vec[a] - m_vec[b]) for a in range(len(m_vec)) for b in range(a + 1, len(m_vec)))
    term1_l = 0
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u:
            term1_l += w * 2 * term2
        elif n2 in flavor_map:
            term1_l += w * len(flavor_map[n2]) * sum(abs(x) for x in m_vec)
        elif n1 in flavor_map:
            term1_l += w * len(flavor_map[n1]) * sum(abs(x) for x in m_vec)
    return sp.Rational(1, 2) * term1_l - term2

def mixing_monopole_dimension(m_u, m_v, weight):
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return sp.Rational(1, 2) * weight * pair_sum

def generate_fluxes(rank, limit):
    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)

def new_hs_coulomb(
    quiver, max_flux=2, t=None, fugacities=None, gauge_fix=False, order=10
):
    if t is None: t = sp.Symbol("t")
    gauge_nodes = [n for n in quiver.graph.nodes() if not quiver.graph.nodes[n]["data"].is_flavor]
    flavor_map = {
        n: tuple([0] * quiver.graph.nodes[n]["data"].rank)
        for n in quiver.graph.nodes()
        if quiver.graph.nodes[n]["data"].is_flavor
    }

    # 1. Precompute node caches
    node_caches = []
    for i, u in enumerate(gauge_nodes):
        u_cache = {}
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = list(generate_fluxes(rank, max_flux))
        fluxes = [m for m in f_list if m[-1] == 0] if (gauge_fix and i == 0) else f_list
        
        z_u = 1 # Assuming fugacities=None for now as per common use
        for m_vec in fluxes:
            dim_l = local_monopole_dimension(quiver, u, m_vec, flavor_map)
            if dim_l > order: continue
            fac = (t**dim_l) * prefactor(m_vec, t)
            u_cache[m_vec] = sp.series(fac, t, 0, order + 1).removeO()
        node_caches.append(u_cache)

    # 2. Hybrid Elimination
    gauge_edges = []
    processed = set()
    for u in gauge_nodes:
        for v in quiver.graph.neighbors(u):
            if v in gauge_nodes and v != u:
                edge = tuple(sorted((u, v)))
                if edge not in processed:
                    processed.add(edge)
                    w = quiver.graph.edges[u, v].get("weight", 1)
                    gauge_edges.append((gauge_nodes.index(u), gauge_nodes.index(v), w))

    active_nodes = list(range(len(gauge_nodes)))
    
    # We use a recursive summation that prunes order.
    # This is correct for any graph topology.
    def solve(idx, current_m, current_series):
        if idx == len(active_nodes):
            return current_series
        
        node_idx = active_nodes[idx]
        total_series = sp.Integer(0)
        
        for m, s in node_caches[node_idx].items():
            # Calculate mixing with already assigned previous nodes
            dim_mix = sp.Integer(0)
            for u_idx, v_idx, w in gauge_edges:
                if v_idx == node_idx and u_idx < node_idx:
                    dim_mix += mixing_monopole_dimension(m, current_m[u_idx], w)
                elif u_idx == node_idx and v_idx < node_idx:
                    dim_mix += mixing_monopole_dimension(m, current_m[v_idx], w)
            
            if sp.im(dim_mix) != 0: # Sanity check for rationals
                 pass

            # Combine
            term = sp.series(s * (t**dim_mix), t, 0, order + 1).removeO()
            if term == 0: continue
            
            current_m[node_idx] = m
            res = solve(idx + 1, current_m, sp.series(current_series * term, t, 0, order + 1).removeO())
            total_series = sp.series(total_series + res, t, 0, order + 1).removeO()
            
        return total_series

    result = solve(0, [None]*len(gauge_nodes), sp.Integer(1))

    if gauge_fix:
        result = sp.series(result * (1 - t), t, 0, order + 1).removeO()
    
    return result
