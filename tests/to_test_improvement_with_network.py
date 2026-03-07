import sympy as sp
import itertools
import functools
from collections import Counter, defaultdict
from networkx.algorithms.graph_hashing import weisfeiler_lehman_graph_hash

@functools.lru_cache(maxsize=None)
def prefactor(m_vec, t):
    counts = Counter(m_vec).values()
    res = sp.Integer(1)
    for count in counts:
        term = sp.Integer(1)
        for j in range(1, count + 1):
            term *= (1 - t**j)
        res *= 1 / term
    return res

def generate_fluxes(rank, limit):
    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)

def get_node_local_contribution(quiver, u, m_vec, t, flux_map_z, flavor_map):
    term2 = sum(abs(m_vec[a] - m_vec[b]) for a in range(len(m_vec)) for b in range(a + 1, len(m_vec)))
    term1_l = 0
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u: term1_l += w * 2 * term2
        elif n1 == u and n2 in flavor_map: term1_l += w * len(flavor_map[n2]) * sum(abs(x) for x in m_vec)
        elif n2 == u and n1 in flavor_map: term1_l += w * len(flavor_map[n1]) * sum(abs(x) for x in m_vec)
    
    dim_l = sp.Rational(1, 2) * term1_l - term2
    z_u = flux_map_z.get(u, 1)
    return (t**dim_l) * prefactor(m_vec, t) * (z_u ** sum(m_vec))

def new_hs_coulomb(quiver, max_flux=2, t=None, fugacities=None, gauge_fix=False, order=10):
    if t is None: t = sp.Symbol("t")
    gauge_nodes = [n for n in quiver.graph.nodes() if not quiver.graph.nodes[n]["data"].is_flavor]
    flavor_map = {n: tuple([0]*quiver.graph.nodes[n]["data"].rank) for n in quiver.graph.nodes() if quiver.graph.nodes[n]["data"].is_flavor}

    flux_map_z = {}
    if fugacities:
        if isinstance(fugacities, (list, tuple)):
            for i, z in enumerate(fugacities): flux_map_z[gauge_nodes[i]] = z
        elif isinstance(fugacities, dict): flux_map_z = fugacities
        else:
            for idx in gauge_nodes: flux_map_z[idx] = fugacities
    else:
        for idx in gauge_nodes: flux_map_z[idx] = sp.Symbol(f"z{idx}")

    # 1. Identify Junction
    degrees = {u: len([v for v in quiver.graph.neighbors(u) if v in gauge_nodes]) for u in gauge_nodes}
    junctions = [u for u in gauge_nodes if degrees[u] > 2]
    if not junctions:
        # Fallback to simple contraction if no obvious junction (cycle/line)
        junction = gauge_nodes[0]
    else:
        junction = junctions[0] # Assume one junction for now (Star)

    # 2. Identify Legs
    legs = []
    visited = {junction}
    for n in quiver.graph.neighbors(junction):
        if n not in gauge_nodes: continue
        # Trace this leg until leaves
        leg_nodes = []
        stack = [n]
        is_isolated = True
        while stack:
            curr = stack.pop()
            if curr in visited: continue
            leg_nodes.append(curr)
            visited.add(curr)
            for nbr in quiver.graph.neighbors(curr):
                if nbr in gauge_nodes and nbr != junction:
                    stack.append(nbr)
                elif nbr in gauge_nodes and nbr == junction:
                    pass
                else: 
                    # Flavor on leg
                    pass
        legs.append((n, leg_nodes)) # (entry_node, target_nodes)

    # 3. Precompute unique legs
    rank_j = quiver.graph.nodes[junction]["data"].rank
    m_j_list = list(generate_fluxes(rank_j, max_flux))
    if gauge_fix: m_j_list = [m for m in m_j_list if m[-1] == 0]

    leg_contributions = []
    cached_leg_results = {} # hash -> junction_flux_to_val_map

    for entry, nodes in legs:
        # Extract subgraph for hashing
        subG = quiver.graph.subgraph(nodes)
        for node in subG.nodes: subG.nodes[node]["rank_label"] = str(quiver.graph.nodes[node]["data"].rank)
        # Add 'entry point' label to distinguish where it attaches
        subG.nodes[entry]["entry"] = "True"
        leg_hash = weisfeiler_lehman_graph_hash(subG, node_attr="rank_label")
        
        if leg_hash in cached_leg_results:
            cached_map, cached_orig_nodes = cached_leg_results[leg_hash]
            subs_dict = {flux_map_z[old]: flux_map_z[new] for old, new in zip(cached_orig_nodes, nodes) if flux_map_z[old] != flux_map_z[new]}
            leg_contributions.append({mj: val.subs(subs_dict) for mj, val in cached_map.items()})
            continue

        # Solve this leg for each junction flux
        w_jv = quiver.graph.edges[junction, entry].get("weight", 1)
        res_map = {mj: sp.Integer(0) for mj in m_j_list}
        
        # Recursive internal solver or simple contraction for the leg? 
        # For E6, legs are length 2. Let's just solve them.
        # leg: v1 (entry) -- v2 (leaf)
        # sum over m_v1, m_v2 of (local_v1 * local_v2 * mixing_v1_v2 * mixing_j_v1)
        
        # General leg solver (contraction towards entry)
        leg_active = set(nodes)
        leg_adj = {u: set(quiver.graph.neighbors(u)) & leg_active for u in nodes}
        leg_caches = {u: {} for u in nodes}
        for u in nodes:
            rank_u = quiver.graph.nodes[u]["data"].rank
            for m_u in generate_fluxes(rank_u, max_flux):
                val = get_node_local_contribution(quiver, u, m_u, t, flux_map_z, flavor_map)
                leg_caches[u][m_u] = sp.series(val, t, 0, order+1).removeO()

        while len(leg_active) > 1:
            u_leaf = next(u for u in leg_active if len(leg_adj[u]) == 1 and u != entry)
            v_parent = next(iter(leg_adj[u_leaf]))
            w_up = quiver.graph.edges[u_leaf, v_parent].get("weight", 1)
            
            new_cache_v = defaultdict(lambda: sp.Integer(0))
            for mv, fv in leg_caches[v_parent].items():
                term_u = sum(fu * (t**(sp.Rational(1, 2) * w_up * sum(abs(ai-aj) for ai in mu for aj in mv))) for mu, fu in leg_caches[u_leaf].items())
                new_cache_v[mv] = sp.series(fv * term_u, t, 0, order+1).removeO()
            leg_caches[v_parent] = dict(new_cache_v)
            leg_active.remove(u_leaf)
            leg_adj[v_parent].remove(u_leaf)

        # entry is now the only one left in leg_active
        for mj in m_j_list:
            total_leg = sp.Integer(0)
            for me, fe in leg_caches[entry].items():
                mixing_j_e = t**(sp.Rational(1, 2) * w_jv * sum(abs(aj-ae) for aj in mj for ae in me))
                total_leg += fe * mixing_j_e
            res_map[mj] = sp.series(total_leg, t, 0, order+1).removeO()
        
        cached_leg_results[leg_hash] = (res_map, nodes.copy())
        leg_contributions.append(res_map)

    # 4. Junction Final Sum
    final_hs = sp.Integer(0)
    for mj in m_j_list:
        term = get_node_local_contribution(quiver, junction, mj, t, flux_map_z, flavor_map)
        term = sp.series(term, t, 0, order+1).removeO()
        for leg_res in leg_contributions:
            term = sp.series(term * leg_res[mj], t, 0, order+1).removeO()
        final_hs += term

    if gauge_fix:
        final_hs *= (1 - t)
    
    return sp.series(final_hs, t, 0, order+1).removeO()
