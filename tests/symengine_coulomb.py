import symengine as se
import itertools
from collections import Counter, defaultdict

try:
    from mqtools.quiver import Quiver
except ImportError:
    pass


def prefactor(m_vec, t):
    counts = Counter(m_vec).values()
    res = se.Integer(1)
    for count in counts:
        term = se.Integer(1)
        for j in range(1, count + 1):
            term *= 1 - t**j
        res *= 1 / term
    return res


def local_monopole_dimension(quiver, u, m_vec, flavor_map):
    term2 = sum(
        abs(m_vec[a] - m_vec[b])
        for a in range(len(m_vec))
        for b in range(a + 1, len(m_vec))
    )

    term1_l = 0
    for n1, n2, data in quiver.graph.edges(u, data=True):
        w = data.get("weight", 1)
        if n1 == u and n2 == u:
            term1_l += w * 2 * term2
        elif n2 in flavor_map:
            term1_l += w * len(flavor_map[n2]) * sum(abs(x) for x in m_vec)
        elif n1 in flavor_map:
            term1_l += w * len(flavor_map[n1]) * sum(abs(x) for x in m_vec)

    return (term1_l // 2) - term2


def mixing_monopole_dimension(m_u, m_v, weight):
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return (weight * pair_sum) // 2


def generate_fluxes(rank, limit):
    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def truncate_series(expr, t, order):
    """Safely handles truncation depending on the symengine version."""
    s = se.series(expr, t, 0, order + 1)
    try:
        return s.removeO()
    except AttributeError:
        # Fallback if removeO is not exposed in the specific symengine build
        return se.expand(s)


def hilbert_series_coulomb(
    quiver, max_flux=2, t=None, fugacities=None, gauge_fix=False, order=10
):
    if t is None:
        t = se.Symbol("t")
    else:
        t = se.sympify(t)
        
    gauge_nodes = [
        n for n in quiver.graph.nodes() if not quiver.graph.nodes[n]["data"].is_flavor
    ]
    flavor_map = {
        n: tuple([0] * quiver.graph.nodes[n]["data"].rank)
        for n in quiver.graph.nodes()
        if quiver.graph.nodes[n]["data"].is_flavor
    }

    # Fugacities mapped to SymEngine
    flux_map_z = {}
    if fugacities:
        if isinstance(fugacities, (list, tuple)):
            for i, z in enumerate(fugacities):
                flux_map_z[gauge_nodes[i]] = se.sympify(z)
        elif isinstance(fugacities, dict):
            flux_map_z = {k: se.sympify(v) for k, v in fugacities.items()}
        else:
            for idx in gauge_nodes:
                flux_map_z[idx] = se.sympify(fugacities)
    else:
        for idx in gauge_nodes:
            flux_map_z[idx] = se.Integer(1)

    # 1. Precompute local node contributions
    node_caches = []
    node_to_local_idx = {u: i for i, u in enumerate(gauge_nodes)}
    for i, u in enumerate(gauge_nodes):
        u_cache = defaultdict(lambda: se.Integer(0))
        rank = quiver.graph.nodes[u]["data"].rank
        f_list = list(generate_fluxes(rank, max_flux))
        fluxes = [m for m in f_list if m[-1] == 0] if (gauge_fix and i == 0) else f_list

        z_u = flux_map_z.get(u, 1)

        for m_vec in fluxes:
            dim_l = local_monopole_dimension(quiver, u, m_vec, flavor_map)
            if dim_l > order:
                continue
                
            z_term = z_u ** sum(m_vec)
            fac = (t**dim_l) * prefactor(m_vec, t) * z_term
            u_cache[m_vec] += truncate_series(fac, t, order)
            
        node_caches.append(list(u_cache.items()))

    # Build adjacency
    gauge_edges = {}
    adj = {i: set() for i in range(len(gauge_nodes))}
    for u, v, data in quiver.graph.edges(data=True):
        if u != v and u in node_to_local_idx and v in node_to_local_idx:
            w = data.get("weight", 1)
            i, j = node_to_local_idx[u], node_to_local_idx[v]
            gauge_edges[(i, j)] = gauge_edges[(j, i)] = w
            adj[i].add(j)
            adj[j].add(i)

    # 2. Variable Elimination
    active = set(range(len(gauge_nodes)))
    res = se.Integer(1)
    
    while active:
        deg, u = min((len([n for n in adj[i] if n in active]), i) for i in active)
        if deg == 0:
            node_sum = sum(f for _, f in node_caches[u])
            res = truncate_series(res * node_sum, t, order)
            active.remove(u)
            continue

        v = next(n for n in adj[u] if n in active)
        sibs = [n for n in adj[u] if n in active and n != v]
        w_uv = gauge_edges.get((u, v), 0)

        nc_v = defaultdict(lambda: se.Integer(0))
        for mv, fv in node_caches[v]:
            term_u = se.Integer(0)
            for mu, fu in node_caches[u]:
                mix_dim = mixing_monopole_dimension(mu, mv, w_uv)
                if mix_dim <= order:
                    term_u += fu * (t ** mix_dim)
            
            nc_v[mv] += truncate_series(fv * term_u, t, order)
            
        node_caches[v] = list(nc_v.items())

        for s in sibs:
            nw = gauge_edges.get((v, s), 0) + gauge_edges.get((u, s), 0)
            gauge_edges[(v, s)] = gauge_edges[(s, v)] = nw
            adj[v].add(s)
            adj[s].add(v)
            adj[s].discard(u)
            
        active.remove(u)
        adj[v].discard(u)

    if gauge_fix:
        res *= 1 - t
        
    return truncate_series(res, t, order)