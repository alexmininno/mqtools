import sympy as sp
import itertools
from collections import Counter, defaultdict
import networkx as nx
from networkx.algorithms import isomorphism
from .analysis import find_center_node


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
    return sp.Rational(1, 2) * term1_l - term2


def mixing_monopole_dimension(m_u, m_v, weight):
    pair_sum = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
    return sp.Rational(1, 2) * weight * pair_sum


def generate_fluxes(rank, limit):
    rev_range = range(limit, -limit - 1, -1)
    return itertools.combinations_with_replacement(rev_range, rank)


def hilbert_series_star_sympy(
    quiver, max_flux=2, t=None, fugacities=None, gauge_fix=True, order=10
):
    if t is None:
        t = sp.Symbol("t")

    center_node = find_center_node(quiver)
    if center_node is None:
        raise ValueError("Quiver is not star-shaped or has no clear central node.")

    gauge_nodes = [
        n for n, d in quiver.graph.nodes(data=True) if not d["data"].is_flavor
    ]
    flavor_map = {
        n: tuple([0] * quiver.graph.nodes[n]["data"].rank)
        for n in quiver.graph.nodes()
        if quiver.graph.nodes[n]["data"].is_flavor
    }

    flux_map_z = {idx: sp.Integer(1) for idx in gauge_nodes}
    if fugacities:
        if isinstance(fugacities, (list, tuple)):
            for i, z in enumerate(fugacities):
                flux_map_z[gauge_nodes[i]] = z
        elif isinstance(fugacities, dict):
            flux_map_z.update(fugacities)
        else:
            for idx in gauge_nodes:
                flux_map_z[idx] = fugacities

    g_temp = quiver.graph.copy()
    g_temp.remove_node(center_node)
    tails = list(nx.connected_components(g_temp))

    center_rank = quiver.graph.nodes[center_node]["data"].rank
    c_flux_list = list(generate_fluxes(center_rank, max_flux))
    center_fluxes = [m for m in c_flux_list if m[-1] == 0] if gauge_fix else c_flux_list

    center_local_cache = {}
    for mc in center_fluxes:
        dim_l = local_monopole_dimension(quiver, center_node, mc, flavor_map)
        if dim_l > order:
            center_local_cache[mc] = sp.Integer(0)
            continue
        z_term = flux_map_z[center_node] ** sum(mc)
        fac = (t**dim_l) * prefactor(mc, t) * z_term
        center_local_cache[mc] = sp.series(fac, t, 0, order + 1).removeO()

    tail_cache = {}
    nm = isomorphism.categorical_node_match("rank_label", "1")
    em = isomorphism.numerical_edge_match("weight", 1)
    evaluated_tails = []

    for tail_nodes in tails:
        subG = quiver.graph.subgraph(tail_nodes).copy()
        for n in subG.nodes():
            subG.nodes[n]["rank_label"] = str(subG.nodes[n]["data"].rank)

        b_hash = nx.weisfeiler_lehman_graph_hash(
            subG, node_attr="rank_label", edge_attr="weight"
        )
        tail_contrib = {}

        if b_hash in tail_cache:
            cached_subG, cached_dict = tail_cache[b_hash]
            GM = isomorphism.GraphMatcher(
                subG, cached_subG, node_match=nm, edge_match=em
            )
            GM.is_isomorphic()
            mapping = GM.mapping

            subs_dict = {}
            for current_node, rep_node in mapping.items():
                if current_node in flux_map_z and rep_node in flux_map_z:
                    subs_dict[flux_map_z[rep_node]] = flux_map_z[current_node]

            for mc in center_fluxes:
                if center_local_cache[mc] != 0:
                    tail_contrib[mc] = sp.series(
                        cached_dict[mc].subs(subs_dict), t, 0, order + 1
                    ).removeO()
                else:
                    tail_contrib[mc] = sp.Integer(0)
        else:
            conn_edges = [
                quiver.graph.edges[n, center_node].get("weight", 1)
                for n in tail_nodes
                if quiver.graph.has_edge(n, center_node)
            ]
            w_conn = conn_edges[0] if conn_edges else 0
            conn_node = [
                n for n in tail_nodes if quiver.graph.has_edge(n, center_node)
            ][0]

            tail_gauge_nodes = [
                n for n in tail_nodes if not quiver.graph.nodes[n]["data"].is_flavor
            ]
            tail_flux_iters = [
                list(generate_fluxes(quiver.graph.nodes[n]["data"].rank, max_flux))
                for n in tail_gauge_nodes
            ]

            for mc in center_fluxes:
                if center_local_cache[mc] == 0:
                    tail_contrib[mc] = sp.Integer(0)
                    continue

                sum_mc = sp.Integer(0)
                for combo in itertools.product(*tail_flux_iters):
                    m_map = {
                        tail_gauge_nodes[i]: combo[i]
                        for i in range(len(tail_gauge_nodes))
                    }
                    mixing_dim = mixing_monopole_dimension(m_map[conn_node], mc, w_conn)

                    term1_tail = 0
                    for u, v, data in subG.edges(data=True):
                        w = data.get("weight", 1)
                        term1_tail += w * sum(
                            abs(ua - va)
                            for ua in m_map.get(u, [0])
                            for va in m_map.get(v, [0])
                        )

                    term2_tail = 0
                    for n in tail_gauge_nodes:
                        mv = m_map[n]
                        term2_tail += sum(
                            abs(mv[a] - mv[b])
                            for a in range(len(mv))
                            for b in range(a + 1, len(mv))
                        )

                    dim_local_tail = sp.Rational(1, 2) * term1_tail - term2_tail
                    total_dim = dim_local_tail + mixing_dim

                    if total_dim > order:
                        continue

                    pf = sp.Integer(1)
                    z_term = sp.Integer(1)
                    for n in tail_gauge_nodes:
                        pf *= prefactor(m_map[n], t)
                        z_term *= flux_map_z[n] ** sum(m_map[n])

                    term = (t**total_dim) * pf * z_term
                    sum_mc += sp.series(term, t, 0, order + 1).removeO()

                tail_contrib[mc] = sp.series(sum_mc, t, 0, order + 1).removeO()
            tail_cache[b_hash] = (subG, tail_contrib)

        evaluated_tails.append(tail_contrib)

    total_hs = sp.Integer(0)
    for mc in center_fluxes:
        term = center_local_cache[mc]
        if term == 0:
            continue
        for tail_contrib in evaluated_tails:
            term = sp.series(term * tail_contrib[mc], t, 0, order + 1).removeO()
        total_hs += term

    if gauge_fix:
        total_hs = sp.series(total_hs * (1 - t), t, 0, order + 1).removeO()

    return total_hs
