import sympy as sp
import itertools
import functools
from collections import Counter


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

    # In 3d N=4, hypermultiplets correspond to pairs of chiral multiplets (Q, \tilde{Q}).
    # The dimension formula for N=2 is Delta = 1/2 Sum_{chirals} |w(m)|.
    # For a full hypermultiplet (Q, \tilde{Q}), weights are w and -w.
    # Sum_{weights} |w| = 2 * Sum_{Q} |w|.
    # Thus Delta_{hyper} = 1/2 * (2 * Sum_{Q} |w(m)|) = Sum_{Q} |w(m)|.
    # Our 'term1' computes sum_{edges} weight * Sum_{a,b} |m_u_a - m_v_b|.
    # This matches Sum_{Q} |w(m)|.
    # Therefore, we do NOT divide by 2.

    res = term1 - term2
    return int(res)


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


def hilbert_series_coulomb(
    quiver,
    max_flux=2,
    t=None,
    fugacities=None,
    dim_reduction_factor=1,
    gauge_fix=False,
    order=10,
):
    """
    Computes the Coulomb Branch Hilbert Series summed over monopole fluxes.

    HS(t, z) = sum_{m} t^{Delta(m)} * prod_{i} z_i^{sum(m_i)} * P(t, m)

    Uses delta_contribution for the exact monopole dimension and generates
    Weyl-ordered flux vectors for each gauge node.

    Args:
        quiver:    Quiver object.
        max_flux:  Cutoff for monopole charges |m| <= max_flux.
        t:         Sympy symbol (optional).
        fugacities: List/dict of Sympy symbols (one per gauge node).
        gauge_fix: If True, fix the last component of the first gauge node
                   to zero (removes decoupled overall U(1)) and multiply the
                   result by (1-t).
        order:     Unused; kept for API compatibility.

    Returns:
        Sympy expression (sum of rational functions in t).
    """
    if t is None:
        t = sp.Symbol("t")

    sorted_indices = sorted(quiver.graph.nodes())

    # Separate gauge and flavor nodes
    gauge_nodes = []
    flavor_map = {}
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
        else:
            gauge_nodes.append(idx)

    # Normalise fugacity input
    flux_map_z = {}
    if fugacities:
        if isinstance(fugacities, (list, tuple)):
            for i, z in enumerate(fugacities):
                flux_map_z[gauge_nodes[i]] = z
        elif isinstance(fugacities, dict):
            flux_map_z = fugacities
        else:
            for idx in gauge_nodes:
                flux_map_z[idx] = fugacities

    # Build the list of Weyl-chamber flux iterators for each gauge node.
    # Materialise into lists so we can apply gauge_fix filtering.
    flux_lists = []
    for i, idx in enumerate(gauge_nodes):
        rank = quiver.graph.nodes[idx]["data"].rank
        fluxes = list(generate_fluxes(rank, max_flux))
        if gauge_fix and i == 0:
            # Fix the last (smallest) component to 0 to remove the
            # decoupled overall U(1).
            fluxes = [m for m in fluxes if m[-1] == 0]
        flux_lists.append(fluxes)

    # Direct summation over all flux configurations
    total = sp.Integer(0)

    for combo in itertools.product(*flux_lists):
        # Build the full m_map (gauge + flavor nodes)
        m_map = {gauge_nodes[i]: combo[i] for i in range(len(gauge_nodes))}
        m_map.update(flavor_map)

        # Exact monopole dimension
        d = delta_contribution(quiver, m_map)

        # Casimir prefactor: product over gauge nodes
        pf = sp.Integer(1)
        for i, idx in enumerate(gauge_nodes):
            pf *= prefactor(combo[i], t)

        # Topological fugacity
        z_term = sp.Integer(1)
        for i, idx in enumerate(gauge_nodes):
            if idx in flux_map_z:
                z_term *= flux_map_z[idx] ** sum(combo[i])

        total += t**d * pf * z_term

    if gauge_fix:
        total *= 1 - t

    return total

    # Identify gauge nodes and flavor nodes
    # We need to iterate fluxes for gauge nodes.
    # Flavor nodes have flux 0.

    gauge_nodes = []
    flavor_map = {}  # node_idx -> (0,0,...)

    sorted_indices = sorted(quiver.graph.nodes())

    iterators = []
    node_indices = []

    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        if node_data.is_flavor:
            flavor_map[idx] = tuple([0] * rank)
        else:
            gauge_nodes.append(idx)
            iterators.append(generate_fluxes(rank, max_flux))
            node_indices.append(idx)

    # Handle fugacities input normalization
    # If list, map to sorted gauge_nodes indices.
    flux_map_z = {}
    if fugacities:
        if isinstance(fugacities, (list, tuple)):
            if len(fugacities) != len(gauge_nodes):
                raise ValueError(
                    f"Number of fugacities ({len(fugacities)}) "
                    f"does not match number of gauge nodes ({len(gauge_nodes)})."
                )
            for i, z in enumerate(fugacities):
                flux_map_z[gauge_nodes[i]] = z
        elif isinstance(fugacities, dict):
            flux_map_z = fugacities
        else:
            # Single symbol? Assume global or error?
            # Assign same z to all?
            for idx in gauge_nodes:
                flux_map_z[idx] = fugacities

    # --- Optimization: Precompute Node-Local Terms ---
    # We split Delta(m) into:
    # Delta_local(m_u) = (Sum_{v=Adjoint or Flavor} |m_u - m_v|) - (Sum_{roots} |alpha(m_u)|)
    # Delta_mixing(m_u, m_v) = Sum_{u,v Gauge, u!=v} |m_u - m_v|
    #
    # We precompute 'local_factor' = t**(Delta_local) * P(t, m_u) * z**(sum m_u)
    # for each flux m_u of each gauge node.

    node_caches = (
        []
    )  # List of lists. node_caches[i] contains tuples (m_vec, factor) for gauge_nodes[i]
    node_to_local_idx = {u: i for i, u in enumerate(gauge_nodes)}

    for i, u in enumerate(gauge_nodes):
        u_cache = []

        # Get iterator for this node
        iterator = iterators[
            i
        ]  # Note: iterators is a list of generators? No, list of iterables?
        # generate_fluxes returns an iterator. Once consumed, it's empty.
        # We must regenerate or store?
        # generate_fluxes returns itertools.combinations_with_replacement object (iterable + iterator).
        # We can iterate it once. Since we perform cartesian product later, we need LISTS.
        # So we will materialize the cache.

        # Gauge Fixing on the first node
        if gauge_fix and i == 0:
            # We filter the iterator
            # We need to wrap or list comp
            raw_iter = iterator
            iterator = (m for m in raw_iter if m[-1] == 0)

        # Identify edges contributing to Local Delta for node u
        # 1. Self-loops (Adjoints)
        # 2. Edges to Flavor nodes
        relevant_edges = []
        for n1, n2, data in quiver.graph.edges(data=True):
            weight = data.get("weight", 1)
            if n1 == u and n2 == u:  # Self-loop
                relevant_edges.append(("self", weight))
            elif n1 == u and n2 in flavor_map:  # u connected to flavor n2
                relevant_edges.append(
                    ("flavor", weight, flavor_map[n2])
                )  # flavor flux is 0
            elif n2 == u and n1 in flavor_map:  # flavor n1 connected to u
                relevant_edges.append(("flavor", weight, flavor_map[n1]))

        # Precompute loop
        for m_vec in iterator:
            # 1. Term 2 (Vector Contribution) = Sum_{a<b} |m_a - m_b|
            # (Matches 'term2' in delta_contribution)
            term2 = 0
            for idx_a in range(len(m_vec)):
                for idx_b in range(idx_a + 1, len(m_vec)):
                    term2 += abs(m_vec[idx_a] - m_vec[idx_b])

            # 2. Term 1 Local (Adjoints + Flavors)
            # Matches 'term1' logic but restricted to local edges
            term1_local = 0
            for edge_type, weight, *rest in relevant_edges:
                if edge_type == "self":
                    # Sum |m_a - m_b| all pairs.
                    # As derived, = 2 * sum_{a<b} |m_a - m_b| + 0.
                    pair_sum = 0
                    # Optimization: 2 * term2 ??
                    # Yes, sum_{a,b} |ma-mb| = 2 * sum_{a<b} |ma-mb|
                    pair_sum = 2 * term2
                    term1_local += weight * pair_sum
                elif edge_type == "flavor":
                    other_m = rest[0]  # tuple of 0s
                    # Sum |u_a - 0| * dim(Flavor)
                    # wait, sum |u_a - v_b|. v_b are all 0.
                    # sum_a sum_b |u_a| = len(v) * sum_a |u_a|
                    flavor_dim = len(other_m)
                    sum_abs_u = sum(abs(x) for x in m_vec)
                    term1_local += weight * flavor_dim * sum_abs_u

            # Vector contribution (sum_{roots} |alpha|) is 2 * term2.
            # Delta = 1/2 * (Term1 - Vector).
            # Term1_local is sum_{weights, local} |w|.
            # Vector is 2 * term2.
            # dim_local = 0.5 * (term1_local - 2 * term2) = 0.5 * term1_local - term2.

            dim_local = sp.Rational(1, 2) * term1_local - term2

            # 3. Casimir Prefactor
            p_val = prefactor(m_vec, t)

            # 4. Topological Fugacity
            z_term = 1
            if u in flux_map_z:
                z_term = flux_map_z[u] ** sum(m_vec)

            # Combine
            factor = (t**dim_local) * p_val * z_term
            u_cache.append((m_vec, factor))

        node_caches.append(u_cache)

    # --- Optimization: Variable Elimination (Contraction) ---
    # Instead of sum_{m_1..m_k} prod Factors, we sum over leaves first.
    # Algorithm:
    # 1. Build adjacency of gauge nodes.
    # 2. Find a leaf u connected to v.
    # 3. Contract u into v:
    #    NewFactor_v(m_v) = Factor_v(m_v) * Sum_{m_u} (Factor_u(m_u) * t^{ Mixing(m_u, m_v) })
    # 4. Remove u.
    # 5. Repeat until 1 node remains.
    #
    # This algorithm is exact for tree-like quivers. For quivers with loops,
    # a more general junction tree algorithm or fixing a node's flux and summing
    # over it would be required. Given the typical "Adjoint Star Quiver" context,
    # this tree-based contraction is often sufficient.

    # Build adjacency for active gauge nodes
    # We use indices 0..len(gauge_nodes)-1 for local caches,
    # but map back to original indices for weights.

    # Map index in gauge_nodes list -> original node idx
    node_to_local_idx = {u: i for i, u in enumerate(gauge_nodes)}

    # Edge weights between gauge nodes
    # (local_i, local_j) -> weight
    gauge_edges = {}
    adjacency = {i: set() for i in range(len(gauge_nodes))}

    for u, v, data in quiver.graph.edges(data=True):
        if u != v and u not in flavor_map and v not in flavor_map:
            w = data.get("weight", 1)
            i = node_to_local_idx[u]
            j = node_to_local_idx[v]
            gauge_edges[(i, j)] = w
            gauge_edges[(j, i)] = w
            adjacency[i].add(j)
            adjacency[j].add(i)

    active_nodes = set(range(len(gauge_nodes)))

    # If graph is disconnected, we accumulate the sum of finished components
    final_result = 1

    while len(active_nodes) > 0:
        # 1. Pick a node to eliminate
        # Heuristic: Min degree (leaf first).
        # If degree 0, it's isolated -> sum and remove.

        # Filter adjacency to active nodes
        current_degrees = []
        for i in active_nodes:
            deg = len([n for n in adjacency[i] if n in active_nodes])
            current_degrees.append((deg, i))

        # Sort by degree to find the node with the minimum degree
        current_degrees.sort()
        deg, u_local = current_degrees[0]

        if deg == 0:
            # Isolated node. Sum its contribution and multiply into final result.
            node_sum = 0
            for _, fac in node_caches[u_local]:
                node_sum += fac
            final_result *= node_sum
            active_nodes.remove(u_local)
            continue

        # Collect ALL active neighbours of u except v (siblings).
        # For cyclic quivers u may have multiple active neighbours; the u-sibling
        # edges must not be dropped when u is removed.
        sibling_nodes = [
            nb for nb in adjacency[u_local] if nb in active_nodes and nb != v_local
        ]

        # Identify edge weight u-v
        w_uv = gauge_edges.get((u_local, v_local), 0)

        # Grab caches
        cache_u = node_caches[u_local]
        cache_v = node_caches[v_local]

        # Contract u -> v:  for each m_v sum over m_u of fac_u * mixing(u,v)
        new_cache_v = []
        for m_v, fac_v in cache_v:
            term_from_u = 0
            for m_u, fac_u in cache_u:
                pair_sum_uv = sum(abs(val_u - val_v) for val_u in m_u for val_v in m_v)
                mixing_uv = t ** (w_uv * pair_sum_uv)
                term_from_u += fac_u * mixing_uv

            # Expand locally so terms combine before propagating.
            new_cache_v.append((m_v, sp.expand(fac_v * term_from_u)))

        node_caches[v_local] = new_cache_v

        # Transfer u's sibling edges to v so they are handled in later steps.
        for sib in sibling_nodes:
            w_us = gauge_edges.get((u_local, sib), 0)
            # Accumulate into an existing v-sib edge if one already exists.
            existing = gauge_edges.get((v_local, sib), 0)
            new_w = existing + w_us
            gauge_edges[(v_local, sib)] = new_w
            gauge_edges[(sib, v_local)] = new_w
            adjacency[v_local].add(sib)
            adjacency[sib].add(v_local)
            adjacency[sib].discard(u_local)

        # Remove u_local from active nodes and clean up adjacency.
        active_nodes.remove(u_local)
        adjacency[v_local].discard(u_local)

    # If Gauge Fixing was applied (Decoupling U(1))
    if gauge_fix:
        final_result *= 1 - t

    return final_result
