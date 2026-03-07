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
