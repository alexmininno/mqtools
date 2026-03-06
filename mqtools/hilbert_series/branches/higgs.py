import sympy as sp
from ..algebra.group_theory import haar_measure, complex_integration
from ..algebra.lieart import TFRep
from ..utils.plethystics import PE


def get_su_dynkin(rep_type, rank):
    """
    Returns the Dynkin labels for SU(N) (A_{N-1}) representations.
    """
    if rank == 0:
        return []

    dynkin = [0] * rank
    if rep_type == "fundamental":
        dynkin[0] = 1
    elif rep_type == "antifundamental":
        dynkin[-1] = 1
    elif rep_type == "adjoint":
        if rank == 1:
            dynkin[0] = 2
        else:
            dynkin[0] = 1
            dynkin[-1] = 1
    return dynkin


def hilbert_series_higgs(quiver, t=None, order=10):
    r"""
    Computes the Higgs Branch Hilbert Series via Molien Integral.

    Args:
        quiver: Quiver object.
        t: Sympy symbol.
        order: Expansion order.

    Returns:
        Expanded integrated series.
    """
    if t is None:
        t = sp.Symbol("t")

    all_vars = []
    gauge_node_vars = {}  # idx -> list of symbols (for SU(N) part)
    u1_node_vars = (
        {}
    )  # idx -> list of symbols (for U(1) part, only single symbol needed actually)
    gauge_integrables = []  # symbols that need to be integrated over
    num_u1s = 0

    # Track flavor fugacities explicitly to avoid integrating them but still instantiate them
    flavor_node_vars = {}
    flavor_u1_vars = {}

    sorted_indices = sorted(quiver.graph.nodes())
    total_haar = 1

    # 1. Setup Variables and Haar measure
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        is_flavor = node_data.is_flavor

        # U(N) = SU(N) x U(1)
        # N=1 -> U(1)
        su_rank = rank - 1

        # We need vars for SU(N) and a global U(1) per node.
        # SU(N) variables:
        if su_rank > 0:
            if not is_flavor:
                measure, y_vars = haar_measure("SU", rank, vars_prefix=f"y{idx}")
                gauge_node_vars[idx] = y_vars
                gauge_integrables.extend(y_vars)
                total_haar *= measure
                all_vars.extend(y_vars)
            else:
                y_vars = [sp.Symbol(f"yf{idx}_{i+1}") for i in range(su_rank)]
                flavor_node_vars[idx] = y_vars
                all_vars.extend(y_vars)
        else:
            if not is_flavor:
                gauge_node_vars[idx] = []
            else:
                flavor_node_vars[idx] = []

        # U(1) variable:
        x_var = sp.Symbol(f"x{idx}")
        all_vars.append(x_var)

        if not is_flavor:
            u1_node_vars[idx] = [x_var]
            gauge_integrables.append(x_var)
            num_u1s += 1
        else:
            flavor_u1_vars[idx] = [x_var]

    def get_y_vars(node_idx):
        if node_idx in gauge_node_vars:
            return gauge_node_vars[node_idx]
        return flavor_node_vars[node_idx]

    def get_x_var(node_idx):
        if node_idx in u1_node_vars:
            return u1_node_vars[node_idx][0]
        return flavor_u1_vars[node_idx][0]

    # 2. Construct Integrand Parts
    vector_char = 0
    hyper_char = 0

    # Vector multiplets (only for gauge groups):
    # PE[ -t^2 * (TFRep(SU(N), adjoint) + 1) ]
    # Note: TFRep handles the SU(N) part. The "+ 1" is the adjoint of U(1).
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]

        if not node_data.is_flavor:
            rank = node_data.rank
            su_rank = rank - 1
            if su_rank > 0:
                y_vars = get_y_vars(idx)
                adj_dynkin = get_su_dynkin("adjoint", su_rank)
                vector_char += TFRep(f"A{su_rank}", adj_dynkin, y_vars)

            # The +1 per U(N) node handled via num_u1s later or explicitly here
            vector_char += 1

    # Hypermultiplets (edges):
    for u, v, data in quiver.graph.edges(data=True):
        weight = data.get("weight", 1)

        # Hypermultiplet character: Fund_u x Anti_v + c.c
        # U(N) Fundamental = SU(N)_Fund / x
        # U(N) Anti-Fundamental = SU(N)_Anti * x

        su_rank_u = quiver.graph.nodes[u]["data"].rank - 1
        su_rank_v = quiver.graph.nodes[v]["data"].rank - 1

        y_u = get_y_vars(u)
        y_v = get_y_vars(v)

        x_u = get_x_var(u)
        x_v = get_x_var(v)

        term1 = 1
        if su_rank_u > 0:
            term1 *= TFRep(
                f"A{su_rank_u}", get_su_dynkin("fundamental", su_rank_u), y_u
            )
        if su_rank_v > 0:
            term1 *= TFRep(
                f"A{su_rank_v}", get_su_dynkin("antifundamental", su_rank_v), y_v
            )

        term1 *= x_v / x_u

        # Complex conjugate part
        term2 = 1
        if su_rank_u > 0:
            term2 *= TFRep(
                f"A{su_rank_u}", get_su_dynkin("antifundamental", su_rank_u), y_u
            )
        if su_rank_v > 0:
            term2 *= TFRep(
                f"A{su_rank_v}", get_su_dynkin("fundamental", su_rank_v), y_v
            )

        term2 *= x_u / x_v

        hyper_char += weight * (term1 + term2)

    # 3. Apply PE and multiply with Haar
    # We first apply PE.
    # Note: vector_char is negative with t^2 weight.
    # We can separate them: PE( t * hyper_char - t**2 * vector_char )

    pe_arg = t * hyper_char - (t**2) * vector_char

    # The PE must evaluate Adams operations over *all* fugacities (t, x_j, f_j)
    all_pe_vars = [t] + list(pe_arg.free_symbols - {t})
    pe_t = PE(pe_arg, all_pe_vars, order=order)

    # 4. Refined vs Unrefined setup
    # If the user wants unrefined, we set flavor fugacities to 1 BEFORE integration.
    # We assume unrefined default. If we receive specific argument we can leave them.
    unrefined_subs = {}
    for node_idx, f_vars in flavor_node_vars.items():
        for fv in f_vars:
            unrefined_subs[fv] = 1
    for node_idx, f_vars in flavor_u1_vars.items():
        for fv in f_vars:
            unrefined_subs[fv] = 1

    integrand_series = total_haar * pe_t
    integrand_series = integrand_series.subs(unrefined_subs)

    # 5. Integrate over gauge variables
    hs_eval = complex_integration(integrand_series, gauge_integrables)

    return hs_eval
