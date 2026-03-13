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


def hilbert_series_higgs(quiver, t=None, order=10, as_list=False):
    r"""
    Computes the Higgs Branch Hilbert Series via Molien Integral.

    Args:
        quiver: Quiver object.
        t: Sympy symbol.
        order: Expansion order.
        as_list: If True, returns a list of coefficients for t^{k/2} up to 2*order.

    Returns:
        Expanded integrated series or list of coefficients.
    """
    if t is None:
        t = sp.Symbol("t")

    # Rescale t internally to handle t -> t^{1/2} at the end more cleanly
    # Actually, we work with t directly and then substitute at the end.
    # The convention is that hypers and vectors have double charge.

    all_vars = []
    gauge_node_vars = {}  # idx -> list of symbols (for SU(N) part)
    u1_node_vars = {}  # idx -> list of symbols
    gauge_integrables = []  # symbols that need to be integrated over

    # Track flavor fugacities explicitly
    flavor_node_vars = {}
    flavor_u1_vars = {}

    sorted_indices = sorted(quiver.graph.nodes())
    has_flavor = any(
        quiver.graph.nodes[i]["data"].is_flavor
        and quiver.graph.nodes[i]["data"].rank > 0
        for i in sorted_indices
    )
    
    # U(1) decoupling: if no flavor, set the first gauge node's U(1) to 1.
    decouple_u1_idx = None
    if not has_flavor:
        for idx in sorted_indices:
            if not quiver.graph.nodes[idx]["data"].is_flavor:
                decouple_u1_idx = idx
                break

    total_haar = 1

    # 1. Setup Variables and Haar measure
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        rank = node_data.rank
        is_flavor = node_data.is_flavor

        # U(N) = SU(N) x U(1)
        su_rank = rank - 1

        # SU(N) part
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

        # U(1) part
        if idx == decouple_u1_idx:
            # Decoupled U(1)
            u1_node_vars[idx] = [sp.Integer(1)]
        else:
            x_var = sp.Symbol(f"x{idx}")
            all_vars.append(x_var)
            if not is_flavor:
                u1_node_vars[idx] = [x_var]
                gauge_integrables.append(x_var)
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

    # Vector multiplets:
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        if not node_data.is_flavor:
            rank = node_data.rank
            su_rank = rank - 1
            if su_rank > 0:
                y_vars = get_y_vars(idx)
                adj_dynkin = get_su_dynkin("adjoint", su_rank)
                vector_char += TFRep(f"A{su_rank}", adj_dynkin, y_vars)

            # Standard U(N) has N^2 vectors = SU(N)_adj + 1
            # If we decouple U(1), we remove 1.
            if idx == decouple_u1_idx:
                # Decoupled node: only SU(N) adjoint part remains if su_rank > 0
                pass 
            else:
                vector_char += 1

    # Hypermultiplets (edges):
    for u, v, data in quiver.graph.edges(data=True):
        weight = data.get("weight", 1)
        su_rank_u = quiver.graph.nodes[u]["data"].rank - 1
        su_rank_v = quiver.graph.nodes[v]["data"].rank - 1

        y_u = get_y_vars(u)
        y_v = get_y_vars(v)
        x_u = get_x_var(u)
        x_v = get_x_var(v)

        term1 = 1
        if su_rank_u > 0:
            term1 *= TFRep(f"A{su_rank_u}", get_su_dynkin("fundamental", su_rank_u), y_u)
        if su_rank_v > 0:
            term1 *= TFRep(f"A{su_rank_v}", get_su_dynkin("antifundamental", su_rank_v), y_v)
        term1 *= x_v / x_u

        term2 = 1
        if su_rank_u > 0:
            term2 *= TFRep(f"A{su_rank_u}", get_su_dynkin("antifundamental", su_rank_u), y_u)
        if su_rank_v > 0:
            term2 *= TFRep(f"A{su_rank_v}", get_su_dynkin("fundamental", su_rank_v), y_v)
        term2 *= x_u / x_v

        hyper_char += weight * (term1 + term2)

    # To get coefficients up to t^{order} in the final rescaled result,
    # we need to expand to t^{2*order} initially since t -> t^{1/2}.
    internal_order = 2 * order
    pe_arg = t * hyper_char - (t**2) * vector_char
    all_pe_vars = [t] + list(pe_arg.free_symbols - {t})
    pe_t = PE(pe_arg, all_pe_vars, order=internal_order)

    # 4. Unrefined setup (Flavor fugacities to 1)
    unrefined_subs = {}
    for node_idx, f_vars in flavor_node_vars.items():
        for fv in f_vars: unrefined_subs[fv] = 1
    for node_idx, f_vars in flavor_u1_vars.items():
        for fv in f_vars: unrefined_subs[fv] = 1

    integrand_series = total_haar * pe_t
    integrand_series = integrand_series.subs(unrefined_subs)

    # 5. Integrate over gauge variables
    hs_eval = complex_integration(integrand_series, gauge_integrables)

    # 6. Rescale t -> t^{1/2} and format as list
    # The result hs_eval has powers t^k (original). 
    # Rescaling t -> t^(1/2) makes them t^{k/2} (final).
    # To get coefficent of t_{final}^j, we look at t_{original}^k where k/2 = j => k = 2j.
    # So index j in the final list should have the coefficient of t^{2j}.
    
    if as_list:
        poly = sp.Poly(hs_eval, t)
        coeffs = poly.all_coeffs()[::-1]
        full_coeffs = [0] * (order + 1)
        # We only take every second coefficient from the original series
        for j in range(order + 1):
            k = 2 * j
            if k < len(coeffs):
                full_coeffs[j] = int(coeffs[k])
        return full_coeffs

    t_new = sp.Symbol("t")
    res_expr = hs_eval.subs(t, t_new**sp.Rational(1, 2))
    return res_expr
