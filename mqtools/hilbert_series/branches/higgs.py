import sympy as sp
import multiprocessing as mp
from functools import partial
from ..algebra.group_theory import haar_measure, complex_integration_fast
from ..algebra.lieart import TFRep
from ..utils.plethystics import PE_fast
from ..utils.laurent import FastLaurentPolynomial

def get_su_dynkin(rep_type, rank):
    """
    Returns the Dynkin labels for SU(N) (A_{N-1}) representations.
    Matches higgs.py.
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

def _integration_worker(args):
    pe_n, total_haar, integrate_indices, integrate_vars = args
    from ..utils.laurent import fast_constant_term_product, fast_partial_constant_term_product
    
    if pe_n is None:
        return 0
        
    full_integrate = (len(integrate_indices) == len(total_haar.vars))
    
    if full_integrate:
        val = fast_constant_term_product(total_haar, pe_n)
        if hasattr(val, 'free_symbols'):
            lingering = [s for s in val.free_symbols if s in integrate_vars]
            if lingering:
                for s in lingering:
                    val = sp.expand(val).coeff(s, 0)
        return val
    else:
        return fast_partial_constant_term_product(total_haar, pe_n, integrate_indices)

def hilbert_series_higgs(quiver, order=10, as_list=True, force_decouple_idx=None, refined=False, half_hyper_fugacity=None, gauge_groups=None, n_jobs=1, verbose=True):
    r"""
    Optimized Higgs Branch Hilbert Series computation using FastLaurentPolynomial.
    
    NOTE: In the future, quiver.py will admit attributes for the nodes that precise 
    the gauge group for each node, and the edges also will have attribute that will 
    precise if the representation is fundamental, antifundamental, adjoint or even 
    the dynkin label, so that there won't be need to give the input in 
    higgs_branch_hilbert_series but it will read it from the quiver. 
    For the moment we leave it as extra input in this function.
    
    gauge_groups: dict {node_idx: "SU" or "U"} or single string "SU" or "U".
                  Default is "U" for all gauge nodes.
    """
    t = sp.Symbol("t")
    
    # Handle multiple edge fugacities
    # If half_hyper_fugacity is a list/tuple, we use a_i for each edge.
    # If it is a single symbol, we use it for ALL edges.
    edge_fugacities = {}
    edges = list(quiver.graph.edges(data=True))
    
    if isinstance(half_hyper_fugacity, (list, tuple)):
        for i, e in enumerate(edges):
            if i < len(half_hyper_fugacity):
                edge_fugacities[i] = half_hyper_fugacity[i]
            else:
                edge_fugacities[i] = 1 # fallback
    elif half_hyper_fugacity is not None:
        for i in range(len(edges)):
            edge_fugacities[i] = half_hyper_fugacity
    else:
        for i in range(len(edges)):
            edge_fugacities[i] = 1

    sorted_indices = sorted(quiver.graph.nodes())
    has_flavor = any(
        quiver.graph.nodes[i]["data"].is_flavor
        and quiver.graph.nodes[i]["data"].rank > 0
        for i in sorted_indices
    )
    
    decouple_u1_idx = force_decouple_idx
    if decouple_u1_idx is None and not has_flavor:
        for idx in sorted_indices:
            if not quiver.graph.nodes[idx]["data"].is_flavor:
                decouple_u1_idx = idx
                break
    
    gauge_node_indices = [i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor]
    
    # Handle gauge group types
    if gauge_groups is None:
        gauge_groups = {i: "U" for i in gauge_node_indices}
    elif isinstance(gauge_groups, str):
        gauge_groups = {i: gauge_groups for i in gauge_node_indices}
    
    # Detect flavor nodes attached to SU(2) gauge nodes for $SO(2N_f)$ enhancement
    is_enhanced_flavor = {}
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx]["data"]
        is_enhanced = False
        if node_data.is_flavor:
            neighbors = list(quiver.graph.neighbors(idx))
            gauge_neighbors = [n for n in neighbors if not quiver.graph.nodes[n]["data"].is_flavor]
            # Enhancement occurs if attached to SU(2) gauge nodes. 
            # We check rank==2 for the gauge neighbor.
            if gauge_neighbors and all(quiver.graph.nodes[n]["data"].rank == 2 for n in gauge_neighbors):
                is_enhanced = True
        is_enhanced_flavor[idx] = is_enhanced

    all_gauge_vars = []
    # node_to_vars: idx -> (su_vars, u1_var)
    node_to_su_vars = {}
    node_to_u1_var = {}
    
    # 1. Setup Variables
    if verbose: print("Setup variables...")
    for idx in sorted_indices:
        node_data = quiver.graph.nodes[idx].get("data")
        if node_data is None: 
            # Fallback for core core object if 'data' is missing
            try: node_data = quiver.graph.nodes[idx]
            except: pass
        rank = node_data.rank
        is_flavor = node_data.is_flavor
        
        # SU(N) part or SO(2N) part
        if is_enhanced_flavor.get(idx, False):
            # Enhanced flavor SO(2*rank) -> D_{rank}
            # Dn rank is equal to rank for SO(2*rank)
            y_vars = [sp.Symbol(f"yf{idx}_{i+1}") for i in range(rank)]
            node_to_su_vars[idx] = y_vars
            u1_var = 1 # No U(1) part for SO(2N)
        else:
            su_rank = rank - 1
            if su_rank > 0:
                if not is_flavor:
                    y_vars = [sp.Symbol(f"y{idx}_{i+1}") for i in range(su_rank)]
                    node_to_su_vars[idx] = y_vars
                    all_gauge_vars.extend(y_vars)
                else:
                    y_vars = [sp.Symbol(f"yf{idx}_{i+1}") for i in range(su_rank)]
                    node_to_su_vars[idx] = y_vars
            else:
                node_to_su_vars[idx] = []
                
            # U(1) part
            if idx == decouple_u1_idx:
                u1_var = sp.Symbol(f"x_decoupled_{idx}")
            elif not is_flavor and gauge_groups.get(idx, "U") == "SU":
                u1_var = sp.Symbol(f"x_su_{idx}") # Fixed to 1 later
            else:
                u1_var = sp.Symbol(f"x{idx}")
                if not is_flavor:
                    all_gauge_vars.append(u1_var)
        
        node_to_u1_var[idx] = u1_var

    # all_poly_vars: variables that are tracked in the FastLaurentPolynomial
    all_poly_vars = list(all_gauge_vars)
    
    decouple_subs = {}
    if decouple_u1_idx is not None:
        decouple_subs[sp.Symbol(f"x_decoupled_{decouple_u1_idx}")] = 1
    for idx in gauge_node_indices:
        if gauge_groups.get(idx, "U") == "SU":
            decouple_subs[sp.Symbol(f"x_su_{idx}")] = 1
    
    unrefined_subs = {}
    if not refined:
        for idx in sorted_indices:
            if quiver.graph.nodes[idx]["data"].is_flavor:
                for v in node_to_su_vars[idx]:
                    unrefined_subs[v] = 1
                unrefined_subs[node_to_u1_var[idx]] = 1
        for a_fug in edge_fugacities.values():
            if hasattr(a_fug, 'free_symbols'):
                unrefined_subs[a_fug] = 1
    else:
        # If refined, we add flavor and edge fugacities to all_poly_vars
        for idx in sorted_indices:
            if quiver.graph.nodes[idx]["data"].is_flavor:
                for v in node_to_su_vars[idx]:
                    if v not in all_poly_vars: all_poly_vars.append(v)
                v_u1 = node_to_u1_var[idx]
                if v_u1 not in all_poly_vars: all_poly_vars.append(v_u1)
        for a_fug in edge_fugacities.values():
            if hasattr(a_fug, 'free_symbols') and a_fug not in all_poly_vars:
                all_poly_vars.append(a_fug)

    # 2. Compute Haar measure
    if verbose: print(f"Computing Haar measure for {len(gauge_node_indices)} nodes...")
    full_haar = FastLaurentPolynomial({tuple([0]*len(all_poly_vars)): 1}, all_poly_vars)
    for idx in gauge_node_indices:
        rank = quiver.graph.nodes[idx]["data"].rank
        if rank > 1:
            h_expr, _ = haar_measure("SU", rank, vars_prefix=f"y{idx}")
            if h_expr != 1:
                h_final = sp.expand(h_expr).subs(decouple_subs).subs(unrefined_subs)
                h_fast = FastLaurentPolynomial.from_sympy(sp.expand(h_final), all_poly_vars)
                full_haar = full_haar * h_fast

    # 3. Compute characters
    if verbose: print(f"Computing characters (Edges: {len(edges)}, Refined: {refined})...")
    hypers_poly = FastLaurentPolynomial({}, all_poly_vars)
    for i, (u, v, data) in enumerate(edges):
        weight = data.get("weight", 1)
        
        # Enhanced flavor check
        enh_u = is_enhanced_flavor.get(u, False)
        enh_v = is_enhanced_flavor.get(v, False)
        
        y_u = node_to_su_vars[u]
        y_v = node_to_su_vars[v]
        x_u = node_to_u1_var[u]
        x_v = node_to_u1_var[v]
        
        # Check if neighbor node is SU(2) gauge
        node_u_rank = quiver.graph.nodes[u]["data"].rank
        node_v_rank = quiver.graph.nodes[v]["data"].rank

        if enh_u and node_v_rank == 2 and not quiver.graph.nodes[v]["data"].is_flavor:
            # Enhanced flavor node u attached to SU(2) gauge node v
            char_f = TFRep(f"D{node_u_rank}", [1] + [0]*(node_u_rank-1), y_u)
            char_g = TFRep("A1", [1], y_v)
            combined = char_g * char_f
            # Omit edge fugacities a_i as per user preference for SU(2) enhancement
        elif enh_v and node_u_rank == 2 and not quiver.graph.nodes[u]["data"].is_flavor:
            # Enhanced flavor node v attached to SU(2) gauge node u
            char_f = TFRep(f"D{node_v_rank}", [1] + [0]*(node_v_rank-1), y_v)
            char_g = TFRep("A1", [1], y_u)
            combined = char_g * char_f
        else:
            su_rank_u = node_u_rank - 1
            su_rank_v = node_v_rank - 1
            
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
            
            # Add edge-specific fugacity a_i
            a_i = edge_fugacities[i]
            combined = a_i * term1 + (1/a_i) * term2
            
        char_expanded = sp.expand(combined * weight).subs(decouple_subs).subs(unrefined_subs)
        hypers_poly += FastLaurentPolynomial.from_sympy(sp.expand(char_expanded), all_poly_vars)

    vectors_poly = FastLaurentPolynomial({}, all_poly_vars)
    for idx in gauge_node_indices:
        rank = quiver.graph.nodes[idx]["data"].rank
        su_rank = rank - 1
        
        if su_rank > 0:
            y_vars = node_to_su_vars[idx]
            adj_dynkin = get_su_dynkin("adjoint", su_rank)
            adj_char = TFRep(f"A{su_rank}", adj_dynkin, y_vars)
            adj_exp = sp.expand(adj_char).subs(decouple_subs).subs(unrefined_subs)
            vectors_poly += FastLaurentPolynomial.from_sympy(sp.expand(adj_exp), all_poly_vars)
            
        if idx != decouple_u1_idx and gauge_groups.get(idx, "U") != "SU":
            # We gauge the U(1) factor as well (except for the decoupled one or SU nodes).
            # This contributes chi_Adj(U(1)) = 1 to vectors_poly.
            vectors_poly += 1

    # 4. Integrate
    internal_order = 2 * order
    if verbose: print(f"Integrating (Order: {order}, Rescale Order: {internal_order})...")
    f_list = [None] * (internal_order + 1)
    f_list[1] = hypers_poly
    f_list[2] = vectors_poly * (-1)
    
    if verbose: print("PE expansion...")
    A_list = PE_fast(f_list, order=internal_order)
    
    # Get indices of variables to integrate over
    integrate_indices = [full_haar.var_map[v] for v in all_gauge_vars if v in full_haar.var_map]

    if n_jobs > 1:
        if verbose: print(f"Multiprocessing integration (n_jobs={n_jobs})...")
        pool_args = [(A_list[i], full_haar, integrate_indices, all_gauge_vars) for i in range(len(A_list))]
        with mp.Pool(n_jobs) as pool:
            raw_coeffs = pool.map(_integration_worker, pool_args)
    else:
        if verbose: print("Single-process integration...")
        raw_coeffs = complex_integration_fast(full_haar, A_list, integrate_vars=all_gauge_vars)
    
    if verbose: print("Formatting results...")
    
    if refined:
        # Return the integrated result at each order as a polynomial
        res_polys = []
        for j in range(order + 1):
            idx = 2 * j
            if idx < len(raw_coeffs):
                res_polys.append(raw_coeffs[idx])
            else:
                res_polys.append(0)
        return res_polys

    # 5. Format results (unrefined list)
    res_list = []
    for j in range(order + 1):
        idx = 2 * j
        if idx < len(raw_coeffs):
            val = raw_coeffs[idx]
            if hasattr(val, "simplify"):
                val = val.simplify()
            try:
                res_list.append(int(val))
            except (TypeError, ValueError):
                try:
                    res_list.append(int(float(val)))
                except (TypeError, ValueError):
                    res_list.append(val)
        else:
            res_list.append(0)
            
    return res_list
