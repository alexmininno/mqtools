import sys
import os
import time
import psutil
import numpy as np
import sympy as sp
import argparse
import multiprocessing as mp
from mqtools.quiver import Quiver, QuiverNode
from mqtools.hilbert_series.utils.numba_poly import NumbaLaurentPoly
from mqtools.hilbert_series.algebra.lieart import TFRep
from mqtools.hilbert_series.algebra.group_theory import haar_measure

# --- Memory Monitor ---

def memory_fail_safe(limit_gb=8):
    """Checks the current RSS and exits if it exceeds the limit."""
    process = psutil.Process(os.getpid())
    current_mem_gb = process.memory_info().rss / (1024 ** 3)
    if current_mem_gb > limit_gb:
        print(f"\n[CRITICAL] Memory usage ({current_mem_gb:.2f} GB) exceeded limit ({limit_gb} GB). Terminating.")
        os._exit(1)

# --- Optimized HB HS logic ---

def get_su_dynkin(rep_type, rank):
    if rank == 0: return []
    dynkin = [0] * rank
    if rep_type == "fundamental": dynkin[0] = 1
    elif rep_type == "antifundamental": dynkin[-1] = 1
    elif rep_type == "adjoint":
        if rank == 1: dynkin[0] = 2
        else: dynkin[0] = 1; dynkin[-1] = 1
    return dynkin

def compute_higgs_numba(quiver, order=10, mem_limit=8, gauge_groups=None):
    t = sp.Symbol("t")
    sorted_indices = sorted(quiver.graph.nodes())
    
    # Identify variables
    gauge_node_indices = [i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor]
    flavor_node_indices = [i for i in sorted_indices if quiver.graph.nodes[i]["data"].is_flavor]
    
    if gauge_groups is None:
        gauge_groups = {i: "U" for i in gauge_node_indices}
    elif isinstance(gauge_groups, str):
        gauge_groups = {i: gauge_groups for i in gauge_node_indices}

    # SU(2) flavor enhancement detection
    is_enhanced_flavor = {}
    for idx in flavor_node_indices:
        neighbors = list(quiver.graph.neighbors(idx))
        gauge_neighbors = [n for n in neighbors if not quiver.graph.nodes[n]["data"].is_flavor]
        # Enhancement occurs if attached ONLY to SU(2) gauge nodes
        if gauge_neighbors and all(quiver.graph.nodes[n]["data"].rank == 2 and gauge_groups.get(n) == "SU" for n in gauge_neighbors):
            is_enhanced_flavor[idx] = True
        else:
            is_enhanced_flavor[idx] = False

    # 1. Setup Variables
    start_setup = time.time()
    gauge_vars = []
    flavor_vars = []
    node_to_vars = {}
    
    for idx in sorted_indices:
        data = quiver.graph.nodes[idx]["data"]
        rank = data.rank
        is_enhanced = is_enhanced_flavor.get(idx, False)
        
        # SU part
        if rank > 1:
            if is_enhanced:
                # D_rank for SO(2*rank)
                su_vars = [sp.Symbol(f"yf{idx}_{i+1}") for i in range(rank)]
                flavor_vars.extend(su_vars)
            else:
                prefix = "yf" if data.is_flavor else "y"
                su_vars = [sp.Symbol(f"{prefix}{idx}_{i+1}") for i in range(rank - 1)]
                if data.is_flavor: flavor_vars.extend(su_vars)
                else: gauge_vars.extend(su_vars)
        else:
            su_vars = []
            
        # U(1) part
        u1_var = 1
        if not is_enhanced:
            if not data.is_flavor and gauge_groups.get(idx) == "SU":
                u1_var = 1
            else:
                u1_var = sp.Symbol(f"xf{idx}") if data.is_flavor else sp.Symbol(f"x{idx}")
                if data.is_flavor: flavor_vars.append(u1_var)
                else: gauge_vars.append(u1_var)
        
        node_to_vars[idx] = (su_vars, u1_var)

    all_vars = gauge_vars + flavor_vars
    var_to_idx = {v: i for i, v in enumerate(all_vars)}
    
    print(f"Total variables: {len(all_vars)} ({len(gauge_vars)} gauge, {len(flavor_vars)} flavor)")
    memory_fail_safe(mem_limit)
    
    # 2. Characters and Haar
    print("Computing characters...")
    start_chars = time.time()
    hypers_expr = 0
    edges = list(quiver.graph.edges(data=True))
    for u, v, data in edges:
        su_u, x_u = node_to_vars[u]
        su_v, x_v = node_to_vars[v]
        rank_u = quiver.graph.nodes[u]["data"].rank
        rank_v = quiver.graph.nodes[v]["data"].rank
        enh_u = is_enhanced_flavor.get(u, False)
        enh_v = is_enhanced_flavor.get(v, False)
        
        if enh_u and rank_v == 2 and gauge_groups.get(v) == "SU":
            # SO(2*rank_u) * SU(2)
            char_f = TFRep(f"D{rank_u}", [1] + [0]*(rank_u-1), su_u)
            char_g = TFRep("A1", [1], su_v)
            hypers_expr += char_f * char_g
        elif enh_v and rank_u == 2 and gauge_groups.get(u) == "SU":
            char_f = TFRep(f"D{rank_v}", [1] + [0]*(rank_v-1), su_v)
            char_g = TFRep("A1", [1], su_u)
            hypers_expr += char_f * char_g
        else:
            # Standard bifundamental
            term1 = (x_v / x_u)
            if rank_u > 1: term1 *= TFRep(f"A{rank_u-1}", get_su_dynkin("fundamental", rank_u-1), su_u)
            if rank_v > 1: term1 *= TFRep(f"A{rank_v-1}", get_su_dynkin("antifundamental", rank_v-1), su_v)
            
            term2 = (x_u / x_v)
            if rank_u > 1: term2 *= TFRep(f"A{rank_u-1}", get_su_dynkin("antifundamental", rank_u-1), su_u)
            if rank_v > 1: term2 *= TFRep(f"A{rank_v-1}", get_su_dynkin("fundamental", rank_v-1), su_v)
            
            hypers_expr += term1 + term2

    vectors_expr = 0
    for idx in gauge_node_indices:
        su_vars, x_var = node_to_vars[idx]
        rank = quiver.graph.nodes[idx]["data"].rank
        if rank > 1:
            vectors_expr += TFRep(f"A{rank-1}", get_su_dynkin("adjoint", rank-1), su_vars)
        if gauge_groups.get(idx) == "U":
            vectors_expr += 1 # U(1) part
    
    # Haar measure
    haar_expr = 1
    for idx in gauge_node_indices:
        rank = quiver.graph.nodes[idx]["data"].rank
        if rank > 1:
            h, _ = haar_measure("SU", rank, vars_prefix=f"y{idx}")
            haar_expr *= h
            
    # Remove overall U(1) if necessary
    has_flavor = len(flavor_node_indices) > 0
    if not has_flavor and gauge_vars:
        # Finding a U(1) variable to decouple
        x_decouple = None
        for v in gauge_vars:
            if v.name.startswith("x"):
                x_decouple = v
                break
        if x_decouple:
            hypers_expr = hypers_expr.subs(x_decouple, 1)
            vectors_expr = vectors_expr.subs(x_decouple, 1)
            haar_expr = haar_expr.subs(x_decouple, 1)
            gauge_vars.remove(x_decouple)
            all_vars.remove(x_decouple)
    print(f"Characters computed in {time.time() - start_chars:.2f}s")

    print("Converting to Numba polynomials...")
    start_conv = time.time()
    p_hypers = NumbaLaurentPoly.from_sympy(hypers_expr, all_vars)
    p_vectors = NumbaLaurentPoly.from_sympy(vectors_expr, all_vars)
    p_haar = NumbaLaurentPoly.from_sympy(haar_expr, all_vars)
    print(f"Converted to Numba in {time.time() - start_conv:.2f}s")
    
    memory_fail_safe(mem_limit)
    
    # 3. PE Expansion
    print("PE Expansion...")
    start_pe = time.time()
    f_list = [None] * (2*order + 1)
    f_list[1] = p_hypers
    f_list[2] = p_vectors * (-1)
    
    L_list = [None] * (2*order + 1)
    for m in range(1, 2*order + 1):
        res_m = None
        for k in range(1, m + 1):
            if m % k == 0:
                idx = m // k
                if idx < len(f_list) and f_list[idx] is not None:
                    term = f_list[idx].subst_vars_k(k) * (1.0 / k)
                    if res_m is None: res_m = term
                    else: res_m += term
        L_list[m] = res_m
        
    A_list = [None] * (2*order + 1)
    A_list[0] = NumbaLaurentPoly.from_dict({tuple([0]*len(all_vars)): 1.0}, all_vars)
    
    for n in range(1, 2*order + 1):
        sum_n = None
        for k in range(1, n + 1):
            if L_list[k] is not None and A_list[n-k] is not None:
                term = L_list[k] * A_list[n-k] * k
                if sum_n is None: sum_n = term
                else: sum_n += term
        if sum_n is not None:
            A_list[n] = sum_n * (1.0 / n)
        memory_fail_safe(mem_limit)
    print(f"PE Expansion completed in {time.time() - start_pe:.2f}s")
    
    # 4. Integration
    print("Integrating gauge nodes...")
    start_int = time.time()
    res_orders = []
    for n in range(0, 2*order + 1, 2):
        if A_list[n] is not None:
            prod = A_list[n] * p_haar
            res_poly = prod.partial_constant_term(gauge_vars)
            res_orders.append(res_poly)
        else:
            res_orders.append(None)
    print(f"Integration completed in {time.time() - start_int:.2f}s")
            
    return res_orders

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mem-limit", type=int, default=8)
    parser.add_argument("--order", type=int, default=10)
    args = parser.parse_args()

    # --- EXECUTION ---
    
    # Case 2: U(1) - SU(2) - [3]
    q2 = Quiver(
        [QuiverNode(rank=1), QuiverNode(rank=2), QuiverNode(rank=3, is_flavor=True)],
        [(0,1,1), (1,2,1)]
    )
    
    # Case 3: SU(3) with 6 flavors (Simple test for SU(N) and flavor scaling)
    q3 = Quiver(
        [QuiverNode(rank=3), QuiverNode(rank=6, is_flavor=True)],
        [(0,1,1)]
    )
    
    cases = [
        ("Case 2", q2, {0: "U", 1: "SU"}),
        ("Case 3", q3, {0: "SU"})
    ]
    
    for name, q, gg in cases:
        print(f"\n{'='*20}\nComputing {name} HB HS (Order {args.order}, Mem Limit {args.mem_limit}GB)\n{'='*20}")
        try:
            results = compute_higgs_numba(q, order=args.order, mem_limit=args.mem_limit, gauge_groups=gg)
            
            for i, poly in enumerate(results):
                t_deg = 2*i
                print(f"Order t^{t_deg}:")
                if poly is None or len(poly.vals) == 0:
                    print("  0")
                else:
                    n_terms = len(poly.vals)
                    print(f"  [Terms: {n_terms}]")
                    if n_terms < 50:
                        expr = poly.to_sympy()
                        print(f"  {sp.expand(expr)}")
                    else:
                        # For large polynomials, just show the constant term if it exists
                        # or a few terms.
                        print(f"  (Polynomial too large to display, constant term: {poly.get_constant_term()})")
        except Exception as e:
            print(f"Error computing {name}: {e}")
            import traceback
            traceback.print_exc()
