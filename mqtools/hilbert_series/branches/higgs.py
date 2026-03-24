import time
import os
import psutil
import numpy as np
import sympy as sp
from mqtools.hilbert_series.utils.plethystics import PolySeries
from mqtools.hilbert_series.algebra.lieart import TFRep
from mqtools.hilbert_series.algebra.group_theory import haar_measure

def memory_fail_safe(limit_gb=8):
    """Checks the current RSS and exits if it exceeds the limit."""
    process = psutil.Process(os.getpid())
    current_mem_gb = process.memory_info().rss / (1024 ** 3)
    if current_mem_gb > limit_gb:
        print(f"\n[CRITICAL] Memory usage ({current_mem_gb:.2f} GB) exceeded limit ({limit_gb} GB). Terminating.")
        os._exit(1)

def get_su_dynkin(rep_type, rank):
    if rank == 0: return []
    dynkin = [0] * rank
    if rep_type == "fundamental": dynkin[0] = 1
    elif rep_type == "antifundamental": dynkin[-1] = 1
    elif rep_type == "adjoint":
        if rank == 1: dynkin[0] = 2
        else: dynkin[0] = 1; dynkin[-1] = 1
    return dynkin

class ResPoly:
    def __init__(self, data_dict, actual_vars):
        self.data_dict = data_dict
        self.actual_vars = actual_vars
        self.vals = list(data_dict.values())
        
    def get_constant_term(self):
        if not self.actual_vars:
            return sum(self.data_dict.values())
        zero_key = tuple([0] * len(self.actual_vars))
        return self.data_dict.get(zero_key, 0.0)
        
    def to_sympy(self):
        expr = 0
        for k, v in self.data_dict.items():
            term = v
            if isinstance(term, complex) and abs(term.imag) < 1e-10:
                term = term.real
                if abs(term - round(term)) < 1e-10:
                    term = int(round(term))
            for i, var in enumerate(self.actual_vars):
                if k[i] != 0:
                    term *= (var**int(k[i]))
            expr += term
        return expr

def hilbert_series_higgs(quiver, order=10, mem_limit=8, gauge_groups=None, refined=True, as_list=False, verbose=False):
    """
    High-performance Higgs Branch Hilbert Series computation using Dynamic Programming (Variable Elimination).
    """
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
        if gauge_neighbors and all(quiver.graph.nodes[n]["data"].rank == 2 and gauge_groups.get(n) == "SU" for n in gauge_neighbors):
            is_enhanced_flavor[idx] = True
        else:
            is_enhanced_flavor[idx] = False

    # 1. Setup Variables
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
        if not is_enhanced:
            if not data.is_flavor and gauge_groups.get(idx) == "SU":
                u1_var = sp.Integer(1)
            else:
                u1_var = sp.Symbol(f"xf{idx}") if data.is_flavor else sp.Symbol(f"x{idx}")
                if data.is_flavor: flavor_vars.append(u1_var)
                else: gauge_vars.append(u1_var)
        else:
            u1_var = sp.Integer(1)
        
        node_to_vars[idx] = (su_vars, u1_var)

    # U(1) decoupling early
    x_decouple = None
    has_flavor = len(flavor_node_indices) > 0
    if not has_flavor and gauge_vars:
        for v in gauge_vars:
            if v.name.startswith("x"):
                x_decouple = v
                break
        if x_decouple:
            gauge_vars.remove(x_decouple)
            
    all_vars = gauge_vars + flavor_vars
    actual_vars = list(gauge_vars)
    if refined:
        actual_vars.extend(flavor_vars)
    
    var_to_idx = {v: i for i, v in enumerate(actual_vars)}
    num_vars = len(actual_vars)

    def prepare_expr(expr):
        if x_decouple:
            expr = expr.subs(x_decouple, 1)
        if not refined and flavor_vars:
            expr = expr.subs({v: 1 for v in flavor_vars})
        return expr

    memory_fail_safe(mem_limit)
    
    # max_terms limit. 1.0 GB is roughly ~2,000,000 minimal items, but polynomial dicts are hefty
    poly_terms_limit = 2000000 
    
    # 2. Local Factors
    factors = []
    
    # Edges (Hypermultiplets)
    edges = list(quiver.graph.edges(data=True))
    for u, v, data_edge in edges:
        su_u, x_u = node_to_vars[u]
        su_v, x_v = node_to_vars[v]
        rank_u = quiver.graph.nodes[u]["data"].rank
        rank_v = quiver.graph.nodes[v]["data"].rank
        enh_u = is_enhanced_flavor.get(u, False)
        enh_v = is_enhanced_flavor.get(v, False)
        
        edge_expr = sp.Integer(0)
        if enh_u and rank_v == 2 and gauge_groups.get(v) == "SU":
            char_f = TFRep(f"D{rank_u}", [1] + [0]*(rank_u-1), su_u)
            char_g = TFRep("A1", [1], su_v)
            edge_expr += char_f * char_g
        elif enh_v and rank_u == 2 and gauge_groups.get(u) == "SU":
            char_f = TFRep(f"D{rank_v}", [1] + [0]*(rank_v-1), su_v)
            char_g = TFRep("A1", [1], su_u)
            edge_expr += char_f * char_g
        else:
            term1 = (x_v / x_u)
            if rank_u > 1: term1 *= TFRep(f"A{rank_u-1}", get_su_dynkin("fundamental", rank_u-1), su_u)
            if rank_v > 1: term1 *= TFRep(f"A{rank_v-1}", get_su_dynkin("antifundamental", rank_v-1), su_v)
            
            term2 = (x_u / x_v)
            if rank_u > 1: term2 *= TFRep(f"A{rank_u-1}", get_su_dynkin("antifundamental", rank_u-1), su_u)
            if rank_v > 1: term2 *= TFRep(f"A{rank_v-1}", get_su_dynkin("fundamental", rank_v-1), su_v)
            
            edge_expr += term1 + term2
            
        edge_expr = prepare_expr(edge_expr)
        if edge_expr != 0:
            f_hyper = PolySeries.from_sympy(edge_expr, actual_vars, t_power=1, num_vars=num_vars, max_order=2*order)
            f_hyper.max_terms = poly_terms_limit
            pe_hyper = PolySeries._plethystic_exp(f_hyper, 2*order, num_vars)
            factors.append(pe_hyper)

    # Nodes (Vector multiplets & Haar)
    for idx in gauge_node_indices:
        su_vars, x_var = node_to_vars[idx]
        rank = quiver.graph.nodes[idx]["data"].rank
        
        vectors_expr = sp.Integer(0)
        if rank > 1:
            vectors_expr += TFRep(f"A{rank-1}", get_su_dynkin("adjoint", rank-1), su_vars)
        if gauge_groups.get(idx) == "U":
            vectors_expr += 1
            
        vectors_expr = prepare_expr(vectors_expr)
        pe_node = PolySeries.from_scalar(1.0, num_vars, max_order=2*order)
        pe_node.max_terms = poly_terms_limit
        if vectors_expr != 0:
            f_vector = PolySeries.from_sympy(-vectors_expr, actual_vars, t_power=2, num_vars=num_vars, max_order=2*order)
            f_vector.max_terms = poly_terms_limit
            pe_vector = PolySeries._plethystic_exp(f_vector, 2*order, num_vars)
            pe_node = pe_node * pe_vector
            
        haar_expr = sp.Integer(1)
        if rank > 1:
            h, _ = haar_measure("SU", rank, vars_prefix=f"y{idx}")
            haar_expr *= h
            
        haar_expr = prepare_expr(haar_expr)
        if haar_expr != 1:
            p_haar = PolySeries.from_sympy(haar_expr, actual_vars, t_power=0, num_vars=num_vars, max_order=2*order)
            pe_node = pe_node * p_haar
            
        factors.append(pe_node)

    memory_fail_safe(mem_limit)

    # 3. Variable Elimination (DP)
    for v in gauge_vars:
        if v not in var_to_idx:
            continue
        v_idx = var_to_idx[v]
        
        active_factors = []
        keep_factors = []
        for f in factors:
            has_var = False
            for c in f.coeffs:
                if any(k[v_idx] != 0 for k in c.keys()):
                    has_var = True
                    break
            if has_var:
                active_factors.append(f)
            else:
                keep_factors.append(f)
                
        if active_factors:
            merged = active_factors[0]
            for f in active_factors[1:]:
                merged = merged * f
            merged = merged.integrate_vars([v_idx])
            keep_factors.append(merged)
            
        factors = keep_factors

    # Final multiplication for any remaining flavored vars
    if factors:
        res = factors[0]
        for f in factors[1:]:
            res = res * f
    else:
        res = PolySeries.from_scalar(1.0, num_vars, 2*order)

    res_orders = []
    for n in range(0, 2*order + 1, 2):
        if n <= res.max_order and res.coeffs[n]:
            res_orders.append(ResPoly(res.coeffs[n], actual_vars))
        else:
            res_orders.append(None)
            
    if as_list:
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not refined:
                val = p.get_constant_term()
                out_list.append(int(round(val.real)) if isinstance(val, complex) else int(round(val)))
            else:
                out_list.append(sp.expand(p.to_sympy()))
        return out_list
        
    t_sym = sp.Symbol("t")
    res_expr = sp.Integer(0)
    for i, p in enumerate(res_orders):
        if not p:
            continue
        if not refined:
            val = p.get_constant_term()
            coeff = int(round(val.real)) if isinstance(val, complex) else int(round(val))
            res_expr += coeff * (t_sym**i)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**i)
            
    return res_expr
