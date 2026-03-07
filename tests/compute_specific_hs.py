import time
import sympy as sp
import os
import sys
from collections import Counter, defaultdict

# Ensure the parent directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode

def prefactor_dict(m_vec, order_2x):
    """Returns a dict {2*exponent: coeff}."""
    counts = Counter(m_vec).values()
    res = {0: 1}
    for count in counts:
        for j in range(1, count + 1):
            new_res = defaultdict(int)
            # 1/(1-t^j) = 1 + t^j + t^2j ...
            # in 2*exp terms: increments are 2*j
            j2 = 2 * j
            for exp2, coeff in res.items():
                k = 0
                while exp2 + k * j2 <= order_2x:
                    new_res[exp2 + k * j2] += coeff
                    k += 1
            res = dict(new_res)
    return res

def add_series(s1, s2):
    res = defaultdict(int, s1)
    for e2, c2 in s2.items():
        res[e2] += c2
    return dict(res)

def multiply_series(s1, s2, order_2x):
    res = defaultdict(int)
    for e1, c1 in s1.items():
        if e1 > order_2x: continue
        for e2, c2 in s2.items():
            e = e1 + e2
            if e <= order_2x:
                res[e] += c1 * c2
    return dict(res)

def mixing_2x(m1, m2):
    """Returns 2 * mixing dimension (always integer)."""
    return sum(abs(a - b) for a in m1 for b in m2)

def compute():
    t = sp.Symbol("t")
    order = 15
    order_2x = 2 * order
    max_flux = 15
    
    print(f"Computing HS for Quiver [1,1,1,1,1,2] up to order {order}, max_flux {max_flux}")
    
    import itertools
    u1_fluxes = [(m,) for m in range(max_flux, -max_flux - 1, -1)]
    u2_fluxes = [m for m in itertools.combinations_with_replacement(range(max_flux, -max_flux - 1, -1), 2)]
    u2_fluxes_fixed = [m for m in u2_fluxes if m[-1] == 0]

    print(f"Generating local caches...")
    # dim_local = 1/2 * flavor_sum - vector_sum
    # Here only node 5 (U(2)) has vector_sum = |m1 - m2|.
    # u1 nodes: local_dim = 0.
    u1_cache = {m: prefactor_dict(m, order_2x) for m in u1_fluxes}
    
    u2_cache = {}
    for m in u2_fluxes_fixed:
        dim_local_2x = -2 * abs(m[0] - m[1])
        p_dict = prefactor_dict(m, order_2x)
        u2_cache[m] = {e + dim_local_2x: c for e, c in p_dict.items() if e + dim_local_2x <= order_2x}

    print("Computing Part 23 (triangle 2-3-5)...")
    part23 = {}
    for m5 in u2_fluxes_fixed:
        res = defaultdict(int)
        for m2 in u1_fluxes:
            s2 = u1_cache[m2]
            dm25_2x = mixing_2x(m2, m5)
            if dm25_2x > order_2x: continue
            for m3 in u1_fluxes:
                s3 = u1_cache[m3]
                total_dim_2x = dm25_2x + mixing_2x(m3, m5) + mixing_2x(m2, m3)
                if total_dim_2x > order_2x: continue
                
                s_prod = multiply_series(s2, s3, order_2x - total_dim_2x)
                for exp, coeff in s_prod.items():
                    res[exp + total_dim_2x] += coeff
        part23[m5] = dict(res)

    print("Computing Part 014 (square 0-4-1-5)...")
    part014 = {}
    for m5 in u2_fluxes_fixed:
        res = defaultdict(int)
        for m4 in u1_fluxes:
            s4 = u1_cache[m4]
            def get_leg_sum(m_nbr5, m_nbr4):
                leg_sum = defaultdict(int)
                for ml in u1_fluxes:
                    sl = u1_cache[ml]
                    dl2 = mixing_2x(ml, m_nbr5) + mixing_2x(ml, m_nbr4)
                    if dl2 <= order_2x:
                        for exp, coeff in sl.items():
                            if exp + dl2 <= order_2x:
                                leg_sum[exp + dl2] += coeff
                return dict(leg_sum)

            sum_0 = get_leg_sum(m5, m4)
            sum_1 = sum_0 # identical
            s_legs = multiply_series(sum_0, sum_1, order_2x)
            s_total = multiply_series(s4, s_legs, order_2x)
            for exp, coeff in s_total.items():
                res[exp] += coeff
        part014[m5] = dict(res)

    print("Final Assembly...")
    final_res = defaultdict(int)
    for m5 in u2_fluxes_fixed:
        s5 = u2_cache[m5]
        s_parts = multiply_series(part23[m5], part014[m5], order_2x)
        s_total = multiply_series(s5, s_parts, order_2x)
        for exp, coeff in s_total.items():
            final_res[exp] += coeff

    # Gauge fix multiplier (1-t) = (1 - x^2)
    fix_res = defaultdict(int)
    for exp, coeff in final_res.items():
        fix_res[exp] += coeff
        fix_res[exp + 2] -= coeff
    
    final_series = sorted([(exp, coeff) for exp, coeff in fix_res.items() if exp <= order_2x])
    
    print("\n--- Result (powers of t) ---")
    # Mapping 2*exp to t^(exp/2)
    expr = sp.Integer(0)
    for e2, c in final_series:
        if c == 0: continue
        power = sp.Rational(e2, 2)
        expr += c * (t**power)
    print(expr)

if __name__ == "__main__":
    compute()
