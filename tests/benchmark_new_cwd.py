import time
import sympy as sp
import os
import sys

# Ensure the parent directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode
import coulomb_withdictionaries as cwd
import tested_faster_coulomb as tfc

def define_quiver():
    # Ranks: [1, 1, 2, 1, 2, 2]
    nodes = [
        QuiverNode(rank=1), # 0
        QuiverNode(rank=1), # 1
        QuiverNode(rank=2), # 2
        QuiverNode(rank=1), # 3
        QuiverNode(rank=2), # 4
        QuiverNode(rank=2), # 5
    ]
    edges = [
        (0, 5),
        (1, 3), (1, 4),
        (2, 3), (2, 4), (2, 5),
        (3, 5),
        (4, 5)
    ]
    return Quiver(nodes, edges)

def run_test(name, q, order, max_flux):
    t = sp.Symbol("t")
    print(f"\n--- Testing {name} (Order {order}, Max Flux {max_flux}) ---")
    
    # CWD Method (Dictionary + 2x Dimension scaling)
    print(f"Running CWD (coulomb_withdictionaries.py)...")
    start = time.time()
    res_cwd = cwd.hilbert_series_coulomb(q, max_flux=max_flux, t=t, gauge_fix=True, order=order)
    res_cwd_expr = sp.series(res_cwd, t, 0, order + 1).removeO()
    end = time.time()
    t_cwd = end - start
    print(f"CWD Time: {t_cwd:.4f}s")
    print(f"CWD Result: {res_cwd_expr}")

    # TFC Method (Fixed Recursive Summation + SymPy series)
    print(f"Running TFC (fixed tested_faster_coulomb.py)...")
    start = time.time()
    res_tfc = tfc.new_hs_coulomb(q, max_flux=max_flux, t=t, gauge_fix=True, order=order)
    res_tfc_expr = sp.series(res_tfc, t, 0, order + 1).removeO()
    end = time.time()
    t_tfc = end - start
    print(f"TFC Time: {t_tfc:.4f}s")
    print(f"TFC Result: {res_tfc_expr}")
    
    match = (res_cwd_expr == res_tfc_expr)
    print(f"Match: {match}")
    return t_cwd, t_tfc, match

def main():
    max_flux = 2
    order = 2
    
    print("Benchmarking Fixed TFC vs CWD")
    
    # Test: Specific Quiver [1,1,2,1,2,2]
    t_cwd, t_tfc, m = run_test("Specific [1,1,2,1,2,2]", define_quiver(), order, max_flux)
    
    print("\n\n=== Final Summary ===")
    print(f"{'Quiver':<25} | {'CWD Time':<10} | {'TFC Time':<10} | {'Match'}")
    print("-" * 65)
    print(f"{'Specific [1,1,2,1,2,2]':<25} | {t_cwd:<10.4f} | {t_tfc:<10.4f} | {m}")

if __name__ == "__main__":
    main()
