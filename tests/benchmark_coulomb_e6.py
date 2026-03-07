import time
import sympy as sp
import os
import sys

# Ensure the parent directory is in the path so we can import mqtools and the test files
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb as original_hs
import coulomb_withdictionaries as cwd

def benchmark():
    t = sp.Symbol("t")
    max_flux = 1
    
    # Define Affine E6
    nodes = [
        QuiverNode(rank=3), # 0: Center
        QuiverNode(rank=2), # 1: Leg1-inner
        QuiverNode(rank=1), # 2: Leg1-outer
        QuiverNode(rank=2), # 3: Leg2-inner
        QuiverNode(rank=1), # 4: Leg2-outer
        QuiverNode(rank=2), # 5: Leg3-inner
        QuiverNode(rank=1), # 6: Leg3-outer
    ]
    edges = [
        (0, 1), (1, 2),
        (0, 3), (3, 4),
        (0, 5), (5, 6)
    ]
    q = Quiver(nodes, edges)

    print(f"--- Affine E6 Coulomb Branch HS Benchmark ---")
    print(f"Using max_flux = {max_flux}")

    # 1. General Variable Elimination (order=8)
    print("\n[1] Running General Variable Elimination (coulomb_withdictionaries.py) up to order 8...")
    order_cwd = 8
    start = time.time()
    hs_cwd = cwd.new_hs_coulomb(q, max_flux=max_flux, t=t, gauge_fix=True, order=order_cwd)
    end = time.time()
    t_cwd = end - start
    print(f"CWD (order 8) Time: {t_cwd:.4f}s")
    print(f"Result (order 8): {hs_cwd}")

    # 2. Original Summation (order=3)
    print("\n[2] Running Original Summation (hilbert_series_coulomb) up to order 3...")
    order_orig = 3
    start = time.time()
    hs_orig_expr = original_hs(q, max_flux=max_flux, t=t, gauge_fix=True)
    hs_orig = sp.series(hs_orig_expr, t, 0, order_orig + 1).removeO()
    end = time.time()
    t_orig = end - start
    print(f"Original (order 3) Time: {t_orig:.4f}s")
    print(f"Result (order 3): {hs_orig}")

    # Partial Verification
    hs_cwd_truncated = sp.series(hs_cwd, t, 0, order_orig + 1).removeO()
    matches = (hs_cwd_truncated == hs_orig)
    
    print("\n--- Summary ---")
    print(f"{'Method':<30} | {'Order':<5} | {'Time (s)':<10}")
    print("-" * 55)
    print(f"{'General Var Elimination':<30} | {order_cwd:<5} | {t_cwd:<10.4f}")
    print(f"{'Original Summation':<30} | {order_orig:<5} | {t_orig:<10.4f}")
    print(f"\nAgreement at order {order_orig}: {matches}")

if __name__ == "__main__":
    benchmark()
