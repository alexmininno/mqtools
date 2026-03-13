import sympy as sp
import os
import sys

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode
from mqtools.hilbert_series.branches.higgs_fast import hilbert_series_higgs_fast

def debug_sun_nf(rank=2, n_flavors=4):
    print(f"\n--- Testing rank {rank} with {n_flavors} flavors ---")
    
    # Define gauge node (index 0) and flavor node (index 1)
    nodes = [
        QuiverNode(rank=rank, is_flavor=False),
        QuiverNode(rank=n_flavors, is_flavor=True)
    ]
    edges = [(0, 1, 1)]
    
    quiver = Quiver(nodes, edges)
    
    a = sp.Symbol('a')
    
    print(f"\nComparing G=SU vs G=U for rank={rank}, Nf={n_flavors}...")
    
    # Case 1: SU Gauging
    print(f"1. G=SU:")
    res_su = hilbert_series_higgs_fast(quiver, order=1, refined=True, half_hyper_fugacity=a, gauge_groups="SU")
    p1_su = res_su[1].to_sympy()
    count1_su = sp.expand(p1_su).subs({s: 1 for s in p1_su.free_symbols}).as_real_imag()[0]
    print(f"Order 1 Counts (Refined Poly Terms): {count1_su}")
    
    # Case 2: U Gauging
    print(f"2. G=U (decoupled):")
    res_u = hilbert_series_higgs_fast(quiver, order=1, refined=True, half_hyper_fugacity=a, force_decouple_idx=0)
    p1_u = res_u[1].to_sympy()
    count1_u = sp.expand(p1_u).subs({s: 1 for s in p1_u.free_symbols}).as_real_imag()[0]
    print(f"Order 1 Counts (Refined Poly Terms): {count1_u}")

    print("\n--- End of comparison ---")

if __name__ == "__main__":
    r = 2
    n = 4
    if len(sys.argv) > 1:
        r = int(sys.argv[1])
    if len(sys.argv) > 2:
        n = int(sys.argv[2])
    debug_sun_nf(r, n)
