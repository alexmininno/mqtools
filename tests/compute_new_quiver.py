import time
import sympy as sp
import os
import sys

# Ensure the parent directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode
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

def main():
    q = define_quiver()
    order = 2
    max_flux = 2
    t = sp.Symbol("t")
    
    print(f"Computing HS for Quiver [1,1,2,1,2,2] up to order {order}, max_flux {max_flux}")
    print("Using tested_faster_coulomb.py...")
    
    start = time.time()
    res = tfc.new_hs_coulomb(q, max_flux=max_flux, t=t, gauge_fix=True, order=order)
    # Simplify expression
    res_expr = sp.series(res, t, 0, order + 1).removeO()
    end = time.time()
    
    print(f"Computation Time: {end - start:.4f}s")
    print("\n--- Hilbert Series Result ---")
    print(res_expr)

if __name__ == "__main__":
    main()
