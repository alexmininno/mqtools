import sympy as sp
import os
import sys

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.branches.higgs_fast import hilbert_series_higgs_fast
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs

from mqtools.quiver import Quiver, QuiverNode

def debug_e6():
    # Affine E6: ranks [1, 2, 3, 2, 1, 2, 1]
    # To get the 1-instanton space, add a rank 1 flavor node to node 0.
    ranks = [1, 2, 3, 2, 1, 2, 1]
    nodes = [QuiverNode(rank=r) for r in ranks]
    # Add flavor node (index 7) with rank 1
    nodes.append(QuiverNode(rank=1, is_flavor=True))
    
    # Standard affine edges
    edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
    # Connect flavor to node 0
    edges.append((0, 7, 1))
    
    quiver = Quiver(nodes, edges)
    # Check nodes and ranks
    print("E6 1-Instanton Quiver Nodes:")
    for n in quiver.graph.nodes(data=True):
        print(f"Node {n[0]}: {n[1]['data']}")
        
    print("\nAssigning unique fugacities to E6 edges...")
    edges = list(quiver.graph.edges())
    a_list = [sp.Symbol(f"a{i}") for i in range(len(edges))]
    
    print("\nComputing Refined E6 HS (Orders 1 and 2)...")
    # Default is U gauge groups. We decouple node 0.
    res_refined = hilbert_series_higgs_fast(quiver, order=2, refined=True, half_hyper_fugacity=a_list, force_decouple_idx=0)
    
    print("\nResult Order 1 (Poly):")
    p1 = res_refined[1].to_sympy()
    print(p1)
    
    # Substituting all 1 to count generators
    count1 = sp.expand(p1).subs({s: 1 for s in p1.free_symbols}).as_real_imag()[0]
    print(f"\nOrder 1 Unrefined Count: {count1}")
    
    print("\nResult Order 2 (Poly) computed.")

if __name__ == "__main__":
    debug_e6()
