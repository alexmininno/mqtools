import json
import time
import sympy as sp
import os
import sys

# Ensure the parent directory is in the path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver, QuiverNode
import coulomb_withdictionaries as cwd

def get_quiver_from_data(entry):
    ranks = entry["ranks"]
    adj = entry["adjacency_matrix"]
    nodes = [QuiverNode(rank=r) for r in ranks]
    edges = []
    for i in range(len(adj)):
        for j in range(i, len(adj)):
            if adj[i][j] > 0:
                # Add edge multiple times if weigh > 1
                for _ in range(adj[i][j]):
                    edges.append((i, j))
    return Quiver(nodes, edges)

def main():
    db_path = "/Users/amininno/Library/CloudStorage/GoogleDrive-alex.mininno@gmail.com/My Drive/Work/Papers/OnGoing/Danese/ML_QuiverFI/Code/mqtools/tests/quiver_db.json"
    
    with open(db_path, 'r') as f:
        data = json.load(f)
    
    problematic = []
    for i, entry in enumerate(data):
        hs = entry.get("HS_coulomb", [])
        if hs and hs[0] != 1:
            problematic.append((i, entry))
            
    print(f"Found {len(problematic)} problematic entries in the DB.")
    
    t = sp.Symbol("t")
    results = []
    
    for i, (idx, entry) in enumerate(problematic):
        print(f"\n[{i+1}/{len(problematic)}] Recomputing index {idx} in DB...")
        print(f"Ranks: {entry['ranks']}")
        print(f"Old HS start: {entry['HS_coulomb'][0]}")
        
        q = get_quiver_from_data(entry)
        order = 2 # Most DB entries seem to have short lists
        
        try:
            # We use max_flux=2 as a baseline for quick check
            res_expr = cwd.hilbert_series_coulomb(q, max_flux=2, t=t, gauge_fix=True, order=order)
            
            # Check the constant term
            constant_term = res_expr.subs(t, 0)
            
            print(f"New HS Result: {res_expr}")
            print(f"Starts with 1? {constant_term == 1}")
            
            results.append({
                "index": idx,
                "ranks": entry["ranks"],
                "old_start": entry["HS_coulomb"][0],
                "new_hs": str(res_expr),
                "starts_with_1": bool(constant_term == 1)
            })
        except Exception as e:
            print(f"Error recomputing: {e}")
            
    # Output summary
    print("\n=== Summary ===")
    for res in results:
        print(f"DB Index {res['index']} ({res['ranks']}): Old Start {res['old_start']} -> Starts with 1: {res['starts_with_1']}")

if __name__ == "__main__":
    main()
