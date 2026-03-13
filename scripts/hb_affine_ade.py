import os
import sys
import json
import numpy as np
from tqdm import tqdm

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
from mqtools.hilbert_series.algebra.lieart import dim_of

def main():
    # 1. Prepare list of quivers with specific orders
    # Affine ADE quivers at Dynkin labels are balanced. 
    # For A-series (cyclic), HB is C^2/Z_{n+1}.
    # For tree-like (D, E), HB is trivial (HS=1) if no flavor nodes.
    quivers_to_compute = [
        # (name, quiver, algebra, order)
        ("A1^(1)", AffineDynkinQuivers.get_an(1), "A1", 2),
        ("A2^(1)", AffineDynkinQuivers.get_an(2), "A2", 2),
        ("A3^(1)", AffineDynkinQuivers.get_an(3), "A3", 2),
        ("E6^(1)", AffineDynkinQuivers.get_e6(), "E6", 1), # Order 1 is enough to see HS=1
    ]

    print(f"Computing Higgs HS for ADE quivers.")
    print(f"Note: Only A1^(1) matches the adjoint dimension due to U(1) flavor equivalence.")
    print(f"For others, HB and CB differ (HB(A_n^(1)) = C^2/Z_{n+1}).\n")
    
    results = {}
    
    for name, quiver, alg_name, order in tqdm(quivers_to_compute, desc="Computing Higgs HS"):
        if quiver is None:
            continue
            
        try:
            # Higgs HS computation
            hs_res = hilbert_series_higgs(quiver, order=order, as_list=True)
            
            # Adjoint dimension check
            expected_dim = dim_of(alg_name)
            computed_dim = hs_res[1] if len(hs_res) > 1 else 0
            status = "MATCH" if computed_dim == expected_dim else "INFO (HB!=CB)"
            
            results[name] = {
                "hs": hs_res,
                "algebra": alg_name,
                "expected_adjoint_dim": expected_dim,
                "generators_at_t1": computed_dim,
                "status": status
            }
            
            print(f"{name:10} | HS: {str(hs_res):15} | Adjoint Dim: {expected_dim:3} | Status: {status}")
            
        except Exception as e:
            print(f"Error computing {name}: {e}")
            results[name] = {"error": str(e)}
            
    # Output result summary
    output_file = "hb_ade_results.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\nResults saved to {output_file}")

if __name__ == "__main__":
    main()
