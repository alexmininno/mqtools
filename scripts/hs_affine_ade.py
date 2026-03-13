import os
import sys
import json
import numpy as np
from tqdm import tqdm

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb as hs_numba
from mqtools.hilbert_series.algebra.lieart import dim_of

def main():
    max_order = 2
    num_cpus = 4 # Using 4 CPUs for parallel DFS fallback
    
    # 1. Prepare list of quivers
    quivers_to_compute = []
    
    # A_n: 1 to 9
    for n in range(1, 10):
        quivers_to_compute.append((f"A{n}^(1)", AffineDynkinQuivers.get_an(n), f"A{n}"))
        
    # D_n: 4 to 9
    for n in range(4, 10):
        quivers_to_compute.append((f"D{n}^(1)", AffineDynkinQuivers.get_dn(n), f"D{n}"))
        
    # E_n: 6, 7, 8
    quivers_to_compute.append(("E6^(1)", AffineDynkinQuivers.get_e6(), "E6"))
    quivers_to_compute.append(("E7^(1)", AffineDynkinQuivers.get_e7(), "E7"))
    quivers_to_compute.append(("E8^(1)", AffineDynkinQuivers.get_e8(), "E8"))
    
    print(f"Computing HS (gauge_fix=True, order={max_order}) for {len(quivers_to_compute)} ADE quivers.")
    print(f"Validating t^2 coefficient against Lie Algebra dimensions.\n")
    
    results = {}
    
    for name, quiver, alg_name in tqdm(quivers_to_compute, desc="Computing HS"):
        if quiver is None:
            continue
            
        try:
            # For large quivers or E-series, we prefer DFS to stay in memory safety limits on DP
            # The internal switcher also helps, but we can be proactive.
            force_dfs = False
            if "E" in name or (("A" in name or "D" in name) and int(name[1]) >= 8):
                 # Let's see if we need to force DFS
                 # Actually, let's trust the switcher now that bit-packing is dynamic
                 pass

            hs_res = hs_numba(
                quiver, 
                max_flux=2, 
                order=max_order, 
                num_cpus=num_cpus,
                gauge_fix=True,
                as_list=True,
                max_mem_gb=20 # Be conservative on memory
            )
            
            # Adjoint dimension check
            expected_dim = dim_of(alg_name)
            # hs_res is [1, t^2_coeff, t^4_coeff, ...]
            computed_dim = hs_res[1]
            status = "MATCH" if computed_dim == expected_dim else "FAIL"
            
            results[name] = {
                "hs": hs_res,
                "algebra": alg_name,
                "expected_dim": expected_dim,
                "computed_dim": computed_dim,
                "status": status
            }
            
            print(f"{name:10} | HS: {str(hs_res):15} | Expected: {expected_dim:3} | Status: {status}")
            
        except Exception as e:
            print(f"Error computing {name}: {e}")
            results[name] = {"error": str(e)}
            
    # Output result summary
    output_file = "hs_ade_results_verified.json"
    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)
        
    print(f"\nVerification results saved to {output_file}")

if __name__ == "__main__":
    main()
