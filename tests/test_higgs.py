import os
import sys
import time
import sympy as sp

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.generation.dynkin import AffineDynkinQuivers
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs
from mqtools.hilbert_series.branches.higgs_fast import hilbert_series_higgs_fast

def test_u1_n_flavors():
    print("\n--- Testing U(1) with 2 flavors ---")
    # This is equivalent to A1 affine CB
    # We can create a simple U(1) quiver or just use A1 affine (which is U(1) with 2 hypers effectively)
    # Actually A1 affine has 2 nodes: U(1)-(u)-U(1). 
    # With 1 node decoupled, it's U(1) with one bifundamental between 0 and 1. 
    # 0 is decoupled, so z0=1. Node 1 has a loop? No, edge between 0 and 1.
    # edge 0-1 contributes z1 + 1/z1.
    
    an1 = AffineDynkinQuivers.get_an(1)
    order = 2
    
    print("Normal implementation...")
    start = time.time()
    res_normal = hilbert_series_higgs(an1, order=order, as_list=True)
    end = time.time()
    print(f"Normal Result: {res_normal} | Time: {end-start:.4f}s")
    
    print("Optimized implementation...")
    start = time.time()
    res_fast = hilbert_series_higgs_fast(an1, order=order, as_list=True)
    end = time.time()
    print(f"Fast Result:   {res_fast} | Time: {end-start:.4f}s")
    
    assert res_normal == res_fast, "U(1) test failed!"

def test_a2_affine():
    print("\n--- Testing A2 Affine ---")
    quiver = AffineDynkinQuivers.get_an(2)
    order = 2
    
    print("Normal implementation...")
    start = time.time()
    res_normal = hilbert_series_higgs(quiver, order=order, as_list=True)
    end = time.time()
    print(f"Normal Result: {res_normal} | Time: {end-start:.4f}s")
    
    print("Optimized implementation...")
    start = time.time()
    res_fast = hilbert_series_higgs_fast(quiver, order=order, as_list=True)
    end = time.time()
    print(f"Fast Result:   {res_fast} | Time: {end-start:.4f}s")
    
    assert res_normal == res_fast, "A2 test failed!"

def test_e6_affine():
    print("\n--- Testing E6 Affine (Optimization benchmark) ---")
    quiver = AffineDynkinQuivers.get_e6()
    order = 2
    
    print("Optimized implementation (Order 1)...")
    try:
        start = time.time()
        res_fast = hilbert_series_higgs_fast(quiver, order=order, as_list=True)
        end = time.time()
        print(f"Fast Result:   {res_fast} | Time: {end-start:.4f}s")
    except Exception as e:
        print(f"E6 Test failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Run normal for E6 if it's too slow, but order 1 should be okay.
    print("Normal implementation (Order 1)...")
    start = time.time()
    res_normal = hilbert_series_higgs(quiver, order=order, as_list=True)
    end = time.time()
    print(f"Normal Result: {res_normal} | Time: {end-start:.4f}s")
    
    if res_normal != res_fast:
        print(f"ERROR: E6 Results mismatch!")
        print(f"Normal: {res_normal} (type={type(res_normal)})")
        print(f"Fast:   {res_fast} (type={type(res_fast)})")
        if len(res_normal) == len(res_fast):
            for i, (n, f) in enumerate(zip(res_normal, res_fast)):
                if n != f:
                    print(f"  Mismatch at index {i}: Normal={n} ({type(n)}), Fast={f} ({type(f)})")
        else:
            print(f"  Length mismatch: Normal={len(res_normal)}, Fast={len(res_fast)}")
        assert False, "E6 test failed!"
    else:
        print(f"SUCCESS: E6 results match: {res_fast}")
    
if __name__ == "__main__":
    try:
        test_u1_n_flavors()
        test_a2_affine()
        test_e6_affine()
        print("\nAll tests passed successfully!")
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
