import sympy as sp
import sys
import os

# Add root to PYTHONPATH to ensure we use local mqtools
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
from mqtools.hilbert_series.branches.higgs import hilbert_series_higgs

def test_coulomb_list():
    print("Testing Coulomb Branch List...")
    node0 = QuiverNode(rank=1, is_flavor=False)
    node1 = QuiverNode(rank=1, is_flavor=True)
    q = Quiver([node0, node1], [(0, 1, 1)])
    
    order = 2
    hs_list = hilbert_series_coulomb(q, order=order, as_list=True)
    hs_sympy = hilbert_series_coulomb(q, order=order, as_list=False)
    
    print(f"Coulomb List (order={order}): {hs_list}")
    print(f"Coulomb Sympy: {hs_sympy}")
    
    assert len(hs_list) == 2 * order + 1
    t = sp.Symbol("t")
    for k, coeff in enumerate(hs_list):
        term = hs_sympy.coeff(t**(sp.Rational(k, 2)))
        print(f"Index {k} (t**{k}/2): List={coeff}, Sympy={term}")
        assert int(coeff) == int(term)

def test_higgs_list():
    print("\nTesting Higgs Branch List...")
    node0 = QuiverNode(rank=1, is_flavor=False)
    node1 = QuiverNode(rank=1, is_flavor=True)
    q = Quiver([node0, node1], [(0, 1, 1)])
    
    order = 2
    hs_list = hilbert_series_higgs(q, order=order, as_list=True, refined=False)
    hs_sympy = hilbert_series_higgs(q, order=order, as_list=False, refined=False)
    
    print(f"Higgs List (order={order}): {hs_list}")
    print(f"Higgs Sympy: {hs_sympy}")
    
    assert len(hs_list) == 2 * order + 1
    t = sp.Symbol("t")
    for k, coeff in enumerate(hs_list):
        term = hs_sympy.coeff(t**(sp.Rational(k, 2)))
        print(f"Index {k} (t**{k}/2): List={coeff}, Sympy={term}")
        assert int(coeff) == int(term)

if __name__ == "__main__":
    try:
        test_coulomb_list()
        test_higgs_list()
        print("\nAll tests passed successfully!")
    except Exception as e:
        print(f"\nTest failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
