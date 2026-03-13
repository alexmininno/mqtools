import os
import sys
import numpy as np

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb

def test_quality():
    # 1. GOOD QUIVER: U(1) with 2 flavors
    print("\n--- Testing GOOD Quiver (U(1) with 2 flavors) ---")
    nodes_good = [QuiverNode(rank=1, is_flavor=False), QuiverNode(rank=2, is_flavor=True)]
    edges_good = [(0, 1, 1)] # node 0 connected to node 1 (flavor)
    q_good = Quiver(nodes_good, edges_good)
    res_good = hilbert_series_coulomb(q_good, max_flux=1, order=1, as_list=True)
    print(f"Good Result: {res_good}")

    # 2. UGLY QUIVER: U(1) with 1 flavor
    print("\n--- Testing UGLY Quiver (U(1) with 1 flavor) ---")
    nodes_ugly = [QuiverNode(rank=1, is_flavor=False), QuiverNode(rank=1, is_flavor=True)]
    edges_ugly = [(0, 1, 1)]
    q_ugly = Quiver(nodes_ugly, edges_ugly)
    res_ugly = hilbert_series_coulomb(q_ugly, max_flux=1, order=1, as_list=True)
    print(f"Ugly Result: {res_ugly}")

    # 3. BAD QUIVER: U(1) with 0 flavors
    print("\n--- Testing BAD Quiver (U(1) with 0 flavors) ---")
    nodes_bad = [QuiverNode(rank=1, is_flavor=False)]
    edges_bad = []
    q_bad = Quiver(nodes_bad, edges_bad)
    print("This should prompt for (y/n). We will test by piping 'n' or 'y'.")
    # In automated test, we can Mock input or just see if it prints warning.
    # Since we are running in terminal, we can interact.
    res_bad = hilbert_series_coulomb(q_bad, max_flux=1, order=1, as_list=True)
    print(f"Bad Result: {res_bad}")

if __name__ == "__main__":
    test_quality()
