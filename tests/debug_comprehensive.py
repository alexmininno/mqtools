print("Starting imports...", flush=True)
import sympy as sp
import os
import sys
import time

# Ensure the project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

print("Importing mqtools.quiver...", flush=True)
from mqtools.quiver import Quiver, QuiverNode

print("Importing higgs_fast...", flush=True)
from mqtools.hilbert_series.branches.higgs_fast import hilbert_series_higgs_fast
from mqtools.hilbert_series.utils.laurent import FastLaurentPolynomial
from mqtools.hilbert_series.utils.plethystics import PE_fast
from mqtools.hilbert_series.algebra.group_theory import complex_integration_fast
from mqtools.hilbert_series.algebra.lieart import TFRep, rank_of, IdentifyAndMap

print("Imports complete.", flush=True)


def process_and_map_res(res, label):
    print(f"\n--- {label} (Refined) ---", flush=True)
    res_sympy = [p.to_sympy() if hasattr(p, "to_sympy") else p for p in res]

    # Identify all variables in the polynomial (except 't' if it exists)
    all_vars = set()
    for p in res_sympy:
        if hasattr(p, "free_symbols"):
            all_vars.update(p.free_symbols)

    vars_source = sorted(list(all_vars), key=lambda x: str(x))
    print(f"Source Variables: {vars_source}", flush=True)

    print("Computed Refined HS:", flush=True)
    for i, p in enumerate(res_sympy):
        print(f"  Order {i}: {sp.expand(p)}", flush=True)

    if len(res_sympy) > 1 and res_sympy[1] != 0:
        print(
            f"\nIdentifying algebra for {label} (Dimension: {int(res_sympy[1].subs({v: 1 for v in vars_source}))})...",
            flush=True,
        )
        # IdentifyAndMap now handles multiples and rank-shifting internally
        vars_target = sp.symbols(f"y1:{len(vars_source)+1}")
        id_res = IdentifyAndMap(res_sympy[1], vars_source, vars_target)

        if isinstance(id_res, dict):
            mapping = id_res["mapping"]
            print(f"Match: {id_res['config']}", flush=True)
            print(f"Symmetry Mapping Rule:")
            for src, tgt in mapping.items():
                print(f"  {src} -> {tgt}")

            print("\nHS in Character Basis:", flush=True)
            for i, p in enumerate(res_sympy):
                p_mapped = sp.expand(p.subs(mapping))
                print(f"  Order {i}: {p_mapped}", flush=True)
        else:
            print(f"Identification failed: {id_res}", flush=True)


def run_case_1():
    nodes = [QuiverNode(rank=2, is_flavor=False), QuiverNode(rank=4, is_flavor=True)]
    edges = [(0, 1, 1)]
    quiver = Quiver(nodes, edges)
    a = sp.Symbol("a")
    res = hilbert_series_higgs_fast(
        quiver, order=1, refined=True, half_hyper_fugacity=a, n_jobs=1
    )
    process_and_map_res(res, "Case 1: U(2) with 4 flavors")


def run_case_2():
    # Case 2: U(1) x SU(2) with 3 flavors
    # User Note: For SU(2) gauge with 3 flavors, flavor symmetry enhancers to SO(6) (Type D3)
    nodes = [
        QuiverNode(rank=1, is_flavor=False),
        QuiverNode(rank=2, is_flavor=False),
        QuiverNode(rank=3, is_flavor=True),
    ]
    edges = [(0, 1, 1), (1, 2, 1)]
    quiver = Quiver(nodes, edges)
    # User requested to remove fugitive A (set half-hyper fugacity to 1)
    res = hilbert_series_higgs_fast(
        quiver,
        order=1,
        refined=True,
        half_hyper_fugacity=1,
        gauge_groups={1: "SU"},
        n_jobs=1,
    )
    process_and_map_res(res, "Case 2: U(1) x SU(2) + 3f (Expected SO(6))")


def run_case_3():
    nodes = [
        QuiverNode(rank=1, is_flavor=False),
        QuiverNode(rank=2, is_flavor=False),
        QuiverNode(rank=1, is_flavor=False),
        QuiverNode(rank=2, is_flavor=True),
    ]
    edges = [(0, 1, 1), (1, 2, 1), (1, 3, 1)]
    quiver = Quiver(nodes, edges)
    a = sp.Symbol("a")
    res = hilbert_series_higgs_fast(
        quiver, order=1, refined=True, half_hyper_fugacity=a, n_jobs=1
    )
    process_and_map_res(res, "Case 3: U(1) x U(2) x U(1)")


def run_exceptional_u1(flavor_group, target_dim, label, order=5):
    print(f"\n--- U(1) gauge with {flavor_group} ({label}) hypers ---")
    print(f"Targeting fundamental dimension: {target_dim}")

    x = sp.Symbol("x")
    rank_flavor = rank_of(flavor_group)
    y_vars = [sp.Symbol(f"y_{i}") for i in range(rank_flavor)]

    # Robustly find the representation with the target dimension
    dynkin = None
    for i in range(rank_flavor):
        d_test = [0] * rank_flavor
        d_test[i] = 1
        try:
            chi_test = TFRep(flavor_group, d_test, y_vars)
            dim_test = int(chi_test.subs({v: 1 for v in y_vars}))
            if dim_test == target_dim:
                dynkin = d_test
                print(
                    f"Found {flavor_group} dimension {target_dim} at Dynkin label {dynkin}"
                )
                break
        except:
            continue

    if dynkin is None:
        print(
            f"Warning: Could not find dim {target_dim} for {flavor_group}. Using [1, 0...]"
        )
        dynkin = [0] * rank_flavor
        dynkin[0] = 1

    chi_r = TFRep(flavor_group, dynkin, y_vars)
    chi_r_val = int(chi_r.subs({v: 1 for v in y_vars}))

    # One FULL hyper: Q in R (charge 1), Qtilde in R_bar (charge -1)
    # Contribution: chi_R(y)*x + chi_Rbar(y)*x^-1
    # For unrefined: dim(R) * (x + x^-1)

    f_list = [None] * (2 * order + 1)
    f_list[1] = chi_r_val * (x + 1 / x)
    f_list[2] = -1  # U(1) vector

    all_poly_vars = [x]
    f_list_poly = []
    for f in f_list:
        if f is not None:
            f_list_poly.append(
                FastLaurentPolynomial.from_sympy(sp.expand(f), all_poly_vars)
            )
        else:
            f_list_poly.append(None)

    A_list = PE_fast(f_list_poly, order=2 * order)
    haar = FastLaurentPolynomial({(0,): 1}, [x])
    raw_coeffs = complex_integration_fast(haar, A_list)

    res = [int(raw_coeffs[2 * j]) for j in range(order + 1)]
    print(f"HS (Unrefined, 1 Full Hyper): {res}")


if __name__ == "__main__":
    run_case_1()
    run_case_2()
    run_case_3()

    print("\nSkipping exceptional cases as requested.")
