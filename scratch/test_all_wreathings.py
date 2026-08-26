import sys
import os
import sympy as sp

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from mqtools.quiver import Quiver, QuiverNode
from mqtools.hilbert_series.branches.coulomb_sub import hilbert_series_wreathed_coulomb
from mqtools.analysis import get_symmetries, generate_subgroup, find_all_subgroups

def get_d5_quiver():
    nodes = [
        QuiverNode(rank=2),  # 0
        QuiverNode(rank=2),  # 1
        QuiverNode(rank=1),  # 2
        QuiverNode(rank=1),  # 3
        QuiverNode(rank=1),  # 4
        QuiverNode(rank=1),  # 5
    ]
    edges = [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)]
    return Quiver(nodes, edges)

def get_e6_quiver():
    nodes = [
        QuiverNode(rank=1),  # 0
        QuiverNode(rank=2),  # 1
        QuiverNode(rank=3),  # 2
        QuiverNode(rank=2),  # 3
        QuiverNode(rank=1),  # 4
        QuiverNode(rank=2),  # 5
        QuiverNode(rank=1),  # 6
    ]
    edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
    return Quiver(nodes, edges)

def process_quiver(name, q, md_file):
    md_file.write(f"## {name} Quiver\n\n")
    generators = get_symmetries(q)
    nodes = list(q.graph.nodes())
    full_group = generate_subgroup(generators, nodes)
    all_subgroups = find_all_subgroups(full_group, nodes)
    
    md_file.write(f"Found {len(all_subgroups)} subgroups.\n\n")
    
    order = 1
    t = sp.Symbol("t")
    
    for idx, subgroup in enumerate(all_subgroups):
        md_file.write(f"### Subgroup {idx + 1} (Order: {len(subgroup)})\n")
        md_file.write(f"Generators: `{subgroup}`\n\n")
        
        try:
            print(f"Computing {name} Subgroup {idx+1}/{len(all_subgroups)} (Order {len(subgroup)}) UNREFINED...")
            hs_unref = hilbert_series_wreathed_coulomb(
                q, subgroup, order=order, refined=False, as_list=False, double_charge=False
            )
            hs_unref_str = str(hs_unref)
        except Exception as e:
            hs_unref_str = f"ERROR: {e}"
            
        try:
            print(f"Computing {name} Subgroup {idx+1}/{len(all_subgroups)} (Order {len(subgroup)}) REFINED...")
            hs_ref = hilbert_series_wreathed_coulomb(
                q, subgroup, order=order, refined=True, as_list=False, double_charge=False
            )
            hs_ref, reps = sp.posify(hs_ref)
            hs_ref = hs_ref.subs(reps)
            hs_ref = sp.collect(sp.expand(hs_ref), t)
            hs_ref_str = str(hs_ref)
            
            # Evaluate at z=1
            z_syms = {sym: 1 for sym in hs_ref.free_symbols if str(sym).startswith('z')}
            hs_ref_eval = sp.simplify(hs_ref.subs(z_syms))
            hs_ref_eval_str = str(hs_ref_eval)
        except Exception as e:
            hs_ref_str = f"ERROR: {e}"
            hs_ref_eval_str = f"ERROR"
            
        md_file.write(f"**Unrefined HS:**\n```\n{hs_unref_str}\n```\n\n")
        md_file.write(f"**Refined HS:**\n```\n{hs_ref_str}\n```\n\n")
        md_file.write(f"**Refined HS (Evaluated at $z=1$):**\n```\n{hs_ref_eval_str}\n```\n\n")
        
        if hs_unref_str == hs_ref_eval_str:
            md_file.write("✅ **Match: Unrefined == Refined (at z=1)**\n\n")
        else:
            md_file.write("❌ **Mismatch!**\n\n")
            
        md_file.write("---\n\n")

def main():
    out_path = "/Users/amininno/.gemini/antigravity-ide/brain/b5d1449b-5e45-4ad9-a262-581bd27c4609/wreathed_refined_results.md"
    
    with open(out_path, "w") as f:
        f.write("# Wreathed Hilbert Series Parity Check\n\n")
        f.write("Comparing Refined (evaluated at z=1) and Unrefined Wreathed Coulomb Branch Hilbert Series for all subgroups.\n\n")
        
        q_d5 = get_d5_quiver()
        process_quiver("Affine D5", q_d5, f)
        
        q_e6 = get_e6_quiver()
        process_quiver("Affine E6", q_e6, f)
        
    print(f"Results written to {out_path}")

if __name__ == "__main__":
    main()
