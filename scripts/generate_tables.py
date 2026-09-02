import json
import argparse
import sympy as sp
from collections import Counter
import glob
import os
import re

from mqtools.hilbert_series.utils.utils import to_latex
from mqtools.generation.t_rho_sigma import TSU, TSO_even, TUSp, TSO_odd
from sympy.combinatorics import Permutation, PermutationGroup


def get_tail_ranges(rho_list, central_node_type="U"):
    if central_node_type == "U":
        tail_func = TSU
    elif central_node_type == "SO_even":
        tail_func = TSO_even
    elif central_node_type == "USp":
        tail_func = TUSp
    elif central_node_type == "SO_odd":
        tail_func = TSO_odd
    else:
        raise ValueError(f"Unknown central_node_type: {central_node_type}")
    
    ranges = []
    current_idx = 1
    for rho in rho_list:
        sub_q = tail_func(rho)
        num_nodes = len(sub_q.nodes) - 1
        ranges.append(list(range(current_idx, current_idx + num_nodes)))
        current_idx += num_nodes
    return ranges


def map_permutation_to_tails(rho_list, central_node_type, perm_cycles):
    ranges = get_tail_ranges(rho_list, central_node_type)
    # find tail for each node
    node_to_tail = {}
    for tail_idx, node_list in enumerate(ranges):
        for node in node_list:
            node_to_tail[node] = tail_idx
            
    # apply to first node of each tail
    tail_perm = list(range(len(rho_list)))
    for tail_idx in range(len(rho_list)):
        if not ranges[tail_idx]:
            continue
        first_node = ranges[tail_idx][0]
        mapped_node = first_node
        for cycle in perm_cycles:
            if first_node in cycle:
                idx = cycle.index(first_node)
                mapped_node = cycle[(idx + 1) % len(cycle)]
                break
        if mapped_node != first_node:
            tail_perm[tail_idx] = node_to_tail[mapped_node]
            
    return tail_perm


def identify_group_and_format(perms, T):
    if not perms:
        return r"$\mathbb{Z}_1$"
    
    if not any(p.is_Identity for p in perms):
        perms.append(Permutation(T-1))
        
    G = PermutationGroup(perms)
    order = G.order()
    
    if order == 1: group_name = r"\mathbb{Z}_1"
    elif order == 2: group_name = r"\mathbb{Z}_2"
    elif order == 3: group_name = r"\mathbb{Z}_3"
    elif order == 4:
        if G.is_abelian:
            max_order = max([p.order() for p in G.elements])
            group_name = r"\mathbb{Z}_4" if max_order == 4 else r"V_4"
        else:
            group_name = r"\text{Non-abelian 4}"
    elif order == 5: group_name = r"\mathbb{Z}_5"
    elif order == 6:
        group_name = r"\mathbb{Z}_6" if G.is_abelian else r"S_3"
    elif order == 8:
        if G.is_abelian:
            max_order = max([p.order() for p in G.elements])
            if max_order == 8: group_name = r"\mathbb{Z}_8"
            elif max_order == 4: group_name = r"\mathbb{Z}_4 \times \mathbb{Z}_2"
            else: group_name = r"\mathbb{Z}_2^3"
        else:
            group_name = r"D_4"
    elif order == 10:
        group_name = r"D_5"
    elif order == 12:
        group_name = r"A_4"
    elif order == 20:
        group_name = r"F_{20}"
    elif order == 24:
        group_name = r"S_4"
    elif order == 60:
        group_name = r"A_5"
    elif order == 120:
        group_name = r"S_5"
    else:
        group_name = rf"\text{{Order {order}}}"

    # get the orbits (partitions involved) for printing
    orbit_strs = []
    for orbit in G.orbits():
        if len(orbit) > 1:
            orbit_list = sorted(list(orbit))
            orbit_strs.append("(" + " ".join(str(c + 1) for c in orbit_list) + ")")
            
    if not orbit_strs:
        return r"$" + group_name + r"$"
        
    gens_combined = r"\text{" + "".join(orbit_strs) + r"}"
    return r"$\begin{array}{c}" + group_name + r" \\ " + gens_combined + r"\end{array}$"


def format_partition(part):
    counts = Counter(part)
    elements = []
    for k in sorted(counts.keys(), reverse=True):
        if counts[k] > 1:
            elements.append(f"{k}^{{{counts[k]}}}")
        else:
            elements.append(f"{k}")
    return "[" + ", ".join(elements) + "]"


def format_partitions(parts_list):
    return r"$\begin{array}{c}" + r" \\ ".join([f"{{{format_partition(p)}}}" for p in parts_list]) + r"\end{array}$"


def format_pl_latex(pl_expr, terms_per_line=3):
    pl_tex = to_latex(pl_expr)
    pl_tex = pl_tex.replace("w", r"\omega")
    
    tokens = []
    current = ""
    depth = 0
    i = 0
    while i < len(pl_tex):
        if pl_tex[i:].startswith(r"\left("):
            depth += 1
            current += r"\left("
            i += 6
        elif pl_tex[i:].startswith(r"\right)"):
            depth -= 1
            current += r"\right)"
            i += 7
        elif pl_tex[i] == "(":
            depth += 1
            current += "("
            i += 1
        elif pl_tex[i] == ")":
            depth -= 1
            current += ")"
            i += 1
        elif depth == 0 and (pl_tex[i:].startswith(" + ") or pl_tex[i:].startswith(" - ")):
            if current:
                tokens.append(current)
            if pl_tex[i:].startswith(" + "):
                tokens.append(" + ")
            else:
                tokens.append(" - ")
            i += 3
            current = ""
        else:
            current += pl_tex[i]
            i += 1
            
    if current:
        tokens.append(current)
        
    if len(tokens) <= 1:
        return f"${pl_tex}$"
        
    all_terms = [tokens[0]]
    for i in range(1, len(tokens), 2):
        if i + 1 < len(tokens):
            all_terms.append(tokens[i] + tokens[i+1])
        else:
            all_terms.append(tokens[i])
        
    lines = []
    for i in range(0, len(all_terms), terms_per_line):
        line = "".join(all_terms[i:i+terms_per_line])
        lines.append(line)
        
    if len(lines) == 1:
        return f"${lines[0]}$"
    else:
        return r"$\begin{aligned} & " + r" \\ & ".join(lines) + r"\end{aligned}$"


def generate_latex_table(json_files, central_node_type, label):
    t, w = sp.symbols("t w")
    
    latex_code = [
        r"\begingroup",
        r" \small",
        r" \setlength{\tabcolsep}{4pt}",
        r" \pagestyle{empty}\renewcommand{\arraystretch}{1.2}",
        r" \begin{longtable}{c|c|c|c|c}",
        rf" \label{{{label}}} Partitions & CB & Wr. Group & Wr. Order & PL \\",
        r" \hhline{=|=|=|=|=}",
        r" \endfirsthead",
        r" Partitions & CB & Wr. Group & Wr. Order & PL \\",
        r" \hhline{=|=|=|=|=}",
        r" \endhead"
    ]
    all_data = []
    for json_path in json_files:
        with open(json_path, "r") as f:
            all_data.extend(json.load(f))
            
    # Sort by N (sum of first partition) ascending, then by CB descending
    all_data.sort(key=lambda row: (sum(row["partitions"][0]), -row["dim_CB"]))
    
    for row in all_data:
        parts_tex = format_partitions(row["partitions"])
        cb = row["dim_CB"]
        hb = row["dim_HB"]
        wr_order = row["wreathing_group_order"]
        
        tail_perms = []
        for elem in row["wreathing_group"]:
            if not elem:
                tail_perms.append(Permutation(len(row["partitions"]) - 1))
            else:
                t_perm = map_permutation_to_tails(row["partitions"], central_node_type, elem)
                tail_perms.append(Permutation(t_perm))
        
        wr_group_tex = identify_group_and_format(tail_perms, len(row["partitions"]))
        
        pl_expr = sp.sympify(row["pl"])
        pl_tex = format_pl_latex(pl_expr)
        
        latex_code.append(f" {parts_tex} & ${cb}$ & {wr_group_tex} & ${wr_order}$ & {pl_tex} \\\\")
        latex_code.append(r" \hline")
            
    latex_code.append(r" \end{longtable}")
    latex_code.append(r"\endgroup")
    
    return "\n".join(latex_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Quiver Database JSON to LaTeX Tables")
    parser.add_argument("db_dir", help="Path to the databases directory", default="databases_unrefined/")
    parser.add_argument("--output", help="Path to save the generated LaTeX file", default="generated_tables.tex")
    parser.add_argument("--T", type=int, help="Number of partitions (tails) to filter by", default=None)
    args = parser.parse_args()
    
    db_dir = args.db_dir
    if not os.path.isdir(db_dir):
        print(f"Directory {db_dir} not found.")
        exit(1)
        
    a_pattern = f"A_star_*_T{args.T}_*.json" if args.T is not None else "A_star_*.json"
    a_files = sorted(glob.glob(os.path.join(db_dir, a_pattern)))
    
    d_pattern = f"D_star_*_T{args.T}_*.json" if args.T is not None else "D_star_*.json"
    d_files = sorted(glob.glob(os.path.join(db_dir, d_pattern)))
    
    c_pattern = f"C_star_*_T{args.T}_*.json" if args.T is not None else "C_star_*.json"
    c_files = sorted(glob.glob(os.path.join(db_dir, c_pattern)))
    
    final_latex = []
    
    if a_files:
        final_latex.append(r"\subsection{A-type}")
        final_latex.append(generate_latex_table(a_files, "U", "tbl:a_type"))
        final_latex.append("\n")
        
    if d_files:
        final_latex.append(r"\subsection{D-type}")
        final_latex.append(generate_latex_table(d_files, "SO_even", "tbl:d_type"))
        final_latex.append("\n")
        
    if c_files:
        final_latex.append(r"\subsection{C-type}")
        final_latex.append(generate_latex_table(c_files, "USp", "tbl:c_type"))
        final_latex.append("\n")
        
    tex_output = "\n".join(final_latex)
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(tex_output)
        print(f"LaTeX tables saved to {args.output}")
    else:
        print(tex_output)
