import json
import argparse
import sympy as sp
from collections import Counter
import glob
import os
import re

from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.generation.t_rho_sigma import t_so_even, t_so_odd, t_su, t_usp
from mqtools.hilbert_series.utils.utils import to_latex
from sympy.combinatorics import Permutation, PermutationGroup


def get_tail_ranges(rho_list, central_node_type="U"):
    if central_node_type == "U":
        tail_func = t_su
    elif central_node_type == "SO_even":
        tail_func = t_so_even
    elif central_node_type == "USp":
        tail_func = t_usp
    elif central_node_type == "SO_odd":
        tail_func = t_so_odd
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
        perms.append(Permutation(T - 1))

    G = PermutationGroup(perms)
    order = G.order()

    if order == 1:
        group_name = r"\mathbb{Z}_1"
    elif order == 2:
        group_name = r"\mathbb{Z}_2"
    elif order == 3:
        group_name = r"\mathbb{Z}_3"
    elif order == 4:
        if G.is_abelian:
            max_order = max([p.order() for p in G.elements])
            if max_order == 4:
                group_name = r"\mathbb{Z}_4"
            else:
                if T == 4:
                    is_normal = all(
                        len(p.cyclic_form) == 2
                        for p in G.elements
                        if not p.is_Identity
                    )
                    group_name = (
                        r"V_4^{\text{n}}" if is_normal else r"V_4^{\text{nn}}"
                    )
                else:
                    group_name = r"V_4"
        else:
            group_name = r"\text{Non-abelian 4}"
    elif order == 5:
        group_name = r"\mathbb{Z}_5"
    elif order == 6:
        group_name = r"\mathbb{Z}_6" if G.is_abelian else r"S_3"
    elif order == 8:
        if G.is_abelian:
            max_order = max([p.order() for p in G.elements])
            if max_order == 8:
                group_name = r"\mathbb{Z}_8"
            elif max_order == 4:
                group_name = r"\mathbb{Z}_4 \times \mathbb{Z}_2"
            else:
                group_name = r"\mathbb{Z}_2^3"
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
            orbit_strs.append(
                "(" + " ".join(str(c + 1) for c in orbit_list) + ")"
            )

    if not orbit_strs:
        return r"$" + group_name + r"$"

    gens_combined = r"\text{" + "".join(orbit_strs) + r"}"
    return (
        r"$\begin{array}{c}"
        + group_name
        + r" \\ "
        + gens_combined
        + r"\end{array}$"
    )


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
    return (
        r"$\begin{array}{c}"
        + r" \\ ".join([f"{{{format_partition(p)}}}" for p in parts_list])
        + r"\end{array}$"
    )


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
        elif depth == 0 and (
            pl_tex[i:].startswith(" + ") or pl_tex[i:].startswith(" - ")
        ):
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
            all_terms.append(tokens[i] + tokens[i + 1])
        else:
            all_terms.append(tokens[i])

    lines = []
    for i in range(0, len(all_terms), terms_per_line):
        line = "".join(all_terms[i : i + terms_per_line])
        lines.append(line)

    if len(lines) == 1:
        return f"${lines[0]}$"
    else:
        return (
            r"$\begin{aligned} & " + r" \\ & ".join(lines) + r"\end{aligned}$"
        )


def generate_tikz_quiver(partitions, central_node_type):
    q = TRhoSigmaMerger.merge(partitions, central_node_type)
    ranges = get_tail_ranges(partitions, central_node_type)

    T = len(partitions)
    if T == 3:
        angles = [180, 0, 90]
    elif T == 4:
        angles = [180, 0, 90, 270]
    else:
        angles = [i * 360 / T for i in range(T)]

    tikz_nodes = []
    tikz_edges = []

    def get_N_val(n):
        if n.algebra == "SO":
            return 2 * n.rank + getattr(n, "epsilon", 0)
        elif n.algebra == "USp":
            return 2 * n.rank
        else:
            return n.rank

    def get_color(n):
        if n.algebra == "SO":
            return ",fill=red"
        elif n.algebra == "USp":
            return ",fill=blue"
        return ""

    c_node = q.nodes[0]
    N_val = get_N_val(c_node)
    color = get_color(c_node)
    tikz_nodes.append(
        f"\\node[node, label=below:{{${N_val}$}}{color}] (N0) at (0,0) {{}};"
    )

    for k, tail_nodes in enumerate(ranges):
        angle = angles[k]
        if 45 <= angle <= 135 or 225 <= angle <= 315:
            label_pos = "right"
        else:
            label_pos = "below"

        dist_step = 0.5
        if angle % 180 == 0:
            dist_step = 0.6
        elif angle % 180 == 90:
            dist_step = 0.4

        prev_node_id = "N0"
        for i, node_idx in enumerate(reversed(tail_nodes)):
            n = q.nodes[node_idx]
            N_val = get_N_val(n)
            color = get_color(n)
            dist = dist_step * (i + 1)
            node_id = f"N{node_idx}"
            tikz_nodes.append(
                f"\\node[node, label={label_pos}:{{${N_val}$}}{color}] ({node_id}) at ({angle}:{dist}) {{}};"
            )
            tikz_edges.append(f"\\draw ({prev_node_id}) -- ({node_id});")
            prev_node_id = node_id

    tikz_str = "\\begin{tikzpicture}[baseline=0,font=\\footnotesize]"
    tikz_str += "".join(tikz_nodes)
    tikz_str += "".join(tikz_edges)
    tikz_str += "\\end{tikzpicture}"

    return tikz_str


def generate_latex_table(json_files, central_node_type, label):
    t, w = sp.symbols("t w")

    all_data = []
    for json_path in json_files:
        with open(json_path, "r") as f:
            all_data.extend(json.load(f))

    # Sort by N (sum of first partition) ascending, then by CB descending
    all_data.sort(key=lambda row: (sum(row["partitions"][0]), -row["dim_CB"]))

    latex_code = []
    chunk_size = 50

    for i in range(0, len(all_data), chunk_size):
        chunk = all_data[i : i + chunk_size]

        latex_code.extend(
            [
                r"\begingroup",
                r" \small",
                r" \setlength{\tabcolsep}{4pt}",
                r" \pagestyle{empty}\renewcommand{\arraystretch}{1.2}",
                r" \begin{longtable}{c|c|c|c|c|c}",
                rf" \label{{{label}_{i // chunk_size}}} Partitions & Quiver & CB & Wr. Group & Wr. Order & PL \\",
                r" \hhline{=|=|=|=|=|=}",
                r" \endfirsthead",
                r" Partitions & Quiver & CB & Wr. Group & Wr. Order & PL \\",
                r" \hhline{=|=|=|=|=|=}",
                r" \endhead",
            ]
        )

        for row in chunk:
            parts_tex = format_partitions(row["partitions"])
            cb = row["dim_CB"]
            hb = row["dim_HB"]
            wr_order = row["wreathing_group_order"]

            tail_perms = []
            for elem in row["wreathing_group"]:
                if not elem:
                    tail_perms.append(Permutation(len(row["partitions"]) - 1))
                else:
                    t_perm = map_permutation_to_tails(
                        row["partitions"], central_node_type, elem
                    )
                    tail_perms.append(Permutation(t_perm))

            wr_group_tex = identify_group_and_format(
                tail_perms, len(row["partitions"])
            )

            pl_expr = sp.sympify(row["pl"])
            pl_tex = format_pl_latex(pl_expr)

            quiver_tex = generate_tikz_quiver(
                row["partitions"], central_node_type
            )

            latex_code.append(
                f" {parts_tex} & {quiver_tex} & ${cb}$ & {wr_group_tex} & ${wr_order}$ & {pl_tex} \\\\"
            )
            latex_code.append(r" \hline")

        latex_code.append(r" \end{longtable}")
        latex_code.append(r"\endgroup")

        if i + chunk_size < len(all_data):
            latex_code.append(r"\clearpage")

    return "\n".join(latex_code)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Convert Quiver Database JSON to LaTeX Tables"
    )
    parser.add_argument(
        "db_dir",
        help="Path to the databases directory",
        default="databases_unrefined/",
    )
    parser.add_argument(
        "--output",
        help="Path to save the generated LaTeX file",
        default="generated_tables.tex",
    )
    parser.add_argument(
        "--T",
        type=int,
        help="Number of partitions (tails) to filter by",
        default=None,
    )
    args = parser.parse_args()

    db_dir = args.db_dir
    if not os.path.isdir(db_dir):
        print(f"Directory {db_dir} not found.")
        exit(1)

    a_pattern = (
        f"A_star_*_T{args.T}_*.json" if args.T is not None else "A_star_*.json"
    )
    a_files = sorted(glob.glob(os.path.join(db_dir, a_pattern)))

    d_pattern = (
        f"D_star_*_T{args.T}_*.json" if args.T is not None else "D_star_*.json"
    )
    d_files = sorted(glob.glob(os.path.join(db_dir, d_pattern)))

    c_pattern = (
        f"C_star_*_T{args.T}_*.json" if args.T is not None else "C_star_*.json"
    )
    c_files = sorted(glob.glob(os.path.join(db_dir, c_pattern)))

    b_pattern = (
        f"B_star_*_T{args.T}_*.json" if args.T is not None else "B_star_*.json"
    )
    b_files = sorted(glob.glob(os.path.join(db_dir, b_pattern)))

    all_files = {"A": a_files, "D": d_files, "C": c_files, "B": b_files}

    t_values = set()
    for files in all_files.values():
        for f in files:
            m = re.search(r"_T(\d+)_", f)
            if m:
                t_values.add(int(m.group(1)))

    final_latex = []

    for T in sorted(list(t_values)):
        final_latex.append(f"\\section{{Tables for {T}-Punctured Spheres}}")

        a_for_T = [f for f in a_files if f"_T{T}_" in f]
        if a_for_T:
            final_latex.append(r"\subsection{A-type}")
            final_latex.append(
                generate_latex_table(a_for_T, "U", f"tbl:a_type-T{T}")
            )
            final_latex.append("\n")

        d_for_T = [f for f in d_files if f"_T{T}_" in f]
        if d_for_T:
            final_latex.append(r"\subsection{D-type}")
            final_latex.append(
                generate_latex_table(d_for_T, "SO_even", f"tbl:d_type-T{T}")
            )
            final_latex.append("\n")

        c_for_T = [f for f in c_files if f"_T{T}_" in f]
        if c_for_T:
            final_latex.append(r"\subsection{C-type}")
            final_latex.append(
                generate_latex_table(c_for_T, "USp", f"tbl:c_type-T{T}")
            )
            final_latex.append("\n")

        b_for_T = [f for f in b_files if f"_T{T}_" in f]
        if b_for_T:
            final_latex.append(r"\subsection{B-type}")
            final_latex.append(
                generate_latex_table(b_for_T, "SO_odd", f"tbl:b_type-T{T}")
            )
            final_latex.append("\n")

    tex_output = "\n".join(final_latex)

    if args.output:
        with open(args.output, "w") as f:
            f.write(tex_output)
        print(f"LaTeX tables saved to {args.output}")
    else:
        print(tex_output)
