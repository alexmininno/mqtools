r"""Compile wreathed star-quiver JSON databases into LaTeX `longtable` files.

Reads serialized JSON outputs from the $A$-, $B$-, $C$-, and $D$-type wreathed
star-quiver generators, identifies the induced permutation action of each
wreathing subgroup $\Gamma$ on the $T$ tails, renders radial TikZ quiver
diagrams, and formats the plethystic logarithm series into multi-page LaTeX
tables grouped by puncture count $T$.
"""

import argparse
import glob
import json
import os
import re
import sys
from collections import Counter

import sympy as sp
from sympy.combinatorics import Permutation, PermutationGroup

from mqtools import star_quiver, t_so_even, t_so_odd, t_su, t_usp, to_latex


def get_tail_ranges(
    rho_list: list[list[int]], central_node_type: str = "U"
) -> list[list[int]]:
    r"""Compute the contiguous node-index ranges of each tail in a star quiver.

    Args:
        rho_list (list[list[int]]): List of partitions $\rho^{(i)}$ defining
            the $T$ legs.
        central_node_type (str, optional): Central gauge algebra identifier
            (`"U"`, `"SO_even"`, `"USp"`, or `"SO_odd"`). Defaults to `"U"`.

    Returns:
        list[list[int]]: Node index lists in the merged star quiver (where node
        `0` is the central vertex) for each leg.

    Raises:
        ValueError: If `central_node_type` is not one of the supported
            classical types.
    """
    tail_builders = {
        "U": t_su,
        "SO_even": t_so_even,
        "USp": t_usp,
        "SO_odd": t_so_odd,
    }
    if central_node_type not in tail_builders:
        raise ValueError(f"Unknown central_node_type: {central_node_type}")
    tail_func = tail_builders[central_node_type]

    ranges: list[list[int]] = []
    current_idx = 1
    for rho in rho_list:
        sub_q = tail_func(rho)
        num_nodes = len(sub_q.nodes) - 1
        ranges.append(list(range(current_idx, current_idx + num_nodes)))
        current_idx += num_nodes
    return ranges


def map_permutation_to_tails(
    rho_list: list[list[int]],
    central_node_type: str,
    perm_cycles: list[list[int]] | list[tuple[int, ...]],
) -> list[int]:
    """Project a node-level automorphism permutation onto tail indices.

    Args:
        rho_list (list[list[int]]): List of tail partitions.
        central_node_type (str): Central gauge node family identifier.
        perm_cycles (list[list[int]] | list[tuple[int, ...]]): Disjoint cycle
            decomposition of the quiver automorphism on graph vertices.

    Returns:
        list[int]: Permutation image `[sigma(0), ..., sigma(T-1)]` of the $T$
        tails.
    """
    ranges = get_tail_ranges(rho_list, central_node_type)
    node_to_tail: dict[int, int] = {}
    for tail_idx, node_list in enumerate(ranges):
        for node in node_list:
            node_to_tail[node] = tail_idx

    tail_perm = list(range(len(rho_list)))
    for tail_idx, tail_nodes in enumerate(ranges):
        if not tail_nodes:
            continue
        first_node = tail_nodes[0]
        mapped_node = first_node
        for cycle in perm_cycles:
            if first_node in cycle:
                idx = cycle.index(first_node)
                mapped_node = cycle[(idx + 1) % len(cycle)]
                break
        if mapped_node != first_node:
            tail_perm[tail_idx] = node_to_tail[mapped_node]

    return tail_perm


def identify_group_and_format(perms: list[Permutation], num_tails: int) -> str:
    r"""Identify the isomorphism class of a tail permutation group in LaTeX.

    Args:
        perms (list[Permutation]): SymPy `Permutation` instances acting on
            $\{0, \dots, T-1\}$.
        num_tails (int): Total number of tails $T$.

    Returns:
        str: LaTeX string naming the finite group $\Gamma$ and its non-trivial
        tail orbits.
    """
    if not perms:
        return r"$\mathbb{Z}_1$"

    if not any(p.is_Identity for p in perms):
        perms.append(Permutation(num_tails - 1))

    grp = PermutationGroup(perms)
    order = grp.order()

    if order == 1:
        group_name = r"\mathbb{Z}_1"
    elif order == 2:
        group_name = r"\mathbb{Z}_2"
    elif order == 3:
        group_name = r"\mathbb{Z}_3"
    elif order == 4:
        if grp.is_abelian:
            max_order = max(p.order() for p in grp.elements)
            if max_order == 4:
                group_name = r"\mathbb{Z}_4"
            elif num_tails == 4:
                is_normal = all(
                    len(p.cyclic_form) == 2
                    for p in grp.elements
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
        group_name = r"\mathbb{Z}_6" if grp.is_abelian else r"S_3"
    elif order == 8:
        if grp.is_abelian:
            max_order = max(p.order() for p in grp.elements)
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

    orbit_strs = []
    for orbit in grp.orbits():
        if len(orbit) > 1:
            orbit_list = sorted(orbit)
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


def format_partition(part: list[int]) -> str:
    r"""Format a partition into exponential multiplicity notation.

    Args:
        part (list[int]): Integer partition $[p_1, p_2, \dots]$.

    Returns:
        str: Formatted string such as `"[2^{2}, 1^{4}]"`.
    """
    counts = Counter(part)
    elements = [
        f"{k}^{{{counts[k]}}}" if counts[k] > 1 else f"{k}"
        for k in sorted(counts.keys(), reverse=True)
    ]
    return "[" + ", ".join(elements) + "]"


def format_partitions(parts_list: list[list[int]]) -> str:
    """Format a list of tail partitions as a stacked LaTeX `array` block.

    Args:
        parts_list (list[list[int]]): List of integer partitions for the $T$
            legs.

    Returns:
        str: LaTeX math mode `array` string.
    """
    rows = r" \\ ".join(f"{{{format_partition(p)}}}" for p in parts_list)
    return r"$\begin{array}{c}" + rows + r"\end{array}$"


def _format_single_algebra_latex(alg_str: str) -> str:
    r"""Format a canonical Lie algebra string into LaTeX math notation.

    Args:
        alg_str (str): Canonical Lie algebra string such as `"E6"` or
            `"D4 + U1 + U1"`.

    Returns:
        str: LaTeX math string (without surrounding `$` delimiters).
    """
    factors = [f.strip() for f in alg_str.split("+") if f.strip()]
    tex_parts: list[str] = []
    for fac in factors:
        if fac == "U1":
            tex_parts.append(r"\mathfrak{u}(1)")
        else:
            m = re.fullmatch(r"([A-G])(\d+)", fac)
            if m:
                tex_parts.append(rf"{m.group(1)}_{{{m.group(2)}}}")
            else:
                tex_parts.append(fac)
    return r" \oplus ".join(tex_parts)


def format_algebra_cell(algebra: str, manifest_algebra: str) -> str:
    r"""Format enhanced and manifest global symmetry algebras in a stacked cell.

    Places the identified global symmetry algebra on the top line and the
    manifest subalgebra in parentheses on the line below.

    Args:
        algebra (str): Identified global symmetry algebra string.
        manifest_algebra (str): Manifest symmetry subalgebra string.

    Returns:
        str: LaTeX math mode `array` string, or `"-"` when `algebra` is empty.
    """
    if not algebra:
        return "-"
    alg_tex = _format_single_algebra_latex(algebra)
    if manifest_algebra:
        man_tex = _format_single_algebra_latex(manifest_algebra)
        return (
            r"$\begin{array}{c}"
            + alg_tex
            + r" \\ ("
            + man_tex
            + r")\end{array}$"
        )
    return rf"${alg_tex}$"


def format_pl_latex(pl_expr: sp.Expr, terms_per_line: int = 3) -> str:
    """Format a plethystic logarithm polynomial into a wrapped LaTeX block.

    Args:
        pl_expr (sp.Expr): Symbolic plethystic logarithm expression in $t$ (and
            optional discrete fugacity $w$).
        terms_per_line (int, optional): Maximum top-level additive terms per
            line before wrapping in an `aligned` environment. Defaults to 3.

    Returns:
        str: Inline LaTeX math string or multi-line `aligned` math block.
    """
    pl_tex = to_latex(pl_expr).replace("w", r"\omega")

    tokens: list[str] = []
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
            tokens.append(" + " if pl_tex[i:].startswith(" + ") else " - ")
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
    for idx in range(1, len(tokens), 2):
        if idx + 1 < len(tokens):
            all_terms.append(tokens[idx] + tokens[idx + 1])
        else:
            all_terms.append(tokens[idx])

    lines = [
        "".join(all_terms[idx : idx + terms_per_line])
        for idx in range(0, len(all_terms), terms_per_line)
    ]

    if len(lines) == 1:
        return f"${lines[0]}$"
    return r"$\begin{aligned} & " + r" \\ & ".join(lines) + r"\end{aligned}$"


def generate_tikz_quiver(
    partitions: list[list[int]], central_node_type: str
) -> str:
    """Render a star-shaped quiver with radial legs as an inline TikZ picture.

    Args:
        partitions (list[list[int]]): Tail partitions defining the star quiver.
        central_node_type (str): Central gauge node type (`"U"`, `"SO_even"`,
            `"USp"`, or `"SO_odd"`).

    Returns:
        str: LaTeX `tikzpicture` environment string.
    """
    q = star_quiver(partitions, central_node_type=central_node_type)
    ranges = get_tail_ranges(partitions, central_node_type)

    num_tails = len(partitions)
    if num_tails == 3:
        angles: list[float] = [180, 0, 90]
    elif num_tails == 4:
        angles = [180, 0, 90, 270]
    else:
        angles = [i * 360 / num_tails for i in range(num_tails)]

    def _get_color(alg: str) -> str:
        """Return the TikZ fill option for a gauge node algebra.

        Args:
            alg (str): Node algebra (`"U"`, `"SO"`, or `"USp"`).

        Returns:
            str: TikZ fill specification (`",fill=red"`, `",fill=blue"`, or
            `""`).
        """
        if alg == "SO":
            return ",fill=red"
        if alg == "USp":
            return ",fill=blue"
        return ""

    tikz_nodes: list[str] = []
    tikz_edges: list[str] = []

    c_node = q.nodes[0]
    c_color = _get_color(c_node.algebra)
    tikz_nodes.append(
        f"\\node[node, label=below:{{${c_node.N}$}}{c_color}] "
        "(N0) at (0,0) {};"
    )

    for k, tail_nodes in enumerate(ranges):
        angle = angles[k]
        label_pos = (
            "right" if (45 <= angle <= 135 or 225 <= angle <= 315) else "below"
        )

        dist_step = 0.5
        if angle % 180 == 0:
            dist_step = 0.6
        elif angle % 180 == 90:
            dist_step = 0.4

        prev_node_id = "N0"
        for i, node_idx in enumerate(reversed(tail_nodes)):
            nd = q.nodes[node_idx]
            color = _get_color(nd.algebra)
            dist = dist_step * (i + 1)
            node_id = f"N{node_idx}"
            tikz_nodes.append(
                f"\\node[node, label={label_pos}:{{${nd.N}$}}{color}] "
                f"({node_id}) at ({angle}:{dist}) {{}};"
            )
            tikz_edges.append(f"\\draw ({prev_node_id}) -- ({node_id});")
            prev_node_id = node_id

    return (
        "\\begin{tikzpicture}[baseline=0,font=\\footnotesize]"
        + "".join(tikz_nodes)
        + "".join(tikz_edges)
        + "\\end{tikzpicture}"
    )


def generate_latex_table(
    json_files: list[str], central_node_type: str, label: str
) -> str:
    """Compile JSON database files into chunked LaTeX `longtable` blocks.

    Args:
        json_files (list[str]): Paths to wreathed star-quiver JSON files.
        central_node_type (str): Central gauge node type (`"U"`, `"SO_even"`,
            `"USp"`, or `"SO_odd"`).
        label (str): Base LaTeX table label prefix.

    Returns:
        str: Concatenated LaTeX `longtable` source code.
    """
    all_data = []
    for json_path in json_files:
        with open(json_path) as f:
            all_data.extend(json.load(f))

    all_data.sort(key=lambda row: (sum(row["partitions"][0]), -row["dim_CB"]))

    latex_code: list[str] = []
    chunk_size = 50
    header_cols = (
        r"Partitions & Quiver & CB & Wr. Group & Wr. Order & "
        r"$\begin{array}{c}\text{Algebra} \\ (\text{Manifest})\end{array}$ & "
        r"$\begin{array}{c}\text{PL(HS)} \\ \text{PL(HWG)}\end{array}$ \\"
    )

    for i in range(0, len(all_data), chunk_size):
        chunk = all_data[i : i + chunk_size]

        latex_code.extend(
            [
                r"\begingroup",
                r" \small",
                r" \setlength{\tabcolsep}{4pt}",
                r" \pagestyle{empty}\renewcommand{\arraystretch}{1.2}",
                r" \begin{longtable}{c|c|c|c|c|c|c}",
                rf" \label{{{label}_{i // chunk_size}}} {header_cols}",
                r" \hhline{=|=|=|=|=|=|=}",
                r" \endfirsthead",
                f" {header_cols}",
                r" \hhline{=|=|=|=|=|=|=}",
                r" \endhead",
            ]
        )

        for row in chunk:
            parts_tex = format_partitions(row["partitions"])
            cb = row["dim_CB"]
            wr_order = row["wreathing_group_order"]

            tail_perms: list[Permutation] = []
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

            alg_cell_tex = format_algebra_cell(
                row.get("algebra", ""), row.get("manifest_algebra", "")
            )

            pl_expr = sp.sympify(row["pl"])
            pl_tex = format_pl_latex(pl_expr)

            pl_hwg_str = row.get("pl_hwg", "")
            if pl_hwg_str:
                pl_hwg_expr = sp.sympify(pl_hwg_str)
                raw_hwg_tex = to_latex(pl_hwg_expr)
                hwg_terms_per_line = 1 if r"\left(" in raw_hwg_tex else 3
                pl_hwg_tex = format_pl_latex(
                    pl_hwg_expr, terms_per_line=hwg_terms_per_line
                )
                pl_cell_tex = (
                    r"$\begin{array}{c}"
                    + pl_tex[1:-1]
                    + r" \\ "
                    + pl_hwg_tex[1:-1]
                    + r"\end{array}$"
                )
            else:
                pl_cell_tex = pl_tex

            quiver_tex = generate_tikz_quiver(
                row["partitions"], central_node_type
            )

            latex_code.append(
                f" {parts_tex} & {quiver_tex} & ${cb}$ & "
                f"{wr_group_tex} & ${wr_order}$ & {alg_cell_tex} & "
                f"{pl_cell_tex} \\\\"
            )
            latex_code.append(r" \hline")

        latex_code.append(r" \end{longtable}")
        latex_code.append(r"\endgroup")

        if i + chunk_size < len(all_data):
            latex_code.append(r"\clearpage")

    return "\n".join(latex_code)


def main() -> None:
    """Parse command-line arguments and write the combined LaTeX tables."""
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
        sys.exit(1)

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

    t_values: set[int] = set()
    for files in all_files.values():
        for fname in files:
            m = re.search(r"_T(\d+)_", fname)
            if m:
                t_values.add(int(m.group(1)))

    final_latex: list[str] = []

    for num_tails in sorted(t_values):
        final_latex.append(
            f"\\section{{Tables for {num_tails}-Punctured Spheres}}"
        )

        a_for_t = [f for f in a_files if f"_T{num_tails}_" in f]
        if a_for_t:
            final_latex.append(r"\subsection{A-type}")
            final_latex.append(
                generate_latex_table(a_for_t, "U", f"tbl:a_type-T{num_tails}")
            )
            final_latex.append("\n")

        d_for_t = [f for f in d_files if f"_T{num_tails}_" in f]
        if d_for_t:
            final_latex.append(r"\subsection{D-type}")
            final_latex.append(
                generate_latex_table(
                    d_for_t, "SO_even", f"tbl:d_type-T{num_tails}"
                )
            )
            final_latex.append("\n")

        c_for_t = [f for f in c_files if f"_T{num_tails}_" in f]
        if c_for_t:
            final_latex.append(r"\subsection{C-type}")
            final_latex.append(
                generate_latex_table(c_for_t, "USp", f"tbl:c_type-T{num_tails}")
            )
            final_latex.append("\n")

        b_for_t = [f for f in b_files if f"_T{num_tails}_" in f]
        if b_for_t:
            final_latex.append(r"\subsection{B-type}")
            final_latex.append(
                generate_latex_table(
                    b_for_t, "SO_odd", f"tbl:b_type-T{num_tails}"
                )
            )
            final_latex.append("\n")

    tex_output = "\n".join(final_latex)

    if args.output:
        with open(args.output, "w") as f:
            f.write(tex_output)
        print(f"LaTeX tables saved to {args.output}")
    else:
        print(tex_output)


if __name__ == "__main__":
    main()
