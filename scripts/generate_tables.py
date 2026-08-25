import json
import argparse
import sympy as sp
from collections import Counter
from mqtools.hilbert_series.utils.utils import to_latex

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

def format_wreathing_group(wg):
    if not wg:
        return r"$\ID$"
    elements_tex = []
    for elem in wg:
        if not elem:
            elements_tex.append(r"\ID")
        else:
            cycles_str = "".join([f"({ ' '.join(map(str, cycle)) })" for cycle in elem])
            elements_tex.append(cycles_str)
    return r"$\begin{array}{c}" + r" \\ ".join(elements_tex) + r"\end{array}$"

def generate_latex_table(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)
    
    t, w = sp.symbols("t w")
    
    latex_code = [
        r"\begingroup",
        r" \small",
        r" \setlength{\tabcolsep}{4pt}",
        r" \pagestyle{empty}\renewcommand{\arraystretch}{1.2}",
        r" \begin{longtable}{c|c|c|c|c|c|c}",
        r" \label{tbl:generated_table} Partitions & CB & HB & Wr. Group & Wr. Order & HS & PL \\",
        r" \hhline{=|=|=|=|=|=|=}",
        r" \endfirsthead",
        r" Partitions & CB & HB & Wr. Group & Wr. Order & HS & PL \\",
        r" \hhline{=|=|=|=|=|=|=}",
        r" \endhead"
    ]
    
    for row in data:
        parts_tex = format_partitions(row["partitions"])
        cb = row["dim_CB"]
        hb = row["dim_HB"]
        wr_order = row["wreathing_group_order"]
        wr_group_tex = format_wreathing_group(row["wreathing_group"])
        
        # Parse HS and PL back to sympy to convert to LaTeX
        hs_expr = sp.sympify(row["hilbert_series"])
        pl_expr = sp.sympify(row["pl"])
        
        hs_tex = f"${to_latex(hs_expr)}$"
        pl_tex = f"${to_latex(pl_expr)}$"
        
        latex_code.append(f" {parts_tex} & ${cb}$ & ${hb}$ & {wr_group_tex} & ${wr_order}$ & {hs_tex} & {pl_tex} \\\\")
        latex_code.append(r" \hline")
        
    latex_code.append(r" \end{longtable}")
    latex_code.append(r"\endgroup")
    
    return "\n".join(latex_code)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert Quiver Database JSON to LaTeX Table")
    parser.add_argument("input", help="Path to the JSON database file")
    parser.add_argument("--output", help="Path to save the generated LaTeX file", default=None)
    args = parser.parse_args()
    
    tex_output = generate_latex_table(args.input)
    
    if args.output:
        with open(args.output, "w") as f:
            f.write(tex_output)
        print(f"LaTeX table saved to {args.output}")
    else:
        print(tex_output)
