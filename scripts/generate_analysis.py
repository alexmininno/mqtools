"""Analyze N-scaling symmetry patterns across wreathed star-quiver databases.

Groups star-shaped quivers across increasing rank/size parameter `N` at fixed
puncture count `T` and classical central gauge family (`A`, `B`, `C`, or `D`)
by their functional partition templates `rho^(i)(N)` and canonical wreathing
subgroup `Gamma` (up to relabeling of identical partition legs). Identifies
asymptotic `N`-dependent closed-form formulas and low-`N` enhancements for both
the Coulomb branch global symmetry algebra (`algebra`) and the manifest
balanced-node subalgebra (`manifest_algebra`), as well as theories and families
with no continuous global symmetry at all. Outputs both Markdown and LaTeX
reports.
"""

import argparse
import functools
import glob
import itertools
import math
import os
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from fractions import Fraction
from typing import Any


try:
    from scripts.generate_tables import (
        _format_single_algebra_lines,
        classify_4d_wreathing,
        identify_group_and_format,
        load_json_database,
        map_permutation_to_tails,
    )
except ModuleNotFoundError:
    from generate_tables import (  # type: ignore[no-redef]
        _format_single_algebra_lines,
        classify_4d_wreathing,
        identify_group_and_format,
        load_json_database,
        map_permutation_to_tails,
    )

_ALLOWED_SLOPES = {
    Fraction(0),
    Fraction(1, 2),
    Fraction(1),
    Fraction(2),
}


def math_lcm(a: int, b: int) -> int:
    """Compute the least common multiple of two positive integers.

    Args:
        a (int): First integer.
        b (int): Second integer.

    Returns:
        int: Least common multiple of `a` and `b`.
    """
    return abs(a * b) // math.gcd(a, b)


def _format_linear_expr_latex(
    slope: Fraction, intercept: Fraction, var: str = "N"
) -> str:
    """Format an affine-linear expression `slope * N + intercept` in LaTeX.

    Args:
        slope (Fraction): Rational coefficient of `var`.
        intercept (Fraction): Rational constant term.
        var (str, optional): Variable symbol. Defaults to `"N"`.

    Returns:
        str: Compact LaTeX math string for the linear expression.
    """
    if slope == 0:
        return str(intercept)

    if slope.denominator == 1:
        m = slope.numerator
        b = intercept.numerator if intercept.denominator == 1 else None
        if b is not None:
            if m == 1:
                term = var
            elif m == -1:
                term = f"-{var}"
            else:
                term = f"{m}{var}"
            if b == 0:
                return term
            if b > 0:
                return f"{term}+{b}"
            return f"{term}{b}"

    d = math_lcm(slope.denominator, intercept.denominator)
    a = int(slope * d)
    b = int(intercept * d)
    if a == 1:
        num = var
    elif a == -1:
        num = f"-{var}"
    else:
        num = f"{a}{var}"
    if b > 0:
        num = f"{num}+{b}"
    elif b < 0:
        num = f"{num}{b}"
    if d == 1:
        return num
    if b == 0:
        return f"{num}/{d}"
    return f"({num})/{d}"


def partition_to_tail_padded_template(part: Sequence[int], family: str) -> str:
    """Map an integer partition at rank `N` to its tail-padded template.

    For `A`, `C`, and `D` families, pads fixed parts `p_i > 1` with `1^{M - C}`
    (where `M = N` for `A, D` and `M = N + 1` for `C`). For `B` family, where
    all good leg partitions consist of even parts `>= 2` summing to `M = N - 1`,
    pads fixed parts `p_i > 2` with `2^{(N - 1 - C)/2}`.

    Args:
        part (Sequence[int]): Concrete integer partition.
        family (str): Classical family identifier (`"A"`, `"B"`, `"C"`, `"D"`).

    Returns:
        str: Symbolic partition template string as a function of `N`.
    """
    if family == "B":
        above = [p for p in part if p > 2]
        c = sum(above)
        counts = Counter(above)
        prefix = [
            f"{k}^{{{counts[k]}}}" if counts[k] > 1 else f"{k}"
            for k in sorted(counts.keys(), reverse=True)
        ]
        exp_str = _format_linear_expr_latex(
            Fraction(1, 2), Fraction(-(c + 1), 2), "N"
        )
        prefix.append(f"2^{{{exp_str}}}")
        return "[" + ", ".join(prefix) + "]"

    non_ones = [p for p in part if p > 1]
    c = sum(non_ones)
    counts = Counter(non_ones)
    prefix = [
        f"{k}^{{{counts[k]}}}" if counts[k] > 1 else f"{k}"
        for k in sorted(counts.keys(), reverse=True)
    ]
    delta = 1 if family == "C" else 0
    exp_str = _format_linear_expr_latex(Fraction(1), Fraction(delta - c), "N")
    prefix.append(f"1^{{{exp_str}}}")
    return "[" + ", ".join(prefix) + "]"


def partition_to_leading_part_template(
    part: Sequence[int], family: str
) -> str | None:
    """Map an integer partition to a leading-part template `[M - c, suffix]`.

    Requires `part[0] > part[1]` (unique strictly largest part) and
    `part[0] >= 2` so the leading part genuinely scales with `N` while the
    remaining suffix `part[1:]` stays fixed.

    Args:
        part (Sequence[int]): Concrete integer partition.
        family (str): Classical family identifier (`"A"`, `"B"`, `"C"`, `"D"`).

    Returns:
        str | None: Symbolic leading-part template string, or `None` if `part`
        does not have a unique strictly largest part.
    """
    if not part or part[0] < 2:
        return None
    if len(part) >= 2 and part[0] == part[1]:
        return None
    suffix = list(part[1:])
    c = sum(suffix)
    delta = 1 if family == "C" else (-1 if family == "B" else 0)
    lead_str = _format_linear_expr_latex(Fraction(1), Fraction(delta - c), "N")
    counts = Counter(suffix)
    rest = [
        f"{k}^{{{counts[k]}}}" if counts[k] > 1 else f"{k}"
        for k in sorted(counts.keys(), reverse=True)
    ]
    return "[" + ", ".join([lead_str, *rest]) + "]"


@functools.cache
def _canonicalize_wreathing_subgroup(
    template_tuple: tuple[str, ...],
    tail_perms: tuple[tuple[int, ...], ...],
) -> tuple[tuple[str, ...], tuple[tuple[int, ...], ...]] | None:
    """Canonicalize a template tuple and subgroup up to leg relabeling.

    Sorts `template_tuple` canonically, verifies that every permutation in
    `tail_perms` preserves the symbolic template of each tail, and returns the
    lexicographically minimal conjugate subgroup under the stabilizer of
    `template_tuple` in `S_T`.

    Args:
        template_tuple (tuple[str, ...]): Symbolic partition templates for the
            `T` tails.
        tail_perms (tuple[tuple[int, ...], ...]): Closed subgroup of 0-based
            tail permutations `(sigma(0), ..., sigma(T-1))`.

    Returns:
        tuple[tuple[str, ...], tuple[tuple[int, ...], ...]] | None: Pair
        `(sorted_templates, canonical_tail_perms)`, or `None` if `tail_perms`
        permutes tails carrying distinct symbolic templates.
    """
    num_tails = len(template_tuple)
    for sigma in tail_perms:
        for i in range(num_tails):
            if template_tuple[i] != template_tuple[sigma[i]]:
                return None

    order = sorted(range(num_tails), key=lambda i: template_tuple[i])
    inv_order = [0] * num_tails
    for new_pos, old_pos in enumerate(order):
        inv_order[old_pos] = new_pos
    sorted_templates = tuple(template_tuple[old_pos] for old_pos in order)

    relabelled_perms = [
        tuple(inv_order[sigma[order[new_i]]] for new_i in range(num_tails))
        for sigma in tail_perms
    ]

    blocks: list[list[int]] = []
    i = 0
    while i < num_tails:
        j = i + 1
        while j < num_tails and sorted_templates[j] == sorted_templates[i]:
            j += 1
        blocks.append(list(range(i, j)))
        i = j

    block_perms_lists = [list(itertools.permutations(b)) for b in blocks]
    best_conj: tuple[tuple[int, ...], ...] | None = None

    for combo in itertools.product(*block_perms_lists):
        pi = [0] * num_tails
        pi_inv = [0] * num_tails
        for b, b_perm in zip(blocks, combo, strict=True):
            for src, dst in zip(b, b_perm, strict=True):
                pi[src] = dst
                pi_inv[dst] = src
        conj = tuple(
            sorted(
                tuple(pi[sigma[pi_inv[k]]] for k in range(num_tails))
                for sigma in relabelled_perms
            )
        )
        if best_conj is None or conj < best_conj:
            best_conj = conj

    assert best_conj is not None
    return sorted_templates, best_conj


def _parse_algebra_factors(alg_str: str) -> tuple[list[tuple[str, int]], int]:
    """Parse an algebra string into simple `(series, rank)` factors and `U1`s.

    Unpacks the semisimple algebra `D2` into its two simple ideals
    `("A", 1), ("A", 1)` so that unitary balanced nodes are represented
    uniformly while allowing orthogonal/D-series normalizers to re-pair
    `A1 + A1 -> D2` when needed.

    Args:
        alg_str (str): Canonical algebra string (e.g. `"A3 + A3 + U1"`).

    Returns:
        tuple[list[tuple[str, int]], int]: Pair `(simple_factors, u1_count)`.
    """
    if not alg_str or not alg_str.strip():
        return [], 0
    simple: list[tuple[str, int]] = []
    u1_count = 0
    for raw in alg_str.split("+"):
        tok = raw.strip()
        if not tok:
            continue
        if tok == "U1":
            u1_count += 1
        elif tok == "D2":
            simple.append(("A", 1))
            simple.append(("A", 1))
        else:
            m = re.fullmatch(r"([A-G])(\d+)", tok)
            if m:
                simple.append((m.group(1), int(m.group(2))))
            else:
                simple.append((tok, 0))
    simple.sort(key=lambda x: (x[0], x[1]))
    return simple, u1_count


def _normalize_simple_factors_for_target_types(
    simple: list[tuple[str, int]],
    target_types: tuple[str, ...],
    allow_a0: bool = False,
) -> list[tuple[str, int]] | None:
    """Attempt to rewrite low-rank classical factors to match `target_types`.

    Applies standard low-rank Lie algebra isomorphisms:
    - `D2 <-> A1 + A1`
    - `D3 <-> A3`
    - `B1 <-> A1`, `C1 <-> A1`
    - `B2 <-> C2`
    When `allow_a0=True` (at the lowest `N` of a suffix), also allows padding
    missing `"A"` factors with `("A", 0)` to represent balanced `A_{N-c}`
    chains of length zero at boundary `N = c`.

    Args:
        simple (list[tuple[str, int]]): Simple factors `(series, rank)`.
        target_types (tuple[str, ...]): Target sorted tuple of series letters.
        allow_a0 (bool, optional): Whether to allow `("A", 0)` padding for
            vanishing `A_{N-c}` factors. Defaults to False.

    Returns:
        list[tuple[str, int]] | None: Rewritten sorted factor list matching
        `target_types`, or `None` if no low-rank isomorphism matches.
    """
    if tuple(s for s, _ in simple) == target_types:
        return list(simple)

    a1_count = sum(1 for s, r in simple if s == "A" and r == 1)
    non_a1 = [(s, r) for s, r in simple if not (s == "A" and r == 1)]
    target_counts = Counter(target_types)

    for num_d2_from_a1 in range(a1_count // 2 + 1):
        rem_a1 = a1_count - 2 * num_d2_from_a1
        base_list = non_a1 + [("D", 2)] * num_d2_from_a1 + [("A", 1)] * rem_a1
        options_per_factor: list[list[list[tuple[str, int]]]] = []
        for s, r in base_list:
            opts: list[list[tuple[str, int]]] = [[(s, r)]]
            if s == "A" and r == 1:
                opts.extend([[("B", 1)], [("C", 1)]])
            elif s == "A" and r == 3:
                opts.append([("D", 3)])
            elif s == "B" and r == 2:
                opts.append([("C", 2)])
            elif s == "C" and r == 2:
                opts.append([("B", 2)])
            elif s == "D" and r == 2:
                opts.append([("A", 1), ("A", 1)])
            elif s == "D" and r == 3:
                opts.append([("A", 3)])
            options_per_factor.append(opts)

        for choice in itertools.product(*options_per_factor):
            cand: list[tuple[str, int]] = []
            for piece in choice:
                cand.extend(piece)
            if allow_a0 and len(cand) < len(target_types):
                cand_counts = Counter(s for s, _ in cand)
                diff = target_counts - cand_counts
                extra = cand_counts - target_counts
                if not extra and set(diff.keys()) <= {"A"}:
                    cand = cand + [("A", 0)] * diff["A"]
            cand_sorted = sorted(cand, key=lambda x: (x[0], x[1]))
            if tuple(s for s, _ in cand_sorted) == target_types:
                return cand_sorted

    return None


def _candidate_so_dimension_lists(
    simple: list[tuple[str, int]],
) -> list[list[int]]:
    """Enumerate valid `so(m)` dimension lists for `simple`.

    Args:
        simple (list[tuple[str, int]]): Simple factors `(series, rank)`.

    Returns:
        list[list[int]]: Candidate sorted `so(m)` dimension lists.
    """
    if not simple:
        return []
    a1_count = sum(1 for s, r in simple if s == "A" and r == 1)
    others = [(s, r) for s, r in simple if not (s == "A" and r == 1)]
    dims_base: list[int] = []
    for s, r in others:
        if s == "B":
            dims_base.append(2 * r + 1)
        elif s == "D":
            dims_base.append(2 * r)
        elif s == "A" and r == 3:
            dims_base.append(6)
        else:
            return []

    results: list[list[int]] = []
    for num_so4 in range(a1_count // 2 + 1):
        rem_so3 = a1_count - 2 * num_so4
        results.append(sorted(dims_base + [4] * num_so4 + [3] * rem_so3))
    return results


def _fit_linear_sequence(
    n_vals: Sequence[int], y_vals: Sequence[int]
) -> tuple[Fraction, Fraction] | None:
    """Check if `(n_vals, y_vals)` lies on a line `y = slope * N + intercept`.

    Args:
        n_vals (Sequence[int]): Sequence of `N` values (`len >= 2`).
        y_vals (Sequence[int]): Corresponding integer ranks or multiplicities.

    Returns:
        tuple[Fraction, Fraction] | None: `(slope, intercept)` if colinear with
        `slope in _ALLOWED_SLOPES`, else `None`.
    """
    if len(n_vals) < 2:
        return None
    slope = Fraction(y_vals[1] - y_vals[0], n_vals[1] - n_vals[0])
    if slope not in _ALLOWED_SLOPES:
        return None
    intercept = Fraction(y_vals[0]) - slope * n_vals[0]
    for n, y in zip(n_vals[2:], y_vals[2:], strict=True):
        if slope * n + intercept != y:
            return None
    return slope, intercept


def _try_fit_suffix(
    points: list[tuple[int, str]],
    start_idx: int = 0,
) -> str | None:
    """Attempt to fit a closed-form `N`-formula to `points = [(N, alg), ...]`.

    Args:
        points (list[tuple[int, str]]): Sequence of `(N, alg_str)` pairs with
            `len(points) >= 2`.
        start_idx (int, optional): Starting index of `points` within the full
            trajectory. Defaults to 0.

    Returns:
        str | None: LaTeX math string for the fitted `N`-dependent algebra
        formula (without `$` delimiters), or `None` if `points` does not follow
        a valid physical linear law.
    """
    n_vals = [p[0] for p in points]
    alg_strs = [p[1] for p in points]

    if all(a == "" for a in alg_strs):
        return r"\text{None}"
    if any(a == "" for a in alg_strs):
        return None

    if len(set(alg_strs)) == 1:
        return " ".join(
            _format_single_algebra_lines(alg_strs[0], max_factors_per_line=10)
        )

    dn = n_vals[1] - n_vals[0]
    parsed = [_parse_algebra_factors(a) for a in alg_strs]
    u1_vals = [u for _, u in parsed]
    u1_fit = _fit_linear_sequence(n_vals, u1_vals)
    if u1_fit is None:
        return None
    if len(points) == 2:
        max_du1 = 1 if start_idx > 1 else 4
        if u1_fit[0] * dn not in set(range(max_du1 + 1)):
            return None

    target_simple = parsed[-1][0]
    target_types = tuple(s for s, _ in target_simple)

    aligned_simples: list[list[tuple[str, int]]] = []
    all_aligned = True
    for pt_idx, (simple, _) in enumerate(parsed):
        if len(points) == 2 and start_idx > 1:
            rewritten = (
                list(simple)
                if tuple(s for s, _ in simple) == target_types
                else None
            )
        else:
            rewritten = _normalize_simple_factors_for_target_types(
                simple, target_types, allow_a0=(pt_idx == 0)
            )
        if rewritten is None:
            all_aligned = False
            break
        aligned_simples.append(rewritten)

    if all_aligned and target_types:
        num_factors = len(target_types)
        factor_fits: list[tuple[str, Fraction, Fraction]] = []
        valid = True
        for idx in range(num_factors):
            s_letter = target_types[idx]
            r_seq = [al[idx][1] for al in aligned_simples]
            fit = _fit_linear_sequence(n_vals, r_seq)
            if fit is None:
                valid = False
                break
            sl, inter = fit
            if r_seq[0] == 0 and sl * dn != 1:
                valid = False
                break
            if len(points) == 2:
                delta_r = sl * dn
                allowed_dr = (
                    {0, 1, 2} if (start_idx == 0 and dn == 1) else {0, 1}
                )
                if delta_r not in allowed_dr:
                    valid = False
                    break
            factor_fits.append((s_letter, sl, inter))

        if valid:
            counts = Counter(factor_fits)
            ordered_unique = list(dict.fromkeys(factor_fits))
            tex_parts: list[str] = []
            for s_letter, sl, inter in ordered_unique:
                mult = counts[(s_letter, sl, inter)]
                rk_tex = _format_linear_expr_latex(sl, inter, "N")
                base = rf"{s_letter}_{{{rk_tex}}}"
                if mult > 1:
                    tex_parts.append(rf"{base}^{{\oplus {mult}}}")
                else:
                    tex_parts.append(base)
            u_sl, u_in = u1_fit
            if u_sl != 0 or u_in != 0:
                u_tex = _format_linear_expr_latex(u_sl, u_in, "N")
                if u_tex == "1":
                    tex_parts.append(r"\mathfrak{u}(1)")
                else:
                    tex_parts.append(rf"\mathfrak{{u}}(1)^{{\oplus {u_tex}}}")
            return r" \oplus ".join(tex_parts)

    cand_lists = [_candidate_so_dimension_lists(s) for s, _ in parsed]
    if all(cand_lists):
        target_lens = {len(c) for c in cand_lists[-1]}
        for k_len in sorted(target_lens):
            filtered = [
                [c for c in cands if len(c) == k_len] for cands in cand_lists
            ]
            if not all(filtered):
                continue
            for combo in itertools.product(*filtered):
                so_fits: list[tuple[Fraction, Fraction]] = []
                ok = True
                for idx in range(k_len):
                    m_seq = [c[idx] for c in combo]
                    fit = _fit_linear_sequence(n_vals, m_seq)
                    if fit is None:
                        ok = False
                        break
                    if len(points) == 2 and fit[0] * dn not in {0, 1, 2}:
                        ok = False
                        break
                    so_fits.append(fit)
                if ok:
                    counts = Counter(so_fits)
                    ordered_unique = list(dict.fromkeys(so_fits))
                    tex_parts = []
                    for sl, inter in ordered_unique:
                        mult = counts[(sl, inter)]
                        dim_tex = _format_linear_expr_latex(sl, inter, "N")
                        base = rf"\mathfrak{{so}}({dim_tex})"
                        if mult > 1:
                            tex_parts.append(rf"{base}^{{\oplus {mult}}}")
                        else:
                            tex_parts.append(base)
                    u_sl, u_in = u1_fit
                    if u_sl != 0 or u_in != 0:
                        u_tex = _format_linear_expr_latex(u_sl, u_in, "N")
                        if u_tex == "1":
                            tex_parts.append(r"\mathfrak{u}(1)")
                        else:
                            tex_parts.append(
                                rf"\mathfrak{{u}}(1)^{{\oplus {u_tex}}}"
                            )
                    return r" \oplus ".join(tex_parts)

    return None


def analyze_algebra_sequence(
    n_to_alg: dict[int, str],
) -> dict[str, Any]:
    """Fit an asymptotic `N`-pattern and identify low-`N` exceptions.

    Tests suffixes of `sorted(n_to_alg.items())` from longest (`all N`) down to
    the last 2 `N`-points to find the maximal asymptotic regime `N >= N_0`
    governed by a closed-form linear rank/multiplicity law.

    Args:
        n_to_alg (dict[int, str]): Mapping `{N: algebra_str}`.

    Returns:
        dict[str, Any]: Dictionary with keys:
        - `"pattern_latex"`: Closed-form LaTeX formula or progression.
        - `"asymptotic_start_N"`: First `N` of the fitted asymptotic suffix, or
          `None` if no closed-form pattern matched.
        - `"exceptions"`: Dict `{N: alg_str}` for `N < asymptotic_start_N`.
        - `"all_none"`: `True` if every `N` has `alg_str == ""`.
        - `"has_none"`: `True` if at least one `N` has `alg_str == ""`.
    """
    points = sorted(n_to_alg.items())
    all_none = all(a == "" for _, a in points)
    has_none = any(a == "" for _, a in points)

    if all_none:
        return {
            "pattern_latex": r"\text{None}",
            "asymptotic_start_N": points[0][0] if points else None,
            "exceptions": {},
            "all_none": True,
            "has_none": True,
        }

    for start_idx in range(len(points) - 1):
        suffix = points[start_idx:]
        fit_tex = _try_fit_suffix(suffix, start_idx=start_idx)
        if fit_tex is not None:
            exceptions = dict(points[:start_idx])
            return {
                "pattern_latex": fit_tex,
                "asymptotic_start_N": suffix[0][0],
                "exceptions": exceptions,
                "all_none": False,
                "has_none": has_none,
            }

    prog_parts = []
    for n, a in points:
        a_tex = (
            " ".join(_format_single_algebra_lines(a, max_factors_per_line=10))
            if a
            else r"\text{None}"
        )
        prog_parts.append(rf"N={n}:\,{a_tex}")
    return {
        "pattern_latex": r";\; ".join(prog_parts),
        "asymptotic_start_N": None,
        "exceptions": {},
        "all_none": False,
        "has_none": has_none,
    }


def _latex_to_markdown_math(tex: str) -> str:
    """Wrap a raw LaTeX math formula in `$...$` for Markdown tables.

    Args:
        tex (str): LaTeX math string without `$` delimiters.

    Returns:
        str: Markdown math string.
    """
    if not tex or tex == "-":
        return "-"
    if tex.startswith("$") and tex.endswith("$"):
        return tex
    return f"${tex}$"


TrajectoryMap = dict[
    tuple[tuple[str, ...], tuple[tuple[int, ...], ...]],
    dict[int, dict[str, Any]],
]


def collect_trajectories_for_family(
    files: list[str],
    family: str,
    central_node_type: str,
    mode: str = "tail_padded",
) -> tuple[TrajectoryMap, dict[int, dict[str, int]]]:
    """Collect canonical `(template_tuple, wreathing_group)` trajectories.

    Args:
        files (list[str]): Sorted JSON database file paths for `(T, family)`.
        family (str): Classical family (`"A"`, `"B"`, `"C"`, `"D"`).
        central_node_type (str): Central gauge node type (`"U"`, `"SO_odd"`,
            `"USp"`, `"SO_even"`).
        mode (str, optional): Template extraction mode (`"tail_padded"` or
            `"leading_part"`). Defaults to `"tail_padded"`.

    Returns:
        tuple[TrajectoryMap, dict[int, dict[str, int]]]: Pair
        `(trajectories, per_n_stats)` where
        `trajectories[(tmpl_tuple, canon_perms)][N]` holds the record metadata
        and `per_n_stats[N]` holds summary counts at rank `N`.
    """
    trajectories: TrajectoryMap = defaultdict(dict)
    per_n_stats: dict[int, dict[str, int]] = {}

    for fpath in files:
        m = re.search(r"_N(\d+)_", os.path.basename(fpath))
        if not m:
            continue
        n_val = int(m.group(1))
        rows = load_json_database(fpath)
        if not rows:
            continue

        n_total = len(rows)
        n_no_sym = 0
        n_enhanced = 0
        seen_canon_at_n: set[
            tuple[tuple[str, ...], tuple[tuple[int, ...], ...]]
        ] = set()
        canon_no_sym = 0
        canon_enhanced = 0
        canon_4d_af = 0
        canon_4d_pa = 0
        canon_s_dual = 0

        for row in rows:
            alg = row.get("algebra", "")
            man = row.get("manifest_algebra", "")
            if not alg and not man:
                n_no_sym += 1
            elif alg != man:
                n_enhanced += 1

            parts = row["partitions"]
            num_tails = len(parts)

            if mode == "tail_padded":
                raw_tmpls = tuple(
                    partition_to_tail_padded_template(p, family) for p in parts
                )
            elif mode == "leading_part":
                cand_tmpls: list[str] = []
                has_leading = False
                ok = True
                for p in parts:
                    is_min_leg = (family != "B" and all(x == 1 for x in p)) or (
                        family == "B" and all(x == 2 for x in p)
                    )
                    if is_min_leg:
                        cand_tmpls.append(
                            partition_to_tail_padded_template(p, family)
                        )
                    else:
                        lt = partition_to_leading_part_template(p, family)
                        if lt is None:
                            ok = False
                            break
                        cand_tmpls.append(lt)
                        has_leading = True
                if not ok or not has_leading:
                    continue
                raw_tmpls = tuple(cand_tmpls)
            else:
                raise ValueError(f"Unknown mode: {mode}")

            tail_perms = tuple(
                sorted(
                    {
                        tuple(range(num_tails))
                        if not elem
                        else tuple(
                            map_permutation_to_tails(
                                parts, central_node_type, elem
                            )
                        )
                        for elem in row["wreathing_group"]
                    }
                )
            )

            canon_res = _canonicalize_wreathing_subgroup(raw_tmpls, tail_perms)
            if canon_res is None:
                continue
            key = canon_res
            sorted_parts = sorted(parts, key=lambda p: tuple(p))
            info_4d = classify_4d_wreathing(list(key[1]), sorted_parts)

            if key not in seen_canon_at_n:
                seen_canon_at_n.add(key)
                if not alg and not man:
                    canon_no_sym += 1
                elif alg != man:
                    canon_enhanced += 1
                if info_4d["is_4d_realized"]:
                    if info_4d["anomaly_free"]:
                        canon_4d_af += 1
                    else:
                        canon_4d_pa += 1
                else:
                    canon_s_dual += 1

            if n_val not in trajectories[key]:
                trajectories[key][n_val] = {
                    "algebra": alg,
                    "manifest_algebra": man,
                    "dim_CB": row["dim_CB"],
                    "dim_HB": row.get("dim_HB", 0),
                    "wreathing_group_order": row["wreathing_group_order"],
                    "concrete_partitions": sorted_parts,
                    "info_4d": info_4d,
                }

        per_n_stats[n_val] = {
            "raw_rows": n_total,
            "raw_no_sym": n_no_sym,
            "raw_enhanced": n_enhanced,
            "canon_classes": len(seen_canon_at_n),
            "canon_4d_af": canon_4d_af,
            "canon_4d_pa": canon_4d_pa,
            "canon_s_dual": canon_s_dual,
            "canon_no_sym": canon_no_sym,
            "canon_enhanced": canon_enhanced,
        }

    return trajectories, per_n_stats


def _format_group_inline_latex(
    canon_perms: tuple[tuple[int, ...], ...], num_tails: int
) -> str:
    """Format a canonical tail subgroup into a single-line LaTeX string.

    Args:
        canon_perms (tuple[tuple[int, ...], ...]): Canonical 0-based tail
            permutation tuples.
        num_tails (int): Number of tails `T`.

    Returns:
        str: Single-line LaTeX representation of the wreathing group and its
        tail orbits (with `$` delimiters).
    """
    box = identify_group_and_format(list(canon_perms), num_tails)
    m = re.fullmatch(
        r"\$\\begin\{array\}\{c\}(.*?) \\\\ (.*?)\\end\{array\}\$", box
    )
    if m:
        return rf"${m.group(1)}\; {m.group(2)}$"
    return box


def _wrap_oplus_latex(expr_tex: str, max_per_line: int = 3) -> list[str]:
    r"""Wrap a top-level `\oplus`-separated LaTeX algebra expression.

    Splits only on `\oplus` tokens at brace depth 0 so exponents such as
    `^{\oplus 2}` or `^{\oplus N-5}` are never broken across lines.

    Args:
        expr_tex (str): LaTeX math string without `$` delimiters.
        max_per_line (int, optional): Maximum `\oplus` summands per line.
            Defaults to 3.

    Returns:
        list[str]: Lines suitable for joining with ` \\ ` inside an `array`.
    """
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    i = 0
    token = r"\oplus"
    n = len(expr_tex)
    while i < n:
        ch = expr_tex[i]
        if ch == "{":
            depth += 1
            cur.append(ch)
            i += 1
        elif ch == "}":
            depth = max(0, depth - 1)
            cur.append(ch)
            i += 1
        elif depth == 0 and expr_tex.startswith(token, i):
            part = "".join(cur).strip()
            if part:
                parts.append(part)
            cur = []
            i += len(token)
        else:
            cur.append(ch)
            i += 1
    tail = "".join(cur).strip()
    if tail:
        parts.append(tail)

    if len(parts) <= max_per_line:
        return [expr_tex]
    lines: list[str] = []
    for idx in range(0, len(parts), max_per_line):
        chunk = r" \oplus ".join(parts[idx : idx + max_per_line])
        if idx + max_per_line < len(parts):
            chunk += r" \oplus"
        lines.append(chunk)
    return lines


def generate_reports(
    db_dir: str,
    output_tex: str,
    output_md: str,
    filter_t: int | None = None,
    filter_type: str | None = None,
    min_points: int = 2,
    include_unfitted: bool = False,
    include_s_duality_tex: bool = False,
) -> tuple[str, str]:
    """Analyze matching database files and compile Markdown and LaTeX reports.

    Args:
        db_dir (str): Directory containing `{A,B,C,D}_star_N*_T*_*.json` files.
        output_tex (str): Destination path for the LaTeX report.
        output_md (str): Destination path for the Markdown report.
        filter_t (int | None, optional): Optional puncture count `T` filter.
            Defaults to None.
        filter_type (str | None, optional): Optional classical family filter
            (`"A"`, `"B"`, `"C"`, `"D"`). Defaults to None.
        min_points (int, optional): Minimum number of distinct `N` values to
            include in multi-`N` pattern tables. Defaults to 2.
        include_unfitted (bool, optional): Whether to include unfitted
            point-by-point progressions (`asymptotic_start_N is None`) in
            pattern tables. Defaults to False.
        include_s_duality_tex (bool, optional): Whether to emit S-duality-only
            tables to the LaTeX report in addition to 4d physically realized
            tables. Defaults to False.

    Returns:
        tuple[str, str]: Pair `(md_content, tex_content)`.
    """
    family_specs = [
        ("A", "U", r"\mathrm{SU}(N)", "M = N"),
        ("B", "SO_odd", r"\mathrm{SO}(N)\;(N=2r+1)", "M = N - 1"),
        ("C", "USp", r"\mathrm{USp}(N)\;(N=2r)", "M = N + 1"),
        ("D", "SO_even", r"\mathrm{SO}(N)\;(N=2r)", "M = N"),
    ]
    if filter_type is not None:
        family_specs = [s for s in family_specs if s[0] == filter_type]

    all_files: dict[str, list[str]] = {}
    t_values: set[int] = set()
    for fam, _, _, _ in family_specs:
        pat = (
            f"{fam}_star_*_T{filter_t}_*.json"
            if filter_t is not None
            else f"{fam}_star_*.json"
        )
        files = sorted(
            glob.glob(os.path.join(db_dir, pat)),
            key=lambda p: (
                int(m.group(1)) if (m := re.search(r"_N(\d+)_", p)) else 0,
                p,
            ),
        )
        all_files[fam] = files
        for f in files:
            m = re.search(r"_T(\d+)_", os.path.basename(f))
            if m:
                t_values.add(int(m.group(1)))

    md_lines: list[str] = [
        "# Wreathed Star-Quiver Symmetry Pattern Analysis",
        "",
        (
            "This report analyzes the closed-form $N$-scaling patterns of the "
            "Coulomb branch global symmetry algebra (`Algebra`) and manifest "
            "balanced-node subalgebra (`Manifest`) across fixed puncture "
            "counts $T$ and classical central gauge families ($A, B, C, D$). "
            "Wreathing subgroups $\\Gamma \\le S_T$ are canonicalized up to "
            "relabeling of identical partition legs and separated into "
            "**4d Physically Realized Symmetries** ($\\Gamma \\le \\Gamma_x = "
            "\\mathrm{Stab}_{\\Gamma_{\\text{punct}}}(x) \\subset "
            "\\mathrm{PSL}(2,\\mathbb{C})$ on $\\mathcal{M}_{0,T}$, annotated "
            "with their 4d fixed locus and 5d Spin-bordism group "
            "$\\Omega_5^{\\mathrm{Spin}}(B\\Gamma_x)$) versus "
            "**S-Duality-Only Graph Automorphisms** ($\\Gamma \\not\\le "
            "\\Gamma_x$ for any $x \\in \\mathcal{M}_{0,T}$)."
        ),
        "",
    ]

    tex_lines: list[str] = [
        r"% Auto-generated by scripts/generate_analysis.py",
        r"\section{Symmetry Pattern Analysis Across Rank $N$}",
        r"\label{app:analysis_patterns}",
        "",
        (
            r"This appendix summarizes the closed-form $N$-scaling laws, "
            r"global symmetry enhancements ($\mathfrak{g}_{\mathrm{CB}} "
            r"\supsetneq \mathfrak{g}_{\mathrm{manifest}}$), and symmetryless "
            r"trajectories extracted from the wreathed star-quiver databases "
            r"across $T \in \{3, 4, 5\}$ punctures and central gauge families "
            r"$A, B, C, D$ for all 4d physically realized wreathing "
            r"subgroups $\Gamma \le \Gamma_x \subset "
            r"\mathrm{PSL}(2,\mathbb{C})$."
        ),
        "",
    ]

    def _render_trajectory_table(
        rows_list: list[dict[str, Any]],
        num_tails: int,
        caption_tex: str,
        include_4d_cols: bool,
        emit_tex: bool = True,
    ) -> None:
        if include_4d_cols:
            md_lines.append(
                "| Partitions $\\vec{\\rho}(N)$ | Wr. Group $\\Gamma$ | "
                "4d Locus on $\\mathcal{M}_{0,T}$ | "
                "$\\Omega_5^{\\mathrm{Spin}}(B\\Gamma_x)$ | "
                "$N$ Range | Asymptotic Algebra ($N \\ge N_0$) | "
                "Asymptotic Manifest ($N \\ge N_0$) | Low-$N$ "
                "Enhancements / Exceptions |"
            )
            md_lines.append(
                "| :---: | :---: | :---: | :---: | "
                ":---: | :---: | :---: | :---: |"
            )
            header_row_tex = (
                r" $\vec{\rho}(N)$ & $\Gamma$ & "
                r"$\begin{array}{c}\text{4d Locus} \\ "
                r"\Omega_5^{\mathrm{Spin}}\end{array}$ & $N$ & "
                r"$\begin{array}{c}\text{Algebra}(N) \\ "
                r"(\text{Manifest}(N))\end{array}$ & $N_0$ & "
                r"Low-$N$ Exceptions ($\text{Alg} / \text{Man}$) \\"
            )
            col_spec_tex = r"{c|c|c|c|c|c|c}"
            hhline_tex = r" \hhline{=|=|=|=|=|=|=}"
        else:
            md_lines.append(
                "| Partitions $\\vec{\\rho}(N)$ | Wr. Group $\\Gamma$ | "
                "$N$ Range | Asymptotic Algebra ($N \\ge N_0$) | "
                "Asymptotic Manifest ($N \\ge N_0$) | Low-$N$ "
                "Enhancements / Exceptions |"
            )
            md_lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")
            header_row_tex = (
                r" $\vec{\rho}(N)$ & $\Gamma$ & $N$ & "
                r"$\begin{array}{c}\text{Algebra}(N) \\ "
                r"(\text{Manifest}(N))\end{array}$ & $N_0$ & "
                r"Low-$N$ Exceptions ($\text{Alg} / \text{Man}$) \\"
            )
            col_spec_tex = r"{c|c|c|c|c|c}"
            hhline_tex = r" \hhline{=|=|=|=|=|=}"

        if emit_tex:
            tex_lines.extend(
                [
                    r"\begingroup",
                    r"\footnotesize",
                    r"\setlength{\tabcolsep}{3pt}",
                    r"\renewcommand{\arraystretch}{1.25}",
                    rf"\begin{{longtable}}{col_spec_tex}",
                    rf" \caption{{{caption_tex}}} \\",
                    header_row_tex,
                    hhline_tex,
                    r" \endfirsthead",
                    header_row_tex,
                    hhline_tex,
                    r" \endhead",
                ]
            )

        for item in rows_list:
            tmpls = item["tmpl_tuple"]
            grp_md = _format_group_inline_latex(item["canon_perms"], num_tails)
            grp_tex = identify_group_and_format(
                list(item["canon_perms"]), num_tails
            )
            info_4d = item["info_4d"]
            locus_md = f"${info_4d['locus']}$"
            omega5_md = f"${info_4d['omega5']}$"
            locus_omega_tex = (
                r"$\begin{array}{c}"
                + info_4d["locus"]
                + r" \\ \Omega_5="
                + info_4d["omega5"]
                + r"\end{array}$"
            )

            n_keys = sorted(item["by_n"].keys())
            n_range_str = (
                f"${n_keys[0]} \\dots {n_keys[-1]}$"
                if len(n_keys) > 2
                else "$" + ", ".join(str(x) for x in n_keys) + "$"
            )
            alg_pat = item["alg_res"]["pattern_latex"]
            man_pat = item["man_res"]["pattern_latex"]
            n0_alg = item["alg_res"]["asymptotic_start_N"]
            n0_man = item["man_res"]["asymptotic_start_N"]
            n0 = (
                max(x for x in (n0_alg, n0_man) if x is not None)
                if (n0_alg is not None or n0_man is not None)
                else None
            )

            exc_parts_md: list[str] = []
            exc_parts_tex: list[str] = []
            if n0 is not None:
                for n in n_keys:
                    if n < n0:
                        a_s = item["by_n"][n]["algebra"]
                        m_s = item["by_n"][n]["manifest_algebra"]
                        a_t = (
                            " ".join(
                                _format_single_algebra_lines(
                                    a_s, max_factors_per_line=10
                                )
                            )
                            if a_s
                            else r"\text{None}"
                        )
                        m_t = (
                            " ".join(
                                _format_single_algebra_lines(
                                    m_s, max_factors_per_line=10
                                )
                            )
                            if m_s
                            else r"\text{None}"
                        )
                        if a_s == m_s:
                            exc_parts_md.append(f"$N={n}: {a_t}$")
                            exc_parts_tex.append(rf"N={n}:\,{a_t}")
                        else:
                            exc_parts_md.append(f"$N={n}: {a_t}\\;({m_t})$")
                            exc_parts_tex.append(rf"N={n}:\,{a_t}\;({m_t})")

            exc_md = ", ".join(exc_parts_md) if exc_parts_md else "-"
            exc_tex = (
                r"$\begin{array}{c}"
                + r" \\ ".join(exc_parts_tex)
                + r"\end{array}$"
                if exc_parts_tex
                else "-"
            )
            tmpl_md = "$" + ",\\; ".join(tmpls) + "$"
            tmpl_tex = (
                r"$\begin{array}{c}"
                + r" \\ ".join(f"{{{t}}}" for t in tmpls)
                + r"\end{array}$"
            )
            n0_str = f"${n0}$" if n0 is not None else "-"
            alg_md = _latex_to_markdown_math(alg_pat)
            man_md = _latex_to_markdown_math(man_pat)
            alg_wrapped = _wrap_oplus_latex(alg_pat, max_per_line=3)
            man_wrapped = _wrap_oplus_latex(man_pat, max_per_line=3)
            man_wrapped[0] = "(" + man_wrapped[0]
            man_wrapped[-1] = man_wrapped[-1] + ")"
            if alg_pat == man_pat:
                alg_man_cell = (
                    r"$\begin{array}{c}"
                    + r" \\ ".join(alg_wrapped)
                    + r"\end{array}$"
                )
            else:
                alg_man_cell = (
                    r"$\begin{array}{c}"
                    + r" \\ ".join(alg_wrapped + man_wrapped)
                    + r"\end{array}$"
                )

            if include_4d_cols:
                md_lines.append(
                    f"| {tmpl_md} | {grp_md} | {locus_md} | {omega5_md} | "
                    f"{n_range_str} | {alg_md} | {man_md} | {exc_md} |"
                )
                if emit_tex:
                    tex_lines.append(
                        f" {tmpl_tex} & {grp_tex} & {locus_omega_tex} & "
                        f"{n_range_str} & {alg_man_cell} & {n0_str} & "
                        f"{exc_tex} \\\\"
                    )
                    tex_lines.append(r" \hline")
            else:
                md_lines.append(
                    f"| {tmpl_md} | {grp_md} | {n_range_str} | "
                    f"{alg_md} | {man_md} | {exc_md} |"
                )
                if emit_tex:
                    tex_lines.append(
                        f" {tmpl_tex} & {grp_tex} & {n_range_str} & "
                        f"{alg_man_cell} & {n0_str} & {exc_tex} \\\\"
                    )
                    tex_lines.append(r" \hline")

        if emit_tex:
            tex_lines.extend([r"\end{longtable}", r"\endgroup", ""])

    for num_tails in sorted(t_values):
        md_lines.append(f"## {num_tails}-Punctured Spheres ($T = {num_tails}$)")
        md_lines.append("")
        tex_lines.append(
            f"\\subsection{{{num_tails}-Punctured Spheres ($T = {num_tails}$)}}"
        )
        tex_lines.append("")

        for fam, c_type, group_desc, sum_desc in family_specs:
            fam_files = [
                f for f in all_files.get(fam, []) if f"_T{num_tails}_" in f
            ]
            if not fam_files:
                continue

            trajectories, per_n_stats = collect_trajectories_for_family(
                fam_files, fam, c_type, mode="tail_padded"
            )
            leading_trajs, _ = collect_trajectories_for_family(
                fam_files, fam, c_type, mode="leading_part"
            )

            if not per_n_stats:
                continue

            md_lines.append(
                f"### {fam}-Type ($G = {group_desc}$, "
                f"partition sum ${sum_desc}$)"
            )
            md_lines.append("")
            tex_lines.append(
                f"\\subsubsection{{{fam}-Type ($G = {group_desc}$, "
                f"${sum_desc}$)}}"
            )
            tex_lines.append("")

            md_lines.append("#### 1. Summary Statistics by $N$")
            md_lines.append("")
            md_lines.append(
                "| $N$ | Raw Rows | Canonical $(\\vec{\\rho}, \\Gamma)$ | "
                "4d Realized ($\\Omega_5=0$ / Pot. Anom.) | S-Duality Only | "
                "With Symmetry | Enhanced ($\\text{Alg} \\neq \\text{Man}$) | "
                "No Symmetry |"
            )
            md_lines.append(
                "| :---: | :---: | :---: | :---: | "
                ":---: | :---: | :---: | :---: |"
            )

            tex_lines.extend(
                [
                    r"\begingroup",
                    r"\footnotesize",
                    r"\setlength{\tabcolsep}{4pt}",
                    r"\renewcommand{\arraystretch}{1.2}",
                    r"\begin{longtable}{c|c|c|c|c|c|c|c}",
                    (
                        rf" \caption{{Summary statistics by $N$ for "
                        rf"$T={num_tails}$, {fam}-type.}} \\"
                    ),
                    (
                        r" $N$ & Raw Rows & Canonical $(\vec{\rho}, \Gamma)$ "
                        r"& 4d ($\Omega_5=0$ / Anom.) & S-Duality & "
                        r"With Sym. & Enhanced & No Sym. \\"
                    ),
                    r" \hhline{=|=|=|=|=|=|=|=}",
                    r" \endhead",
                ]
            )
            for n_val, st in sorted(per_n_stats.items()):
                with_sym = st["canon_classes"] - st["canon_no_sym"]
                raw_r = st["raw_rows"]
                can_c = st["canon_classes"]
                c_af = st["canon_4d_af"]
                c_pa = st["canon_4d_pa"]
                c_sd = st["canon_s_dual"]
                can_e = st["canon_enhanced"]
                can_ns = st["canon_no_sym"]
                md_lines.append(
                    f"| ${n_val}$ | {raw_r} | {can_c} | "
                    f"{c_af + c_pa} ({c_af} / {c_pa}) | {c_sd} | "
                    f"{with_sym} | {can_e} | {can_ns} |"
                )
                tex_lines.append(
                    f" ${n_val}$ & ${raw_r}$ & ${can_c}$ & "
                    f"${c_af + c_pa}\\;({c_af}/{c_pa})$ & ${c_sd}$ & "
                    f"${with_sym}$ & ${can_e}$ & ${can_ns}$ \\\\"
                )
                tex_lines.append(r" \hline")
            tex_lines.extend([r"\end{longtable}", r"\endgroup", ""])
            md_lines.append("")

            multi_trajs = {
                k: v for k, v in trajectories.items() if len(v) >= min_points
            }

            sym_4d_rows: list[dict[str, Any]] = []
            sym_sdual_rows: list[dict[str, Any]] = []
            no_sym_4d_rows: list[dict[str, Any]] = []
            no_sym_sdual_rows: list[dict[str, Any]] = []
            enhanced_4d_rows: list[dict[str, Any]] = []
            enhanced_sdual_rows: list[dict[str, Any]] = []

            for (tmpl_tuple, canon_perms), by_n in sorted(
                multi_trajs.items(),
                key=lambda item: (
                    min(item[1].keys()),
                    item[0][0],
                    len(item[0][1]),
                    item[0][1],
                ),
            ):
                n_to_alg = {n: d["algebra"] for n, d in by_n.items()}
                n_to_man = {n: d["manifest_algebra"] for n, d in by_n.items()}
                alg_res = analyze_algebra_sequence(n_to_alg)
                man_res = analyze_algebra_sequence(n_to_man)
                first_d = next(iter(by_n.values()))
                info_4d = first_d["info_4d"]
                is_fitted = (
                    alg_res["asymptotic_start_N"] is not None
                    and man_res["asymptotic_start_N"] is not None
                )

                has_enhancement = any(
                    d["algebra"] != d["manifest_algebra"] for d in by_n.values()
                )
                entry = {
                    "tmpl_tuple": tmpl_tuple,
                    "canon_perms": canon_perms,
                    "by_n": by_n,
                    "alg_res": alg_res,
                    "man_res": man_res,
                    "is_fitted": is_fitted,
                    "has_enhancement": has_enhancement,
                    "info_4d": info_4d,
                }
                if info_4d["is_4d_realized"]:
                    if alg_res["all_none"] and man_res["all_none"]:
                        no_sym_4d_rows.append(entry)
                    else:
                        sym_4d_rows.append(entry)
                        if alg_res["has_none"]:
                            no_sym_4d_rows.append(entry)
                    if has_enhancement:
                        enhanced_4d_rows.append(entry)
                else:
                    if alg_res["all_none"] and man_res["all_none"]:
                        no_sym_sdual_rows.append(entry)
                    else:
                        sym_sdual_rows.append(entry)
                        if alg_res["has_none"]:
                            no_sym_sdual_rows.append(entry)
                    if has_enhancement:
                        enhanced_sdual_rows.append(entry)

            disp_4d_rows = (
                sym_4d_rows
                if include_unfitted
                else [r for r in sym_4d_rows if r["is_fitted"]]
            )
            disp_sdual_rows = (
                sym_sdual_rows
                if include_unfitted
                else [r for r in sym_sdual_rows if r["is_fitted"]]
            )

            md_lines.append(
                f"#### 2A. 4d Physically Realized Wreathings Across $N$ "
                f"($\\Gamma \\le \\Gamma_x \\subset "
                f"\\mathrm{{PSL}}(2,\\mathbb{{C}})$, "
                f"{len(disp_4d_rows)} closed-form patterns out of "
                f"{len(sym_4d_rows)} multi-$N$ trajectories)"
            )
            md_lines.append("")
            if disp_4d_rows:
                _render_trajectory_table(
                    disp_4d_rows,
                    num_tails,
                    (
                        rf"4d physically realized closed-form $N$-scaling "
                        rf"patterns for $T={num_tails}$, {fam}-type."
                    ),
                    include_4d_cols=True,
                    emit_tex=True,
                )
            else:
                md_lines.append(
                    "_No closed-form 4d-realized tail-padded patterns found._"
                )
            md_lines.append("")

            if sym_sdual_rows or num_tails >= 4:
                md_lines.append(
                    f"#### 2B. S-Duality-Only Graph Automorphisms Across $N$ "
                    f"($\\Gamma \\not\\le \\Gamma_x$, "
                    f"{len(disp_sdual_rows)} closed-form patterns out of "
                    f"{len(sym_sdual_rows)} multi-$N$ trajectories)"
                )
                md_lines.append("")
                if disp_sdual_rows:
                    _render_trajectory_table(
                        disp_sdual_rows,
                        num_tails,
                        (
                            rf"S-duality-only closed-form graph automorphism "
                            rf"patterns for $T={num_tails}$, {fam}-type."
                        ),
                        include_4d_cols=False,
                        emit_tex=include_s_duality_tex,
                    )
                else:
                    md_lines.append(
                        "_No closed-form S-duality-only patterns found._"
                    )
                md_lines.append("")

            multi_leading = {
                k: v for k, v in leading_trajs.items() if len(v) >= min_points
            }
            if multi_leading:
                leading_4d_rows: list[dict[str, Any]] = []
                leading_sdual_rows: list[dict[str, Any]] = []
                for (tmpl_tuple, canon_perms), by_n in sorted(
                    multi_leading.items(),
                    key=lambda item: (
                        min(item[1].keys()),
                        item[0][0],
                        len(item[0][1]),
                        item[0][1],
                    ),
                ):
                    n_to_alg = {n: d["algebra"] for n, d in by_n.items()}
                    n_to_man = {
                        n: d["manifest_algebra"] for n, d in by_n.items()
                    }
                    alg_res = analyze_algebra_sequence(n_to_alg)
                    man_res = analyze_algebra_sequence(n_to_man)
                    if alg_res["all_none"] and man_res["all_none"]:
                        continue
                    is_fitted = (
                        alg_res["asymptotic_start_N"] is not None
                        and man_res["asymptotic_start_N"] is not None
                    )
                    if not include_unfitted and not is_fitted:
                        continue
                    info_4d = next(iter(by_n.values()))["info_4d"]
                    l_entry = {
                        "tmpl_tuple": tmpl_tuple,
                        "canon_perms": canon_perms,
                        "by_n": by_n,
                        "alg_res": alg_res,
                        "man_res": man_res,
                        "is_fitted": is_fitted,
                        "info_4d": info_4d,
                    }
                    if info_4d["is_4d_realized"]:
                        leading_4d_rows.append(l_entry)
                    else:
                        leading_sdual_rows.append(l_entry)

                if leading_4d_rows:
                    md_lines.append(
                        f"#### 3A. Leading-Part Growing Partition Patterns — "
                        f"4d Realized ({len(leading_4d_rows)} "
                        f"closed-form patterns)"
                    )
                    md_lines.append("")
                    _render_trajectory_table(
                        leading_4d_rows,
                        num_tails,
                        (
                            rf"4d physically realized leading-part "
                            rf"$N$-scaling patterns for $T={num_tails}$, "
                            rf"{fam}-type."
                        ),
                        include_4d_cols=True,
                        emit_tex=True,
                    )
                    md_lines.append("")

                if leading_sdual_rows:
                    md_lines.append(
                        f"#### 3B. Leading-Part Growing Partition Patterns — "
                        f"S-Duality Only ({len(leading_sdual_rows)} "
                        f"closed-form patterns)"
                    )
                    md_lines.append("")
                    _render_trajectory_table(
                        leading_sdual_rows,
                        num_tails,
                        (
                            rf"S-duality-only leading-part $N$-scaling "
                            rf"patterns for $T={num_tails}$, {fam}-type."
                        ),
                        include_4d_cols=False,
                        emit_tex=include_s_duality_tex,
                    )
                    md_lines.append("")

            md_lines.append(
                f"#### 4. Enhanced Global Symmetry Trajectories "
                f"($\\text{{Algebra}} \\neq \\text{{Manifest}}$, "
                f"{len(enhanced_4d_rows)} 4d-realized, "
                f"{len(enhanced_sdual_rows)} S-duality-only)"
            )
            md_lines.append("")
            if enhanced_4d_rows or enhanced_sdual_rows:
                for sub_hdr, enh_list, emit_enh_tex, enh_cap in [
                    (
                        "**4d Physically Realized:**",
                        enhanced_4d_rows,
                        True,
                        (
                            rf"4d physically realized enhanced global "
                            rf"symmetries ($\text{{Algebra}} \supsetneq "
                            rf"\text{{Manifest}}$) for $T={num_tails}$, "
                            rf"{fam}-type."
                        ),
                    ),
                    (
                        "**S-Duality-Only:**",
                        enhanced_sdual_rows,
                        include_s_duality_tex,
                        (
                            rf"S-duality-only enhanced global symmetries for "
                            rf"$T={num_tails}$, {fam}-type."
                        ),
                    ),
                ]:
                    if not enh_list:
                        continue
                    md_lines.append(sub_hdr)
                    md_lines.append("")
                    md_lines.append(
                        "| Partitions $\\vec{\\rho}(N)$ | "
                        "Wr. Group $\\Gamma$ | 4d Status | "
                        "Enhanced Values ($N$: $\\text{Algebra} \\supset "
                        "\\text{Manifest}$) |"
                    )
                    md_lines.append("| :---: | :---: | :---: | :--- |")
                    if emit_enh_tex:
                        enh_hdr_tex = (
                            r" $\vec{\rho}(N)$ & $\Gamma$ & "
                            r"$\begin{array}{c}\text{4d Locus} \\ "
                            r"\Omega_5^{\mathrm{Spin}}\end{array}$ & "
                            r"Enhanced Ranks ($N:\;\text{Algebra} \supset "
                            r"(\text{Manifest})$) \\"
                        )
                        tex_lines.extend(
                            [
                                r"\begingroup",
                                r"\footnotesize",
                                r"\setlength{\tabcolsep}{3pt}",
                                r"\renewcommand{\arraystretch}{1.2}",
                                r"\begin{longtable}{c|c|c|c}",
                                rf" \caption{{{enh_cap}}} \\",
                                enh_hdr_tex,
                                r" \hhline{=|=|=|=}",
                                r" \endfirsthead",
                                enh_hdr_tex,
                                r" \hhline{=|=|=|=}",
                                r" \endhead",
                            ]
                        )
                    for item in enh_list:
                        tmpl_md = "$" + ",\\; ".join(item["tmpl_tuple"]) + "$"
                        tmpl_tex = (
                            r"$\begin{array}{c}"
                            + r" \\ ".join(
                                f"{{{t}}}" for t in item["tmpl_tuple"]
                            )
                            + r"\end{array}$"
                        )
                        grp_md = _format_group_inline_latex(
                            item["canon_perms"], num_tails
                        )
                        grp_tex = identify_group_and_format(
                            list(item["canon_perms"]), num_tails
                        )
                        info_4d = item["info_4d"]
                        status_str = (
                            f"${info_4d['locus']}\\;(\\Omega_5={info_4d['omega5']})$"
                            if info_4d["is_4d_realized"]
                            else "S-duality only"
                        )
                        locus_omega_tex = (
                            r"$\begin{array}{c}"
                            + info_4d["locus"]
                            + r" \\ \Omega_5="
                            + info_4d["omega5"]
                            + r"\end{array}$"
                            if info_4d["is_4d_realized"]
                            else r"\text{S-duality}"
                        )
                        enh_strs_md = []
                        enh_strs_tex = []
                        for n, d in sorted(item["by_n"].items()):
                            if d["algebra"] != d["manifest_algebra"]:
                                a_t = " ".join(
                                    _format_single_algebra_lines(
                                        d["algebra"], max_factors_per_line=10
                                    )
                                )
                                m_t = (
                                    " ".join(
                                        _format_single_algebra_lines(
                                            d["manifest_algebra"],
                                            max_factors_per_line=10,
                                        )
                                    )
                                    if d["manifest_algebra"]
                                    else r"\text{None}"
                                )
                                enh_strs_md.append(
                                    f"$N={n}: {a_t} \\supset ({m_t})$"
                                )
                                enh_strs_tex.append(
                                    rf"N={n}:\;{a_t} \supset ({m_t})"
                                )
                        md_lines.append(
                            f"| {tmpl_md} | {grp_md} | {status_str} | "
                            f"{', '.join(enh_strs_md)} |"
                        )
                        if emit_enh_tex:
                            enh_cell_tex = (
                                r"$\begin{array}{c}"
                                + r" \\ ".join(enh_strs_tex)
                                + r"\end{array}$"
                            )
                            tex_lines.append(
                                f" {tmpl_tex} & {grp_tex} & "
                                f"{locus_omega_tex} & {enh_cell_tex} \\\\"
                            )
                            tex_lines.append(r" \hline")
                    if emit_enh_tex:
                        tex_lines.extend([r"\end{longtable}", r"\endgroup", ""])
                    md_lines.append("")
            else:
                md_lines.append(
                    "_All multi-$N$ trajectories in this sector have "
                    "$\\text{Algebra} = \\text{Manifest}$._"
                )
                md_lines.append("")

            no_sym_rows = no_sym_4d_rows + no_sym_sdual_rows
            persistent_no_sym = [
                item for item in no_sym_rows if item["alg_res"]["all_none"]
            ]
            threshold_no_sym = [
                item
                for item in no_sym_rows
                if not item["alg_res"]["all_none"]
                and item["alg_res"]["has_none"]
            ]
            md_lines.append(
                f"#### 5. Theories with No Symmetries At All "
                f"({len(persistent_no_sym)} persistently symmetryless, "
                f"{len(threshold_no_sym)} threshold-onset; "
                f"{len(no_sym_4d_rows)} 4d-realized vs. "
                f"{len(no_sym_sdual_rows)} S-duality-only)"
            )
            md_lines.append("")
            if persistent_no_sym or threshold_no_sym:
                for sub_hdr, sub_no_sym, emit_ns_tex, sub_cap in [
                    (
                        "**4d Physically Realized:**",
                        no_sym_4d_rows,
                        True,
                        (
                            rf"4d-realized trajectories with no symmetry for "
                            rf"$T={num_tails}$, {fam}-type."
                        ),
                    ),
                    (
                        "**S-Duality-Only:**",
                        no_sym_sdual_rows,
                        include_s_duality_tex,
                        (
                            rf"S-duality-only trajectories with no symmetry "
                            rf"for $T={num_tails}$, {fam}-type."
                        ),
                    ),
                ]:
                    if not sub_no_sym:
                        continue
                    pers_sub = [
                        it for it in sub_no_sym if it["alg_res"]["all_none"]
                    ]
                    thresh_sub = [
                        it
                        for it in sub_no_sym
                        if not it["alg_res"]["all_none"]
                        and it["alg_res"]["has_none"]
                        and (include_unfitted or it["is_fitted"])
                    ]
                    omitted_thresh = sum(
                        1
                        for it in sub_no_sym
                        if not it["alg_res"]["all_none"]
                        and it["alg_res"]["has_none"]
                        and not (include_unfitted or it["is_fitted"])
                    )
                    if not pers_sub and not thresh_sub:
                        md_lines.append(
                            f"{sub_hdr} _{omitted_thresh} threshold-onset "
                            f"trajectories without a closed-form asymptotic "
                            f"fit omitted._"
                        )
                        md_lines.append("")
                        continue

                    md_lines.append(sub_hdr)
                    if omitted_thresh:
                        md_lines.append(
                            f"_(Showing {len(pers_sub)} persistently "
                            f"symmetryless and {len(thresh_sub)} closed-form "
                            f"threshold-onset trajectories; {omitted_thresh} "
                            f"unfitted threshold-onset trajectories omitted.)_"
                        )
                    md_lines.append("")
                    md_lines.append(
                        "| Category | Partitions $\\vec{\\rho}(N)$ | "
                        "Wr. Group $\\Gamma$ | Symmetryless $N$ Values | "
                        "Behavior at Higher $N$ |"
                    )
                    md_lines.append("| :---: | :---: | :---: | :---: | :---: |")

                    if emit_ns_tex:
                        no_sym_hdr = (
                            r" Category & $\vec{\rho}(N)$ & $\Gamma$ & "
                            r"Symmetryless $N$ & Higher-$N$ Algebra Pattern \\"
                        )
                        tex_lines.extend(
                            [
                                r"\begingroup",
                                r"\footnotesize",
                                r"\setlength{\tabcolsep}{3pt}",
                                r"\renewcommand{\arraystretch}{1.2}",
                                r"\begin{longtable}{c|c|c|c|c}",
                                rf" \caption{{{sub_cap}}} \\",
                                no_sym_hdr,
                                r" \hhline{=|=|=|=|=}",
                                r" \endfirsthead",
                                no_sym_hdr,
                                r" \hhline{=|=|=|=|=}",
                                r" \endhead",
                            ]
                        )

                    for item in pers_sub + thresh_sub:
                        is_pers = item["alg_res"]["all_none"]
                        cat_str = (
                            "Persistent (All $N$)"
                            if is_pers
                            else "Threshold Onset"
                        )
                        tmpl_md = "$" + ",\\; ".join(item["tmpl_tuple"]) + "$"
                        tmpl_tex = (
                            r"$\begin{array}{c}"
                            + r" \\ ".join(
                                f"{{{t}}}" for t in item["tmpl_tuple"]
                            )
                            + r"\end{array}$"
                        )
                        grp_md = _format_group_inline_latex(
                            item["canon_perms"], num_tails
                        )
                        grp_tex = identify_group_and_format(
                            list(item["canon_perms"]), num_tails
                        )
                        zero_ns = [
                            str(n)
                            for n, d in sorted(item["by_n"].items())
                            if not d["algebra"] and not d["manifest_algebra"]
                        ]
                        zero_n_str = "$" + ", ".join(zero_ns) + "$"
                        higher_pat = (
                            r"\text{None for all tested } N"
                            if is_pers
                            else item["alg_res"]["pattern_latex"]
                        )
                        higher_md = _latex_to_markdown_math(higher_pat)
                        higher_wrapped = _wrap_oplus_latex(
                            higher_pat, max_per_line=3
                        )
                        higher_tex_cell = (
                            r"$\begin{array}{c}"
                            + r" \\ ".join(higher_wrapped)
                            + r"\end{array}$"
                        )
                        md_lines.append(
                            f"| {cat_str} | {tmpl_md} | {grp_md} | "
                            f"{zero_n_str} | {higher_md} |"
                        )
                        if emit_ns_tex:
                            tex_lines.append(
                                f" {cat_str} & {tmpl_tex} & {grp_tex} & "
                                f"{zero_n_str} & {higher_tex_cell} \\\\"
                            )
                            tex_lines.append(r" \hline")

                    if emit_ns_tex:
                        tex_lines.extend([r"\end{longtable}", r"\endgroup", ""])
                    md_lines.append("")
            else:
                md_lines.append(
                    "_Every multi-$N$ trajectory in this sector has a "
                    "non-trivial global symmetry at all tested $N$._"
                )
                md_lines.append("")

    md_content = "\n".join(md_lines)
    tex_content = "\n".join(tex_lines)

    if output_md:
        os.makedirs(os.path.dirname(output_md) or ".", exist_ok=True)
        with open(output_md, "w") as f:
            f.write(md_content)
        print(f"Markdown analysis saved to {output_md}")

    if output_tex:
        os.makedirs(os.path.dirname(output_tex) or ".", exist_ok=True)
        with open(output_tex, "w") as f:
            f.write(tex_content)
        print(f"LaTeX analysis saved to {output_tex}")

    return md_content, tex_content


def main() -> None:
    """Parse CLI arguments and execute the N-scaling pattern analysis."""
    parser = argparse.ArgumentParser(
        description=(
            "Analyze N-scaling patterns for algebra and manifest algebra "
            "across wreathed star-quiver JSON databases."
        )
    )
    parser.add_argument(
        "db_dir",
        nargs="?",
        help="Path to the databases directory (default: databases/)",
        default="databases/",
    )
    parser.add_argument(
        "--output-tex",
        help="Path to save the generated LaTeX analysis report",
        default="drafts/analysis_patterns.tex",
    )
    parser.add_argument(
        "--output-md",
        help="Path to save the generated Markdown analysis report",
        default="drafts/analysis_patterns.md",
    )
    parser.add_argument(
        "--T",
        type=int,
        help="Number of punctures (tails) to filter by",
        default=None,
    )
    parser.add_argument(
        "--type",
        choices=["A", "B", "C", "D"],
        help="Classical family type (A, B, C, or D) to filter by",
        default=None,
    )
    parser.add_argument(
        "--min-points",
        type=int,
        help="Minimum number of N points required for a multi-N trajectory",
        default=2,
    )
    parser.add_argument(
        "--include-unfitted",
        action="store_true",
        help=(
            "Include trajectories that do not fit a closed-form N-pattern "
            "in the trajectory tables"
        ),
    )
    parser.add_argument(
        "--include-s-duality",
        action="store_true",
        help="Include S-duality-only tables in the LaTeX output as well",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.db_dir):
        print(f"Directory {args.db_dir} not found.")
        sys.exit(1)

    generate_reports(
        db_dir=args.db_dir,
        output_tex=args.output_tex,
        output_md=args.output_md,
        filter_t=args.T,
        filter_type=args.type,
        min_points=args.min_points,
        include_unfitted=args.include_unfitted,
        include_s_duality_tex=args.include_s_duality,
    )


if __name__ == "__main__":
    main()
