r"""Compile wreathed star-quiver JSON databases into LaTeX `longtable` files.

Reads serialized JSON outputs from the $A$-, $B$-, $C$-, and $D$-type wreathed
star-quiver generators, identifies the induced permutation action of each
wreathing subgroup $\Gamma$ on the $T$ tails, renders radial TikZ quiver
diagrams, and formats the plethystic logarithm series into multi-page LaTeX
tables split into `{T}Punc_{type}_appendix.tex` files (where `type` is `A`,
`B`, `C`, or `D`) with line-wrapped columns constrained to fit within
`\textwidth`.
"""

import argparse
import functools
import glob
import itertools
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Sequence
from typing import Any

import sympy as sp

from mqtools import (
    SymmetryGroup,
    generate_subgroup,
    star_quiver,
    t_so_even,
    t_so_odd,
    t_su,
    t_usp,
    to_latex,
)


def load_json_database(json_path: str) -> list[dict[str, Any]]:
    """Load a wreathed star-quiver JSON database stripping unused bulk fields.

    Drops the large serialized `"hs_refined"` and `"pl_refined"` strings while
    streaming lines from disk so multi-gigabyte database files load in seconds
    with minimal memory overhead.

    Args:
        json_path (str): Path to the JSON database file.

    Returns:
        list[dict[str, Any]]: Parsed list of database records.
    """
    lines: list[str] = []
    with open(json_path) as f:
        for line in f:
            if '"hs_refined":' in line or '"pl_refined":' in line:
                key = "hs_refined" if '"hs_refined":' in line else "pl_refined"
                comma = "," if line.rstrip().endswith(",") else ""
                lines.append(f'    "{key}": ""{comma}\n')
            else:
                lines.append(line)
    return json.loads("".join(lines))


@functools.cache
def _cached_tail_ranges(
    rho_tuples: tuple[tuple[int, ...], ...], central_node_type: str = "U"
) -> tuple[tuple[int, ...], ...]:
    """Compute and cache the contiguous node-index ranges of each tail.

    Args:
        rho_tuples (tuple[tuple[int, ...], ...]): Tuple of partition tuples
            defining the $T$ legs.
        central_node_type (str, optional): Central gauge algebra identifier
            (`"U"`, `"SO_even"`, `"USp"`, or `"SO_odd"`). Defaults to `"U"`.

    Returns:
        tuple[tuple[int, ...], ...]: Cached node index tuples for each leg.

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

    ranges: list[tuple[int, ...]] = []
    current_idx = 1
    for rho in rho_tuples:
        sub_q = tail_func(list(rho))
        num_nodes = len(sub_q.nodes) - 1
        ranges.append(tuple(range(current_idx, current_idx + num_nodes)))
        current_idx += num_nodes
    return tuple(ranges)


def get_tail_ranges(
    rho_list: Sequence[Sequence[int]], central_node_type: str = "U"
) -> list[list[int]]:
    r"""Compute the contiguous node-index ranges of each tail in a star quiver.

    Args:
        rho_list (Sequence[Sequence[int]]): List of partitions $\rho^{(i)}$
            defining the $T$ legs.
        central_node_type (str, optional): Central gauge algebra identifier
            (`"U"`, `"SO_even"`, `"USp"`, or `"SO_odd"`). Defaults to `"U"`.

    Returns:
        list[list[int]]: Node index lists in the merged star quiver (where node
        `0` is the central vertex) for each leg.
    """
    rho_tuples = tuple(tuple(int(x) for x in rho) for rho in rho_list)
    cached = _cached_tail_ranges(rho_tuples, central_node_type)
    return [list(r) for r in cached]


def map_permutation_to_tails(
    rho_list: Sequence[Sequence[int]],
    central_node_type: str,
    perm_cycles: Sequence[Sequence[int]],
) -> list[int]:
    """Project a node-level automorphism permutation onto tail indices.

    Args:
        rho_list (Sequence[Sequence[int]]): List of tail partitions.
        central_node_type (str): Central gauge node family identifier.
        perm_cycles (Sequence[Sequence[int]]): Disjoint cycle decomposition of
            the quiver automorphism on graph vertices.

    Returns:
        list[int]: Permutation image `[sigma(0), ..., sigma(T-1)]` of the $T$
        tails.
    """
    rho_tuples = tuple(tuple(int(x) for x in rho) for rho in rho_list)
    ranges = _cached_tail_ranges(rho_tuples, central_node_type)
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
                idx = list(cycle).index(first_node)
                mapped_node = cycle[(idx + 1) % len(cycle)]
                break
        if mapped_node != first_node:
            tail_perm[tail_idx] = node_to_tail[mapped_node]

    return tail_perm


def _format_group_token_latex(tok: str) -> str:
    """Format a single atomic group label token from `SymmetryGroup.name`.

    Args:
        tok (str): Atomic isomorphism token (e.g. `"Z4"`, `"Z2^3"`, `"F20"`).

    Returns:
        str: LaTeX math representation without surrounding `$` delimiters.
    """
    m = re.fullmatch(r"(.+) wr (.+)", tok)
    if m:
        left = _format_group_token_latex(m.group(1))
        right = _format_group_token_latex(m.group(2))
        return rf"{left} \wr {right}"
    m = re.fullmatch(r"(.+) : (.+)", tok)
    if m:
        left = _format_group_token_latex(m.group(1))
        right = _format_group_token_latex(m.group(2))
        return rf"{left} \rtimes {right}"
    m = re.fullmatch(r"Z(\d+)\^(\d+)", tok)
    if m:
        sub = m.group(1) if len(m.group(1)) == 1 else f"{{{m.group(1)}}}"
        sup = m.group(2) if len(m.group(2)) == 1 else f"{{{m.group(2)}}}"
        return rf"\mathbb{{Z}}_{sub}^{sup}"
    m = re.fullmatch(r"Z(\d+)", tok)
    if m:
        sub = m.group(1) if len(m.group(1)) == 1 else f"{{{m.group(1)}}}"
        return rf"\mathbb{{Z}}_{sub}"
    m = re.fullmatch(r"D(\d+)\^(\d+)", tok)
    if m:
        order_val = str(2 * int(m.group(1)))
        sub = order_val if len(order_val) == 1 else f"{{{order_val}}}"
        sup = m.group(2) if len(m.group(2)) == 1 else f"{{{m.group(2)}}}"
        return rf"D_{sub}^{sup}"
    m = re.fullmatch(r"D(\d+)", tok)
    if m:
        order_val = str(2 * int(m.group(1)))
        sub = order_val if len(order_val) == 1 else f"{{{order_val}}}"
        return rf"D_{sub}"
    m = re.fullmatch(r"([SAFQ])(\d+)\^(\d+)", tok)
    if m:
        sub = m.group(2) if len(m.group(2)) == 1 else f"{{{m.group(2)}}}"
        sup = m.group(3) if len(m.group(3)) == 1 else f"{{{m.group(3)}}}"
        return rf"{m.group(1)}_{sub}^{sup}"
    m = re.fullmatch(r"([SAFQ])(\d+)", tok)
    if m:
        sub = m.group(2) if len(m.group(2)) == 1 else f"{{{m.group(2)}}}"
        return rf"{m.group(1)}_{sub}"
    m = re.fullmatch(r"Dic(\d+)", tok)
    if m:
        sub = m.group(1) if len(m.group(1)) == 1 else f"{{{m.group(1)}}}"
        return rf"\mathrm{{Dic}}_{sub}"
    m = re.fullmatch(r"G\(\|G\|=(\d+)\)", tok)
    if m:
        return rf"\text{{Order {m.group(1)}}}"
    return rf"\mathrm{{{tok}}}"


def _format_group_name_latex(grp: SymmetryGroup, num_tails: int) -> str:
    """Format a tail `SymmetryGroup` isomorphism label into LaTeX math syntax.

    Args:
        grp (SymmetryGroup): Closed tail `SymmetryGroup` on `{1, ..., T}`.
        num_tails (int): Total number of tails `T`.

    Returns:
        str: LaTeX math string for the group isomorphism class.
    """
    if grp.order <= 1 or grp.name in ("1", "∅"):
        return r"\mathbb{Z}_1"
    if grp.name == "Z2 x Z2":
        if num_tails == 4:
            is_normal = all(
                len(g) == 2 and all(len(c) == 2 for c in g) for g in grp if g
            )
            return r"V_4^{\text{n}}" if is_normal else r"V_4^{\text{nn}}"
        return r"V_4"
    return r" \times ".join(
        _format_group_token_latex(tok) for tok in grp.name.split(" x ")
    )


@functools.cache
def _identify_group_cached(
    perms_tuple: tuple[tuple[int, ...], ...], num_tails: int
) -> str:
    """Cached helper identifying and formatting a tail permutation group.

    Args:
        perms_tuple (tuple[tuple[int, ...], ...]): Tuple of 0-based tail image
            tuples.
        num_tails (int): Total number of tails `T`.

    Returns:
        str: Formatted LaTeX string for the wreathing group cell.
    """
    if not perms_tuple:
        return r"$\mathbb{Z}_1$"
    tail_nodes = list(range(1, num_tails + 1))
    generators = [
        {idx + 1: int(val) + 1 for idx, val in enumerate(p)}
        for p in perms_tuple
    ]
    grp = generate_subgroup(generators, nodes=tail_nodes)
    group_name = _format_group_name_latex(grp, num_tails)
    orbit_strs = [
        "(" + " ".join(str(c) for c in orbit) + ")" for orbit in grp.legs
    ]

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


def identify_group_and_format(
    perms: SymmetryGroup | Sequence[Any], num_tails: int
) -> str:
    r"""Identify the isomorphism class of a tail permutation group in LaTeX.

    Uses `mqtools.SymmetryGroup` and `mqtools.generate_subgroup` to determine
    the isomorphism class (`grp.name`) and non-trivial tail orbits (`grp.legs`).

    Args:
        perms (SymmetryGroup | Sequence[Any]): Tail `SymmetryGroup` on
            `{1, ..., T}`, or a sequence of 0-based tail image lists
            `[sigma(0), ..., sigma(T-1)]` / cycle decompositions.
        num_tails (int): Total number of tails $T$.

    Returns:
        str: LaTeX string naming the finite group $\Gamma$ and its non-trivial
        tail orbits.
    """
    if not perms:
        return r"$\mathbb{Z}_1$"

    if not isinstance(perms, SymmetryGroup) and all(
        isinstance(p, (list, tuple))
        and len(p) == num_tails
        and all(isinstance(x, int) for x in p)
        for p in perms
    ):
        perms_tuple = tuple(sorted({tuple(int(x) for x in p) for p in perms}))
        return _identify_group_cached(perms_tuple, num_tails)

    tail_nodes = list(range(1, num_tails + 1))
    if isinstance(perms, SymmetryGroup):
        grp = perms
    else:
        generators: list[Any] = []
        for p in perms:
            if (
                isinstance(p, (list, tuple))
                and len(p) == num_tails
                and all(isinstance(x, int) for x in p)
            ):
                generators.append(
                    {idx + 1: int(val) + 1 for idx, val in enumerate(p)}
                )
            else:
                generators.append(p)
        grp = generate_subgroup(generators, nodes=tail_nodes)

    group_name = _format_group_name_latex(grp, num_tails)
    orbit_strs = [
        "(" + " ".join(str(c) for c in orbit) + ")" for orbit in grp.legs
    ]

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


def classify_4d_wreathing(
    perms: SymmetryGroup | Sequence[Any],
    partitions: Sequence[Sequence[int]],
) -> dict[str, Any]:
    r"""Classify whether a tail-permutation subgroup is realized on $\mathcal{M}_{0,T}$.

    Determines whether $\Gamma \le \Gamma_{\text{punct}} \le S_T$ embeds into
    the conformal-manifold stabilizer $\Gamma_x = \mathrm{Stab}_{\Gamma_{\text{punct}}}(x)
    \subset \mathrm{PSL}(2,\mathbb{C})$ at some point $x \in \mathcal{M}_{0,T}$
    (a genuine 4d discrete global symmetry) or acts purely on marginal couplings
    as an S-duality transformation ($\Gamma \not\le \Gamma_x$), and reports the
    5d Spin-bordism anomaly group $\Omega_5^{\mathrm{Spin}}(B\Gamma_x)$.

    Args:
        perms (SymmetryGroup | Sequence[Any]): Tail `SymmetryGroup` on
            `{1, ..., T}`, or a sequence of 0-based tail image lists
            `[sigma(0), ..., sigma(T-1)]`.
        partitions (Sequence[Sequence[int]]): Tail partitions defining the $T$
            punctures.

    Returns:
        dict[str, Any]: Dictionary with keys `"is_4d_realized"`, `"locus"`,
        `"dim_locus"`, `"omega5"`, and `"anomaly_free"`.
    """
    num_tails = len(partitions)
    tail_nodes = list(range(1, num_tails + 1))
    if isinstance(perms, SymmetryGroup):
        grp = perms
    elif not perms:
        grp = generate_subgroup([], nodes=tail_nodes)
    else:
        generators: list[Any] = []
        for p in perms:
            if (
                isinstance(p, (list, tuple))
                and len(p) == num_tails
                and all(isinstance(x, int) for x in p)
            ):
                generators.append(
                    {idx + 1: int(val) + 1 for idx, val in enumerate(p)}
                )
            else:
                generators.append(p)
        grp = generate_subgroup(generators, nodes=tail_nodes)

    mult_counts = tuple(
        sorted(Counter(tuple(p) for p in partitions).values(), reverse=True)
    )
    orbit_sizes = tuple(sorted((len(leg) for leg in grp.legs), reverse=True))

    if num_tails == 3:
        is_z3_in_s3 = grp.name == "Z3" and mult_counts == (3,)
        return {
            "is_4d_realized": True,
            "locus": r"\text{unique}",
            "dim_locus": 0,
            "omega5": r"0\text{ (via }S_3\text{)}" if is_z3_in_s3 else "0",
            "anomaly_free": True,
        }

    if num_tails == 4:
        if grp.order <= 1:
            return {
                "is_4d_realized": True,
                "locus": r"\text{all } z",
                "dim_locus": 1,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 2:
            if orbit_sizes == (2, 2):
                return {
                    "is_4d_realized": True,
                    "locus": r"\text{all } z",
                    "dim_locus": 1,
                    "omega5": "0",
                    "anomaly_free": True,
                }
            loc = (
                r"z \in \{-1, \tfrac{1}{2}, 2\}"
                if mult_counts in ((4,), (3, 1))
                else r"z = \tfrac{1}{2}"
            )
            return {
                "is_4d_realized": True,
                "locus": loc,
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 3:
            return {
                "is_4d_realized": True,
                "locus": r"z = e^{\pm \pi i/3}",
                "dim_locus": 0,
                "omega5": r"\mathbb{Z}_9",
                "anomaly_free": False,
            }
        if grp.order == 4:
            if grp.name == "Z4":
                return {
                    "is_4d_realized": True,
                    "locus": r"z \in \{-1, \tfrac{1}{2}, 2\}",
                    "dim_locus": 0,
                    "omega5": r"0\text{ (via }D_8\text{)}",
                    "anomaly_free": True,
                }
            is_normal = all(
                len(g) == 2 and all(len(c) == 2 for c in g) for g in grp if g
            )
            if is_normal:
                return {
                    "is_4d_realized": True,
                    "locus": r"\text{all } z",
                    "dim_locus": 1,
                    "omega5": "0",
                    "anomaly_free": True,
                }
            loc = (
                r"z \in \{-1, \tfrac{1}{2}, 2\}"
                if mult_counts == (4,)
                else r"z = \tfrac{1}{2}"
            )
            return {
                "is_4d_realized": True,
                "locus": loc,
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 8 and grp.name == "D4":
            return {
                "is_4d_realized": True,
                "locus": r"z \in \{-1, \tfrac{1}{2}, 2\}",
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 12 and grp.name == "A4":
            return {
                "is_4d_realized": True,
                "locus": r"z = e^{\pm \pi i/3}",
                "dim_locus": 0,
                "omega5": r"\mathbb{Z}_9",
                "anomaly_free": False,
            }
        return {
            "is_4d_realized": False,
            "locus": r"\text{S-duality only}",
            "dim_locus": None,
            "omega5": "-",
            "anomaly_free": False,
        }

    if num_tails == 5:
        if grp.order <= 1:
            return {
                "is_4d_realized": True,
                "locus": r"\text{2d }\mathcal{M}_{0,5}",
                "dim_locus": 2,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 2 and orbit_sizes == (2, 2):
            return {
                "is_4d_realized": True,
                "locus": r"\text{1d locus}",
                "dim_locus": 1,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 3 and orbit_sizes == (3,):
            moved = set(grp.legs[0])
            fixed = sorted(set(range(1, 6)) - moved)
            extends_s3 = (
                len(fixed) == 2
                and tuple(partitions[fixed[0] - 1])
                == tuple(partitions[fixed[1] - 1])
            )
            return {
                "is_4d_realized": True,
                "locus": r"\text{0d locus}",
                "dim_locus": 0,
                "omega5": (
                    r"0\text{ (via }S_3\text{)}"
                    if extends_s3
                    else r"\mathbb{Z}_9"
                ),
                "anomaly_free": extends_s3,
            }
        if grp.order == 6 and grp.name == "S3" and orbit_sizes == (3, 2):
            return {
                "is_4d_realized": True,
                "locus": r"\text{0d locus}",
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 4 and grp.name == "Z4" and orbit_sizes == (4,):
            return {
                "is_4d_realized": True,
                "locus": r"\text{0d locus}",
                "dim_locus": 0,
                "omega5": r"\mathbb{Z}_4",
                "anomaly_free": False,
            }
        if grp.order == 5 and grp.name == "Z5":
            return {
                "is_4d_realized": True,
                "locus": r"\text{0d locus}",
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        if grp.order == 10 and grp.name == "D5":
            return {
                "is_4d_realized": True,
                "locus": r"\text{0d locus}",
                "dim_locus": 0,
                "omega5": "0",
                "anomaly_free": True,
            }
        return {
            "is_4d_realized": False,
            "locus": r"\text{S-duality only}",
            "dim_locus": None,
            "omega5": "-",
            "anomaly_free": False,
        }

    return {
        "is_4d_realized": True,
        "locus": "-",
        "dim_locus": None,
        "omega5": "-",
        "anomaly_free": True,
    }


@functools.cache
def _canonicalize_partitions_and_perms(
    parts_tuple: tuple[tuple[int, ...], ...],
    tail_perms: tuple[tuple[int, ...], ...],
) -> tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None:
    """Canonicalize tail partitions and subgroup up to identical-leg relabeling.

    Args:
        parts_tuple (tuple[tuple[int, ...], ...]): Tuple of tail partitions.
        tail_perms (tuple[tuple[int, ...], ...]): Closed subgroup of 0-based
            tail permutations `(sigma(0), ..., sigma(T-1))`.

    Returns:
        tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]] | None:
        Pair `(sorted_parts, canonical_tail_perms)`, or `None` if `tail_perms`
        permutes non-identical partitions.
    """
    num_tails = len(parts_tuple)
    for sigma in tail_perms:
        for i in range(num_tails):
            if parts_tuple[i] != parts_tuple[sigma[i]]:
                return None

    order = sorted(range(num_tails), key=lambda i: parts_tuple[i])
    inv_order = [0] * num_tails
    for new_pos, old_pos in enumerate(order):
        inv_order[old_pos] = new_pos
    sorted_parts = tuple(parts_tuple[old_pos] for old_pos in order)

    relabelled_perms = [
        tuple(inv_order[sigma[order[new_i]]] for new_i in range(num_tails))
        for sigma in tail_perms
    ]

    blocks: list[list[int]] = []
    i = 0
    while i < num_tails:
        j = i + 1
        while j < num_tails and sorted_parts[j] == sorted_parts[i]:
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
    return sorted_parts, best_conj


def format_partition(part: Sequence[int]) -> str:
    r"""Format a partition into exponential multiplicity notation.

    Args:
        part (Sequence[int]): Integer partition $[p_1, p_2, \dots]$.

    Returns:
        str: Formatted string such as `"[2^{2}, 1^{4}]"`.
    """
    counts = Counter(part)
    elements = [
        f"{k}^{{{counts[k]}}}" if counts[k] > 1 else f"{k}"
        for k in sorted(counts.keys(), reverse=True)
    ]
    return "[" + ", ".join(elements) + "]"


def format_partitions(parts_list: Sequence[Sequence[int]]) -> str:
    """Format a list of tail partitions as a stacked LaTeX `array` block.

    Args:
        parts_list (Sequence[Sequence[int]]): List of integer partitions for
            the $T$ legs.

    Returns:
        str: LaTeX math mode `array` string.
    """
    rows = r" \\ ".join(f"{{{format_partition(p)}}}" for p in parts_list)
    return r"$\begin{array}{c}" + rows + r"\end{array}$"


def _format_single_algebra_lines(
    alg_str: str, max_factors_per_line: int = 3
) -> list[str]:
    r"""Format a canonical Lie algebra string into condensed, wrapped lines.

    Repeated simple or abelian factors are condensed using direct-sum exponent
    notation (e.g. `A_{3}^{\oplus 3}` or `\mathfrak{u}(1)^{\oplus 5}`), and
    long direct sums are broken across lines of at most `max_factors_per_line`
    distinct factor groups.

    Args:
        alg_str (str): Canonical Lie algebra string such as `"E6"` or
            `"D2 + U1 + U1 + U1 + U1 + U1"`.
        max_factors_per_line (int, optional): Maximum distinct factor tokens
            per line. Defaults to 3.

    Returns:
        list[str]: LaTeX math line strings (without surrounding `$`
        delimiters).
    """
    factors = [f.strip() for f in alg_str.split("+") if f.strip()]
    if not factors:
        return []

    counts: Counter[str] = Counter(factors)
    ordered_unique: list[str] = list(dict.fromkeys(factors))

    tex_parts: list[str] = []
    for fac in ordered_unique:
        mult = counts[fac]
        if fac == "U1":
            base = r"\mathfrak{u}(1)"
        else:
            m = re.fullmatch(r"([A-G])(\d+)", fac)
            base = rf"{m.group(1)}_{{{m.group(2)}}}" if m else fac
        if mult > 1:
            tex_parts.append(rf"{base}^{{\oplus {mult}}}")
        else:
            tex_parts.append(base)

    lines: list[str] = []
    for idx in range(0, len(tex_parts), max_factors_per_line):
        chunk = tex_parts[idx : idx + max_factors_per_line]
        joined = r" \oplus ".join(chunk)
        if idx > 0:
            joined = r"\oplus\, " + joined
        lines.append(joined)
    return lines


def _format_single_algebra_latex(alg_str: str) -> str:
    r"""Format a canonical Lie algebra string into condensed LaTeX notation.

    Args:
        alg_str (str): Canonical Lie algebra string such as `"E6"` or
            `"D4 + U1 + U1"`.

    Returns:
        str: Condensed LaTeX math string (without surrounding `$` delimiters).
    """
    return r" \\ ".join(_format_single_algebra_lines(alg_str))


def format_algebra_cell(
    algebra: str, manifest_algebra: str, max_factors_per_line: int = 3
) -> str:
    r"""Format enhanced and manifest global symmetry algebras in a stacked cell.

    Places the identified global symmetry algebra on top and the manifest
    subalgebra in parentheses below, condensing repeated factors and wrapping
    long direct sums across multiple lines.

    Args:
        algebra (str): Identified global symmetry algebra string.
        manifest_algebra (str): Manifest symmetry subalgebra string.
        max_factors_per_line (int, optional): Maximum distinct factor groups
            per line. Defaults to 3.

    Returns:
        str: LaTeX math mode `array` string, or `"-"` when `algebra` is empty.
    """
    if not algebra:
        return "-"
    alg_lines = _format_single_algebra_lines(
        algebra, max_factors_per_line=max_factors_per_line
    )
    if manifest_algebra:
        man_lines = _format_single_algebra_lines(
            manifest_algebra, max_factors_per_line=max_factors_per_line
        )
        if man_lines:
            man_lines[0] = "(" + man_lines[0]
            man_lines[-1] = man_lines[-1] + ")"
        all_lines = alg_lines + man_lines
        return r"$\begin{array}{c}" + r" \\ ".join(all_lines) + r"\end{array}$"
    if len(alg_lines) == 1:
        return rf"${alg_lines[0]}$"
    return r"$\begin{array}{c}" + r" \\ ".join(alg_lines) + r"\end{array}$"


def _split_top_level_latex_terms(tex_str: str) -> list[tuple[str, str]]:
    """Split a LaTeX polynomial expression into top-level `(sign, term)` pairs.

    Args:
        tex_str (str): LaTeX math string.

    Returns:
        list[tuple[str, str]]: Sequence of `(sign_prefix, term_body)` pairs at
        parenthesis/brace depth 0.
    """
    tokens: list[str] = []
    current = ""
    depth = 0
    i = 0
    while i < len(tex_str):
        if tex_str[i:].startswith(r"\left("):
            depth += 1
            current += r"\left("
            i += 6
        elif tex_str[i:].startswith(r"\right)"):
            depth = max(0, depth - 1)
            current += r"\right)"
            i += 7
        elif tex_str[i] in "({":
            depth += 1
            current += tex_str[i]
            i += 1
        elif tex_str[i] in ")}":
            depth = max(0, depth - 1)
            current += tex_str[i]
            i += 1
        elif depth == 0 and (
            tex_str[i:].startswith(" + ") or tex_str[i:].startswith(" - ")
        ):
            if current:
                tokens.append(current)
            tokens.append(" + " if tex_str[i:].startswith(" + ") else " - ")
            i += 3
            current = ""
        else:
            current += tex_str[i]
            i += 1

    if current:
        tokens.append(current)

    if not tokens:
        return []

    pairs: list[tuple[str, str]] = [("", tokens[0])]
    for idx in range(1, len(tokens), 2):
        sign = tokens[idx]
        body = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        pairs.append((sign, body))
    return pairs


def _estimate_latex_visual_width(tex_fragment: str) -> int:
    """Estimate the rendered horizontal character width of a LaTeX math token.

    Args:
        tex_fragment (str): LaTeX math substring.

    Returns:
        int: Approximate visual width in character units.
    """
    s = tex_fragment
    # For fractions, approximate width by the longer of numerator/denominator.
    frac_pat = re.compile(r"\\frac\{([^{}]*)\}\{([^{}]*)\}")
    while frac_pat.search(s):
        s = frac_pat.sub(
            lambda m: (
                m.group(1) if len(m.group(1)) >= len(m.group(2)) else m.group(2)
            ),
            s,
        )
    s = re.sub(r"\\(left|right|bigl|bigr|Bigl|Bigr|quad|omega)", "w", s)
    s = re.sub(r"[_^{}\\]", "", s)
    return max(1, len(s))


def format_pl_latex(
    pl_expr: sp.Expr,
    terms_per_line: int = 3,
    max_line_visual_width: int = 38,
) -> str:
    r"""Format a plethystic logarithm polynomial into a width-bounded block.

    Splits both top-level terms in $t$ and multi-term parenthesized character
    coefficients `\left( ... \right) t^k` across multiple `aligned` lines so
    that the `PL(HS) / PL(HWG)` column fits within `\textwidth`.

    Args:
        pl_expr (sp.Expr): Symbolic plethystic logarithm expression in $t$ (and
            optional fugacities).
        terms_per_line (int, optional): Maximum additive terms per line.
            Defaults to 3.
        max_line_visual_width (int, optional): Soft upper bound on estimated
            rendered characters per line. Defaults to 38.

    Returns:
        str: Inline LaTeX math string or multi-line `aligned` math block.
    """
    pl_tex = to_latex(pl_expr).replace("w", r"\omega")
    top_pairs = _split_top_level_latex_terms(pl_tex)
    if not top_pairs:
        return f"${pl_tex}$"

    lines: list[str] = []
    pending_line = ""
    pending_count = 0
    pending_width = 0

    def _flush_pending() -> None:
        nonlocal pending_line, pending_count, pending_width
        if pending_line:
            lines.append(pending_line)
            pending_line = ""
            pending_count = 0
            pending_width = 0

    paren_term_re = re.compile(r"^\\left\((.*)\\right\)(.*)$", flags=re.DOTALL)

    for sign, body in top_pairs:
        m = paren_term_re.fullmatch(body.strip())
        if m:
            inner_poly = m.group(1)
            t_suffix = m.group(2)
            inner_pairs = _split_top_level_latex_terms(inner_poly)
            total_inner_width = sum(
                _estimate_latex_visual_width(s + b) for s, b in inner_pairs
            )
            if (
                len(inner_pairs) > terms_per_line
                or total_inner_width > max_line_visual_width
            ):
                _flush_pending()
                inner_lines: list[str] = []
                cur_inner = ""
                cur_cnt = 0
                cur_w = 0
                for in_sign, in_body in inner_pairs:
                    piece = in_sign + in_body
                    w = _estimate_latex_visual_width(piece)
                    if cur_cnt > 0 and (
                        cur_cnt >= terms_per_line
                        or cur_w + w > max_line_visual_width
                    ):
                        inner_lines.append(cur_inner)
                        cur_inner = piece
                        cur_cnt = 1
                        cur_w = w
                    else:
                        cur_inner += piece
                        cur_cnt += 1
                        cur_w += w
                if cur_inner:
                    inner_lines.append(cur_inner)

                if len(inner_lines) == 1:
                    lines.append(
                        f"{sign}\\left({inner_lines[0]}\\right){t_suffix}"
                    )
                else:
                    lines.append(f"{sign}\\left({inner_lines[0]}\\right.")
                    for mid_line in inner_lines[1:-1]:
                        lines.append(rf"\quad {mid_line}")
                    lines.append(
                        rf"\quad \left.{inner_lines[-1]}\right){t_suffix}"
                    )
                continue

        piece = sign + body
        w = _estimate_latex_visual_width(piece)
        if pending_count > 0 and (
            pending_count >= terms_per_line
            or pending_width + w > max_line_visual_width
        ):
            _flush_pending()
        pending_line += piece
        pending_count += 1
        pending_width += w

    _flush_pending()

    if len(lines) <= 1:
        single = lines[0] if lines else pl_tex
        return f"${single}$"
    return r"$\begin{aligned} & " + r" \\ & ".join(lines) + r"\end{aligned}$"


@functools.cache
def _format_pl_str_cached(
    pl_str: str,
    is_hwg: bool = False,
    max_order_hwg: float | None = None,
) -> str:
    """Parse and format a serialized PL string with caching and optional truncation.

    Args:
        pl_str (str): Serialized SymPy expression string.
        is_hwg (bool, optional): Whether the expression is a `PL(HWG)` series.
            Defaults to False.
        max_order_hwg (float | None, optional): Maximum `t`-degree to retain
            when `is_hwg` is True. Defaults to None (no truncation).

    Returns:
        str: Formatted LaTeX math block.
    """
    expr = sp.sympify(pl_str)
    was_truncated = False
    if is_hwg and max_order_hwg is not None:
        t_sym = next(
            (s for s in expr.free_symbols if s.name == "t"),
            None,
        )
        if t_sym is not None:
            kept_terms: list[sp.Expr] = []
            for term in sp.Add.make_args(expr):
                _, pow_t = term.as_independent(t_sym, as_Add=False)
                if pow_t == 1:
                    deg = 0.0
                elif pow_t == t_sym:
                    deg = 1.0
                elif pow_t.is_Pow and pow_t.base == t_sym:
                    deg = float(pow_t.exp)
                else:
                    deg = float(sp.degree(term, t_sym))
                if deg <= max_order_hwg + 1e-9:
                    kept_terms.append(term)
                else:
                    was_truncated = True
            if not kept_terms:
                return r"$\dots$"
            expr = sp.Add(*kept_terms)

    if is_hwg:
        formatted = format_pl_latex(
            expr, terms_per_line=3, max_line_visual_width=36
        )
        if was_truncated:
            if formatted.endswith(r"\end{aligned}$"):
                formatted = (
                    formatted[: -len(r"\end{aligned}$")]
                    + r" + \dots\end{aligned}$"
                )
            else:
                formatted = formatted[:-1] + r" + \dots$"
        return formatted
    return format_pl_latex(expr, terms_per_line=3, max_line_visual_width=38)


def generate_tikz_quiver(
    partitions: Sequence[Sequence[int]], central_node_type: str
) -> str:
    """Render a star-shaped quiver with radial legs as an inline TikZ picture.

    Args:
        partitions (Sequence[Sequence[int]]): Tail partitions defining the star
            quiver.
        central_node_type (str): Central gauge node type (`"U"`, `"SO_even"`,
            `"USp"`, or `"SO_odd"`).

    Returns:
        str: LaTeX `tikzpicture` environment string.
    """
    q = star_quiver(
        [list(p) for p in partitions], central_node_type=central_node_type
    )
    ranges = get_tail_ranges(partitions, central_node_type)

    num_tails = len(partitions)
    if num_tails == 3:
        angles: list[float] = [180, 0, 90]
    elif num_tails == 4:
        angles = [180, 0, 90, 270]
    else:
        angles = [i * 360 / num_tails for i in range(num_tails)]

    def _get_color(alg: str) -> str:
        """Return the TikZ fill option for a gauge node algebra."""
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
    json_files: list[str],
    central_node_type: str,
    label: str,
    include_plots: bool = False,
    max_order_hwg: float | None = None,
    include_s_duality: bool = False,
    deduplicate_conjugates: bool = True,
) -> str:
    r"""Compile JSON database files into chunked LaTeX `longtable` blocks.

    Args:
        json_files (list[str]): Paths to wreathed star-quiver JSON files.
        central_node_type (str): Central gauge node type (`"U"`, `"SO_even"`,
            `"USp"`, or `"SO_odd"`).
        label (str): Base LaTeX table label prefix.
        include_plots (bool, optional): Whether to include the inline TikZ
            `Quiver` diagram column. Defaults to False.
        max_order_hwg (float | None, optional): Maximum `t`-degree to retain
            in `PL(HWG)`. Defaults to None (full HWG).
        include_s_duality (bool, optional): Whether to include S-duality-only
            graph automorphisms not realized on $\mathcal{M}_{0,T}$. Defaults
            to False (only 4d physical symmetries).
        deduplicate_conjugates (bool, optional): Whether to deduplicate
            conjugate subgroups under relabeling of identical punctures.
            Defaults to True.

    Returns:
        str: Concatenated LaTeX `longtable` source code.
    """
    raw_data: list[dict[str, Any]] = []
    for json_path in json_files:
        raw_data.extend(load_json_database(json_path))

    if not raw_data:
        return ""

    raw_data.sort(
        key=lambda row: (
            sum(row["partitions"][0]),
            -row["dim_CB"],
            row["wreathing_group_order"],
        )
    )

    all_data: list[dict[str, Any]] = []
    seen_canonical: set[
        tuple[tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]]
    ] = set()

    for row in raw_data:
        parts = row["partitions"]
        num_tails = len(parts)
        tail_perms_set = {
            tuple(range(num_tails))
            if not elem
            else tuple(
                map_permutation_to_tails(parts, central_node_type, elem)
            )
            for elem in row["wreathing_group"]
        }
        tail_perms_tuple = tuple(sorted(tail_perms_set))

        if deduplicate_conjugates:
            parts_tuple = tuple(tuple(int(x) for x in p) for p in parts)
            canon_key = _canonicalize_partitions_and_perms(
                parts_tuple, tail_perms_tuple
            )
            if canon_key is None or canon_key in seen_canonical:
                continue
            seen_canonical.add(canon_key)
            row = dict(row)
            row["_canon_tail_perms"] = list(canon_key[1])
        else:
            row = dict(row)
            row["_canon_tail_perms"] = [list(p) for p in tail_perms_tuple]

        if not include_s_duality:
            info = classify_4d_wreathing(row["_canon_tail_perms"], parts)
            if not info["is_4d_realized"]:
                continue

        all_data.append(row)

    if not all_data:
        return ""

    latex_code: list[str] = []
    chunk_size = 50
    if include_plots:
        col_spec = r"{c|c|c|c|c|c|c}"
        hhline_spec = r" \hhline{=|=|=|=|=|=|=}"
        header_cols = (
            r"Partitions & Quiver & CB & Wr. Group & Wr. Order & "
            r"$\begin{array}{c}\text{Algebra} \\ (\text{Manifest})\end{array}$"
            r" & "
            r"$\begin{array}{c}\text{PL(HS)} \\ \text{PL(HWG)}\end{array}$ \\"
        )
    else:
        col_spec = r"{c|c|c|c|c|c}"
        hhline_spec = r" \hhline{=|=|=|=|=|=}"
        header_cols = (
            r"Partitions & CB & Wr. Group & Wr. Order & "
            r"$\begin{array}{c}\text{Algebra} \\ (\text{Manifest})\end{array}$"
            r" & "
            r"$\begin{array}{c}\text{PL(HS)} \\ \text{PL(HWG)}\end{array}$ \\"
        )

    for i in range(0, len(all_data), chunk_size):
        chunk = all_data[i : i + chunk_size]

        latex_code.extend(
            [
                r"\begingroup",
                r" \footnotesize",
                r" \setlength{\tabcolsep}{3pt}",
                r" \pagestyle{empty}\renewcommand{\arraystretch}{1.2}",
                rf" \begin{{longtable}}{col_spec}",
                rf" \label{{{label}_{i // chunk_size}}} {header_cols}",
                hhline_spec,
                r" \endfirsthead",
                f" {header_cols}",
                hhline_spec,
                r" \endhead",
            ]
        )

        for row in chunk:
            parts_tex = format_partitions(row["partitions"])
            cb = row["dim_CB"]
            wr_order = row["wreathing_group_order"]

            tail_perms = row.get("_canon_tail_perms")
            if tail_perms is None:
                tail_perms = []
                for elem in row["wreathing_group"]:
                    if not elem:
                        tail_perms.append(list(range(len(row["partitions"]))))
                    else:
                        tail_perms.append(
                            map_permutation_to_tails(
                                row["partitions"], central_node_type, elem
                            )
                        )

            wr_group_tex = identify_group_and_format(
                tail_perms, len(row["partitions"])
            )

            alg_cell_tex = format_algebra_cell(
                row.get("algebra", ""), row.get("manifest_algebra", "")
            )

            pl_tex = _format_pl_str_cached(row["pl"], is_hwg=False)

            pl_hwg_str = row.get("pl_hwg", "")
            if pl_hwg_str:
                pl_hwg_tex = _format_pl_str_cached(
                    pl_hwg_str, is_hwg=True, max_order_hwg=max_order_hwg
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

            if include_plots:
                quiver_tex = generate_tikz_quiver(
                    row["partitions"], central_node_type
                )
                latex_code.append(
                    f" {parts_tex} & {quiver_tex} & ${cb}$ & "
                    f"{wr_group_tex} & ${wr_order}$ & {alg_cell_tex} & "
                    f"{pl_cell_tex} \\\\"
                )
            else:
                latex_code.append(
                    f" {parts_tex} & ${cb}$ & "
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
    """Parse CLI arguments and write `{T}Punc_{type}_appendix.tex` files."""
    parser = argparse.ArgumentParser(
        description=(
            "Convert Quiver Database JSON files into split "
            "{T}Punc_{type}_appendix.tex LaTeX tables."
        )
    )
    parser.add_argument(
        "db_dir",
        nargs="?",
        help="Path to the databases directory (default: databases/)",
        default="databases/",
    )
    parser.add_argument(
        "--output-dir",
        help="Directory to save the {T}Punc_{type}_appendix.tex files",
        default="drafts",
    )
    parser.add_argument(
        "--output",
        help=(
            "Optional legacy output path or directory; if a directory is given "
            "or omitted, writes {T}Punc_{type}_appendix.tex files."
        ),
        default=None,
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
        "--plot",
        action="store_true",
        default=False,
        help="Include inline TikZ quiver diagrams in the generated tables",
    )
    parser.add_argument(
        "--max_order_hwg",
        "--max-order-hwg",
        dest="max_order_hwg",
        type=float,
        default=None,
        help=(
            "Truncate the PL(HWG) expression to terms of t-degree <= "
            "max_order_hwg (appending + \\dots when higher-order terms "
            "are omitted)."
        ),
    )
    parser.add_argument(
        "--include-s-duality",
        action="store_true",
        default=False,
        help=(
            "Include S-duality-only graph automorphisms not realized on the "
            "4d conformal manifold M_{0,T} (by default, only physically "
            "realized 4d symmetries are included)."
        ),
    )
    parser.add_argument(
        "--keep-conjugate-duplicates",
        action="store_true",
        default=False,
        help=(
            "Keep conjugate duplicate subgroups under relabeling of "
            "identical punctures (by default, rows are deduplicated up to "
            "conjugacy in Gamma_punct)."
        ),
    )
    args = parser.parse_args()

    db_dir = args.db_dir
    if not os.path.isdir(db_dir):
        print(f"Directory {db_dir} not found.")
        sys.exit(1)

    output_dir = args.output_dir
    if args.output:
        if os.path.isdir(args.output) or args.output.endswith(os.sep):
            output_dir = args.output
        elif os.path.dirname(args.output):
            output_dir = os.path.dirname(args.output)
    os.makedirs(output_dir, exist_ok=True)

    family_specs = [
        ("A", "U", "tbl:a_type"),
        ("B", "SO_odd", "tbl:b_type"),
        ("C", "USp", "tbl:c_type"),
        ("D", "SO_even", "tbl:d_type"),
    ]
    if args.type is not None:
        family_specs = [s for s in family_specs if s[0] == args.type]

    all_files: dict[str, list[str]] = {}
    t_values: set[int] = set()
    for fam, _, _ in family_specs:
        pattern = (
            f"{fam}_star_*_T{args.T}_*.json"
            if args.T is not None
            else f"{fam}_star_*.json"
        )
        files = sorted(
            glob.glob(os.path.join(db_dir, pattern)),
            key=lambda p: (
                int(m.group(1)) if (m := re.search(r"_N(\d+)_", p)) else 0,
                p,
            ),
        )
        all_files[fam] = files
        for fname in files:
            m = re.search(r"_T(\d+)_", fname)
            if m:
                t_values.add(int(m.group(1)))

    for num_tails in sorted(t_values):
        first_for_t = True
        for fam, c_type, tbl_prefix in family_specs:
            fam_files = [
                f for f in all_files.get(fam, []) if f"_T{num_tails}_" in f
            ]
            if not fam_files:
                continue

            table_body = generate_latex_table(
                fam_files,
                c_type,
                f"{tbl_prefix}-T{num_tails}",
                include_plots=args.plot,
                max_order_hwg=args.max_order_hwg,
                include_s_duality=args.include_s_duality,
                deduplicate_conjugates=not args.keep_conjugate_duplicates,
            )
            if not table_body:
                continue

            section_lines: list[str] = []
            if first_for_t:
                section_lines.append(
                    f"\\section{{Tables for {num_tails}-Punctured Spheres}}"
                )
                first_for_t = False
            section_lines.append(f"\\subsection{{{fam}-type}}")
            section_lines.append(table_body)
            section_lines.append("")

            out_path = os.path.join(
                output_dir, f"{num_tails}Punc_{fam}_appendix.tex"
            )
            with open(out_path, "w") as f:
                f.write("\n".join(section_lines))
            print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
