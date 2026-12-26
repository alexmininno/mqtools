"""Brane locking multi-cone decomposition and Coulomb-branch abelian orbifolds.

Implements the 5-brane web locking algorithm (`brane_lock_cones`,
`arXiv:2111.04745` and `arXiv:2303.16939`) expressing the Higgs branch of a
linear `U`/`SU` quiver as a `QuiverUnion` of purely unitary 3d `N=4` Coulomb
branches, and diagrammatic cyclic `Z_k` Coulomb-branch orbifolds
(`coulomb_orbifold_quiver`, `arXiv:2311.02773`).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from typing import Any

import networkx as nx

from ..core import QuiverNode, _remap_hs_kwargs, _require_int_not_bool
from ..physics import (
    _compute_gauge_lacing_ratios,
    _get_quiver_hyperedges,
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..quiver import Quiver
from ..union import QuiverUnion


__all__ = [
    "brane_lock_cones",
    "coulomb_orbifold_quiver",
]


def _coerce_quiver(quiver: Quiver | str, name: str = "quiver") -> Quiver:
    """Coerce a `Quiver` instance or linear quiver string into a `Quiver`.

    Args:
        quiver (Quiver | str): Input `Quiver` object or string specification.
        name (str, optional): Parameter name for error messages. Defaults to
            `"quiver"`.

    Returns:
        Quiver: Validated `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` instance nor a `str`.
    """
    if isinstance(quiver, str):
        return Quiver(quiver)
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"Expected Quiver instance or quiver string for {name}, "
            f"got {type(quiver).__name__}."
        )
    return quiver


def _extract_linear_usu_chain(
    quiver: Quiver,
) -> tuple[list[int], list[int], list[str]]:
    """Extract `(flavors, ranks, algebras)` along a linear `U`/`SU` quiver.

    Args:
        quiver (Quiver): Linear quiver containing `U` and/or `SU` gauge nodes
            with fundamental flavor attachments.

    Returns:
        tuple[list[int], list[int], list[str]]: Triple `(nf_list, k_list,
        s_list)` ordered along the linear gauge chain from left to right.

    Raises:
        ValueError: If `quiver` contains non-`U`/`SU` nodes, self-loops,
            hyperedges, non-unit charges, cycles, or branching gauge vertices.
    """
    if _get_quiver_hyperedges(quiver):
        raise ValueError(
            "brane_lock_cones does not support quivers with multi-node "
            "hyperedges."
        )

    gauge_nodes: list[int] = []
    for u in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[u]["data"]
        if quiver.graph.has_edge(u, u):
            raise ValueError(
                f"brane_lock_cones does not support self-loops on node {u}."
            )
        if nd.algebra not in ("U", "SU"):
            raise ValueError(
                f"brane_lock_cones requires U or SU nodes, got {nd.label!r} "
                f"at node {u}."
            )
        if not nd.is_flavor:
            if nd.N < 1:
                raise ValueError(
                    f"Gauge node {u} must have N >= 1, got {nd.N}."
                )
            gauge_nodes.append(u)

    if not gauge_nodes:
        return [], [], []

    g_set = set(gauge_nodes)
    g_sub = nx.Graph()
    g_sub.add_nodes_from(gauge_nodes)
    flavor_counts: dict[int, int] = dict.fromkeys(gauge_nodes, 0)

    for u, v, data in quiver.graph.edges(data=True):
        nu = quiver.graph.nodes[u]["data"]
        nv = quiver.graph.nodes[v]["data"]
        channels = _unpack_edge_channels(
            data.get("weight", 1), u, v, nu.is_flavor, nv.is_flavor
        )
        if u in g_set and v in g_set:
            if channels != [(1, 1, 1)]:
                raise ValueError(
                    f"brane_lock_cones requires unit-weight simply-laced "
                    f"gauge bonds, got {channels!r} on ({u}, {v})."
                )
            g_sub.add_edge(u, v)
        elif u in g_set and nv.is_flavor:
            for m_e, q_u, q_v in channels:
                if abs(q_u) != 1 or abs(q_v) != 1:
                    raise ValueError(
                        "brane_lock_cones requires fundamental unit-charge "
                        f"flavor edges, got charges ({q_u}, {q_v})."
                    )
                flavor_counts[u] += int(m_e) * int(nv.N)
        elif v in g_set and nu.is_flavor:
            for m_e, q_u, q_v in channels:
                if abs(q_u) != 1 or abs(q_v) != 1:
                    raise ValueError(
                        "brane_lock_cones requires fundamental unit-charge "
                        f"flavor edges, got charges ({q_u}, {q_v})."
                    )
                flavor_counts[v] += int(m_e) * int(nu.N)

    if not nx.is_connected(g_sub):
        raise ValueError(
            "brane_lock_cones requires a connected linear gauge chain."
        )
    if any(g_sub.degree(u) > 2 for u in gauge_nodes):
        raise ValueError(
            "brane_lock_cones requires a linear (unbranched) U/SU gauge chain."
        )
    if g_sub.number_of_edges() != len(gauge_nodes) - 1:
        raise ValueError(
            "brane_lock_cones does not support cyclic gauge graphs."
        )

    if len(gauge_nodes) == 1:
        ordered = list(gauge_nodes)
    else:
        endpoints = sorted(u for u in gauge_nodes if g_sub.degree(u) == 1)
        ordered = [endpoints[0]]
        prev = -1
        curr = endpoints[0]
        while True:
            nxt_list = [nb for nb in g_sub.neighbors(curr) if nb != prev]
            if not nxt_list:
                break
            prev = curr
            curr = nxt_list[0]
            ordered.append(curr)

    nf_list = [flavor_counts[u] for u in ordered]
    k_list = [int(quiver.graph.nodes[u]["data"].N) for u in ordered]
    s_list = [str(quiver.graph.nodes[u]["data"].algebra) for u in ordered]
    return nf_list, k_list, s_list


def _collapse_sequence(seq: Sequence[int]) -> list[int]:
    """Collapse an integer sequence into a non-increasing sequence.

    Applies the box-pushing collapse operator of `arXiv:2111.04745` Section
    3.2: whenever `x_j < x_{j+1}` at the leftmost inversion `j`, replaces
    `(x_j, x_{j+1})` by `(ceil((x_j + x_{j+1})/2), floor((x_j + x_{j+1})/2))`
    until the sequence is non-increasing.

    Args:
        seq (Sequence[int]): Input integer sequence of 5-brane slopes.

    Returns:
        list[int]: Stabilized non-increasing integer list.
    """
    arr = [int(x) for x in seq]
    m_len = len(arr)
    if m_len <= 1:
        return arr
    while True:
        inv_idx = -1
        for idx in range(m_len - 1):
            if arr[idx] < arr[idx + 1]:
                inv_idx = idx
                break
        if inv_idx < 0:
            return arr
        total = arr[inv_idx] + arr[inv_idx + 1]
        half_lo = total // 2
        arr[inv_idx] = total - half_lo
        arr[inv_idx + 1] = half_lo


def _transpose_partition(part: Sequence[int]) -> list[int]:
    """Compute the Young-diagram transpose of a non-increasing sequence.

    Args:
        part (Sequence[int]): Non-increasing integer sequence.

    Returns:
        list[int]: Row lengths `[|{x in part : x >= r}| for r in 1..max(part)]`,
        or `[]` when `part` has no positive entries.
    """
    if not part:
        return []
    top = max(part)
    if top <= 0:
        return []
    return [sum(1 for x in part if x >= row) for row in range(1, top + 1)]


def _cumul_suffix(seq: Sequence[int]) -> list[int]:
    """Compute suffix partial sums `(Sigma(seq))_i = sum_{j >= i} seq_j`.

    Args:
        seq (Sequence[int]): Input integer sequence.

    Returns:
        list[int]: List of suffix partial sums of length `len(seq)`.
    """
    out = [0] * len(seq)
    running = 0
    for idx in range(len(seq) - 1, -1, -1):
        running += int(seq[idx])
        out[idx] = running
    return out


def _set_partitions(
    items: tuple[int, ...],
) -> list[tuple[tuple[int, ...], ...]]:
    """Enumerate all set partitions of `items` ordered by block minima.

    Args:
        items (tuple[int, ...]): Sorted tuple of distinct integers.

    Returns:
        list[tuple[tuple[int, ...], ...]]: All set partitions of `items`.
    """
    if not items:
        return [()]
    partitions: list[list[list[int]]] = [[[items[0]]]]
    for elem in items[1:]:
        next_parts: list[list[list[int]]] = []
        for part in partitions:
            for b_idx in range(len(part)):
                copied = [list(b) for b in part]
                copied[b_idx].append(elem)
                next_parts.append(copied)
            next_parts.append([*[list(b) for b in part], [elem]])
        partitions = next_parts
    return [
        tuple(sorted((tuple(b) for b in part), key=lambda blk: blk[0]))
        for part in partitions
    ]


def _build_base_locking(
    n_gauges: int,
    s_list: Sequence[str],
    lock_sets: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...]:
    """Build the base NS5 brane locking partition `L_base` of `{0, ..., n}`.

    Args:
        n_gauges (int): Number of gauge nodes `n` (`|I_0| == n + 1`).
        s_list (Sequence[str]): Algebra labels (`"U"` or `"SU"`) along the
            gauge chain.
        lock_sets (Sequence[Sequence[int]] | None): Optional user-supplied
            NS5 locking subsets over `{0, ..., n}`.

    Returns:
        tuple[tuple[int, ...], ...]: Canonical partition of `{0, ..., n}` with
        sorted blocks ordered by lowest element.

    Raises:
        TypeError: If `lock_sets` or any element has an invalid type.
        ValueError: If an index in `lock_sets` lies outside `0 .. n_gauges`.
    """
    parent = list(range(n_gauges + 1))

    def _find(x: int) -> int:
        """Find union-find root of `x`.

        Args:
            x (int): Element in `0 .. n_gauges`.

        Returns:
            int: Representative root index.
        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        """Merge union-find sets containing `a` and `b`.

        Args:
            a (int): First element.
            b (int): Second element.
        """
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    if lock_sets is not None:
        if isinstance(lock_sets, (str, bytes)) or not isinstance(
            lock_sets, Sequence
        ):
            raise TypeError(
                "lock_sets must be a sequence of integer sequences, got "
                f"{type(lock_sets).__name__}."
            )
        parsed_groups: list[list[int]] = []
        for grp in lock_sets:
            if isinstance(grp, (str, bytes)) or not isinstance(grp, Sequence):
                raise TypeError(
                    "Each entry of lock_sets must be a sequence of integers, "
                    f"got {type(grp).__name__}."
                )
            g_ints = [_require_int_not_bool(v, "NS5 index") for v in grp]
            for v_idx in g_ints:
                if v_idx < 0 or v_idx > n_gauges:
                    raise ValueError(
                        f"NS5 locking index {v_idx} out of range for linear "
                        f"quiver with {n_gauges} gauge nodes (expected "
                        f"0..{n_gauges})."
                    )
            if g_ints:
                parsed_groups.append(g_ints)

        flat = [v for g in parsed_groups for v in g]
        is_exact_partition = len(flat) == n_gauges + 1 and set(flat) == set(
            range(n_gauges + 1)
        )
        if not is_exact_partition:
            for idx_i, alg_s in enumerate(s_list, start=1):
                if alg_s == "U":
                    _union(idx_i - 1, idx_i)
        for g_ints in parsed_groups:
            first_v = g_ints[0]
            for other_v in g_ints[1:]:
                _union(first_v, other_v)
    else:
        for idx_i, alg_s in enumerate(s_list, start=1):
            if alg_s == "U":
                _union(idx_i - 1, idx_i)

    buckets: dict[int, list[int]] = {}
    for v_idx in range(n_gauges + 1):
        buckets.setdefault(_find(v_idx), []).append(v_idx)
    blocks = [tuple(sorted(vals)) for vals in buckets.values()]
    blocks.sort(key=lambda blk: blk[0])
    return tuple(blocks)


def _is_coarser_locking(
    coarse: tuple[tuple[int, ...], ...],
    fine: tuple[tuple[int, ...], ...],
) -> bool:
    """Return `True` if every block in `fine` is a subset of one in `coarse`.

    Args:
        coarse (tuple[tuple[int, ...], ...]): Candidate coarser (more locked)
            partition.
        fine (tuple[tuple[int, ...], ...]): Candidate finer (less locked)
            partition.

    Returns:
        bool: `True` iff `coarse` is at least as locked as `fine`.
    """
    coarse_sets = [set(blk) for blk in coarse]
    return all(
        any( set(f_blk) <= c_set for c_set in coarse_sets )
        for f_blk in fine
    )


def _build_magnetic_quiver_for_locking(
    locking: tuple[tuple[int, ...], ...],
    ft_left: list[list[int]],
    black_nodes: list[int],
    slopes: list[int],
    n_gauges: int,
    nf_total: int,
    free_twisted_hypers: int,
    free_twisted_hypers_quotient: Any = None,
) -> Quiver:
    """Construct the unitary 3d magnetic quiver for an admissible locking.

    Implements Step beta (equations (3.5)--(3.10)) of `arXiv:2111.04745`.

    Args:
        locking (tuple[tuple[int, ...], ...]): Partition `(L_1, ..., L_c)` of
            `{0, ..., n_gauges}`.
        ft_left (list[list[int]]): Reversed padded S-rule vectors `rho^j` of
            length `nf_total` for `j = 0 .. c - 1`.
        black_nodes (list[int]): D5 chain rank vector `rho^0` of length
            `nf_total`.
        slopes (list[int]): NS5 linking numbers `x_0, ..., x_{n_gauges}`.
        n_gauges (int): Number of electric gauge nodes `n`.
        nf_total (int): Total flavor count `N = sum_i N_i`.
        free_twisted_hypers (int): Decoupled hypermultiplets inherited from the
            parent electric quiver as Coulomb-branch twisted hypermultiplets.
        free_twisted_hypers_quotient (Any, optional): Optional abelian quotient
            inherited from `parent.free_hypers_quotient`. Defaults to `None`.

    Returns:
        Quiver: Unframed purely unitary magnetic quiver for the cone.
    """
    n_colors = len(locking)
    ft_right: list[list[int]] = [
        [
            sum(slopes[idx] for idx in grp if idx > col_i)
            for col_i in range(n_gauges)
        ]
        for grp in locking
    ]

    nz_black = [col for col in range(nf_total) if black_nodes[col] > 0]
    n_black = len(nz_black)

    ranks_mq = [black_nodes[col] for col in nz_black] + [1] * n_colors
    edges_mq: list[tuple[int, int, int]] = []

    # 1. Chain edges along positive-rank D5 black nodes
    for b_pos in range(n_black - 1):
        edges_mq.append((b_pos, b_pos + 1, 1))

    # 2. Edges between colored NS5 U(1) nodes
    for j1 in range(n_colors):
        for j2 in range(j1 + 1, n_colors):
            if nf_total == 0:
                inter_left = 0
            else:
                line1 = ft_left[j1]
                line2 = ft_left[j2]
                inter_left = (
                    sum(
                        line1[i] * line2[i + 1]
                        + line2[i] * line1[i + 1]
                        - 2 * line1[i] * line2[i]
                        for i in range(nf_total - 1)
                    )
                    - line1[nf_total - 1] * line2[nf_total - 1]
                )
            inter_right = sum(
                ft_right[j2][idx] for idx in locking[j1] if idx < n_gauges
            ) + sum(
                ft_right[j1][idx] for idx in locking[j2] if idx < n_gauges
            )
            mult_jj = inter_left + inter_right
            if mult_jj > 0:
                edges_mq.append((n_black + j1, n_black + j2, int(mult_jj)))

    # 3. Edges between colored NS5 U(1) nodes and D5 black chain nodes
    for j_idx in range(n_colors):
        line_j = ft_left[j_idx]
        for b_pos, col in enumerate(nz_black):
            val_next = line_j[col + 1] if (col + 1) < nf_total else 0
            val_curr = line_j[col]
            val_prev = line_j[col - 1] if col > 0 else 0
            mult_jb = val_next - 2 * val_curr + val_prev
            if mult_jb > 0:
                edges_mq.append((b_pos, n_black + j_idx, int(mult_jb)))

    q_cone = Quiver(
        ranks_mq,
        edges_mq,
        free_twisted_hypers=free_twisted_hypers,
        free_twisted_hypers_quotient=free_twisted_hypers_quotient,
    )
    if int(q_cone.dim_cb) == 0:
        return Quiver([])
    if int(q_cone.dim_cb) - int(q_cone.free_twisted_hypers) == 0:
        return Quiver(
            [],
            free_twisted_hypers=free_twisted_hypers,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )
    return q_cone


def brane_lock_cones(
    quiver: Quiver | str,
    lock_sets: Sequence[Sequence[int]] | None = None,
) -> QuiverUnion:
    """Decompose the Higgs branch of a linear `U`/`SU` quiver via brane locking.

    Implements the 5-brane web locking algorithm of Bourget, Grimminger,
    Hanany, Kalveks, and Zhong (`arXiv:2111.04745` and `arXiv:2303.16939`),
    returning a `QuiverUnion` of purely unitary magnetic quivers `Q_0, ...,
    Q_{m-1}` whose 3d `N=4` Coulomb branch union `union_a C(Q_a)` equals the
    reduced classical Higgs branch variety `H(quiver)`. Pairwise and
    higher-order cone intersection quivers are resolved automatically by the
    returned `QuiverUnion`.

    Args:
        quiver (Quiver | str): Input linear `U`/`SU` electric quiver or linear
            quiver string (e.g. `"[2]-(SU(2))-[2]"`, `"[2]-(SU(2))"`, or
            `"[1]-(1)-(SU(2))-(1)-[1]"`).
        lock_sets (Sequence[Sequence[int]] | None, optional): Optional explicit
            NS5 brane locking subsets over `{0, ..., n}`, where `n` is the
            number of gauge nodes. When a complete partition of `{0, ..., n}`
            is supplied, uses it directly as the base locking; when partial
            subsets are supplied, merges them on top of the `U`/`SU`-induced
            locking `L(s)`. Defaults to `None`.

    Returns:
        QuiverUnion: Multi-cone Coulomb-branch `QuiverUnion` of purely unitary
        magnetic quivers representing `H(quiver)`.

    Raises:
        TypeError: If `quiver` or `lock_sets` has an invalid type.
        ValueError: If `quiver` is not a valid linear `U`/`SU` quiver or
            `lock_sets` contains out-of-range NS5 indices.
    """
    q = _coerce_quiver(quiver)
    nf_list, k_list, s_list = _extract_linear_usu_chain(q)
    n_gauges = len(k_list)
    f_hyp = int(q.free_hypers)
    f_quot = q.free_hypers_quotient

    if n_gauges == 0:
        return QuiverUnion(
            [
                Quiver(
                    [],
                    free_twisted_hypers=f_hyp,
                    free_twisted_hypers_quotient=f_quot,
                )
            ],
            branch="coulomb",
        )

    nf_total = sum(nf_list)
    if nf_total == 0:
        total_branes_left: list[int] = []
    else:
        total_branes_left = list(
            reversed(
                _cumul_suffix(_transpose_partition(_cumul_suffix(nf_list)))
            )
        )

    k_ext = [0, *k_list, 0]
    nf_ext = [0, *nf_list, 0]
    slopes = [
        k_ext[i] - k_ext[i + 1] + sum(nf_ext[i + 1 : n_gauges + 1])
        for i in range(n_gauges + 1)
    ]

    base_blocks = _build_base_locking(n_gauges, s_list, lock_sets)
    block_indices = tuple(range(len(base_blocks)))
    compatible_lockings: list[tuple[tuple[int, ...], ...]] = []
    for meta_part in _set_partitions(block_indices):
        merged_blocks = [
            tuple(sorted(v for b_i in meta_blk for v in base_blocks[b_i]))
            for meta_blk in meta_part
        ]
        merged_blocks.sort(key=lambda blk: blk[0])
        compatible_lockings.append(tuple(merged_blocks))

    # Deduplicate while preserving deterministic order
    seen_lockings: set[tuple[tuple[int, ...], ...]] = set()
    unique_lockings: list[tuple[tuple[int, ...], ...]] = []
    for lk in compatible_lockings:
        if lk not in seen_lockings:
            seen_lockings.add(lk)
            unique_lockings.append(lk)

    # Filter by S-rule
    good_records: list[
        tuple[tuple[tuple[int, ...], ...], list[list[int]], list[int]]
    ] = []
    for lk in unique_lockings:
        ft_left_lk: list[list[int]] = []
        srule_ok = True
        for grp in lk:
            collapsed = _collapse_sequence([slopes[idx] for idx in grp])
            if any(val < 0 for val in collapsed):
                srule_ok = False
                break
            srule_vec = _cumul_suffix(_transpose_partition(collapsed))
            if len(srule_vec) > nf_total:
                srule_ok = False
                break
            padded = srule_vec + [0] * (nf_total - len(srule_vec))
            ft_left_lk.append(list(reversed(padded)))
        if not srule_ok:
            continue
        black_lk = [
            total_branes_left[col]
            - sum(ft_left_lk[j][col] for j in range(len(lk)))
            for col in range(nf_total)
        ]
        if any(val < 0 for val in black_lk):
            continue
        good_records.append((lk, ft_left_lk, black_lk))

    if not good_records:
        return QuiverUnion(
            [
                Quiver(
                    [],
                    free_twisted_hypers=f_hyp,
                    free_twisted_hypers_quotient=f_quot,
                )
            ],
            branch="coulomb",
        )

    # Filter by dominance
    dominant_cones: list[Quiver] = []
    for idx1, (lk1, ft_left1, black1) in enumerate(good_records):
        dominated = False
        for idx2, (lk2, _ft_left2, black2) in enumerate(good_records):
            if idx1 == idx2:
                continue
            if _is_coarser_locking(lk1, lk2):
                more_freedom = (
                    all(
                        b1 >= b2
                        for b1, b2 in zip(black1, black2, strict=True)
                    )
                    and black1 != black2
                )
                if not more_freedom:
                    dominated = True
                    break
        if not dominated:
            dominant_cones.append(
                _build_magnetic_quiver_for_locking(
                    lk1,
                    ft_left1,
                    black1,
                    slopes,
                    n_gauges,
                    nf_total,
                    f_hyp,
                    f_quot,
                )
            )

    return QuiverUnion(dominant_cones, branch="coulomb")


def _has_decoupled_u1_center(quiver: Quiver) -> bool:
    """Check whether `quiver` has a decoupled overall `U(1)` gauge center.

    Args:
        quiver (Quiver): Input quiver.

    Returns:
        bool: `True` iff `quiver` is non-empty, unframed, purely unitary, and
        cycle-consistent.
    """
    gauge_nodes = [
        u
        for u, d in quiver.graph.nodes(data=True)
        if not d["data"].is_flavor
    ]
    if not gauge_nodes:
        return False
    if any(
        d["data"].is_flavor or d["data"].algebra != "U"
        for _, d in quiver.graph.nodes(data=True)
    ):
        return False
    _, _, comps = _compute_gauge_lacing_ratios(quiver)
    return bool(comps) and all(c_ok for _, c_ok in comps)


def coulomb_orbifold_quiver(
    quiver: Quiver | str,
    quotient_order: int,
    *,
    cycle_nodes: Sequence[int] | None = None,
) -> Quiver:
    """Apply a diagrammatic abelian `Z_q` orbifold action on the Coulomb branch.

    Implements the abelian monopole-lattice Molien scaling of Hanany, Kumaran,
    Li, Liu, and Sperling (`arXiv:2311.02773` Sections 2, 3.3, and 5) for
    `q = quotient_order`:

    * Given an active subset `S` of `U(1)` gauge nodes, edges internal to `S`
      have their hypermultiplet multiplicity scaled `m -> q * m`, while edges
      connecting `u in S` to a background gauge node `b not in S` acquire a
      `q`-laced directed factor pointing from `u` into `b` (`q_u -> q * q_u`).
    * When `cycle_nodes` is `None`, automatically selects `|S| = 2` `U(1)`
      gauge nodes on unframed unitary quivers (so `Z_q^{|S|-1} = Z_q`, e.g.
      `CG_{2,n} -> CG_{2,qn}` realizing `A_{n-1} / Z_q -> A_{qn-1}`,
      `H^m -> C^{2m} / Z_q`, and `A_{m-1}^{(1)} -> a_{m-1} / Z_q`) or `|S| = 1`
      on framed quivers (so `Z_q^{|S|} = Z_q`).
    * When `cycle_nodes` is supplied explicitly with `|S|` nodes, realizes the
      `Z_q^{|S|-1}` (unframed background) or `Z_q^{|S|}` (framed background)
      Coulomb-branch orbifold (ungauging a spectator `U(1)` anchor when
      `|S| == 1` on an unframed quiver so a single-node selection still acts
      as a faithful `Z_q` quotient).

    Args:
        quiver (Quiver | str): Input magnetic quiver or linear quiver string.
        quotient_order (int): Cyclic orbifold order `q >= 1`.
        cycle_nodes (Sequence[int] | None, optional): Optional explicit subset
            of `U(1)` gauge node indices on which the `Z_q` fugacity action is
            applied. Defaults to `None`.

    Returns:
        Quiver: Orbifolded magnetic quiver whose Coulomb branch is the abelian
        discrete quotient of `C(quiver)`.

    Raises:
        TypeError: If `quiver`, `quotient_order`, or `cycle_nodes` has an
            invalid type.
        ValueError: If `quotient_order < 1`, insufficient `U(1)` gauge nodes
            exist, or `cycle_nodes` creates an inconsistent NSL lacing cycle.
    """
    q = _coerce_quiver(quiver)
    q_ord = _require_int_not_bool(quotient_order, "quotient_order")
    if q_ord < 1:
        raise ValueError(
            f"quotient_order must be >= 1, got {quotient_order!r}."
        )

    he_nodes = {
        u for he in _get_quiver_hyperedges(q) for u in he["nodes"]
    }
    eligible_u1: list[int] = []
    for u in sorted(q.graph.nodes()):
        nd = q.graph.nodes[u]["data"]
        if (
            not nd.is_flavor
            and nd.algebra == "U"
            and nd.N == 1
            and u not in he_nodes
        ):
            eligible_u1.append(u)

    work_q = q.copy()
    is_unframed_u = _has_decoupled_u1_center(work_q)

    if cycle_nodes is not None:
        if isinstance(cycle_nodes, (str, bytes)) or not isinstance(
            cycle_nodes, Sequence
        ):
            raise TypeError(
                "cycle_nodes must be a sequence of integer node indices or "
                f"None, got {type(cycle_nodes).__name__}."
            )
        parsed_s = [
            _require_int_not_bool(u, "cycle_nodes entry") for u in cycle_nodes
        ]
        if not parsed_s:
            raise ValueError("cycle_nodes cannot be empty when provided.")
        if len(set(parsed_s)) != len(parsed_s):
            raise ValueError(
                f"cycle_nodes contains duplicate indices: {parsed_s!r}."
            )
        for u_s in parsed_s:
            if u_s not in work_q.graph:
                raise ValueError(
                    f"cycle_nodes index {u_s} is not in quiver."
                )
            nd_s = work_q.graph.nodes[u_s]["data"]
            if nd_s.is_flavor or nd_s.algebra != "U" or nd_s.N != 1:
                raise ValueError(
                    f"cycle_nodes index {u_s} ({nd_s.label}) must be a U(1) "
                    "gauge node."
                )
            if u_s in he_nodes:
                raise ValueError(
                    f"cycle_nodes index {u_s} cannot participate in a "
                    "multi-node hyperedge."
                )
        active_set = set(parsed_s)
        if q_ord > 1 and is_unframed_u and len(active_set) == 1:
            spectators = [
                u
                for u in eligible_u1
                if u not in active_set and not work_q.graph.has_edge(u, u)
            ]
            if not spectators:
                raise ValueError(
                    "Single-node cycle_nodes on an unframed quiver requires "
                    "at least one spectator U(1) gauge node to anchor the "
                    "decoupled overall U(1)."
                )
            spectators.sort(
                key=lambda u: sum(
                    1 for nb in work_q.graph.neighbors(u) if nb != u
                )
            )
            work_q.graph.nodes[spectators[0]]["data"].is_flavor = True
    else:
        if q_ord == 1:
            return work_q
        if is_unframed_u:
            if len(eligible_u1) < 2:
                raise ValueError(
                    "Unframed coulomb_orbifold_quiver requires at least 2 "
                    "U(1) gauge nodes."
                )
            leaves = [
                u
                for u in eligible_u1
                if sum(1 for nb in work_q.graph.neighbors(u) if nb != u) == 1
            ]
            if len(leaves) >= 2:
                active_set = {leaves[0], leaves[-1]}
            else:
                adj_pair: tuple[int, int] | None = None
                for i_u in range(len(eligible_u1)):
                    for j_u in range(i_u + 1, len(eligible_u1)):
                        if work_q.graph.has_edge(
                            eligible_u1[i_u], eligible_u1[j_u]
                        ):
                            adj_pair = (eligible_u1[i_u], eligible_u1[j_u])
                            break
                    if adj_pair is not None:
                        break
                if adj_pair is not None:
                    active_set = {adj_pair[0], adj_pair[1]}
                else:
                    active_set = {eligible_u1[0], eligible_u1[1]}
        else:
            if not eligible_u1:
                raise ValueError(
                    "coulomb_orbifold_quiver requires at least one U(1) gauge "
                    "node."
                )
            leaves = [
                u
                for u in eligible_u1
                if sum(1 for nb in work_q.graph.neighbors(u) if nb != u) == 1
            ]
            active_set = {leaves[0] if leaves else eligible_u1[0]}

    if q_ord == 1:
        return work_q

    nodes_out: list[QuiverNode] = []
    remap: dict[int, int] = {}
    for u in sorted(work_q.graph.nodes()):
        remap[u] = len(nodes_out)
        nodes_out.append(copy.copy(work_q.graph.nodes[u]["data"]))

    out = Quiver(
        nodes_out,
        [],
        graph_type=work_q.graph_type,
        hs_kwargs=_remap_hs_kwargs(work_q.hs_kwargs, remap),
        free_hypers=int(work_q.free_hypers),
        free_twisted_hypers=int(work_q.free_twisted_hypers),
        free_hypers_quotient=work_q.free_hypers_quotient,
        free_twisted_hypers_quotient=work_q.free_twisted_hypers_quotient,
    )

    for u, v, data in work_q.graph.edges(data=True):
        nu = work_q.graph.nodes[u]["data"]
        nv = work_q.graph.nodes[v]["data"]
        w = data.get("weight", 1)
        dst_u = remap[u]
        dst_v = remap[v]

        if u == v:
            for m_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                w, nu.algebra
            ):
                if m_s > 0:
                    if q_s == 1 and rep_s is None and not tr_s:
                        out._add_or_merge_self_loop(dst_u, m_s)
                    else:
                        out._add_or_merge_self_loop(
                            dst_u,
                            {
                                "mult": m_s,
                                "q": q_s,
                                "rep": rep_s,
                                "traceless": tr_s,
                            },
                        )
            continue

        u_in = u in active_set
        v_in = v in active_set
        for m_e, q_u, q_v in _unpack_edge_channels(
            w, u, v, nu.is_flavor, nv.is_flavor
        ):
            if m_e <= 0:
                continue
            if u_in and v_in:
                m_new = q_ord * m_e
                if q_u == 1 and q_v == 1:
                    out.add_edge(dst_u, dst_v, m_new)
                else:
                    out.add_edge(dst_u, dst_v, m_new, charges=(q_u, q_v))
            elif u_in and not v_in:
                if nv.is_flavor:
                    m_new = q_ord * m_e
                    if q_u == 1 and q_v == 1:
                        out.add_edge(dst_u, dst_v, m_new)
                    else:
                        out.add_edge(dst_u, dst_v, m_new, charges=(q_u, q_v))
                else:
                    qu_scaled = q_ord * q_u
                    g_div = math.gcd(abs(qu_scaled), abs(q_v))
                    m_new = m_e * g_div
                    qu_red = qu_scaled // g_div
                    qv_red = q_v // g_div
                    if qu_red == 1 and qv_red == 1:
                        out.add_edge(dst_u, dst_v, m_new)
                    else:
                        out.add_edge(
                            dst_u, dst_v, m_new, charges=(qu_red, qv_red)
                        )
            elif v_in and not u_in:
                if nu.is_flavor:
                    m_new = q_ord * m_e
                    if q_u == 1 and q_v == 1:
                        out.add_edge(dst_u, dst_v, m_new)
                    else:
                        out.add_edge(dst_u, dst_v, m_new, charges=(q_u, q_v))
                else:
                    qv_scaled = q_ord * q_v
                    g_div = math.gcd(abs(q_u), abs(qv_scaled))
                    m_new = m_e * g_div
                    qu_red = q_u // g_div
                    qv_red = qv_scaled // g_div
                    if qu_red == 1 and qv_red == 1:
                        out.add_edge(dst_u, dst_v, m_new)
                    else:
                        out.add_edge(
                            dst_u, dst_v, m_new, charges=(qu_red, qv_red)
                        )
            else:
                if q_u == 1 and q_v == 1:
                    out.add_edge(dst_u, dst_v, m_e)
                else:
                    out.add_edge(dst_u, dst_v, m_e, charges=(q_u, q_v))

    for he in _get_quiver_hyperedges(work_q):
        mapped_he = [remap[u] for u in he["nodes"]]
        out.add_hyperedge(
            mapped_he,
            multiplicity=int(he["multiplicity"]),
            charges=he["charges"],
            matter=he["matter"],
            reps=he["reps"],
        )

    out.compute_excess()
    out.compute_connection()
    _, _, post_comps = _compute_gauge_lacing_ratios(out)
    if any(not ok for _, ok in post_comps):
        raise ValueError(
            "coulomb_orbifold_quiver produced an inconsistent NSL lacing "
            "cycle."
        )
    return out
