"""Multi-cone moduli space union container and inclusion-exclusion evaluators.

Defines `QuiverUnion`, representing a union of intersecting Coulomb or Higgs
branch cones `X = union_{a=0}^{m-1} C(Q_a)` together with pairwise and
higher-order intersection quivers `Q_I` (`|I| >= 2`), automatic Hasse-diagram
meet resolution, and exact inclusion-exclusion Hilbert series evaluation.
"""

from __future__ import annotations

import copy
import hashlib
import html
import itertools
import math
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import networkx as nx

from .core import CoreQuiver, _CallableInt, _require_int_not_bool


if TYPE_CHECKING:
    from .quiver import Quiver


def _scale_dc_order(ord_val: int | float, dc_flag: bool) -> int | float:
    """Scale conformal-dimension `ord_val` to `t`-degree order.

    Args:
        ord_val (int | float): Conformal-dimension truncation cap.
        dc_flag (bool): Whether `double_charge` grading is active.

    Returns:
        int | float: `2 * ord_val` (as `int` when integral) if `dc_flag` is
        `True`, else `ord_val`.
    """
    if not dc_flag:
        return ord_val
    ord_2x = 2 * ord_val
    if abs(ord_2x - round(ord_2x)) < 1e-12:
        return int(round(ord_2x))
    return ord_2x


def _coerce_cone_quiver(item: Any) -> Quiver:
    """Coerce a cone or intersection specification into an independent `Quiver`.

    Args:
        item (Quiver | CoreQuiver | str | Mapping[str, Any]): Input quiver
            instance, linear quiver string, or serialized quiver dictionary.

    Returns:
        Quiver: Copied or newly constructed `Quiver` instance.

    Raises:
        TypeError: If `item` cannot be coerced into a `Quiver`.
    """
    from .quiver import Quiver as _Quiver

    if isinstance(item, _Quiver):
        return item.copy()
    if isinstance(item, CoreQuiver):
        return _Quiver(item.to_dict())
    if isinstance(item, (str, Mapping)):
        return _Quiver(item)
    raise TypeError(
        "Expected Quiver, CoreQuiver, str, or dict for QuiverUnion cone, "
        f"got {type(item).__name__}: {item!r}."
    )


def _normalize_branch_name(branch: str) -> str:
    """Normalize a moduli space branch selector to `'coulomb'` or `'higgs'`.

    Args:
        branch (str): Raw branch selector (`"coulomb"`, `"cb"`, `"higgs"`, or
            `"hb"`).

    Returns:
        str: Canonical `"coulomb"` or `"higgs"`.

    Raises:
        TypeError: If `branch` is not a string.
        ValueError: If `branch` is not a recognized moduli space branch.
    """
    if not isinstance(branch, str):
        raise TypeError(
            f"branch must be a str, got {type(branch).__name__}: {branch!r}."
        )
    clean = branch.strip().lower()
    if clean in ("coulomb", "cb"):
        return "coulomb"
    if clean in ("higgs", "hb"):
        return "higgs"
    raise ValueError(
        f"Unsupported branch {branch!r} for QuiverUnion; expected "
        "'coulomb' or 'higgs'."
    )


def _parse_subset_key(raw_key: Any, n_cones: int) -> frozenset[int]:
    """Normalize an intersection index key into a validated `frozenset[int]`.

    Args:
        raw_key (frozenset[int] | Sequence[int] | set[int] | str): Subset of
            cone indices (`|key| >= 2`), given as a collection of integers or a
            comma-delimited index string such as `"0,1"`.
        n_cones (int): Total number of cones `m` in the parent `QuiverUnion`.

    Returns:
        frozenset[int]: Normalized cone-index subset of cardinality `>= 2`.

    Raises:
        TypeError: If `raw_key` or any element has an unsupported type.
        ValueError: If `|key| < 2` or any cone index lies outside
            `0 .. n_cones - 1`.
    """
    if isinstance(raw_key, str):
        cleaned = raw_key.strip().strip("{}[]()")
        tokens = [tok.strip() for tok in cleaned.split(",") if tok.strip()]
        try:
            indices = [int(tok) for tok in tokens]
        except ValueError as exc:
            raise ValueError(
                f"Invalid string intersection key {raw_key!r}; expected "
                "comma-separated integer cone indices such as '0,1'."
            ) from exc
    elif isinstance(raw_key, (frozenset, set, tuple, list)):
        indices = [_require_int_not_bool(x, "cone index") for x in raw_key]
    else:
        raise TypeError(
            "Intersection key must be a frozenset, tuple, list, set, or "
            f"comma-separated str of cone indices, got "
            f"{type(raw_key).__name__}: {raw_key!r}."
        )

    key_fs = frozenset(indices)
    if len(key_fs) < 2:
        raise ValueError(
            f"Intersection subset key {raw_key!r} must reference at least 2 "
            f"distinct cone indices, got {sorted(key_fs)}."
        )
    for idx in key_fs:
        if idx < 0 or idx >= n_cones:
            raise ValueError(
                f"Intersection cone index {idx} out of range for QuiverUnion "
                f"with {n_cones} cones."
            )
    return key_fs


def _extract_hasse_entries(
    quiver: Quiver,
) -> tuple[Any, list[tuple[int, str, Quiver]]]:
    """Build the Hasse diagram of `quiver` and index its leaf theories.

    Args:
        quiver (Quiver): Cone or intersection quiver to stratify.

    Returns:
        tuple[HasseDiagram, list[tuple[int, str, Quiver]]]: Built
        `HasseDiagram` and list of `(dim_cb, wl_hash, theory_quiver)` triples
        ordered by descending `dim_cb`.
    """
    from .diagrams import hasse_diagram

    hd = hasse_diagram(quiver, allow_bad_quivers=True)
    entries: list[tuple[int, str, Quiver]] = []
    for theory in hd.theories.values():
        d_cb = int(theory.dim_cb)
        h_wl = theory.get_wl_hash(
            include_rebalancing=False, include_free_hypers=False
        )
        entries.append((d_cb, h_wl, theory))
    entries.sort(key=lambda item: -item[0])
    return hd, entries


def _meet_hasse_entries(
    entries_a: Sequence[tuple[int, str, Quiver]],
    entries_b: Sequence[tuple[int, str, Quiver]],
    max_dim: int,
) -> Quiver:
    """Select a maximal-`dim_cb` shared lower-bound quiver `<= max_dim`.

    Args:
        entries_a (Sequence[tuple[int, str, Quiver]]): Hasse entries of the
            first quiver sorted by descending `dim_cb`.
        entries_b (Sequence[tuple[int, str, Quiver]]): Hasse entries of the
            second quiver sorted by descending `dim_cb`.
        max_dim (int): Maximum permitted Coulomb branch dimension.

    Returns:
        Quiver: Greatest common lower-bound `Quiver`, normalized to
        `Quiver([])` when the meet is zero-dimensional with zero free hypers.
    """
    from .quiver import Quiver as _Quiver

    if max_dim <= 0:
        return _Quiver([])

    by_dim_hash_b: dict[tuple[int, str], list[Quiver]] = {}
    for d_b, h_b, q_b in entries_b:
        if 0 < d_b <= max_dim:
            by_dim_hash_b.setdefault((d_b, h_b), []).append(q_b)

    for d_a, h_a, q_a in entries_a:
        if d_a > max_dim:
            continue
        if d_a <= 0:
            break
        cands_b = by_dim_hash_b.get((d_a, h_a))
        if not cands_b:
            continue
        for q_b in cands_b:
            if q_a.is_isomorphic(
                q_b, include_rebalancing=False, include_free_hypers=False
            ):
                if (
                    int(q_a.dim_cb) == 0
                    and int(q_a.free_hypers) == 0
                    and int(q_a.free_twisted_hypers) == 0
                ):
                    return _Quiver([])
                return q_a.copy()

    return _Quiver([])


def _ambient_has_multiple_subcone_copies(
    ambient_hd: Any,
    subcone: Quiver,
) -> bool:
    """Check whether `ambient_hd`'s root contains `>= 2` copies of `subcone`.

    Counts distinct Kraft--Procesi subquiver embeddings on the root theory of
    `ambient_hd` whose subtracted daughter reaches `subcone` in the Hasse
    poset. Product cones such as `A_1 x A_1` (`(1)=2=(1)=2=(1)`) admit two
    distinct embeddings reaching `A_1`, whereas cones with a unique singular
    locus of type `subcone` admit only one.

    Args:
        ambient_hd (HasseDiagram): Built `HasseDiagram` of the ambient cone.
        subcone (Quiver): Candidate shared subcone quiver (`dim_cb > 0`).

    Returns:
        bool: `True` if at least two distinct root subtractions reach
        `subcone`, else `False`.
    """
    from .deformation.subtraction import QuiverSubtraction

    target_h = subcone.get_wl_hash(
        include_rebalancing=False, include_free_hypers=False
    )
    target_ids = [
        nid
        for nid, th in ambient_hd.theories.items()
        if th.get_wl_hash(
            include_rebalancing=False, include_free_hypers=False
        )
        == target_h
        and th.is_isomorphic(
            subcone, include_rebalancing=False, include_free_hypers=False
        )
    ]
    if not target_ids:
        return False
    target_id = target_ids[0]
    if 0 not in ambient_hd.theories or target_id == 0:
        return False

    root_q = ambient_hd.theories[0]
    sub_tool = QuiverSubtraction(root_q)
    reaching_matches = 0
    for _name, sub, template in sub_tool.find_subtractions(
        allow_bad_quivers=True
    ):
        res_q = sub_tool.apply_subtraction(
            sub, template, allow_bad_quivers=True
        )
        res_h = res_q.get_wl_hash(
            include_rebalancing=False, include_free_hypers=False
        )
        matched_vid: int | None = None
        for vid in ambient_hd.graph.successors(0):
            v_th = ambient_hd.theories[vid]
            if v_th.get_wl_hash(
                include_rebalancing=False, include_free_hypers=False
            ) == res_h and v_th.is_isomorphic(
                res_q, include_rebalancing=False, include_free_hypers=False
            ):
                matched_vid = vid
                break
        if matched_vid is not None and (
            matched_vid == target_id
            or nx.has_path(ambient_hd.graph, matched_vid, target_id)
        ):
            reaching_matches += 1
            if reaching_matches >= 2:
                return True
    return False


class QuiverUnion:
    """First-class multi-cone union of intersecting quiver moduli spaces.

    Encodes a reducible hyper-Kahler variety `X = union_{a=0}^{m-1} C(Q_a)`
    arising from multi-junction quotient quiver subtraction, brane locking, or
    decorated quiver transitions, paired with optional or Hasse-resolved
    intersection quivers `{I subseteq {0, ..., m-1}, |I| >= 2 : Q_I}`.

    Attributes:
        cones (tuple[Quiver, ...]): Non-empty tuple of irreducible cone
            `Quiver` instances.
        branch (str): Primary moduli space branch (`"coulomb"` or `"higgs"`).
        label (str | None): Optional human-readable identifier for the union.
    """

    def __init__(
        self,
        cones: Sequence[Quiver | str | Mapping[str, Any]],
        *,
        intersections: (
            Mapping[
                frozenset[int] | tuple[int, ...] | str,
                Quiver | str | Mapping[str, Any],
            ]
            | Sequence[Quiver | str | Mapping[str, Any]]
            | None
        ) = None,
        branch: str = "coulomb",
        label: str | None = None,
    ) -> None:
        """Initialize a `QuiverUnion` from cone quivers and intersections.

        Args:
            cones (Sequence[Quiver | str | Mapping[str, Any]]): Non-empty
                sequence of `Quiver` instances (or quiver strings/dicts)
                representing the individual irreducible cones `Q_0, ...,
                Q_{m-1}`.
            intersections (Mapping | Sequence | None, optional): Optional
                intersection quivers `Q_I` for index subsets `I` with
                `|I| >= 2`. Accepts a mapping keyed by `frozenset[int]`,
                `tuple[int, ...]`, or comma-separated strings `"0,1"`, or a
                flat sequence of pairwise intersection quivers in
                lexicographic `(a, b)` order (e.g. `[Q_{0,1}]` when `m == 2`).
                When `None`, intersections are resolved lazily via
                Hasse-diagram greatest common lower bounds on demand. Defaults
                to `None`.
            branch (str, optional): Primary moduli space branch (`"coulomb"`
                or `"higgs"`). Defaults to `"coulomb"`.
            label (str | None, optional): Optional descriptive label. Defaults
                to `None`.

        Raises:
            TypeError: If `cones`, `intersections`, or `branch` has an invalid
                type.
            ValueError: If `cones` is empty, `branch` is unsupported, or
                `intersections` keys/lengths are invalid.
        """
        if isinstance(cones, (str, bytes, Mapping)) or not isinstance(
            cones, Sequence
        ):
            raise TypeError(
                "cones must be a non-empty sequence of Quiver specifications, "
                f"got {type(cones).__name__}."
            )
        if len(cones) == 0:
            raise ValueError("QuiverUnion requires at least one cone quiver.")

        self.cones: tuple[Quiver, ...] = tuple(
            _coerce_cone_quiver(c) for c in cones
        )
        self.branch: str = _normalize_branch_name(branch)
        self.label: str | None = None if label is None else str(label)

        m = len(self.cones)
        self._intersections: dict[frozenset[int], Quiver] = {}
        self._intersections_explicit: bool = intersections is not None

        if intersections is not None:
            if isinstance(intersections, Mapping):
                for raw_k, raw_q in intersections.items():
                    norm_k = _parse_subset_key(raw_k, m)
                    self._intersections[norm_k] = _coerce_cone_quiver(raw_q)
            elif isinstance(intersections, Sequence) and not isinstance(
                intersections, (str, bytes)
            ):
                seq_int = list(intersections)
                if len(seq_int) > 0:
                    n_pairs = math.comb(m, 2)
                    if len(seq_int) != n_pairs:
                        raise ValueError(
                            f"Sequence intersections length ({len(seq_int)}) "
                            f"must match C({m}, 2) = {n_pairs} pairwise "
                            "intersections (or pass a dict keyed by index "
                            "subsets)."
                        )
                    for pair_idx, q_item in zip(
                        itertools.combinations(range(m), 2),
                        seq_int,
                        strict=True,
                    ):
                        self._intersections[frozenset(pair_idx)] = (
                            _coerce_cone_quiver(q_item)
                        )
            else:
                raise TypeError(
                    "intersections must be a Mapping, a Sequence of Quiver "
                    f"specifications, or None, got "
                    f"{type(intersections).__name__}."
                )

    @property
    def n_cones(self) -> int:
        """Return the number of irreducible cones in the union.

        Returns:
            int: Number of cones `len(self.cones)`.
        """
        return len(self.cones)

    @property
    def ncc(self) -> int:
        """Return cone count compatibility alias matching `Quiver.ncc`.

        Returns:
            int: Number of cones `len(self.cones)`.
        """
        return len(self.cones)

    def __len__(self) -> int:
        """Return the number of cones in the union.

        Returns:
            int: Number of cones `len(self.cones)`.
        """
        return len(self.cones)

    def __iter__(self) -> Iterator[Quiver]:
        """Iterate over the individual cone `Quiver` instances.

        Returns:
            Iterator[Quiver]: Iterator over `self.cones`.
        """
        return iter(self.cones)

    def __getitem__(self, idx: int | slice) -> Any:
        """Return the cone `Quiver` (or tuple slice) at position `idx`.

        Args:
            idx (int | slice): Cone index or slice.

        Returns:
            Quiver | tuple[Quiver, ...]: Indexed cone quiver or tuple of cones.
        """
        return self.cones[idx]

    @property
    def dim_cb(self) -> _CallableInt:
        """Return the quaternionic Coulomb branch dimension `max_a dim_CB(Q_a)`.

        Returns:
            _CallableInt: Dual int/callable Coulomb branch dimension.
        """
        return _CallableInt(max(int(c.dim_cb) for c in self.cones))

    @property
    def coulomb_dim(self) -> _CallableInt:
        """Return alias for `dim_cb`.

        Returns:
            _CallableInt: Quaternionic Coulomb branch dimension.
        """
        return self.dim_cb

    @property
    def dim_hb(self) -> _CallableInt | None:
        """Return the quaternionic Higgs branch dimension `max_a dim_HB(Q_a)`.

        Returns:
            _CallableInt | None: Dual int/callable Higgs branch dimension if
            defined on all cones, else `None`.
        """
        from . import physics

        vals: list[int] = []
        for c in self.cones:
            try:
                v = physics.dim_hb(c, warn=False)
            except ValueError:
                # Anomalous or non-Lagrangian cone has no classical Higgs dim.
                return None
            if v is None:
                return None
            vals.append(int(v))
        return _CallableInt(max(vals))

    @property
    def higgs_dim(self) -> _CallableInt | None:
        """Return alias for `dim_hb`.

        Returns:
            _CallableInt | None: Quaternionic Higgs branch dimension, or `None`
            when undefined on any cone.
        """
        return self.dim_hb

    def classify_quiver(self) -> str:
        """Classify overall balance across all cones (`Good`, `Ugly`, `Bad`).

        Returns:
            str: `"Bad"` if any cone is `"Bad"`, else `"Ugly"` if any cone is
            `"Ugly"`, else `"Good"`.
        """
        statuses = {c.classify_quiver() for c in self.cones}
        if "Bad" in statuses:
            return "Bad"
        if "Ugly" in statuses:
            return "Ugly"
        return "Good"

    @property
    def status(self) -> str:
        """Return balance classification string (`'Good'`, `'Ugly'`, `'Bad'`).

        Returns:
            str: Overall balance classification of the union.
        """
        return self.classify_quiver()

    @property
    def balance(self) -> str:
        """Return alias for `status`.

        Returns:
            str: Overall balance classification of the union.
        """
        return self.classify_quiver()

    @property
    def graph_type(self) -> str:
        """Return uniform `graph_type` of `self.cones`, else `'mixed'`.

        Returns:
            str: Uniform `graph_type` identifier or `"mixed"`.
        """
        types = {c.graph_type for c in self.cones}
        return next(iter(types)) if len(types) == 1 else "mixed"

    def connected_components(self) -> list[Quiver]:
        """Return deep copies of the individual cone `Quiver` instances.

        Returns:
            list[Quiver]: List `[c.copy() for c in self.cones]`.
        """
        return [c.copy() for c in self.cones]

    def to_packed_quiver(self) -> Quiver:
        """Pack all cones into a single disconnected multi-component `Quiver`.

        Returns:
            Quiver: Disjoint-union `Quiver` produced by `pack_disjoint_quivers`.
        """
        from .deformation.base import pack_disjoint_quivers

        return pack_disjoint_quivers(list(self.cones))

    @property
    def n(self) -> int:
        """Return total vertex count across the packed disjoint union of cones.

        Returns:
            int: Total number of vertices in `self.to_packed_quiver()`.
        """
        return self.to_packed_quiver().n

    @property
    def graph(self) -> Any:
        """Return the `networkx.Graph` of `self.to_packed_quiver()`.

        Returns:
            Any: Disjoint-union `networkx.Graph` across all cones.
        """
        return self.to_packed_quiver().graph

    def intersections(
        self, compute: bool = True
    ) -> dict[frozenset[int], Quiver]:
        """Return or compute pairwise and higher-order cone intersections `Q_I`.

        If intersections were already supplied or previously computed, returns
        a dictionary of copied `Quiver` instances keyed by `frozenset[int]`.
        When `compute=True`, `len(self.cones) >= 2`, and `self._intersections`
        is empty, resolves pairwise meets `Q_{a,b}` via Hasse-diagram greatest
        common strict lower bounds (`dim_cb < min(dim(Q_a), dim(Q_b))`) and
        iteratively resolves higher-order intersections `|I| >= 3`, caching the
        results in `self._intersections`. Cones intersecting only at the origin
        map to `Quiver([])`.

        Args:
            compute (bool, optional): Whether to automatically compute missing
                intersections via Hasse-diagram meet when `self._intersections`
                is empty. Defaults to `True`.

        Returns:
            dict[frozenset[int], Quiver]: Mapping `{subset_indices: Q_subset}`
            for index subsets of cardinality `>= 2`.
        """
        if (
            self._intersections
            or self._intersections_explicit
            or not compute
            or len(self.cones) < 2
        ):
            return {k: q.copy() for k, q in self._intersections.items()}

        from .quiver import Quiver as _Quiver

        m = len(self.cones)
        cone_hds: dict[int, Any] = {}
        cone_entries: dict[int, list[tuple[int, str, Quiver]]] = {}
        for idx, cone in enumerate(self.cones):
            if (
                cone.n == 0
                or int(cone.dim_cb) - int(cone.free_twisted_hypers) <= 0
            ):
                cone_hds[idx] = None
                cone_entries[idx] = []
            else:
                hd_i, ent_i = _extract_hasse_entries(cone)
                cone_hds[idx] = hd_i
                cone_entries[idx] = ent_i

        computed: dict[frozenset[int], Quiver] = {}
        extra_entries_cache: dict[
            str, list[tuple[int, str, Quiver]]
        ] = {}

        def _get_entries_for_quiver(
            q_obj: Quiver,
        ) -> list[tuple[int, str, Quiver]]:
            """Retrieve memoized Hasse entries for an intermediate quiver.

            Args:
                q_obj (Quiver): Intermediate intersection quiver.

            Returns:
                list[tuple[int, str, Quiver]]: Sorted `(dim_cb, wl_hash, q)`
                entries.
            """
            if (
                q_obj.n == 0
                or int(q_obj.dim_cb) - int(q_obj.free_twisted_hypers) <= 0
            ):
                return []
            h_key = q_obj.get_wl_hash(
                include_rebalancing=False, include_free_hypers=False
            )
            if h_key not in extra_entries_cache:
                _, ents = _extract_hasse_entries(q_obj)
                extra_entries_cache[h_key] = ents
            return extra_entries_cache[h_key]

        for a, b in itertools.combinations(range(m), 2):
            d_max = (
                min(int(self.cones[a].dim_cb), int(self.cones[b].dim_cb)) - 1
            )
            computed[frozenset((a, b))] = _meet_hasse_entries(
                cone_entries[a], cone_entries[b], max_dim=d_max
            )

        for card in range(3, m + 1):
            for comb in itertools.combinations(range(m), card):
                key_fs = frozenset(comb)
                sub_1 = frozenset(comb[:-1])
                sub_2 = frozenset((*comb[:-2], comb[-1]))
                q_1 = computed[sub_1]
                q_2 = computed[sub_2]
                d_1 = int(q_1.dim_cb)
                d_2 = int(q_2.dim_cb)
                if d_1 == 0 or d_2 == 0:
                    computed[key_fs] = _Quiver([])
                    continue
                same_iso = d_1 == d_2 and q_1.is_isomorphic(
                    q_2, include_rebalancing=False, include_free_hypers=False
                )
                if same_iso:
                    pivot_hd = cone_hds[comb[0]]
                    has_multi = (
                        pivot_hd is not None
                        and _ambient_has_multiple_subcone_copies(pivot_hd, q_1)
                    )
                    if has_multi:
                        ent_1 = _get_entries_for_quiver(q_1)
                        computed[key_fs] = _meet_hasse_entries(
                            ent_1, ent_1, max_dim=d_1 - 1
                        )
                    else:
                        computed[key_fs] = q_1.copy()
                else:
                    max_d = (d_1 - 1) if d_1 == d_2 else min(d_1, d_2)
                    computed[key_fs] = _meet_hasse_entries(
                        _get_entries_for_quiver(q_1),
                        _get_entries_for_quiver(q_2),
                        max_dim=max_d,
                    )

        self._intersections = computed
        return {k: q.copy() for k, q in self._intersections.items()}

    def _resolve_subset_quivers_for_ie(self) -> dict[frozenset[int], Quiver]:
        """Resolve all subset quivers `|I| >= 2` for inclusion-exclusion.

        Preserves user-supplied partial intersection dictionaries by treating
        omitted pairs `{a, b}` (and any supersets containing an omitted pair)
        as intersecting only at the trivial origin `Quiver([])`, while
        iteratively intersecting higher subsets whose constituent pairs are all
        non-trivially present.

        Returns:
            dict[frozenset[int], Quiver]: Complete mapping for all `|I| >= 2`.
        """
        from .quiver import Quiver as _Quiver

        m = len(self.cones)
        if m < 2:
            return {}
        if not self._intersections:
            return self.intersections(compute=True)

        full_map: dict[frozenset[int], Quiver] = {}
        for a, b in itertools.combinations(range(m), 2):
            pair_k = frozenset((a, b))
            if pair_k in self._intersections:
                full_map[pair_k] = self._intersections[pair_k]
            else:
                full_map[pair_k] = _Quiver([])

        for card in range(3, m + 1):
            for comb in itertools.combinations(range(m), card):
                key_fs = frozenset(comb)
                if key_fs in self._intersections:
                    full_map[key_fs] = self._intersections[key_fs]
                    continue
                if any(
                    full_map[frozenset((x, y))].n == 0
                    and int(full_map[frozenset((x, y))].free_hypers) == 0
                    and int(full_map[frozenset((x, y))].free_twisted_hypers)
                    == 0
                    for x, y in itertools.combinations(comb, 2)
                ):
                    full_map[key_fs] = _Quiver([])
                    continue
                sub_1 = frozenset(comb[:-1])
                sub_2 = frozenset((*comb[:-2], comb[-1]))
                q_1 = full_map[sub_1]
                q_2 = full_map[sub_2]
                d_1 = int(q_1.dim_cb)
                d_2 = int(q_2.dim_cb)
                if d_1 == 0 or d_2 == 0:
                    full_map[key_fs] = _Quiver([])
                elif d_1 == d_2 and q_1.is_isomorphic(
                    q_2, include_rebalancing=False, include_free_hypers=False
                ):
                    pivot_hd, _ = _extract_hasse_entries(self.cones[comb[0]])
                    if _ambient_has_multiple_subcone_copies(pivot_hd, q_1):
                        _, ent_1 = _extract_hasse_entries(q_1)
                        full_map[key_fs] = _meet_hasse_entries(
                            ent_1, ent_1, max_dim=d_1 - 1
                        )
                    else:
                        full_map[key_fs] = q_1.copy()
                else:
                    _, ent_1 = _extract_hasse_entries(q_1)
                    _, ent_2 = _extract_hasse_entries(q_2)
                    max_d = (d_1 - 1) if d_1 == d_2 else min(d_1, d_2)
                    full_map[key_fs] = _meet_hasse_entries(
                        ent_1, ent_2, max_dim=max_d
                    )
        return full_map

    def coulomb_hs(self, order: int | float = 10, **kwargs: Any) -> Any:
        """Evaluate the Coulomb branch Hilbert series via inclusion-exclusion.

        Computes:
            `HS(union_{a=0}^{m-1} C_a) = sum_{I != empty} (-1)^{|I|-1} HS(C_I)`
        where `C_{a} = self.cones[a]`, `C_I` for `|I| >= 2` is obtained from
        `self.intersections(compute=True)`, and zero-dimensional origin
        intersections contribute `HS = 1`.

        Args:
            order (int | float, optional): Maximum truncation order in the
                grading variable `t`. Defaults to `10`.
            **kwargs (Any): Additional keyword options forwarded to
                `Quiver.coulomb_hs` (e.g. `refined`, `double_charge`,
                `grading_var`).

        Returns:
            list[Any] | SeriesResult: Combined Coulomb branch `SeriesResult`
            (or coefficient list when `as_list=True`).
        """
        from .hilbert_series.result import SeriesResult

        as_list = bool(kwargs.pop("as_list", False))
        dc = bool(kwargs.get("double_charge", False))
        sr_order = _scale_dc_order(order, dc)
        m = len(self.cones)
        can_cache_iso = not bool(kwargs.get("refined")) and not bool(
            kwargs.get("fugacities")
        )
        iso_cache: dict[str, Any] = {}

        def _eval_cone_cb(q_item: Quiver) -> Any:
            """Evaluate or fetch cached Coulomb branch series for `q_item`.

            Args:
                q_item (Quiver): Cone or intersection quiver.

            Returns:
                SeriesResult | int: `1` for a zero-dimensional origin quiver,
                else `SeriesResult`.
            """
            if (
                int(q_item.dim_cb) == 0
                and int(q_item.free_twisted_hypers) == 0
            ):
                return 1
            if q_item.n == 0 and int(q_item.free_twisted_hypers) > 0:
                from .hilbert_series.utils.utils import (
                    free_hypers_hilbert_series,
                )

                dc_cone = bool(
                    kwargs.get(
                        "double_charge",
                        q_item.hs_kwargs.get("double_charge", False),
                    )
                )
                return free_hypers_hilbert_series(
                    int(q_item.free_twisted_hypers),
                    order=order,
                    quotient=q_item.free_twisted_hypers_quotient,
                    double_charge=dc_cone,
                    refined=bool(
                        kwargs.get(
                            "refined", q_item.hs_kwargs.get("refined", False)
                        )
                    ),
                    grading_var=kwargs.get("grading_var", "t"),
                    branch="coulomb",
                )
            use_cache = can_cache_iso and not q_item.hs_kwargs
            if use_cache:
                h_k = q_item.get_wl_hash(include_rebalancing=False)
                if h_k in iso_cache:
                    return iso_cache[h_k]
                res = q_item.coulomb_hs(order=order, **kwargs)
                iso_cache[h_k] = res
                return res
            return q_item.coulomb_hs(order=order, **kwargs)

        if m == 1:
            only = _eval_cone_cb(self.cones[0])
            if isinstance(only, int):
                dc_m1 = bool(
                    kwargs.get(
                        "double_charge",
                        self.cones[0].hs_kwargs.get("double_charge", False),
                    )
                )
                ord_m1 = _scale_dc_order(order, dc_m1)
                res_cb = SeriesResult(
                    1,
                    grading_var=kwargs.get("grading_var"),
                    order=ord_m1,
                    branch="coulomb",
                    double_charge=dc_m1,
                )
                return res_cb.to_list(order=ord_m1) if as_list else res_cb
            eff_m1_ord = only.order if only.order is not None else sr_order
            return only.to_list(order=eff_m1_ord) if as_list else only

        inter_map = self._resolve_subset_quivers_for_ie()
        total: Any = None
        scalar_offset = 0

        for card in range(1, m + 1):
            sign = 1 if (card % 2 == 1) else -1
            for comb in itertools.combinations(range(m), card):
                q_sub = (
                    self.cones[comb[0]]
                    if card == 1
                    else inter_map[frozenset(comb)]
                )
                val = _eval_cone_cb(q_sub)
                if isinstance(val, int):
                    scalar_offset += sign * val
                elif total is None:
                    total = val if sign == 1 else (0 - val)
                else:
                    total = (total + val) if sign == 1 else (total - val)

        if total is None:
            res_out = SeriesResult(
                scalar_offset,
                grading_var=kwargs.get("grading_var"),
                order=sr_order,
                branch="coulomb",
                double_charge=dc,
            )
            return res_out.to_list(order=sr_order) if as_list else res_out
        if scalar_offset != 0:
            total = total + scalar_offset
        eff_tot_ord = total.order if total.order is not None else sr_order
        return total.to_list(order=eff_tot_ord) if as_list else total

    def higgs_hs(self, order: int | float = 10, **kwargs: Any) -> Any:
        """Evaluate the Higgs branch Hilbert series via inclusion-exclusion.

        Args:
            order (int | float, optional): Maximum truncation order in `t`.
                Defaults to `10`.
            **kwargs (Any): Additional keyword options forwarded to
                `Quiver.higgs_hs`.

        Returns:
            list[Any] | SeriesResult | None: Combined Higgs branch
            `SeriesResult` (or coefficient list when `as_list=True`), or
            `None` if the Higgs branch Hilbert series is undefined on any
            participating cone.
        """
        from .hilbert_series.result import SeriesResult

        as_list = bool(kwargs.pop("as_list", False))
        dc = bool(kwargs.get("double_charge", False))
        sr_order = _scale_dc_order(order, dc)
        m = len(self.cones)
        can_cache_iso = not bool(kwargs.get("refined")) and not bool(
            kwargs.get("fugacities")
        )
        iso_cache: dict[str, Any] = {}

        def _eval_cone_hb(q_item: Quiver) -> Any:
            """Evaluate or fetch cached Higgs branch series for `q_item`.

            Args:
                q_item (Quiver): Cone or intersection quiver.

            Returns:
                SeriesResult | int | None: `1` for trivial empty quiver,
                `SeriesResult`, or `None`.
            """
            if q_item.n == 0 and int(q_item.free_hypers) == 0:
                return 1
            if (
                q_item.n == 0
                and int(q_item.free_hypers) > 0
                and q_item.free_hypers_quotient is not None
            ):
                from .hilbert_series.utils.utils import (
                    free_hypers_hilbert_series,
                )

                dc_cone = bool(
                    kwargs.get(
                        "double_charge",
                        q_item.hs_kwargs.get("double_charge", False),
                    )
                )
                return free_hypers_hilbert_series(
                    int(q_item.free_hypers),
                    order=order,
                    quotient=q_item.free_hypers_quotient,
                    double_charge=dc_cone,
                    refined=bool(
                        kwargs.get(
                            "refined", q_item.hs_kwargs.get("refined", False)
                        )
                    ),
                    grading_var=kwargs.get("grading_var", "t"),
                    branch="higgs",
                )
            use_cache = can_cache_iso and not q_item.hs_kwargs
            if use_cache:
                h_k = q_item.get_wl_hash(include_rebalancing=False)
                if h_k in iso_cache:
                    return iso_cache[h_k]
                res = q_item.higgs_hs(order=order, **kwargs)
                iso_cache[h_k] = res
                return res
            return q_item.higgs_hs(order=order, **kwargs)

        if m == 1:
            only = _eval_cone_hb(self.cones[0])
            if only is None:
                return None
            if isinstance(only, int):
                dc_m1 = bool(
                    kwargs.get(
                        "double_charge",
                        self.cones[0].hs_kwargs.get("double_charge", False),
                    )
                )
                ord_m1 = _scale_dc_order(order, dc_m1)
                res_hb = SeriesResult(
                    1,
                    grading_var=kwargs.get("grading_var"),
                    order=ord_m1,
                    branch="higgs",
                    double_charge=dc_m1,
                )
                return res_hb.to_list(order=ord_m1) if as_list else res_hb
            eff_m1_ord = only.order if only.order is not None else sr_order
            return only.to_list(order=eff_m1_ord) if as_list else only

        inter_map = self._resolve_subset_quivers_for_ie()
        total: Any = None
        scalar_offset = 0

        for card in range(1, m + 1):
            sign = 1 if (card % 2 == 1) else -1
            for comb in itertools.combinations(range(m), card):
                q_sub = (
                    self.cones[comb[0]]
                    if card == 1
                    else inter_map[frozenset(comb)]
                )
                val = _eval_cone_hb(q_sub)
                if val is None:
                    return None
                if isinstance(val, int):
                    scalar_offset += sign * val
                elif total is None:
                    total = val if sign == 1 else (0 - val)
                else:
                    total = (total + val) if sign == 1 else (total - val)

        if total is None:
            res_hb_out = SeriesResult(
                scalar_offset,
                grading_var=kwargs.get("grading_var"),
                order=sr_order,
                branch="higgs",
                double_charge=dc,
            )
            return res_hb_out.to_list(order=sr_order) if as_list else res_hb_out
        if scalar_offset != 0:
            total = total + scalar_offset
        eff_tot_ord = total.order if total.order is not None else sr_order
        return total.to_list(order=eff_tot_ord) if as_list else total

    def hilbert_series(
        self,
        branch: str | None = None,
        order: int | float = 10,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the Hilbert series on the requested moduli space branch.

        Args:
            branch (str | None, optional): Target branch (`"coulomb"`,
                `"higgs"`, or `"both"`). Defaults to `None` (using
                `self.branch`).
            order (int | float, optional): Maximum truncation order in `t`.
                Defaults to `10`.
            **kwargs (Any): Additional keyword options forwarded to
                `coulomb_hs` or `higgs_hs`.

        Returns:
            SeriesResult | list[Any] | tuple[Any, Any] | None: Evaluated
            `SeriesResult` (or coefficient list when `as_list=True`, `None`
            when the Higgs branch is undefined, or a `(hs_coulomb, hs_higgs)`
            2-tuple when `branch="both"`).

        Raises:
            ValueError: If `branch` is not `"coulomb"`, `"higgs"`, or `"both"`.
        """
        eff = (
            self.branch
            if branch is None
            else str(branch).strip().lower()
        )
        cb_only_keys = {
            "cyclic_quotient",
            "baryonic_flux",
            "half_integer",
            "max_flux",
            "dp_width_threshold",
            "dp_state_threshold",
            "num_cpus",
            "force_dfs",
            "method",
            "parity",
            "discrete_theta",
            "flavor_reflection",
        }
        hb_only_keys = {
            "max_terms",
            "verbose",
            "slansky",
        }
        cb_kw = {k: v for k, v in kwargs.items() if k not in hb_only_keys}
        hb_kw = {k: v for k, v in kwargs.items() if k not in cb_only_keys}
        if eff in ("coulomb", "cb"):
            return self.coulomb_hs(order=order, **cb_kw)
        if eff in ("higgs", "hb"):
            return self.higgs_hs(order=int(order), **hb_kw)
        if eff in ("both", "all"):
            return (
                self.coulomb_hs(order=order, **cb_kw),
                self.higgs_hs(order=int(order), **hb_kw),
            )
        raise ValueError(
            f"Unsupported branch {branch!r} for QuiverUnion.hilbert_series; "
            "expected 'coulomb', 'higgs', or 'both'."
        )

    def get_wl_hash(
        self,
        include_rebalancing: bool = True,
        include_free_hypers: bool = True,
        include_decoration: bool = True,
    ) -> str:
        """Compute a canonical multiset Weisfeiler--Lehman hash for the union.

        Args:
            include_rebalancing (bool, optional): Whether cone hashes
                distinguish `is_rebalancing`. Defaults to `True`.
            include_free_hypers (bool, optional): Whether cone hashes include
                `free_hypers`. Defaults to `True`.
            include_decoration (bool, optional): Whether cone hashes
                distinguish non-`None` node `decoration` labels. Defaults to
                `True`.

        Returns:
            str: Hexadecimal SHA-256 digest of sorted cone and intersection WL
            hashes.
        """
        cone_hashes = sorted(
            c.get_wl_hash(
                include_rebalancing=include_rebalancing,
                include_free_hypers=include_free_hypers,
                include_decoration=include_decoration,
            )
            for c in self.cones
        )
        payload = [f"branch={self.branch}", *cone_hashes]
        if len(self.cones) >= 2:
            inter_hashes = sorted(
                f"{len(k)}:"
                + q.get_wl_hash(
                    include_rebalancing=include_rebalancing,
                    include_free_hypers=include_free_hypers,
                    include_decoration=include_decoration,
                )
                for k, q in self.intersections(compute=True).items()
                if (
                    q.n > 0
                    or int(q.free_hypers) > 0
                    or int(q.free_twisted_hypers) > 0
                )
            )
            if inter_hashes:
                payload.extend(["__inter__", *inter_hashes])
        return hashlib.sha256("|".join(payload).encode("utf-8")).hexdigest()[
            :32
        ]

    def is_isomorphic(
        self,
        other: Any,
        include_rebalancing: bool = True,
        include_free_hypers: bool = True,
        include_decoration: bool = True,
    ) -> bool:
        """Check isomorphism with another `QuiverUnion` or multi-cone `Quiver`.

        For another `QuiverUnion`, compares the multiset of cone WL hashes and
        (when `len(self.cones) >= 2`) the multiset of non-trivial intersection
        WL hashes. For a disconnected `Quiver` with
        `other.ncc == len(self.cones)`, compares the multiset of
        `other.connected_components()` WL hashes.

        Args:
            other (Any): Candidate `QuiverUnion` or `Quiver` to compare.
            include_rebalancing (bool, optional): Whether node comparisons
                include `is_rebalancing`. Defaults to `True`.
            include_free_hypers (bool, optional): Whether comparisons include
                `free_hypers`. Defaults to `True`.
            include_decoration (bool, optional): Whether node comparisons
                include `decoration`. Defaults to `True`.

        Returns:
            bool: `True` if `self` and `other` have matching cone (and
            intersection) multisets, `False` otherwise.
        """
        if isinstance(other, QuiverUnion):
            if len(self.cones) != len(other.cones):
                return False
            c_self = Counter(
                c.get_wl_hash(
                    include_rebalancing=include_rebalancing,
                    include_free_hypers=include_free_hypers,
                    include_decoration=include_decoration,
                )
                for c in self.cones
            )
            c_other = Counter(
                c.get_wl_hash(
                    include_rebalancing=include_rebalancing,
                    include_free_hypers=include_free_hypers,
                    include_decoration=include_decoration,
                )
                for c in other.cones
            )
            if c_self != c_other:
                return False
            if len(self.cones) >= 2:
                i_self = Counter(
                    (
                        len(k),
                        q.get_wl_hash(
                            include_rebalancing=include_rebalancing,
                            include_free_hypers=include_free_hypers,
                            include_decoration=include_decoration,
                        ),
                    )
                    for k, q in self.intersections(compute=True).items()
                    if (
                        q.n > 0
                        or int(q.free_hypers) > 0
                        or int(q.free_twisted_hypers) > 0
                    )
                )
                i_other = Counter(
                    (
                        len(k),
                        q.get_wl_hash(
                            include_rebalancing=include_rebalancing,
                            include_free_hypers=include_free_hypers,
                            include_decoration=include_decoration,
                        ),
                    )
                    for k, q in other.intersections(compute=True).items()
                    if (
                        q.n > 0
                        or int(q.free_hypers) > 0
                        or int(q.free_twisted_hypers) > 0
                    )
                )
                if i_self != i_other:
                    return False
            return True

        if isinstance(other, CoreQuiver):
            comps = (
                other.connected_components()
                if hasattr(other, "connected_components")
                else [other]
            )
            if len(comps) != len(self.cones):
                return False
            c_self = Counter(
                c.get_wl_hash(
                    include_rebalancing=include_rebalancing,
                    include_free_hypers=include_free_hypers,
                    include_decoration=include_decoration,
                )
                for c in self.cones
            )
            c_other = Counter(
                c.get_wl_hash(
                    include_rebalancing=include_rebalancing,
                    include_free_hypers=include_free_hypers,
                    include_decoration=include_decoration,
                )
                for c in comps
            )
            return c_self == c_other

        return False

    def copy(self) -> QuiverUnion:
        """Return a deep copy of this `QuiverUnion`.

        Returns:
            QuiverUnion: Deep copy of `self`.
        """
        return copy.deepcopy(self)

    def summary(self) -> str:
        """Build a multi-line human-readable ASCII summary of the union.

        Returns:
            str: Formatted summary detailing cones, dimensions, and populated
            non-trivial intersections.
        """
        hb_val = self.dim_hb
        hb_str = "N/A" if hb_val is None else str(int(hb_val))
        lbl_part = f" [{self.label}]" if self.label else ""
        lines = [
            f"QuiverUnion{lbl_part} ({len(self.cones)} cones, "
            f"branch={self.branch!r}, dim_CB={int(self.dim_cb)}, "
            f"dim_HB={hb_str}, balance={self.status})"
        ]
        for idx, cone in enumerate(self.cones):
            cone_diag = str(cone).splitlines()[0]
            c_hb = cone.higgs_dim
            c_hb_str = "N/A" if c_hb is None else str(c_hb)
            lines.append(
                f"  Cone {idx}: {cone_diag} "
                f"(dim_CB={int(cone.dim_cb)}, dim_HB={c_hb_str}, "
                f"balance={cone.status})"
            )
        if self._intersections:
            for key_fs, q_int in sorted(
                self._intersections.items(),
                key=lambda item: (len(item[0]), tuple(sorted(item[0]))),
            ):
                idx_str = ",".join(str(i) for i in sorted(key_fs))
                int_diag = (
                    "origin {0}"
                    if (
                        q_int.n == 0
                        and int(q_int.free_hypers) == 0
                        and int(q_int.free_twisted_hypers) == 0
                    )
                    else str(q_int).splitlines()[0]
                )
                lines.append(
                    f"  Intersection {{{idx_str}}}: {int_diag} "
                    f"(dim_CB={int(q_int.dim_cb)})"
                )
        return "\n".join(lines)

    def __str__(self) -> str:
        """Return multi-line human-readable summary of the `QuiverUnion`.

        Returns:
            str: Summary string from `self.summary()`.
        """
        return self.summary()

    def __repr__(self) -> str:
        """Return concise single-line representation of the `QuiverUnion`.

        Returns:
            str: Concise `QuiverUnion(...)` representation string.
        """
        cone_diags = [str(c).splitlines()[0] for c in self.cones]
        lbl_part = f"label={self.label!r}, " if self.label is not None else ""
        return (
            f"QuiverUnion({lbl_part}n_cones={len(self.cones)}, "
            f"branch={self.branch!r}, dim_cb={int(self.dim_cb)}, "
            f"status={self.status!r}, cones={cone_diags!r})"
        )

    def _repr_latex_(self) -> str:
        r"""Return inline math-mode LaTeX representation for Jupyter display.

        Returns:
            str: Math-mode LaTeX string joining cones with `\cup`.
        """
        from .utils import _format_quiver_inline_latex

        parts = [
            rf"\left({_format_quiver_inline_latex(c)}\right)"
            if len(self.cones) > 1
            else _format_quiver_inline_latex(c)
            for c in self.cones
        ]
        body = r" \cup ".join(parts)
        return f"${body}$"

    def _repr_html_(self) -> str:
        """Render an HTML summary table of the `QuiverUnion` for notebooks.

        Returns:
            str: HTML markup summarizing all cones and populated intersections.
        """
        hb_val = self.dim_hb
        hb_str = "N/A" if hb_val is None else str(int(hb_val))
        lbl_html = (
            f" <em>({html.escape(self.label)})</em>"
            if self.label
            else ""
        )
        rows: list[str] = []
        for idx, cone in enumerate(self.cones):
            diag = html.escape(str(cone).splitlines()[0])
            c_hb = cone.higgs_dim
            c_hb_s = "N/A" if c_hb is None else str(c_hb)
            rows.append(
                f"<tr><td style='padding:2px 8px;'>Cone {idx}</td>"
                f"<td style='padding:2px 8px;'><code>{diag}</code></td>"
                f"<td style='padding:2px 8px;'>{int(cone.dim_cb)}</td>"
                f"<td style='padding:2px 8px;'>{c_hb_s}</td>"
                f"<td style='padding:2px 8px;'>{html.escape(cone.status)}"
                "</td></tr>"
            )
        for key_fs, q_int in sorted(
            self._intersections.items(),
            key=lambda item: (len(item[0]), tuple(sorted(item[0]))),
        ):
            idx_s = ",".join(str(i) for i in sorted(key_fs))
            diag_i = (
                "origin {0}"
                if (
                    q_int.n == 0
                    and int(q_int.free_hypers) == 0
                    and int(q_int.free_twisted_hypers) == 0
                )
                else str(q_int).splitlines()[0]
            )
            i_hb = q_int.higgs_dim
            i_hb_s = "N/A" if i_hb is None else str(i_hb)
            rows.append(
                f"<tr><td style='padding:2px 8px;'>Cap {{{idx_s}}}</td>"
                f"<td style='padding:2px 8px;'>"
                f"<code>{html.escape(diag_i)}</code></td>"
                f"<td style='padding:2px 8px;'>{int(q_int.dim_cb)}</td>"
                f"<td style='padding:2px 8px;'>{i_hb_s}</td>"
                f"<td style='padding:2px 8px;'>{html.escape(q_int.status)}"
                "</td></tr>"
            )

        header = (
            f"<div><strong>QuiverUnion</strong>{lbl_html} "
            f"({len(self.cones)} cones, branch=<code>{self.branch}</code>) "
            f"&mdash; <code>dim_CB = {int(self.dim_cb)}</code>, "
            f"<code>dim_HB = {hb_str}</code>, "
            f"balance: <strong>{html.escape(self.status)}</strong></div>"
        )
        table = (
            "<table style='margin-top:4px;border-collapse:collapse;'>"
            "<thead><tr>"
            "<th style='padding:2px 8px;text-align:left;'>Component</th>"
            "<th style='padding:2px 8px;text-align:left;'>Quiver</th>"
            "<th style='padding:2px 8px;text-align:left;'>dim_CB</th>"
            "<th style='padding:2px 8px;text-align:left;'>dim_HB</th>"
            "<th style='padding:2px 8px;text-align:left;'>Status</th>"
            f"</tr></thead><tbody>{''.join(rows)}</tbody></table>"
        )
        return f"<div>{header}{table}</div>"

    def plot(self, **kwargs: Any) -> Any:
        """Plot all cones of the union side-by-side via `plotting.plot_quivers`.

        Args:
            **kwargs (Any): Keyword arguments forwarded to
                `mqtools.plotting.plot_quivers` (e.g. `titles`, `cols`,
                `layout`, `label`, `figsize`, `filename`, `show`,
                `return_fig`).

        Returns:
            Figure | None: Matplotlib `Figure` when `return_fig=True`, else
            `None`.
        """
        from . import plotting

        eff_kw = dict(kwargs)
        eff_kw.setdefault(
            "titles", [f"Cone {idx}" for idx in range(len(self.cones))]
        )
        return plotting.plot_quivers(list(self.cones), **eff_kw)

    def to_tikz(
        self,
        include_preamble: bool = False,
        baseline: str = "0",
        font: str = r"\footnotesize",
        style: str = "hanany-witten",
        scale: float = 1.5,
        show_excess: bool = False,
        filename: str | None = None,
        node_color: Any = None,
    ) -> str:
        r"""Export the multi-cone union to LaTeX TikZ blocks joined by `\cup`.

        Args:
            include_preamble (bool, optional): If `True`, prepend the standard
                LaTeX package and `\tikzset` preamble once. Defaults to
                `False`.
            baseline (str, optional): TikZ baseline option. Defaults to `"0"`.
            font (str, optional): TikZ font size command. Defaults to
                `r"\footnotesize"`.
            style (str, optional): Visual style preset. Defaults to
                `"hanany-witten"`.
            scale (float, optional): Grid spacing in centimeters. Defaults to
                `1.5`.
            show_excess (bool, optional): If `True`, display gauge node excess
                numbers. Defaults to `False`.
            filename (str | None, optional): Optional destination `.tex` path.
                Defaults to `None`.
            node_color (Any, optional): Custom node fill color specification.
                Defaults to `None`.

        Returns:
            str: TikZ `tikzpicture` blocks separated by `\cup`.
        """
        from .utils import _export_quiver_tikz, tikz_preamble

        blocks = [
            _export_quiver_tikz(
                c,
                include_preamble=False,
                baseline=baseline,
                font=font,
                style=style,
                scale=scale,
                show_excess=show_excess,
                filename=None,
                node_color=node_color,
            )
            for c in self.cones
        ]
        tikz_code = "\n\\cup\n".join(blocks)
        if include_preamble:
            tikz_code = tikz_preamble() + "\n\n" + tikz_code
        if filename is not None:
            with open(filename, "w", encoding="utf-8") as fh_out:
                fh_out.write(tikz_code + "\n")
        return tikz_code

    def to_dict(self, compact: bool = False) -> dict[str, Any]:
        """Serialize this `QuiverUnion` into a JSON-compatible dictionary.

        Args:
            compact (bool, optional): If `True`, serialize standard cone nodes
                as concise label strings. Defaults to `False`.

        Returns:
            dict[str, Any]: JSON-serializable dictionary representation.
        """
        out: dict[str, Any] = {
            "type": "QuiverUnion",
            "branch": self.branch,
            "cones": [c.to_dict(compact=compact) for c in self.cones],
        }
        if self.label is not None:
            out["label"] = self.label
        if self._intersections:
            out["intersections"] = {
                ",".join(str(i) for i in sorted(k)): q.to_dict(compact=compact)
                for k, q in sorted(
                    self._intersections.items(),
                    key=lambda item: (len(item[0]), tuple(sorted(item[0]))),
                )
            }
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuiverUnion:
        """Reconstruct a `QuiverUnion` from a serialized dictionary.

        Args:
            data (Mapping[str, Any]): Dictionary produced by
                `QuiverUnion.to_dict`.

        Returns:
            QuiverUnion: Reconstructed `QuiverUnion` instance.

        Raises:
            TypeError: If `data` is not a mapping.
            ValueError: If `"cones"` is missing from `data`.
        """
        if not isinstance(data, Mapping):
            raise TypeError(
                f"Expected a mapping in QuiverUnion.from_dict, got "
                f"{type(data).__name__}."
            )
        if "cones" not in data:
            raise ValueError(
                "Serialized QuiverUnion dictionary is missing 'cones'."
            )
        return cls(
            data["cones"],
            intersections=data.get("intersections"),
            branch=str(data.get("branch", "coulomb")),
            label=data.get("label"),
        )

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Path:
        """Save this `QuiverUnion` to disk in `.json`, `.pkl`, or `.mqdb`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"json"`,
                `"pickle"`, or `"mqdb"`). Defaults to `None`.
            **kwargs (Any): Additional keyword options forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from .io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


__all__ = ["QuiverUnion"]
