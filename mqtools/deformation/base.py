"""Base classes and topological traversal algorithms for quiver deformations.

Provides abstract deformer interfaces and graph-walking routines, including
external leg identification and subgraph matching for Kraft--Procesi
transitions.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Generator, Iterable, Mapping, Sequence
from typing import Any

import networkx as nx

from ..core import _NODE_INDEXED_HS_DICT_KEYS, _remap_hs_kwargs
from ..generation.dynkin import AffineDynkinQuivers, DynkinDiagram
from ..liealgebras.properties import canonicalize_algebra
from ..physics import _get_quiver_hyperedges
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from ..utils import sort_algebra_labels
from .subquiver import SubQuiver


def _merge_disjoint_branch_hs_kwargs(
    branches: Sequence[Quiver],
    offsets: Sequence[int],
) -> dict[str, Any]:
    """Merge component `hs_kwargs` across disjoint-union branch quivers.

    Args:
        branches (Sequence[Quiver]): Branch quivers being packed.
        offsets (Sequence[int]): Starting vertex index offset of each branch.

    Returns:
        dict[str, Any]: Unified `hs_kwargs` for the packed disjoint quiver.
    """
    if not any(br.hs_kwargs for br in branches):
        return {}

    from ..hilbert_series.branches.coulomb.utils import (
        _resolve_half_integer_coset,
        _select_auto_decoupling_node,
    )

    non_empty = [
        (br, off)
        for br, off in zip(branches, offsets, strict=False)
        if br.n > 0
    ]
    merged: dict[str, Any] = {}

    for br, off in zip(branches, offsets, strict=False):
        if not br.hs_kwargs:
            continue
        node_map = {idx: off + idx for idx in range(br.n)}
        remapped = _remap_hs_kwargs(br.hs_kwargs, node_map)
        for k, v in remapped.items():
            if k in (
                "decoupling_node",
                "half_integer",
                "group",
                "subgroup",
                "generators",
                "wreathed",
            ):
                continue
            if (
                k in _NODE_INDEXED_HS_DICT_KEYS
                and isinstance(v, Mapping)
                and isinstance(merged.get(k), Mapping)
            ):
                sub_d = dict(merged[k])
                sub_d.update(v)
                merged[k] = sub_d
            elif (
                k in ("unrefine_nodes", "lattice_constraints")
                and isinstance(v, list)
                and isinstance(merged.get(k), list)
            ):
                merged[k] = list(merged[k]) + list(v)
            else:
                merged[k] = copy.deepcopy(v)

    if non_empty and any(
        "decoupling_node" in br.hs_kwargs for br, _ in non_empty
    ):
        decs = [br.hs_kwargs.get("decoupling_node") for br, _ in non_empty]
        if all(d is False for d in decs):
            merged["decoupling_node"] = False
        elif all(d is True for d in decs):
            merged["decoupling_node"] = True
        elif not all(d is None for d in decs):
            dec_nodes: list[int] = []
            for (br, off), d in zip(non_empty, decs, strict=False):
                if d is False:
                    continue
                if isinstance(d, int) and not isinstance(d, bool):
                    dec_nodes.append(off + int(d))
                elif isinstance(d, (list, tuple, set, frozenset)):
                    dec_nodes.extend(
                        off + int(u)
                        for u in d
                        if isinstance(u, int) and not isinstance(u, bool)
                    )
                else:
                    auto_dn = _select_auto_decoupling_node(br)
                    if isinstance(auto_dn, int) and not isinstance(
                        auto_dn, bool
                    ):
                        dec_nodes.append(off + int(auto_dn))
            merged["decoupling_node"] = dec_nodes if dec_nodes else False

    if non_empty and any(
        "half_integer" in br.hs_kwargs for br, _ in non_empty
    ):
        raw_his = [
            br.hs_kwargs.get("half_integer", False) for br, _ in non_empty
        ]
        if all(isinstance(h, Mapping) for h in raw_his if h is not False):
            hi_map: dict[Any, Any] = {}
            for br, off in non_empty:
                h_v = br.hs_kwargs.get("half_integer")
                if isinstance(h_v, Mapping):
                    node_map = {idx: off + idx for idx in range(br.n)}
                    rem_hi = _remap_hs_kwargs(
                        {"half_integer": h_v}, node_map
                    ).get("half_integer")
                    if isinstance(rem_hi, Mapping):
                        hi_map.update(rem_hi)
            if hi_map:
                merged["half_integer"] = hi_map
        elif all(h is False for h in raw_his):
            merged["half_integer"] = False
        elif all(h is True for h in raw_his):
            merged["half_integer"] = True
        else:
            hi_nodes: list[int] = []
            for (br, off), h in zip(non_empty, raw_his, strict=False):
                if h is False or h is None:
                    continue
                if isinstance(h, (list, tuple, set, frozenset)):
                    hi_nodes.extend(
                        off + int(u)
                        for u in h
                        if isinstance(u, int) and not isinstance(u, bool)
                    )
                else:
                    shifted = _resolve_half_integer_coset(br, h)
                    hi_nodes.extend(off + int(u) for u in sorted(shifted))
            merged["half_integer"] = hi_nodes if hi_nodes else False

    return merged


def pack_disjoint_quivers(branches: Sequence[Quiver]) -> Quiver:
    """Pack multiple branch quivers into a single disjoint-union `Quiver`.

    Preserves multi-node `hyperedges`, total `free_hypers`, and per-component
    `_component_free_hypers` metadata so `Quiver.connected_components()`
    recovers each branch with its exact `free_hypers` count.

    Args:
        branches (Sequence[Quiver]): Non-empty sequence of branch `Quiver`
            instances.

    Returns:
        Quiver: Single `Quiver` when `len(branches) == 1`, or disjoint union of
        all branches when `len(branches) > 1`.

    Raises:
        ValueError: If `branches` is empty.
    """
    if not branches:
        raise ValueError("branches must be non-empty.")
    if len(branches) == 1:
        return branches[0]
    nodes: list[Any] = []
    edges: list[tuple[int, int, Any]] = []
    hyperedges: list[dict[str, Any]] = []
    comp_fh_map: dict[int, int] = {}
    empty_branch_fhs: list[int] = []
    branch_offsets: list[int] = []
    total_free_hypers = 0
    offset = 0
    for br in branches:
        branch_offsets.append(offset)
        br_fh = int(getattr(br, "free_hypers", 0))
        total_free_hypers += br_fh
        nested_empty = br.graph.graph.get("_empty_branch_free_hypers")
        nested_empty_list = (
            [int(x) for x in nested_empty if int(x) > 0]
            if isinstance(nested_empty, list)
            else []
        )
        if br.n == 0:
            if nested_empty_list:
                empty_branch_fhs.extend(nested_empty_list)
            elif br_fh > 0:
                empty_branch_fhs.append(br_fh)
        else:
            if nested_empty_list:
                empty_branch_fhs.extend(nested_empty_list)
            sub_map = br.graph.graph.get("_component_free_hypers")
            if isinstance(sub_map, dict):
                for orig_root, fh_val in sub_map.items():
                    comp_fh_map[offset + int(orig_root)] = int(fh_val)
            else:
                comp_fh_map[offset] = br_fh - sum(nested_empty_list)
        for idx in range(br.n):
            nodes.append(copy.deepcopy(br.graph.nodes[idx]["data"]))
        for u, v, d in br.graph.edges(data=True):
            u_lo, u_hi = (u, v) if u <= v else (v, u)
            edges.append((u_lo + offset, u_hi + offset, d.get("weight", 1)))
        for he in br.graph.graph.get("hyperedges", []):
            he_cp = copy.deepcopy(he)
            he_cp["nodes"] = tuple(n_id + offset for n_id in he["nodes"])
            hyperedges.append(he_cp)
        offset += br.n
    merged_hs_kw = _merge_disjoint_branch_hs_kwargs(branches, branch_offsets)
    packed = branches[0].__class__(
        nodes,
        edges,
        graph_type=branches[0].graph_type,
        hyperedges=hyperedges or None,
        free_hypers=total_free_hypers,
        hs_kwargs=merged_hs_kw or None,
    )
    if comp_fh_map:
        packed.graph.graph["_component_free_hypers"] = comp_fh_map
    if empty_branch_fhs:
        packed.graph.graph["_empty_branch_free_hypers"] = empty_branch_fhs
    return packed


def _normalize_slice_token(label: str) -> str:
    """Normalize a slice or algebra label for case-insensitive matching.

    Args:
        label (str): Slice or algebra label string.

    Returns:
        str: Lowercase alphanumeric slice token stripped of affine/OS
            suffixes.
    """
    s = label.strip().lower()
    if s.endswith("^(1)"):
        s = s[:-4]
    if s.endswith("_os"):
        s = s[:-3]
    return s.replace("_", "").replace(" ", "")


def _canonical_slice_algebra(label: str) -> str:
    """Attempt to map a slice or group label to its Cartan identifier.

    Args:
        label (str): Slice or Lie group label string.

    Returns:
        str: Canonical lowercase Cartan identifier, or normalized token if
            unmapped.
    """
    norm = _normalize_slice_token(label)
    try:
        return canonicalize_algebra(norm.upper()).lower().replace(" ", "")
    except (ValueError, KeyError, TypeError):
        return norm


def _extract_token_rank(label: str) -> int | None:
    """Extract the explicit Cartan rank from a slice or algebra label.

    Args:
        label (str): Slice or Lie group label string.

    Returns:
        int | None: Parsed integer Cartan rank if explicitly specified, or
            `None` for unranked family prefixes such as `"A"` or `"D"`.
    """
    canon = _canonical_slice_algebra(label)
    match = re.match(r"^[a-z]+(\d+)$", canon)
    if match:
        return int(match.group(1))
    return None


def _find_match_by_name(
    matches: Iterable[SubtractionMatch], query: str
) -> SubtractionMatch:
    """Find the first SubtractionMatch matching `query` by slice/group name.

    Checks exact case-insensitive equality first, then affine/OS-stripped token
    equality, and finally canonical Cartan algebra equivalence. Queries ending
    in `"^(1)"` strictly match affine templates ending in `"^(1)"`, while
    queries without `"^(1)"` prioritize non-affine templates before falling
    back to affine ones.

    Args:
        matches (Iterable[SubtractionMatch]): Candidate matches to search.
        query (str): Target slice or algebra name (e.g. `"a2"`, `"E6^(1)"`,
            `"SU(2)"`).

    Returns:
        SubtractionMatch: The first matching transition.

    Raises:
        ValueError: If no match corresponds to `query`.
    """
    match_list = list(matches)
    q_strip = query.strip()
    q_exact = q_strip.lower()
    for m in match_list:
        if m.name.strip().lower() == q_exact:
            return m

    if q_strip.endswith("^(1)"):
        candidates = [m for m in match_list if m.name.strip().endswith("^(1)")]
    else:
        non_aff = [m for m in match_list if not m.name.strip().endswith("^(1)")]
        aff = [m for m in match_list if m.name.strip().endswith("^(1)")]
        candidates = non_aff + aff

    q_norm = _normalize_slice_token(query)
    for m in candidates:
        if _normalize_slice_token(m.name) == q_norm:
            return m

    q_canon = _canonical_slice_algebra(query)
    for m in candidates:
        if _canonical_slice_algebra(m.name) == q_canon:
            return m

    available = [m.name for m in match_list]
    raise ValueError(
        f"No subtraction matching {query!r} found. "
        f"Available subtractions: {available}"
    )


class SubtractionMatch(tuple):
    """Hybrid `tuple` subclass encoding a quiver subtraction match.

    Unpacks positionally as the 3-tuple `(name, subquiver, template)` for
    `QuiverSubtraction` and `BaseQuotientSubtraction`, and as the 5-tuple
    `(name, subquiver, template, multiplier, result)` for `QuiverDeformer`.
    Alongside tuple unpacking, exposes uniform attributes (`.name`, `.nodes`,
    `.mapping`, `.subquiver`, `.template`, `.mode`, `.multiplicity`, `.result`)
    and a one-step `apply` execution method.
    """

    _mode: str
    _deformer: BaseDeformer | None
    _multiplicity: int
    _result: Quiver | None

    def __new__(
        cls,
        items: tuple | list,
        *,
        mode: str = "subtract",
        deformer: BaseDeformer | None = None,
        multiplicity: int | None = None,
        result: Quiver | None = None,
    ) -> SubtractionMatch:
        """Construct a SubtractionMatch tuple wrapper.

        Args:
            items (tuple | list): Positional tuple elements for unpacking.
            mode (str): Transition mode (`"subtract"`, `"deform"`, or
                `"quotient"`). Defaults to `"subtract"`.
            deformer (BaseDeformer | None): Parent deformer engine used by
                `apply`. Defaults to `None`.
            multiplicity (int | None): Template rank multiplier m. Defaults
                to `items[3]` when present or `1`.
            result (Quiver | None): Pre-evaluated resulting quiver. Defaults to
                `items[4]` when present or `None`.

        Returns:
            SubtractionMatch: Instantiated match tuple.
        """
        obj = super().__new__(cls, items)
        obj._mode = mode
        obj._deformer = deformer
        if multiplicity is not None:
            obj._multiplicity = multiplicity
        elif len(items) >= 4 and isinstance(items[3], int):
            obj._multiplicity = items[3]
        else:
            obj._multiplicity = 1
        if result is not None:
            obj._result = result
        elif len(items) >= 5 and isinstance(items[4], Quiver):
            obj._result = items[4]
        else:
            obj._result = None
        return obj

    @property
    def name(self) -> str:
        """Returns the slice or template algebra name.

        Returns:
            str: Slice or template algebra name.
        """
        return str(self[0])

    @property
    def subquivers(self) -> list[SubQuiver]:
        """Returns the list of matched subquiver branches.

        Returns:
            list[SubQuiver]: List of matched subquiver branches.
        """
        raw = self[1]
        if isinstance(raw, list):
            return list(raw)
        if isinstance(raw, SubQuiver):
            return [raw]
        return []

    @property
    def subquiver(self) -> SubQuiver | list[SubQuiver]:
        """Returns the matched subquiver (or union list).

        Returns:
            SubQuiver | list[SubQuiver]: Matched subquiver or list of branch
                subquivers.
        """
        raw = self[1]
        if isinstance(raw, list):
            return raw[0] if len(raw) == 1 else raw
        return raw

    @property
    def mapping(self) -> dict[int, int]:
        """Returns the node map `{parent_node_idx: template_node_idx}`.

        Returns:
            dict[int, int]: Node index mapping dictionary.
        """
        raw = self[1]
        if isinstance(raw, SubQuiver):
            return dict(getattr(raw, "mapping", {}) or {})
        if isinstance(raw, list) and raw:
            return dict(getattr(raw[0], "mapping", {}) or {})
        if isinstance(raw, dict):
            return dict(raw)
        return {}

    @property
    def mappings(self) -> list[dict[int, int]]:
        """Returns all branch mappings in a union match.

        Returns:
            list[dict[int, int]]: List of node index mapping dictionaries.
        """
        subs = self.subquivers
        if subs:
            return [dict(getattr(s, "mapping", {}) or {}) for s in subs]
        m = self.mapping
        return [m] if m else []

    @property
    def nodes(self) -> list[int]:
        """Returns the matched parent quiver node indices.

        Returns:
            list[int]: Matched parent quiver node indices.
        """
        subs = self.subquivers
        if len(subs) == 1:
            m = self.mapping
            return list(m.keys()) if m else list(subs[0].node_indices)
        if len(subs) > 1:
            seen: list[int] = []
            for s in subs:
                keys = getattr(s, "mapping", None) or s.node_indices
                for idx in keys:
                    if idx not in seen:
                        seen.append(idx)
            return seen
        return list(self.mapping.keys())

    @property
    def template(self) -> Quiver:
        """Returns the Dynkin or quotient template quiver.

        Returns:
            Quiver: Template quiver instance.
        """
        return self[2]

    @property
    def mode(self) -> str:
        """Returns the transition mode.

        Returns:
            str: Transition mode (`"subtract"`, `"deform"`, or `"quotient"`).
        """
        return self._mode

    @property
    def multiplicity(self) -> int:
        """Returns the rank scaling factor m applied to the template.

        Returns:
            int: Template rank scaling factor m.
        """
        return self._multiplicity

    @property
    def multiplier(self) -> int:
        """Alias for `multiplicity`.

        Returns:
            int: Template rank scaling factor m.
        """
        return self._multiplicity

    @property
    def deformer(self) -> BaseDeformer | None:
        """Returns the parent deformation engine.

        Returns:
            BaseDeformer | None: Parent deformer instance, or None.
        """
        return self._deformer

    @property
    def transition(self) -> str:
        """Alias for `name` identifying the transition slice or template.

        Returns:
            str: Slice or template algebra name.
        """
        return self.name

    @property
    def result(self) -> Quiver | None:
        """Returns the resulting quiver after applying the subtraction.

        Returns:
            Quiver | None: Resulting quiver after subtraction, or None.
        """
        if self._result is None and self._deformer is not None:
            self._result = self.apply()
        return self._result

    @property
    def quiver(self) -> Quiver | None:
        """Alias for `result` returning the child quiver after subtraction.

        Returns:
            Quiver | None: Resulting quiver after subtraction, or None.
        """
        return self.result

    @property
    def delta_cb(self) -> int | float | None:
        """Return the Coulomb branch dimension drop across this transition.

        Evaluates `parent.dim_cb - branch.dim_cb` (using the first cone
        branch for multi-cone quotient unions).

        Returns:
            int | float | None: Quaternionic Coulomb branch dimension drop, or
                `None` if the parent deformer or resulting quiver is absent.
        """
        if self._deformer is None:
            return None
        if self.mode == "quotient" and len(self.subquivers) > 1:
            brs = self.branches()
            res = brs[0] if brs else self.result
        else:
            res = self.result
        if res is None:
            return None
        diff = self._deformer.quiver.dim_cb - res.dim_cb
        return int(diff) if diff == int(diff) else diff

    @property
    def delta_hb(self) -> int | float | None:
        """Return the Higgs branch dimension drop across this transition.

        Evaluates `parent.dim_hb - branch.dim_hb` (using the first cone
        branch for multi-cone quotient unions).

        Returns:
            int | float | None: Quaternionic Higgs branch dimension drop, or
                `None` if the parent deformer or resulting quiver is absent.
        """
        if self._deformer is None:
            return None
        if self.mode == "quotient" and len(self.subquivers) > 1:
            brs = self.branches()
            res = brs[0] if brs else self.result
        else:
            res = self.result
        if res is None:
            return None
        p_hb = _dim_hb(self._deformer.quiver, warn=False)
        r_hb = _dim_hb(res, warn=False)
        if p_hb is None or r_hb is None:
            return None
        diff = p_hb - r_hb
        return int(diff) if diff == int(diff) else diff

    def summary(self) -> str:
        """Return a concise single-line physical summary of the transition.

        Returns:
            str: Human-readable transition summary including branch dimensions
                when a parent deformer and resulting quiver are available.
        """
        mult_str = f" (x{self.multiplicity})" if self.multiplicity != 1 else ""
        if self._deformer is not None:
            res = self.result
            if res is not None:
                p = self._deformer.quiver
                p_hb = _dim_hb(p, warn=False)
                r_hb = _dim_hb(res, warn=False)
                p_hb_str = "N/A" if p_hb is None else str(p_hb)
                r_hb_str = "N/A" if r_hb is None else str(r_hb)
                return (
                    f"{self.name}{mult_str} [{self.mode}] on nodes "
                    f"{self.nodes}: dim_cb {int(p.dim_cb)} -> "
                    f"{int(res.dim_cb)}, dim_hb {p_hb_str} -> "
                    f"{r_hb_str}"
                )
        return f"{self.name}{mult_str} [{self.mode}] on nodes {self.nodes}"

    def apply(self, **kwargs: Any) -> Quiver | None:
        """Execute this subtraction on the parent quiver and return the result.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to the parent
                deformer's `apply_subtraction` method.

        Returns:
            Quiver | None: Resulting quiver after subtraction and rebalancing.

        Raises:
            RuntimeError: If no parent deformer is attached to this match.
        """
        if self._result is not None and not kwargs:
            return self._result
        if self._deformer is None:
            raise RuntimeError(
                "No parent deformer attached to this SubtractionMatch."
            )
        res = self._deformer.apply_subtraction(self, **kwargs)
        if not kwargs:
            self._result = res
        return res

    def branches(self, **kwargs: Any) -> list[Quiver]:
        """Return individual cone quivers produced by this subtraction match.

        For multi-cone hyper-Kahler quotient unions, returns one connected
        `Quiver` per branch instead of packing them into a disjoint union. For
        single-cone transitions, returns a 1-element list `[result]`.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to the parent
                deformer.

        Returns:
            list[Quiver]: Evaluated child quiver cones.

        Raises:
            RuntimeError: If no parent deformer or precomputed result exists.
        """
        if self._deformer is not None and hasattr(
            self._deformer, "apply_branches"
        ):
            return list(self._deformer.apply_branches(self, **kwargs))
        res = self.apply(**kwargs)
        return [res] if res is not None else []

    def __repr__(self) -> str:
        """Return a concise readable summary of the subtraction match.

        Returns:
            str: Developer summary string.
        """
        if self._multiplicity != 1:
            return (
                f"SubtractionMatch(name={self.name!r}, nodes={self.nodes}, "
                f"mode={self.mode!r}, multiplicity={self.multiplicity})"
            )
        return (
            f"SubtractionMatch(name={self.name!r}, nodes={self.nodes}, "
            f"mode={self.mode!r})"
        )

    def _repr_html_(self) -> str:
        """Render an HTML summary row for Jupyter notebooks.

        Returns:
            str: HTML table string.
        """
        return (
            "<table><thead><tr><th>Name</th><th>Mode</th>"
            "<th>Multiplicity</th><th>Matched Nodes</th>"
            "<th>Template Nodes</th></tr></thead><tbody>"
            f"<tr><td><code>{self.name}</code></td>"
            f"<td><code>{self.mode}</code></td>"
            f"<td>{self.multiplicity}</td>"
            f"<td><code>{self.nodes}</code></td>"
            f"<td>{self.template.n}</td></tr></tbody></table>"
        )


class SubtractionMatchList(list):
    """List of `SubtractionMatch` returned by `find_subtractions`.

    Subclasses `list` to preserve iteration, indexing, slicing, and boolean
    length checks while providing lookup helpers (`.names`, `.transitions`,
    `.by_name`, `.by_transition`, string indexing `matches["A2"]`, `filter`),
    batch application (`apply_all`, `.results`, `.quivers`), and HTML table
    rendering in Jupyter notebooks.
    """

    @property
    def names(self) -> list[str]:
        """Returns the slice/template names of all matches in order.

        Returns:
            list[str]: Ordered list of slice/template names.
        """
        return [m.name for m in self]

    @property
    def transitions(self) -> list[str]:
        """Alias for `names` returning all transition labels in order.

        Returns:
            list[str]: Ordered list of transition slice/template names.
        """
        return self.names

    @property
    def by_name(self) -> dict[str, SubtractionMatch]:
        """Returns a map of slice names to their first match.

        Returns:
            dict[str, SubtractionMatch]: Dictionary mapping slice names and
                normalized tokens to `SubtractionMatch` instances.
        """
        out: dict[str, SubtractionMatch] = {}
        for m in self:
            if m.name not in out:
                out[m.name] = m
            norm = _normalize_slice_token(m.name)
            if norm not in out:
                out[norm] = m
        return out

    @property
    def by_transition(self) -> dict[str, SubtractionMatch]:
        """Alias for `by_name` mapping transition names to matches.

        Returns:
            dict[str, SubtractionMatch]: Dictionary mapping transition labels
                to `SubtractionMatch` instances.
        """
        return self.by_name

    @property
    def results(self) -> list[Quiver]:
        """Return all child quivers produced by applying every match.

        Returns:
            list[Quiver]: Resulting subtracted or deformed quivers.
        """
        return self.apply_all()

    @property
    def quivers(self) -> list[Quiver]:
        """Alias for `results` returning all evaluated child quivers.

        Returns:
            list[Quiver]: Resulting subtracted or deformed quivers.
        """
        return self.results

    def __getitem__(
        self,
        key: int | slice | str,
    ) -> SubtractionMatch | SubtractionMatchList:
        """Index by integer, slice, or transition slice/algebra name.

        Args:
            key (int | slice | str): Zero-based integer index, slice object,
                or slice/algebra string such as `"A2"` or `"E6^(1)"`.

        Returns:
            SubtractionMatch | SubtractionMatchList: Matched item or sliced
                `SubtractionMatchList`.

        Raises:
            KeyError: If `key` is a string that matches no element.
            IndexError: If `key` is an out-of-range integer index.
        """
        if isinstance(key, str):
            try:
                return _find_match_by_name(self, key)
            except ValueError as exc:
                raise KeyError(str(exc)) from exc
        if isinstance(key, slice):
            return SubtractionMatchList(super().__getitem__(key))
        return super().__getitem__(key)

    def __contains__(self, item: object) -> bool:
        """Check membership of a `SubtractionMatch` or slice name string.

        Args:
            item (object): `SubtractionMatch` instance or slice/algebra name
                string.

        Returns:
            bool: `True` if `item` matches an entry in this list.
        """
        if isinstance(item, str):
            try:
                _find_match_by_name(self, item)
                return True
            except ValueError:
                return False
        return super().__contains__(item)

    def summary(self) -> str:
        """Return a multi-line physical summary of all matches in the list.

        Returns:
            str: Indexed multi-line summary string, or `"No matches."` when
                empty.
        """
        if not self:
            return "No matches."
        return "\n".join(f"[{idx}] {m.summary()}" for idx, m in enumerate(self))

    def filter(
        self, name: str | None = None, mode: str | None = None
    ) -> SubtractionMatchList:
        """Filter matches by slice/algebra name and/or transition mode.

        Args:
            name (str | None): Optional slice or algebra name filter.
            mode (str | None): Optional mode filter (`"subtract"`, `"deform"`,
                or `"quotient"`).

        Returns:
            SubtractionMatchList: Filtered list of matches.
        """
        items: list[SubtractionMatch] = list(self)
        if mode is not None:
            mode_low = mode.strip().lower()
            items = [m for m in items if m.mode.lower() == mode_low]
        if name is not None:
            name_strip = name.strip()
            q_norm = _normalize_slice_token(name)
            q_canon = _canonical_slice_algebra(name)
            matched = [
                m
                for m in items
                if _normalize_slice_token(m.name) == q_norm
                or _canonical_slice_algebra(m.name) == q_canon
            ]
            if name_strip.endswith("^(1)"):
                items = [m for m in matched if m.name.strip().endswith("^(1)")]
            else:
                non_aff = [
                    m for m in matched if not m.name.strip().endswith("^(1)")
                ]
                items = non_aff if non_aff else matched
        return SubtractionMatchList(items)

    def apply_all(self, **kwargs: Any) -> list[Quiver]:
        """Apply every match in the list and return the resulting quivers.

        Args:
            **kwargs (Any): Keyword arguments forwarded to
                `SubtractionMatch.apply`.

        Returns:
            list[Quiver]: Resulting subtracted/deformed quivers.
        """
        results: list[Quiver] = []
        for m in self:
            res = m.apply(**kwargs)
            if res is not None:
                results.append(res)
        return results

    def _repr_html_(self) -> str:
        """Render an HTML table of all subtraction matches for Jupyter.

        Returns:
            str: HTML table string.
        """
        if not self:
            return "<p><em>SubtractionMatchList([])</em></p>"
        rows = [
            f"<tr><td>{idx}</td><td><code>{m.name}</code></td>"
            f"<td><code>{m.mode}</code></td><td>{m.multiplicity}</td>"
            f"<td><code>{m.nodes}</code></td><td>{m.template.n}</td></tr>"
            for idx, m in enumerate(self)
        ]
        return (
            "<table><thead><tr><th>#</th><th>Name</th><th>Mode</th>"
            "<th>Multiplicity</th><th>Matched Nodes</th>"
            "<th>Template Nodes</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
        )


class BaseDeformer:
    """Base class for Quiver deformations and subtractions.

    This class provides shared logic for identifying subquivers and matching
    them against finite, affine, or custom quiver templates. It is intended to
    be subclassed by specific deformation implementations (e.g.,
    `QuiverSubtraction`, `QuiverDeformer`).
    """

    def __init__(
        self,
        quiver: Quiver,
        rebalancing_mode: str = "unitary",
        *,
        warn: bool = True,
    ):
        """Initializes the `BaseDeformer` with a specified `Quiver` instance.

        Establishes the topological structure of the gauge theory for
        subsequent deformation evaluations.

        Args:
            quiver (Quiver): The physical quiver defining the gauge and flavor
                nodes of the theory.
            rebalancing_mode (str, optional): Rebalancing node convention
                (e.g. `"unitary"` or `"orthosymplectic"`). Defaults to
                `"unitary"`.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices on rebalancing
                remainder discrepancies. Defaults to `True`.
        """
        self.quiver = quiver
        self.rebalancing_mode = rebalancing_mode
        self.warn = warn

    def _get_templates(
        self,
        rank_limit: int,
        algebra: str | list[str] | None = None,
        include_affine: bool = True,
        include_finite: bool = False,
        templates: (
            Quiver
            | list[tuple[str, Quiver]]
            | list[Quiver]
            | str
            | list[str]
            | None
        ) = None,
        *,
        unit_ranks: bool | str = False,
    ) -> list[tuple[str, Quiver]]:
        """Retrieves and sorts Dynkin or custom quiver templates.

        When both `include_finite` and `include_affine` are enabled and
        `algebra` is specified, tokens ending in `"^(1)"` route exclusively to
        affine Dynkin templates, explicitly ranked non-affine tokens (such as
        `"D5"` or `"A6"`) route exclusively to finite Dynkin templates, and
        unranked family letters (such as `"A"` or `"D"`) route to both.

        Args:
            rank_limit (int): The maximum rank (size) of the templates to
                generate.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice labels to include (e.g., `'A'`, `'D5'`,
                `'E6^(1)'`). If `None`, all are included.
            include_affine (bool): Whether to include affine Dynkin diagrams.
                Defaults to `True`.
            include_finite (bool): Whether to include finite Dynkin diagrams.
                Defaults to `False`.
            templates (Quiver | list | str | None, optional): Optional custom
                template quiver(s), `(name, Quiver)` pairs, or slice label(s).
                Defaults to `None`.
            unit_ranks (bool | str, optional): Controls node ranks of finite
                non-A Dynkin templates (`False` for dual Kac comarks, `True`
                for all-unit ranks, or `"both"` for their deduplicated union).
                Defaults to `False`.

        Returns:
            list[tuple[str, Quiver]]: A sorted list of `(name, Quiver)` pairs.

        Raises:
            ValueError: If `unit_ranks` is a string other than `"both"`.
        """
        if isinstance(unit_ranks, str):
            if unit_ranks.strip().lower() != "both":
                raise ValueError(
                    f"unit_ranks must be a bool or 'both', got {unit_ranks!r}."
                )
            unit_mode = "both"
        else:
            unit_mode = "unit" if bool(unit_ranks) else "kac"

        if templates is not None:
            if isinstance(templates, Quiver):
                return [("custom", templates)]
            if isinstance(templates, str):
                algebra = templates
            elif isinstance(templates, list):
                if not templates:
                    return []
                if isinstance(templates[0], str):
                    algebra = [str(t) for t in templates]
                elif isinstance(templates[0], Quiver):
                    return [
                        (f"custom_{idx}", q)
                        for idx, q in enumerate(templates)
                        if isinstance(q, Quiver)
                    ]
                else:
                    return [
                        (str(pair[0]), pair[1])
                        for pair in templates
                        if isinstance(pair, tuple) and len(pair) == 2
                    ]

        def _fetch_finite(
            limit_val: int, alg_filter: str | list[str] | None
        ) -> list[tuple[str, Quiver]]:
            """Fetch finite Dynkin templates honoring `unit_mode`.

            Args:
                limit_val (int): Maximum Dynkin rank.
                alg_filter (str | list[str] | None): Optional algebra filter.

            Returns:
                list[tuple[str, Quiver]]: Resolved `(name, template)` pairs.
            """
            if unit_mode == "kac":
                return list(
                    DynkinDiagram.get_templates(
                        limit_val, alg_filter, unit_ranks=False
                    )
                )
            if unit_mode == "unit":
                return list(
                    DynkinDiagram.get_templates(
                        limit_val, alg_filter, unit_ranks=True
                    )
                )
            seen_fin: set[tuple[str, tuple[int, ...]]] = set()
            merged: list[tuple[str, Quiver]] = []
            for ur_flag in (False, True):
                for nm, tq in DynkinDiagram.get_templates(
                    limit_val, alg_filter, unit_ranks=ur_flag
                ):
                    key = (nm, tuple(nd.rank for nd in tq.nodes))
                    if key not in seen_fin:
                        seen_fin.add(key)
                        merged.append((nm, tq))
            return merged

        eff_limit = rank_limit
        if algebra is not None:
            alg_list = [algebra] if isinstance(algebra, str) else list(algebra)
            for tok in alg_list:
                parsed_r = _extract_token_rank(tok)
                if parsed_r is not None and parsed_r > eff_limit:
                    eff_limit = parsed_r

        resolved: list[tuple[str, Quiver]] = []
        if include_finite and include_affine and algebra is not None:
            alg_items = [algebra] if isinstance(algebra, str) else list(algebra)
            fin_algs: list[str] = []
            aff_algs: list[str] = []
            for tok in alg_items:
                s = tok.strip()
                if s.endswith("^(1)"):
                    aff_algs.append(s)
                elif _extract_token_rank(s) is not None:
                    fin_algs.append(s)
                else:
                    fin_algs.append(s)
                    aff_algs.append(s)
            if fin_algs:
                resolved.extend(_fetch_finite(eff_limit, fin_algs))
            if aff_algs:
                resolved.extend(
                    list(AffineDynkinQuivers.get_templates(eff_limit, aff_algs))
                )
        else:
            if include_finite:
                resolved.extend(_fetch_finite(eff_limit, algebra))
            if include_affine:
                resolved.extend(
                    list(AffineDynkinQuivers.get_templates(eff_limit, algebra))
                )

        resolved.sort(key=lambda t: sort_algebra_labels([t[0]])[0])
        return resolved

    @staticmethod
    def _nodes_touch_hyperedge(quiver: Quiver, nodes: Iterable[int]) -> bool:
        """Check whether any active hyperedge on `quiver` touches `nodes`.

        Args:
            quiver (Quiver): Quiver whose active hyperedges are inspected.
            nodes (Iterable[int]): Candidate vertex indices in `quiver.graph`.

        Returns:
            bool: `True` if any active hyperedge contains at least one vertex
                in `nodes`, `False` otherwise.
        """
        node_set = set(nodes)
        if not node_set:
            return False
        return any(
            bool(set(he["nodes"]) & node_set)
            for he in _get_quiver_hyperedges(quiver)
        )

    def _match_subgraph(
        self, subquiver: SubQuiver, template: Quiver
    ) -> Generator[dict]:
        """Yields isomorphic mappings from subquiver nodes to template nodes.

        Matches graph connectivity, edge multiplicities, directed
        non-simply-laced hypermultiplet charges, and induced multi-node
        hyperedges while rejecting partial hyperedge overlaps.

        Args:
            subquiver (SubQuiver): The subquiver to match.
            template (Quiver): The Dynkin template to match against.

        Yields:
            dict: A mapping dictionary of the form
                `{parent_node_idx: template_node_idx}`.
        """
        from ..analysis import _to_directed_charge_graph

        parent_hes = _get_quiver_hyperedges(self.quiver)
        if parent_hes:
            sub_set = set(subquiver.node_indices)
            has_contained_he = False
            for he in parent_hes:
                he_set = set(he["nodes"])
                overlap = len(he_set & sub_set)
                if 0 < overlap < len(he_set):
                    return
                if overlap == len(he_set):
                    has_contained_he = True
            if has_contained_he and not _get_quiver_hyperedges(template):
                return

        raw_sub_g = getattr(subquiver, "subgraph", subquiver.graph)
        sub_g = _to_directed_charge_graph(raw_sub_g)
        template_g = _to_directed_charge_graph(template.graph)
        for u in sub_g.nodes():
            if isinstance(u, tuple) and len(u) > 0 and u[0] == "__hyperedge__":
                continue
            sub_g.nodes[u]["algebra"] = raw_sub_g.nodes[u]["data"].algebra
        for v in template_g.nodes():
            if isinstance(v, tuple) and len(v) > 0 and v[0] == "__hyperedge__":
                continue
            template_g.nodes[v]["algebra"] = template.graph.nodes[v][
                "data"
            ].algebra

        matcher = nx.isomorphism.DiGraphMatcher(
            sub_g,
            template_g,
            node_match=lambda n1, n2: (
                n1.get("hyperedge_spec") == n2.get("hyperedge_spec")
                if ("hyperedge_spec" in n1 or "hyperedge_spec" in n2)
                else (n1.get("algebra", "U") == n2.get("algebra", "U"))
            ),
            edge_match=lambda e1, e2: (
                e1.get("weight", 1) == e2.get("weight", 1)
            ),
        )

        if matcher.is_isomorphic():
            seen_maps: set[tuple[tuple[int, int], ...]] = set()
            for raw_mp in matcher.isomorphisms_iter():
                clean_mp = {
                    k: val
                    for k, val in raw_mp.items()
                    if not (
                        isinstance(k, tuple)
                        and len(k) > 0
                        and k[0] == "__hyperedge__"
                    )
                }
                sig = tuple(sorted(clean_mp.items()))
                if sig not in seen_maps:
                    seen_maps.add(sig)
                    yield clean_mp

    def _is_physically_valid(self, subquiver: SubQuiver) -> bool:
        """Check whether the subquiver contains only gauge nodes.

        Rejects any subquiver that includes a flavor node (`is_flavor == True`)
        or consists of a single isolated rebalancing gauge node
        (`is_rebalancing == True` with `len == 1`). Multi-node slices spanning
        rebalancing nodes (such as Kleinian slices between two rebalancing
        `U(1)` nodes) remain valid.

        Args:
            subquiver (SubQuiver): The candidate subquiver to check.

        Returns:
            bool: `True` if every node is a gauge node and not a single
                rebalancing artifact; `False` otherwise.
        """
        has_non_rebalancing = False
        for q_idx in subquiver.node_indices:
            q_node = self.quiver.graph.nodes[q_idx]["data"]
            if q_node.is_flavor:
                return False
            if not q_node.is_rebalancing:
                has_non_rebalancing = True
        return has_non_rebalancing or len(subquiver.node_indices) >= 2

    def _find_external_legs(self) -> list[list[int]]:
        """Trace the gauge subgraph to extract all external gauge legs.

        An external leg is a one-dimensional chain of gauge nodes extending
        from a gauge leaf (`deg_gauge(n_i) == 1`, or `0` for an isolated single
        gauge node) along gauge spine nodes (`deg_gauge(n_j) <= 2`) until
        terminating at a gauge junction (`deg_gauge(n_k) > 2`) or another gauge
        leaf. Flavor nodes (`is_flavor == True`) are excluded from degree
        counts and path traversal.

        Returns:
            list[list[int]]: Ordered paths `[n_leaf, ..., n_end]` for each
                external gauge leg.
        """
        legs: list[list[int]] = []
        g = self.quiver.graph
        gauge_nodes = {n for n in g.nodes() if not g.nodes[n]["data"].is_flavor}
        if not gauge_nodes:
            return legs

        def gauge_deg(node_id: int) -> int:
            """Count non-flavor gauge neighbors of `node_id`.

            Args:
                node_id (int): Vertex identifier in `self.quiver.graph`.

            Returns:
                int: Number of adjacent gauge vertices.
            """
            return sum(
                1
                for nb in g.neighbors(node_id)
                if nb != node_id and nb in gauge_nodes
            )

        leaf_nodes = [
            n for n in g.nodes() if n in gauge_nodes and gauge_deg(n) in (0, 1)
        ]

        for leaf in leaf_nodes:
            current = leaf
            path = [current]
            visited = {current}

            while True:
                neighbors = [
                    n
                    for n in g.neighbors(current)
                    if n != current and n in gauge_nodes and n not in visited
                ]
                if not neighbors:
                    break

                next_node = neighbors[0]
                path.append(next_node)
                visited.add(next_node)

                if gauge_deg(next_node) > 2:
                    break

                current = next_node

            legs.append(path)

        return legs
