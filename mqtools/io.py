"""Native serialization and database containers for 3d N=4 quiver theories.

Provides `QuiverRecord` and `QuiverDatabase` containers together with top-level
I/O routines (`save`, `load`, `read_mqdb`, `read_json`, `read_csv`,
`read_pickle`, `to_pickle`, `convert_database`) that preserve the full physical
specification of a quiver gauge theory (gauge nodes, flavor frames, edge
multiplicities, foldings, and universal Hilbert series evaluation options
`hs_kwargs` across Coulomb, Higgs, and wreathed branches) alongside evaluated
Hilbert series (`SeriesResult`), Hasse diagrams, symmetry groups, Lie algebra
representations, character decompositions, nilpotent orbits, global Lie groups,
and lifting obstructions.

The native `.mqdb` format stores a versioned 6-byte magic header (`MQDB` + v1)
followed by a gzip-compressed UTF-8 JSON payload with recursive
`__mqtools_type__` descriptors, enabling safe, cross-platform hydration back
into live `mqtools` objects without arbitrary code execution.
"""

from __future__ import annotations

import copy
import csv
import gzip
import html
import io as _io
import json
import pickle
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sympy as sp

from .core import _restore_hs_kwargs
from .utils import _emit_user_warning


if TYPE_CHECKING:
    from .hilbert_series.result import SeriesResult
    from .quiver import Quiver

MQDB_MAGIC = b"MQDB\x01\n"
MQDB_FORMAT_VERSION = "2.0"
MQDB_SCHEMA = "mqtools_database"

_BENCHMARK_CLUTTER_KEYS = frozenset(
    {
        "index",
        "source_id",
        "source_location",
        "source_description",
        "source_expression",
        "source_evidence",
        "source_discrepancy",
        "supported",
        "unsupported_reasons",
        "computed_through_2x",
        "elapsed_ms",
        "matches_database_v1",
        "mismatch_detail",
        "paper_vs_mqtools",
        "literature_coefficients",
    }
)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format.

    Returns:
        str: ISO-8601 UTC timestamp string ending with `'Z'`.
    """
    return (
        datetime.now(UTC)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def _mqtools_version() -> str:
    """Return the active `mqtools` package version string.

    Returns:
        str: Installed or fallback package version string.
    """
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("mqtools")
    except PackageNotFoundError:
        # Distribution metadata unavailable in uninstalled checkout; use
        # package __version__.
        import mqtools

        return mqtools.__version__


def _json_safe_hs_value(val: Any) -> Any:
    """Convert `hs_kwargs` values (`SymmetryGroup`, `sp.Symbol`) to JSON.

    Args:
        val (Any): Raw keyword option value.

    Returns:
        Any: JSON-serializable representation of `val`.
    """
    from .analysis import SymmetryGroup

    if isinstance(val, SymmetryGroup):
        return [[[int(x) for x in cyc] for cyc in elem] for elem in val]
    if isinstance(val, sp.Symbol):
        return val.name
    if isinstance(val, sp.Basic):
        return str(val)
    if isinstance(val, (list, tuple)):
        return [_json_safe_hs_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): _json_safe_hs_value(v) for k, v in val.items()}
    return val


def _clean_hs_kwargs(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Filter a Hilbert series keyword mapping to non-default physical options.

    Supports options across Coulomb, Higgs, wreathed Coulomb, and wreathed
    Higgs branches (`branch`, `wreathed`, `group`, `subgroup`, `generators`,
    `refined`, `unrefine_nodes`, `fugacities`, `max_flux`, `decoupling_node`,
    `double_charge`, `half_integer`, `slansky`, `ungauge_mode`,
    `lattice_constraints`, `discrete_gauging`).

    Args:
        raw (Mapping[str, Any] | None): Raw keyword mapping.

    Returns:
        dict[str, Any]: Filtered dictionary of non-default options.
    """
    if not raw or not isinstance(raw, Mapping):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if v is None:
            continue
        if k == "ungauge_mode" and v == "standard":
            continue
        if k in ("lattice_constraints", "discrete_gauging") and not v:
            continue
        cleaned[str(k)] = _json_safe_hs_value(v)
    return cleaned


def _resolve_multi_component_hs_kwargs(
    components: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Resolve unified `hs_kwargs` across disjoint quiver components.

    Translates per-component `decoupling_node` and `half_integer` specifications
    into global node indices of the disjoint-union quiver so that
    `hilbert_series_coulomb_branch` evaluates each connected component with its
    exact monopole-lattice convention.

    Args:
        components (Sequence[Mapping[str, Any]]): Component dictionaries from a
            multi-component quiver specification.

    Returns:
        dict[str, Any]: Unified `hs_kwargs` dictionary for the combined quiver.
    """
    from .hilbert_series.branches.coulomb.utils import (
        _resolve_half_integer_coset,
        _select_auto_decoupling_node,
    )
    from .quiver import Quiver

    if not components:
        return {}
    if len(components) == 1:
        c0 = components[0]
        kw0 = c0.get("hs_kwargs") or c0.get("coulomb_hs_kwargs") or {}
        return _clean_hs_kwargs(kw0)

    comp_quivers: list[Quiver] = []
    comp_offsets: list[int] = []
    comp_kwargs: list[dict[str, Any]] = []
    offset = 0
    for comp in components:
        cq = Quiver(
            {
                "nodes": comp.get("nodes", []),
                "edges": comp.get("edges", []),
                "foldings": comp.get("foldings", []),
            }
        )
        comp_quivers.append(cq)
        comp_offsets.append(offset)
        offset += cq.graph.number_of_nodes()
        ckw = comp.get("hs_kwargs") or comp.get("coulomb_hs_kwargs") or {}
        comp_kwargs.append(dict(ckw) if isinstance(ckw, Mapping) else {})

    decs = [ckw.get("decoupling_node") for ckw in comp_kwargs]
    if all(d is False for d in decs):
        unified_dec: Any = False
    elif all(d is True for d in decs):
        unified_dec = True
    elif all(d is None for d in decs):
        unified_dec = None
    else:
        dec_nodes: list[int] = []
        for cq, off, d in zip(comp_quivers, comp_offsets, decs, strict=False):
            if d is False:
                continue
            if isinstance(d, int) and not isinstance(d, bool):
                dec_nodes.append(off + int(d))
            else:
                auto_dn = _select_auto_decoupling_node(cq)
                if isinstance(auto_dn, int) and not isinstance(auto_dn, bool):
                    dec_nodes.append(off + int(auto_dn))
        unified_dec = dec_nodes if dec_nodes else False

    his = [ckw.get("half_integer", False) for ckw in comp_kwargs]
    if all(h is False for h in his):
        unified_hi: Any = False
    elif all(h is True for h in his):
        unified_hi = True
    else:
        hi_nodes: list[int] = []
        for cq, off, h in zip(comp_quivers, comp_offsets, his, strict=False):
            if h is False or h is None:
                continue
            shifted = _resolve_half_integer_coset(cq, h)
            hi_nodes.extend(off + int(u) for u in sorted(shifted))
        unified_hi = hi_nodes if hi_nodes else False

    out: dict[str, Any] = {
        "decoupling_node": unified_dec,
        "half_integer": unified_hi,
    }
    for ckw in comp_kwargs:
        if ckw.get("ungauge_mode", "standard") != "standard":
            out["ungauge_mode"] = ckw["ungauge_mode"]
    return _clean_hs_kwargs(out)


def _normalize_quiver_dict(
    q_dict: Mapping[str, Any],
    *,
    compact: bool = True,
) -> dict[str, Any]:
    """Normalize a serialized quiver dictionary and strip redundant fields.

    Collapses legacy multi-component `"components"` arrays into a single
    unified `"hs_kwargs"` specification and removes duplicated `"summary"`,
    `"interpretation"`, and `"node_ids"` keys.

    Args:
        q_dict (Mapping[str, Any]): Raw quiver dictionary.
        compact (bool, optional): Whether to serialize standard nodes as
            compact label strings. Defaults to `True`.

    Returns:
        dict[str, Any]: Normalized quiver dictionary.
    """
    from .quiver import Quiver

    raw_hs_kwargs = (
        q_dict.get("hs_kwargs") or q_dict.get("coulomb_hs_kwargs") or {}
    )
    comps = q_dict.get("components")
    if isinstance(comps, Sequence) and len(comps) > 1:
        hs_kwargs = _resolve_multi_component_hs_kwargs(comps)
    elif isinstance(comps, Sequence) and len(comps) == 1 and not raw_hs_kwargs:
        c0_kw = (
            comps[0].get("hs_kwargs") or comps[0].get("coulomb_hs_kwargs") or {}
        )
        hs_kwargs = _clean_hs_kwargs(c0_kw)
    else:
        hs_kwargs = _clean_hs_kwargs(raw_hs_kwargs)

    q_init: dict[str, Any] = {
        "nodes": q_dict.get("nodes", []),
        "edges": q_dict.get("edges", []),
        "foldings": q_dict.get("foldings", []),
        "graph_type": q_dict.get("graph_type", "A"),
        "free_hypers": q_dict.get("free_hypers", 0),
        "free_twisted_hypers": q_dict.get("free_twisted_hypers", 0),
    }
    if "free_hypers_quotient" in q_dict:
        q_init["free_hypers_quotient"] = q_dict.get("free_hypers_quotient")
    if "free_twisted_hypers_quotient" in q_dict:
        q_init["free_twisted_hypers_quotient"] = q_dict.get(
            "free_twisted_hypers_quotient"
        )
    if "hyperedges" in q_dict and q_dict["hyperedges"] is not None:
        q_init["hyperedges"] = q_dict.get("hyperedges")
    if (
        "decoration_groups" in q_dict
        and q_dict["decoration_groups"] is not None
    ):
        q_init["decoration_groups"] = q_dict.get("decoration_groups")
    q_obj = Quiver(q_init, hs_kwargs=hs_kwargs)
    return q_obj.to_dict(compact=compact)


def _coerce_series_field(
    value: Any,
    *,
    default_branch: str | None = None,
    default_order: int | float | None = None,
    double_charge: bool = False,
) -> SeriesResult | None:
    """Coerce a raw series representation into a `SeriesResult` instance.

    Args:
        value (Any): `SeriesResult`, serialized dictionary, integer coefficient
            list, symbolic string, or `sp.Expr`.
        default_branch (str | None, optional): Default branch tag when not
            specified on `value`. Defaults to `None`.
        default_order (int | float | None, optional): Default truncation order
            when not specified on `value`. Defaults to `None`.
        double_charge (bool, optional): Whether integer coefficient lists or
            strings use doubled R-charge grading. Defaults to `False`.

    Returns:
        SeriesResult | None: Hydrated `SeriesResult`, or `None` if `value` is
        empty or `None`.
    """
    from .hilbert_series.result import SeriesResult

    if value is None or value == "":
        return None
    if isinstance(value, SeriesResult):
        return value
    if isinstance(value, Mapping):
        d = dict(value)
        if default_branch and "branch" not in d:
            d["branch"] = default_branch
        if default_order is not None and "order" not in d:
            d["order"] = default_order
        if double_charge and "double_charge" not in d:
            d["double_charge"] = True
        d["__mqtools_type__"] = "SeriesResult"
        decoded = _decode_mqtools_value(d)
        return (
            decoded
            if isinstance(decoded, SeriesResult)
            else SeriesResult.from_dict(d)
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        coeffs = [int(x) for x in value]
        if not coeffs:
            return None
        ord_val = (
            default_order
            if default_order is not None
            else (len(coeffs) - 1 if double_charge else (len(coeffs) - 1) // 2)
        )
        return SeriesResult.from_dict(
            {
                "coefficients": coeffs,
                "order": ord_val,
                "branch": default_branch or "coulomb",
                "double_charge": bool(double_charge),
            }
        )
    if isinstance(value, (str, sp.Basic)):
        return SeriesResult(
            value,
            order=default_order,
            branch=default_branch,
            double_charge=double_charge,
        )
    return None


def _reconstruct_star_quiver_from_partitions(
    partitions: Sequence[Sequence[int]],
    dim_cb: int | float | None = None,
    dim_hb: int | float | None = None,
    central_node_type: str | None = None,
) -> Quiver:
    """Reconstruct a star-shaped `Quiver` from tail partitions and dimensions.

    Args:
        partitions (Sequence[Sequence[int]]): Tail integer partitions.
        dim_cb (int | float | None, optional): Target quaternionic Coulomb
            branch dimension. Defaults to `None`.
        dim_hb (int | float | None, optional): Target quaternionic Higgs
            branch dimension. Defaults to `None`.
        central_node_type (str | None, optional): Explicit central gauge node
            type (`"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`). Defaults to `None`.

    Returns:
        Quiver: Reconstructed star-shaped `Quiver`.
    """
    from .generation.merging import star_quiver
    from .quiver import Quiver

    parts_list = [[int(x) for x in p] for p in partitions]
    candidates = (
        [central_node_type]
        if central_node_type
        else ["U", "SO_even", "USp", "SO_odd"]
    )
    fallback_q: Quiver | None = None
    for ctype in candidates:
        try:
            q = star_quiver(parts_list, central_node_type=ctype)
        except ValueError:
            # Candidate central hub algebra conflicts with partition parity/sum
            continue
        if fallback_q is None:
            fallback_q = q
        cb_ok = dim_cb is None or q.dim_cb == dim_cb
        hb_ok = dim_hb is None or q.dim_hb == dim_hb
        if cb_ok and hb_ok:
            return q
    return fallback_q if fallback_q is not None else Quiver([])


class QuiverRecord:
    """Single theory entry pairing a `Quiver` with multi-branch `SeriesResult`s.

    Encapsulates one quiver gauge theory record inside a `QuiverDatabase`,
    lazily hydrating the `Quiver` (with universal Hilbert series options bound
    in `quiver.hs_kwargs`) and `SeriesResult` objects across Coulomb, Higgs,
    and wreathed branches on attribute access while supporting dictionary-style
    lookup over record metadata.

    Attributes:
        id (str): Unique record identifier (alias `case_id`).
        label (str): Human-readable theory or quiver summary label.
        order (int | float): Expansion truncation order in `t`.
        paper (dict[str, Any]): Source publication metadata (`arxiv`, `title`,
            `authors`, `year`).
        parameters (dict[str, Any]): Symbolic parameter substitutions used to
            instantiate the quiver.
        category (str): Structural category tag (alias `database_category`).
        status (str): Evaluation status code (e.g. `"OK"`).
        elapsed_seconds (float | None): Evaluation wall-clock time in seconds.
        algebra (str): Identified global symmetry algebra label, if recorded.
        manifest_algebra (str): Manifest global symmetry subalgebra label.
        metadata (dict[str, Any]): Additional user or benchmark fields.
    """

    def __init__(
        self,
        id: str | None = None,
        quiver: Quiver | Mapping[str, Any] | None = None,
        hilbert_series: (
            SeriesResult | Mapping[str, Any] | Sequence[int] | str | None
        ) = None,
        *,
        case_id: str | None = None,
        label: str = "",
        order: int | float | None = None,
        hs_kwargs: Mapping[str, Any] | None = None,
        coulomb_hs: Any = None,
        higgs_hs: Any = None,
        wreathed_hs: Any = None,
        hs_refined: Any = None,
        pl: Any = None,
        pl_refined: Any = None,
        hwg: Any = None,
        pl_hwg: Any = None,
        hasse_diagram: Any = None,
        algebra: str | None = None,
        manifest_algebra: str | None = None,
        paper: Mapping[str, Any] | None = None,
        arxiv: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        category: str = "",
        database_category: str = "",
        status: str = "OK",
        elapsed_seconds: float | None = None,
        notes: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        """Initialize a `QuiverRecord`.

        Args:
            id (str | None, optional): Record identifier. Defaults to `None`.
            quiver (Quiver | Mapping[str, Any] | None, optional): Live `Quiver`
                instance or serialized quiver dictionary. Defaults to `None`.
            hilbert_series (SeriesResult | Mapping | Sequence | str | None):
                Primary `SeriesResult`, serialized Hilbert series dictionary,
                expression string, or unrefined integer coefficient sequence.
                Defaults to `None`.
            case_id (str | None, optional): Alias for `id`. Defaults to `None`.
            label (str, optional): Human-readable quiver label. Defaults to
                `""`.
            order (int | float | None, optional): Truncation order in `t`.
                Defaults to `None`.
            hs_kwargs (Mapping[str, Any] | None, optional): Universal Hilbert
                series evaluation keyword arguments across Coulomb, Higgs, and
                wreathed branches. Defaults to `None`.
            coulomb_hs (Any, optional): Explicit Coulomb-branch `SeriesResult`
                or serialized series. Defaults to `None`.
            higgs_hs (Any, optional): Explicit Higgs-branch `SeriesResult` or
                serialized series. Defaults to `None`.
            wreathed_hs (Any, optional): Explicit wreathed `SeriesResult` or
                serialized series. Defaults to `None`.
            hs_refined (Any, optional): Explicit refined `SeriesResult` or
                serialized series. Defaults to `None`.
            pl (Any, optional): Unrefined plethystic logarithm `SeriesResult`.
                Defaults to `None`.
            pl_refined (Any, optional): Refined plethystic logarithm
                `SeriesResult`. Defaults to `None`.
            hwg (Any, optional): Highest weight generating function
                `SeriesResult`. Defaults to `None`.
            pl_hwg (Any, optional): Plethystic logarithm of the HWG
                `SeriesResult`. Defaults to `None`.
            hasse_diagram (Any, optional): Associated `HasseDiagram` instance.
                Defaults to `None`.
            algebra (str | None, optional): Identified global symmetry algebra.
                Defaults to `None`.
            manifest_algebra (str | None, optional): Manifest global symmetry
                subalgebra. Defaults to `None`.
            paper (Mapping[str, Any] | None, optional): Source paper metadata.
                Defaults to `None`.
            arxiv (str | None, optional): arXiv identifier shortcut. Defaults
                to `None`.
            parameters (Mapping[str, Any] | None, optional): Instantiation
                parameter dictionary. Defaults to `None`.
            category (str, optional): Structural category tag. Defaults to `""`.
            database_category (str, optional): Legacy alias for `category`.
                Defaults to `""`.
            status (str, optional): Evaluation status string. Defaults to
                `"OK"`.
            elapsed_seconds (float | None, optional): Evaluation runtime in
                seconds. Defaults to `None`.
            notes (Sequence[str] | None, optional): Diagnostic or convention
                notes. Defaults to `None`.
            metadata (Mapping[str, Any] | None, optional): Extra metadata
                fields. Defaults to `None`.
        """
        from .hilbert_series.result import SeriesResult
        from .quiver import Quiver

        resolved_id = id if id is not None else (case_id or "")
        self.id: str = str(resolved_id)
        self.label: str = str(label)
        self.category: str = str(category or database_category or "")
        self.status: str = str(status or "OK")
        self.elapsed_seconds: float | None = (
            round(float(elapsed_seconds), 4)
            if elapsed_seconds is not None
            else None
        )
        self.algebra: str = str(algebra or "")
        self.manifest_algebra: str = str(manifest_algebra or "")
        self.paper: dict[str, Any] = dict(paper) if paper else {}
        if arxiv and "arxiv" not in self.paper:
            self.paper["arxiv"] = str(arxiv)
        self.parameters: dict[str, Any] = dict(parameters) if parameters else {}
        self.notes: list[str] = [str(n) for n in notes] if notes else []
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

        self._quiver_obj: Quiver | None = None
        self._quiver_dict: dict[str, Any] | None = None
        if isinstance(quiver, Quiver):
            self._quiver_obj = quiver
            if hs_kwargs:
                merged_kw = dict(quiver.hs_kwargs)
                merged_kw.update(
                    _restore_hs_kwargs(_clean_hs_kwargs(hs_kwargs))
                )
                self._quiver_obj.hs_kwargs = merged_kw
        elif isinstance(quiver, Mapping):
            q_copy = dict(quiver)
            if hs_kwargs:
                existing_kw = dict(
                    q_copy.get("hs_kwargs")
                    or q_copy.get("coulomb_hs_kwargs")
                    or {}
                )
                existing_kw.update(_clean_hs_kwargs(hs_kwargs))
                q_copy["hs_kwargs"] = existing_kw
            self._quiver_dict = _normalize_quiver_dict(q_copy, compact=True)
        elif hs_kwargs:
            self._quiver_dict = {
                "nodes": [],
                "edges": [],
                "hs_kwargs": _clean_hs_kwargs(hs_kwargs),
            }

        self._primary_branch: str = "coulomb"
        if hilbert_series is not None:
            eff_hs = hilbert_series
            hs_b = (
                hilbert_series.branch
                if isinstance(hilbert_series, SeriesResult)
                else (
                    hilbert_series.get("branch")
                    if isinstance(hilbert_series, Mapping)
                    else None
                )
            )
            if hs_b == "higgs" or (
                hs_b is None
                and coulomb_hs is None
                and higgs_hs is not None
                and wreathed_hs is None
            ):
                self._primary_branch = "higgs"
            elif (isinstance(hs_b, str) and hs_b.startswith("wreathed")) or (
                coulomb_hs is None
                and (wreathed_hs is not None or self._has_wreathed_hs_kwargs())
            ):
                self._primary_branch = "wreathed"
            elif (
                hs_b is None
                and coulomb_hs is None
                and str(self.hs_kwargs.get("branch", "")) == "higgs"
            ):
                self._primary_branch = "higgs"
        elif coulomb_hs is not None:
            eff_hs = coulomb_hs
            self._primary_branch = "coulomb"
        elif wreathed_hs is not None:
            eff_hs = wreathed_hs
            self._primary_branch = "wreathed"
        elif higgs_hs is not None:
            eff_hs = higgs_hs
            self._primary_branch = "higgs"
        else:
            eff_hs = None
            self._primary_branch = "coulomb"

        dc_flag = bool(self.hs_kwargs.get("double_charge", False))
        eff_default_branch = (
            "wreathed_coulomb"
            if self._primary_branch == "wreathed"
            else self._primary_branch
        )

        self._hs_obj: SeriesResult | None = None
        self._hs_dict: dict[str, Any] | None = None
        self._coeffs: list[int] | None = None
        if isinstance(eff_hs, SeriesResult):
            self._hs_obj = eff_hs
            if order is None and eff_hs.order is not None:
                order = eff_hs.order
        elif isinstance(eff_hs, Mapping):
            hs_d = dict(eff_hs)
            raw_c = hs_d.get("coefficients")
            if isinstance(raw_c, Sequence) and not isinstance(
                raw_c, (str, bytes)
            ):
                try:
                    self._coeffs = [int(x) for x in raw_c]
                except (TypeError, ValueError):
                    # Symbolic/non-integer entries hydrate via SeriesResult
                    self._coeffs = None
            if order is None and hs_d.get("order") is not None:
                order = hs_d["order"]
            self._hs_dict = hs_d
        elif isinstance(eff_hs, Sequence) and not isinstance(
            eff_hs, (str, bytes)
        ):
            self._coeffs = [int(x) for x in eff_hs]
            if order is None and self._coeffs:
                order = (
                    len(self._coeffs) - 1
                    if dc_flag
                    else (len(self._coeffs) - 1) // 2
                )
        elif isinstance(eff_hs, (str, sp.Basic)) and eff_hs != "":
            self._hs_obj = _coerce_series_field(
                eff_hs,
                default_branch=eff_default_branch,
                default_order=order,
                double_charge=dc_flag,
            )
            if (
                order is None
                and self._hs_obj is not None
                and self._hs_obj.order is not None
            ):
                order = self._hs_obj.order

        self.order: int | float = (
            order
            if order is not None
            else (
                (
                    len(self._coeffs) - 1
                    if dc_flag
                    else (len(self._coeffs) - 1) // 2
                )
                if self._coeffs
                else 0
            )
        )

        self._coulomb_hs: SeriesResult | None = _coerce_series_field(
            coulomb_hs,
            default_branch="coulomb",
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._higgs_hs: SeriesResult | None = _coerce_series_field(
            higgs_hs,
            default_branch="higgs",
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._wreathed_hs: SeriesResult | None = _coerce_series_field(
            wreathed_hs,
            default_branch="coulomb",
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._hs_refined: SeriesResult | None = _coerce_series_field(
            hs_refined,
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._pl: SeriesResult | None = _coerce_series_field(
            pl,
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._pl_refined: SeriesResult | None = _coerce_series_field(
            pl_refined,
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._hwg: SeriesResult | None = _coerce_series_field(
            hwg,
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self._pl_hwg: SeriesResult | None = _coerce_series_field(
            pl_hwg,
            default_order=self.order or None,
            double_charge=dc_flag,
        )
        self.hasse_diagram: Any = (
            _decode_mqtools_value(hasse_diagram)
            if isinstance(hasse_diagram, Mapping)
            else hasse_diagram
        )

        if not self.label:
            if self._quiver_obj is not None:
                self.label = self._format_quiver_label(self._quiver_obj)
            elif self._quiver_dict is not None:
                nodes_list = self._quiver_dict.get("nodes", [])
                if not nodes_list:
                    self.label = "empty"
                else:
                    self.label = "-".join(
                        n if isinstance(n, str) else str(n.get("label", "?"))
                        for n in nodes_list
                    )

    @staticmethod
    def _format_quiver_label(q: Quiver) -> str:
        """Build a concise human-readable node summary for a `Quiver`.

        Args:
            q (Quiver): Quiver instance.

        Returns:
            str: Node label sequence joined by `'-'`.
        """
        if q.graph.number_of_nodes() == 0:
            return "empty"
        return "-".join(
            q.graph.nodes[u]["data"].label for u in sorted(q.graph.nodes())
        )

    @property
    def case_id(self) -> str:
        """Return the record identifier (alias for `id`).

        Returns:
            str: Record identifier string.
        """
        return self.id

    @property
    def database_category(self) -> str:
        """Return the quiver category tag (alias for `category`).

        Returns:
            str: Category string.
        """
        return self.category

    @property
    def arxiv(self) -> str:
        """Return the arXiv identifier from `paper`, if present.

        Returns:
            str: arXiv identifier or `""`.
        """
        return str(self.paper.get("arxiv", ""))

    @property
    def quiver(self) -> Quiver:
        """Return the hydrated `Quiver` object with `hs_kwargs` bound.

        Returns:
            Quiver: Live `mqtools.Quiver` instance.
        """
        from .quiver import Quiver

        if self._quiver_obj is None:
            if self._quiver_dict is not None:
                self._quiver_obj = Quiver(self._quiver_dict)
            else:
                self._quiver_obj = Quiver([])
        return self._quiver_obj

    @quiver.setter
    def quiver(self, value: Quiver | Mapping[str, Any]) -> None:
        """Set the quiver on this record from a `Quiver` or dictionary.

        Args:
            value (Quiver | Mapping[str, Any]): Live `Quiver` instance or
                serialized quiver dictionary.
        """
        from .quiver import Quiver

        if isinstance(value, Quiver):
            self._quiver_obj = value
            self._quiver_dict = None
        else:
            self._quiver_obj = None
            self._quiver_dict = _normalize_quiver_dict(value, compact=True)

    @property
    def hs_kwargs(self) -> dict[str, Any]:
        """Return the Hilbert series keyword options bound to `quiver`.

        Returns:
            dict[str, Any]: Dictionary of Hilbert series evaluation options.
        """
        if self._quiver_obj is not None:
            return self._quiver_obj.hs_kwargs
        if self._quiver_dict is not None:
            return _restore_hs_kwargs(self._quiver_dict.get("hs_kwargs", {}))
        return {}

    def _has_wreathed_hs_kwargs(self) -> bool:
        """Return True if bound `hs_kwargs` specify discrete wreathing.

        Returns:
            bool: True when `wreathed`, `group`, `subgroup`, `generators`, or
            a `"wreathed*"` `branch` is configured on `self.hs_kwargs`.
        """
        kw = self.hs_kwargs
        return bool(
            kw.get("wreathed")
            or kw.get("group") not in (None, False)
            or kw.get("subgroup") not in (None, False)
            or kw.get("generators") is not None
            or str(kw.get("branch", "")).startswith("wreathed")
        )

    @property
    def coefficients(self) -> list[int]:
        """Return the unrefined series coefficients `[c_0, ..., c_{2k}]`.

        Returns:
            list[int]: Integer coefficient list indexed by `2 * degree`.
        """
        if self._coeffs is not None:
            return list(self._coeffs)
        if self._hs_obj is not None:
            raw_c = self._hs_obj.to_dict().get("coefficients")
            if isinstance(raw_c, list):
                self._coeffs = [int(x) for x in raw_c]
                return list(self._coeffs)
            return []
        if self._hs_dict is not None and "expr" in self._hs_dict:
            hs = self.hilbert_series
            if hs is not None:
                raw_c = hs.to_dict().get("coefficients")
                if isinstance(raw_c, list):
                    self._coeffs = [int(x) for x in raw_c]
                    return list(self._coeffs)
        return []

    @property
    def hilbert_series(self) -> SeriesResult | None:
        """Return the hydrated primary `SeriesResult` for this record.

        Returns:
            SeriesResult | None: Hydrated `SeriesResult`, or `None` if no
            Hilbert series is stored.
        """
        if self._hs_obj is not None:
            return self._hs_obj
        dc_flag = bool(self.hs_kwargs.get("double_charge", False))
        eff_branch = (
            "wreathed_coulomb"
            if self._primary_branch == "wreathed"
            else self._primary_branch
        )
        if self._hs_dict is not None and (
            "expr" in self._hs_dict
            or "coefficients" in self._hs_dict
            or "srepr" in self._hs_dict
        ):
            self._hs_obj = _coerce_series_field(
                self._hs_dict,
                default_branch=eff_branch,
                default_order=self.order or None,
                double_charge=dc_flag,
            )
            return self._hs_obj
        if self._coeffs is not None:
            self._hs_obj = _coerce_series_field(
                self._coeffs,
                default_branch=eff_branch,
                default_order=self.order,
                double_charge=dc_flag,
            )
            return self._hs_obj
        return None

    @hilbert_series.setter
    def hilbert_series(
        self,
        value: SeriesResult | Mapping[str, Any] | Sequence[int] | str | None,
    ) -> None:
        """Set the primary `hilbert_series` on this record.

        Args:
            value (SeriesResult | Mapping | Sequence[int] | str | None):
                Primary `SeriesResult`, serialized series dictionary,
                coefficient sequence, or expression string.
        """
        from .hilbert_series.result import SeriesResult

        self._hs_obj = None
        self._hs_dict = None
        self._coeffs = None
        if isinstance(value, SeriesResult):
            self._hs_obj = value
            if value.order is not None:
                self.order = value.order
            if value.branch == "higgs":
                self._primary_branch = "higgs"
            elif str(value.branch or "").startswith("wreathed"):
                self._primary_branch = "wreathed"
            else:
                self._primary_branch = "coulomb"
        elif isinstance(value, Mapping):
            self._hs_dict = dict(value)
            b_val = self._hs_dict.get("branch")
            if b_val == "higgs":
                self._primary_branch = "higgs"
            elif str(b_val or "").startswith("wreathed"):
                self._primary_branch = "wreathed"
            else:
                self._primary_branch = "coulomb"
            raw_c = self._hs_dict.get("coefficients")
            if isinstance(raw_c, Sequence) and not isinstance(
                raw_c, (str, bytes)
            ):
                try:
                    self._coeffs = [int(x) for x in raw_c]
                except (TypeError, ValueError):
                    # Symbolic/non-integer entries hydrate via SeriesResult
                    self._coeffs = None
        elif isinstance(value, Sequence) and not isinstance(
            value, (str, bytes)
        ):
            self._coeffs = [int(x) for x in value]
            self._primary_branch = "coulomb"
        elif isinstance(value, (str, sp.Basic)) and value != "":
            self._primary_branch = "coulomb"
            self._hs_obj = _coerce_series_field(
                value,
                default_order=self.order or None,
                double_charge=bool(self.hs_kwargs.get("double_charge", False)),
            )

    @property
    def hs(self) -> SeriesResult | None:
        """Shorthand alias for `hilbert_series`.

        Returns:
            SeriesResult | None: Hydrated `SeriesResult` or `None`.
        """
        return self.hilbert_series

    @property
    def coulomb_hs(self) -> SeriesResult | None:
        """Return the Coulomb-branch `SeriesResult` for this record.

        Returns:
            SeriesResult | None: Explicit `coulomb_hs` if set, otherwise
            `self.hilbert_series` when it represents an unwreathed
            Coulomb-branch series, or `None`.
        """
        if self._coulomb_hs is not None:
            return self._coulomb_hs
        if (
            self._primary_branch != "coulomb"
            or self._wreathed_hs is not None
            or self._has_wreathed_hs_kwargs()
        ):
            return None
        hs_main = self.hilbert_series
        if hs_main is not None and hs_main.branch in (None, "coulomb"):
            return hs_main
        return None

    @coulomb_hs.setter
    def coulomb_hs(self, value: Any) -> None:
        """Set the explicit Coulomb-branch `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, coefficient list,
                or expression string.
        """
        self._coulomb_hs = _coerce_series_field(
            value,
            default_branch="coulomb",
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )
        if self._hs_obj is None and self._hs_dict is None and not self._coeffs:
            self._hs_obj = self._coulomb_hs

    @property
    def higgs_hs(self) -> SeriesResult | None:
        """Return the Higgs-branch `SeriesResult` if stored on this record.

        Returns:
            SeriesResult | None: Hydrated Higgs-branch `SeriesResult` or `None`.
        """
        if self._higgs_hs is not None:
            return self._higgs_hs
        hs_main = self.hilbert_series
        if hs_main is not None and hs_main.branch == "higgs":
            return hs_main
        return None

    @higgs_hs.setter
    def higgs_hs(self, value: Any) -> None:
        """Set the explicit Higgs-branch `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, coefficient list,
                or expression string.
        """
        self._higgs_hs = _coerce_series_field(
            value,
            default_branch="higgs",
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def wreathed_hs(self) -> SeriesResult | None:
        """Return the wreathed `SeriesResult` if stored on this record.

        Returns:
            SeriesResult | None: Hydrated wreathed `SeriesResult` or `None`.
        """
        if self._wreathed_hs is not None:
            return self._wreathed_hs
        if self._primary_branch == "wreathed" or self._has_wreathed_hs_kwargs():
            return self.hilbert_series
        return None

    @wreathed_hs.setter
    def wreathed_hs(self, value: Any) -> None:
        """Set the explicit wreathed `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, coefficient list,
                or expression string.
        """
        self._wreathed_hs = _coerce_series_field(
            value,
            default_branch="coulomb",
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def hs_refined(self) -> SeriesResult | None:
        """Return the refined `SeriesResult` if stored on this record.

        Returns:
            SeriesResult | None: Hydrated refined `SeriesResult` or `None`.
        """
        return self._hs_refined

    @hs_refined.setter
    def hs_refined(self, value: Any) -> None:
        """Set the refined `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, or expression string.
        """
        self._hs_refined = _coerce_series_field(
            value,
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def pl(self) -> SeriesResult | None:
        """Return the plethystic logarithm `SeriesResult` if stored.

        Returns:
            SeriesResult | None: Hydrated `pl` `SeriesResult` or `None`.
        """
        return self._pl

    @pl.setter
    def pl(self, value: Any) -> None:
        """Set the plethystic logarithm `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, or expression string.
        """
        self._pl = _coerce_series_field(
            value,
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def pl_refined(self) -> SeriesResult | None:
        """Return the refined plethystic logarithm `SeriesResult` if stored.

        Returns:
            SeriesResult | None: Hydrated `pl_refined` `SeriesResult` or `None`.
        """
        return self._pl_refined

    @pl_refined.setter
    def pl_refined(self, value: Any) -> None:
        """Set the refined plethystic logarithm `SeriesResult` on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, or expression string.
        """
        self._pl_refined = _coerce_series_field(
            value,
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def hwg(self) -> SeriesResult | None:
        """Return the highest weight generating function `SeriesResult`.

        Returns:
            SeriesResult | None: Hydrated `hwg` `SeriesResult` or `None`.
        """
        return self._hwg

    @hwg.setter
    def hwg(self, value: Any) -> None:
        """Set the highest weight generating function `SeriesResult`.

        Args:
            value (Any): `SeriesResult`, serialized dict, or expression string.
        """
        self._hwg = _coerce_series_field(
            value,
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    @property
    def pl_hwg(self) -> SeriesResult | None:
        """Return the plethystic logarithm of the HWG if stored.

        Returns:
            SeriesResult | None: Hydrated `pl_hwg` `SeriesResult` or `None`.
        """
        return self._pl_hwg

    @pl_hwg.setter
    def pl_hwg(self, value: Any) -> None:
        """Set the plethystic logarithm of the HWG on this record.

        Args:
            value (Any): `SeriesResult`, serialized dict, or expression string.
        """
        self._pl_hwg = _coerce_series_field(
            value,
            default_order=self.order or None,
            double_charge=bool(self.hs_kwargs.get("double_charge", False)),
        )

    def compute_hs(
        self,
        order: int | float | None = None,
        branch: str | None = None,
        *,
        update: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Recompute the Hilbert series of `self.quiver` using `mqtools`.

        Automatically inherits all branch, wreathing, refinement, and
        monopole-lattice options stored in `self.quiver.hs_kwargs` unless
        overridden in `kwargs`.

        Args:
            order (int | float | None, optional): Truncation order in `t`.
                Defaults to `self.order` (or `5` if `self.order <= 0`).
            branch (str | None, optional): Moduli space branch (`"coulomb"`,
                `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or
                `"both"`). When `None`, inherits `quiver.hs_kwargs["branch"]`
                (or defaults to `"coulomb"`). Defaults to `None`.
            update (bool, optional): If `True`, stores the evaluated series on
                `self.hilbert_series` (and matching branch attributes).
                Defaults to `False`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `quiver.hilbert_series`.

        Returns:
            SeriesResult | dict[str, SeriesResult]: Newly evaluated Hilbert
            series result (or branch dictionary when `branch="both"`).
        """
        eff_order = (
            order
            if order is not None
            else (self.order if self.order > 0 else 5)
        )
        q = self.quiver
        eff_branch = (
            branch
            if branch is not None
            else str(q.hs_kwargs.get("branch", "coulomb"))
        )
        if eff_branch == "coulomb" and q.graph.number_of_nodes() == 0:
            if int(getattr(q, "free_twisted_hypers", 0)) > 0:
                from .hilbert_series.utils.utils import (
                    free_hypers_hilbert_series,
                )

                res: Any = free_hypers_hilbert_series(
                    int(q.free_twisted_hypers),
                    order=eff_order,
                    quotient=q.free_twisted_hypers_quotient,
                    double_charge=bool(
                        kwargs.get(
                            "double_charge",
                            q.hs_kwargs.get("double_charge", False),
                        )
                    ),
                    refined=bool(
                        kwargs.get("refined", q.hs_kwargs.get("refined", False))
                    ),
                    grading_var=kwargs.get("grading_var", "t"),
                    branch="coulomb",
                )
            else:
                from .hilbert_series.result import SeriesResult

                dc_0 = bool(
                    kwargs.get(
                        "double_charge",
                        q.hs_kwargs.get("double_charge", False),
                    )
                )
                ord_0 = (
                    (
                        int(round(2 * eff_order))
                        if abs(2 * eff_order - round(2 * eff_order)) < 1e-12
                        else 2 * eff_order
                    )
                    if dc_0
                    else eff_order
                )
                t_sym = sp.Symbol("t", positive=True)
                res = SeriesResult(
                    sp.Integer(1),
                    grading_var=kwargs.get("grading_var", t_sym),
                    order=ord_0,
                    branch="coulomb",
                    double_charge=dc_0,
                )
        else:
            res = q.hilbert_series(order=eff_order, branch=eff_branch, **kwargs)
        if update:
            if isinstance(res, dict):
                if "coulomb" in res:
                    self.coulomb_hs = res["coulomb"]
                    self.hilbert_series = res["coulomb"]
                if "higgs" in res:
                    self.higgs_hs = res["higgs"]
            else:
                self.hilbert_series = res
                if eff_branch == "higgs":
                    self.higgs_hs = res
                elif eff_branch.startswith("wreathed") or kwargs.get(
                    "wreathed", q.hs_kwargs.get("wreathed", False)
                ):
                    self.wreathed_hs = res
                else:
                    self._coulomb_hs = res
        return res

    def plot(self, **kwargs: Any) -> Any:
        """Plot the quiver diagram for this record.

        Args:
            **kwargs (Any): Keyword arguments forwarded to `self.quiver.plot`.

        Returns:
            Any: Matplotlib figure or axes returned by `Quiver.plot`.
        """
        return self.quiver.plot(**kwargs)

    def to_dict(
        self,
        *,
        compact: bool = True,
        include_metadata: bool = True,
    ) -> dict[str, Any]:
        """Serialize this `QuiverRecord` to a clean JSON-compatible dictionary.

        Args:
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.
            include_metadata (bool, optional): Whether to include extra fields
                from `self.metadata`. Defaults to `True`.

        Returns:
            dict[str, Any]: Clean dictionary representation of the record.
        """
        if self._quiver_obj is not None:
            q_dict = self._quiver_obj.to_dict(compact=compact)
        elif self._quiver_dict is not None:
            if compact:
                q_dict = dict(self._quiver_dict)
            else:
                q_dict = self.quiver.to_dict(compact=False)
        else:
            q_dict = {"nodes": [], "edges": []}

        label_str = self.label or self._format_quiver_label(self.quiver)
        out: dict[str, Any] = {
            "id": self.id,
            "label": label_str,
            "quiver": q_dict,
        }

        coeffs = self.coefficients
        eff_branch_out = (
            "wreathed_coulomb"
            if self._primary_branch == "wreathed"
            and (
                self._hs_obj is None
                or not str(self._hs_obj.branch or "").startswith("wreathed")
            )
            else (
                self._hs_obj.branch
                if self._hs_obj is not None and self._hs_obj.branch
                else (
                    self._hs_dict.get("branch", self._primary_branch)
                    if self._hs_dict is not None
                    else self._primary_branch
                )
            )
        )
        if (
            coeffs
            and (self._hs_obj is None or not self._hs_obj.fugacities)
            and (
                self._hs_obj is None
                or not getattr(self._hs_obj, "double_charge", False)
            )
            and (
                self._hs_obj is None
                or (
                    self._hs_obj.decompositions is None
                    and self._hs_obj.algebra is None
                    and not getattr(self._hs_obj, "slansky", False)
                )
            )
            and (
                self._hs_dict is None
                or (
                    "decompositions" not in self._hs_dict
                    and "algebra" not in self._hs_dict
                    and "srepr" not in self._hs_dict
                    and not self._hs_dict.get("slansky", False)
                    and not self._hs_dict.get("double_charge", False)
                )
            )
        ):
            out["hilbert_series"] = {
                "branch": eff_branch_out,
                "order": self.order,
                "coefficients": coeffs,
            }
        elif self._hs_obj is not None:
            out["hilbert_series"] = _encode_mqtools_value(
                self._hs_obj, compact=compact
            )
        elif self._hs_dict is not None:
            out["hilbert_series"] = dict(self._hs_dict)

        if self._coulomb_hs is not None:
            out["coulomb_hs"] = _encode_mqtools_value(
                self._coulomb_hs, compact=compact
            )
        if self._higgs_hs is not None:
            out["higgs_hs"] = _encode_mqtools_value(
                self._higgs_hs, compact=compact
            )
        if self._wreathed_hs is not None:
            out["wreathed_hs"] = _encode_mqtools_value(
                self._wreathed_hs, compact=compact
            )
        if self._hs_refined is not None:
            out["hs_refined"] = _encode_mqtools_value(
                self._hs_refined, compact=compact
            )
        if self._pl is not None:
            out["pl"] = _encode_mqtools_value(self._pl, compact=compact)
        if self._pl_refined is not None:
            out["pl_refined"] = _encode_mqtools_value(
                self._pl_refined, compact=compact
            )
        if self._hwg is not None:
            out["hwg"] = _encode_mqtools_value(self._hwg, compact=compact)
        if self._pl_hwg is not None:
            out["pl_hwg"] = _encode_mqtools_value(self._pl_hwg, compact=compact)
        if self.hasse_diagram is not None:
            out["hasse_diagram"] = _encode_mqtools_value(
                self.hasse_diagram, compact=compact
            )
        if self.algebra:
            out["algebra"] = self.algebra
        if self.manifest_algebra:
            out["manifest_algebra"] = self.manifest_algebra

        if self.paper:
            out["paper"] = dict(self.paper)
        if self.parameters:
            out["parameters"] = dict(self.parameters)
        if self.category:
            out["category"] = self.category
        if (
            (self.status and self.status != "OK")
            or "status" in self.metadata
            or self.elapsed_seconds is not None
        ):
            out["status"] = self.status
        if self.elapsed_seconds is not None:
            out["elapsed_seconds"] = self.elapsed_seconds
        if self.notes:
            out["notes"] = list(self.notes)
        if include_metadata and self.metadata:
            for k, v in self.metadata.items():
                if k not in out:
                    out[k] = _encode_mqtools_value(v, compact=compact)
        return out

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        keep_benchmark_info: bool = False,
    ) -> QuiverRecord:
        """Reconstruct a `QuiverRecord` from a serialized dictionary.

        Supports the v2 `QuiverRecord` schema, legacy
        `mqtools_quiver_database_v1` dictionaries, `generate_quiver_db.py`
        entries (`ranks`, `adjacency_matrix`, `HS_coulomb`, `HS_higgs`), and
        `generate_{A,B,C,D}_star_wreathed_db.py` entries (`partitions`,
        `wreathing_group`, `hs`, `pl`, `hs_refined`, `hwg`).

        Args:
            data (Mapping[str, Any]): Serialized record dictionary.
            keep_benchmark_info (bool, optional): Whether to retain legacy
                benchmark comparison fields in `record.metadata`. Defaults to
                `False`.

        Returns:
            QuiverRecord: Reconstructed record instance.
        """
        from .core import QuiverNode
        from .quiver import Quiver

        # 1. Detect `generate_quiver_db.py` schema
        if (
            "adjacency_matrix" in data
            and "ranks" in data
            and "quiver" not in data
        ):
            ranks_raw = data["ranks"]
            nodes_list: list[Any] = []
            for item in ranks_raw:
                if (
                    isinstance(item, Sequence)
                    and not isinstance(item, (str, bytes))
                    and len(item) >= 2
                ):
                    nodes_list.append(
                        QuiverNode(rank=int(item[0]), is_flavor=bool(item[1]))
                    )
                else:
                    nodes_list.append(int(item))
            q_obj = Quiver.from_adjacency(data["adjacency_matrix"], nodes_list)
            rec_id = str(data.get("id") or q_obj.get_wl_hash()[:12])
            meta_qdb: dict[str, Any] = {}
            for k_extra in ("classification", "dimCB", "dimHB"):
                if k_extra in data:
                    meta_qdb[k_extra] = data[k_extra]
            for k_hb_alg in ("algebra_higgs", "manifest_algebra_higgs"):
                if data.get(k_hb_alg) not in (None, ""):
                    meta_qdb[k_hb_alg] = str(data[k_hb_alg])
            if data.get("PL_higgs") not in (None, "", []):
                meta_qdb["pl_higgs"] = _coerce_series_field(
                    data["PL_higgs"], default_branch="higgs"
                )
            for k_hb_series in (
                "hs_higgs_refined",
                "pl_higgs_refined",
                "hwg_higgs",
                "pl_hwg_higgs",
            ):
                if data.get(k_hb_series) not in (None, ""):
                    meta_qdb[k_hb_series] = _coerce_series_field(
                        data[k_hb_series],
                        default_branch="higgs",
                        double_charge=True,
                    )
            return cls(
                id=rec_id,
                quiver=q_obj,
                hilbert_series=data.get("HS_coulomb"),
                coulomb_hs=data.get("HS_coulomb"),
                higgs_hs=data.get("HS_higgs"),
                hs_refined=_coerce_series_field(
                    data.get("hs_refined"),
                    default_branch="coulomb",
                    double_charge=True,
                ),
                pl=data.get("PL_coulomb"),
                pl_refined=_coerce_series_field(
                    data.get("pl_refined"),
                    default_branch="coulomb",
                    double_charge=True,
                ),
                hwg=_coerce_series_field(
                    data.get("hwg"),
                    default_branch="coulomb",
                    double_charge=True,
                ),
                pl_hwg=_coerce_series_field(
                    data.get("pl_hwg"),
                    default_branch="coulomb",
                    double_charge=True,
                ),
                algebra=data.get("algebra"),
                manifest_algebra=data.get("manifest_algebra"),
                category=str(data.get("classification") or ""),
                metadata=meta_qdb if meta_qdb else None,
            )

        # 2. Detect star-partition (`generate_*_star*_db.py`) schema
        if "partitions" in data and "quiver" not in data:
            parts = data["partitions"]
            q_star = _reconstruct_star_quiver_from_partitions(
                parts,
                dim_cb=data.get("dim_CB", data.get("dim_cb")),
                dim_hb=data.get("dim_HB", data.get("dim_hb")),
                central_node_type=data.get("central_node_type"),
            )
            if "wreathing_group" in data:
                w_group = data["wreathing_group"]
                q_star.hs_kwargs = {
                    "branch": "wreathed_coulomb",
                    "wreathed": True,
                    "group": _json_safe_hs_value(w_group),
                    "double_charge": True,
                }
                rec_id = str(
                    data.get("id")
                    or (
                        f"star_{parts}_order_"
                        f"{data.get('wreathing_group_order', 1)}"
                    )
                )
                meta_star: dict[str, Any] = {
                    "partitions": parts,
                    "wreathing_group_order": data.get(
                        "wreathing_group_order", 1
                    ),
                    "wreathing_group": w_group,
                }
                for k_dim in ("dim_CB", "dim_HB"):
                    if k_dim in data:
                        meta_star[k_dim] = data[k_dim]
                return cls(
                    id=rec_id,
                    quiver=q_star,
                    hilbert_series=_coerce_series_field(
                        data.get("hs"),
                        default_branch="wreathed_coulomb",
                        double_charge=True,
                    ),
                    wreathed_hs=_coerce_series_field(
                        data.get("hs"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    hs_refined=_coerce_series_field(
                        data.get("hs_refined"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    pl=_coerce_series_field(
                        data.get("pl"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    pl_refined=_coerce_series_field(
                        data.get("pl_refined"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    hwg=_coerce_series_field(
                        data.get("hwg"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    pl_hwg=_coerce_series_field(
                        data.get("pl_hwg"),
                        default_branch="coulomb",
                        double_charge=True,
                    ),
                    algebra=data.get("algebra"),
                    manifest_algebra=data.get("manifest_algebra"),
                    metadata=meta_star,
                )

            raw_star_kw = data.get("hs_kwargs")
            if isinstance(raw_star_kw, Mapping):
                q_star.hs_kwargs = _restore_hs_kwargs(
                    _clean_hs_kwargs(raw_star_kw)
                )
            dc_star = bool(
                data.get(
                    "double_charge",
                    q_star.hs_kwargs.get("double_charge", False),
                )
            )
            rec_id_unw = str(data.get("id") or f"star_{parts}")
            meta_unw: dict[str, Any] = {"partitions": parts}
            for k_dim in ("dim_CB", "dim_HB", "dim_cb", "dim_hb"):
                if k_dim in data:
                    meta_unw[k_dim] = data[k_dim]
            hs_star_raw = (
                data.get("hilbert_series")
                if "hilbert_series" in data
                else (
                    data.get("hs") if "hs" in data else data.get("coulomb_hs")
                )
            )
            return cls(
                id=rec_id_unw,
                quiver=q_star,
                label=str(data.get("label") or ""),
                order=data.get("order"),
                hilbert_series=_coerce_series_field(
                    hs_star_raw,
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                coulomb_hs=_coerce_series_field(
                    data.get("coulomb_hs", hs_star_raw),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                higgs_hs=_coerce_series_field(
                    data.get("higgs_hs"),
                    default_branch="higgs",
                    double_charge=dc_star,
                ),
                hs_refined=_coerce_series_field(
                    data.get("hs_refined"),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                pl=_coerce_series_field(
                    data.get("pl"),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                pl_refined=_coerce_series_field(
                    data.get("pl_refined"),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                hwg=_coerce_series_field(
                    data.get("hwg"),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                pl_hwg=_coerce_series_field(
                    data.get("pl_hwg"),
                    default_branch="coulomb",
                    double_charge=dc_star,
                ),
                algebra=data.get("algebra"),
                manifest_algebra=data.get("manifest_algebra"),
                metadata=meta_unw,
            )

        rec_id = str(data.get("id") or data.get("case_id") or "")
        q_raw = data.get("quiver") or {}
        is_legacy_entry = "case_id" in data or "database_category" in data
        raw_label = str(
            data.get("label")
            or (q_raw.get("summary") if isinstance(q_raw, Mapping) else "")
            or ""
        )
        if is_legacy_entry and (
            "label" not in data
            or len(raw_label) > 60
            or raw_label == rec_id
            or raw_label == rec_id.replace("__", " \u00b7 ").replace("_", "=")
        ):
            label = ""
        else:
            label = raw_label

        hs_raw = (
            data.get("hilbert_series")
            if "hilbert_series" in data
            else (
                data.get("hs")
                if "hs" in data
                else (
                    data.get("coulomb_hs")
                    if "coulomb_hs" in data
                    else data.get("hs_unrefined")
                )
            )
        )
        hs_kwargs_in = dict(data.get("hs_kwargs") or {})
        if "wreathing_group" in data and "group" not in hs_kwargs_in:
            hs_kwargs_in["group"] = data["wreathing_group"]
        order = data.get("order")
        if order is None and isinstance(hs_raw, Mapping):
            order = hs_raw.get("order")

        elapsed_s = data.get("elapsed_seconds")
        if elapsed_s is None and isinstance(hs_raw, Mapping):
            if hs_raw.get("elapsed_seconds") is not None:
                elapsed_s = hs_raw["elapsed_seconds"]
            elif hs_raw.get("elapsed_ms") is not None:
                elapsed_s = round(float(hs_raw["elapsed_ms"]) / 1000.0, 4)
        if elapsed_s is None and data.get("elapsed_ms") is not None:
            elapsed_s = round(float(data["elapsed_ms"]) / 1000.0, 4)

        raw_status = str(
            data.get("status")
            or (hs_raw.get("status") if isinstance(hs_raw, Mapping) else None)
            or "OK"
        )
        if not keep_benchmark_info:
            if raw_status in (
                "MATCH_FULL",
                "MATCH_PARTIAL_TIMEOUT",
                "MATCH_PARTIAL_LOW_ORDER",
            ):
                status = "OK"
            elif raw_status == "STAGE1_TIMEOUT":
                status = "TIMEOUT"
            elif raw_status == "STAGE1_CRASH":
                status = "ERROR"
            else:
                status = raw_status
        else:
            status = raw_status

        paper_raw = data.get("paper")
        paper_dict: dict[str, Any] = (
            dict(paper_raw) if isinstance(paper_raw, Mapping) else {}
        )
        src_loc = data.get("source_location")
        if src_loc and "location" not in paper_dict:
            paper_dict["location"] = src_loc
        arxiv = data.get("arxiv")
        parameters = data.get("parameters")
        category = str(
            data.get("category") or data.get("database_category") or ""
        )

        notes_list_rec: list[str] = []
        if isinstance(data.get("notes"), Sequence) and not isinstance(
            data.get("notes"), (str, bytes)
        ):
            notes_list_rec.extend(str(x) for x in data["notes"])
        if (
            not notes_list_rec
            and isinstance(q_raw, Mapping)
            and isinstance(q_raw.get("notes"), Sequence)
            and not isinstance(q_raw.get("notes"), (str, bytes))
        ):
            notes_list_rec.extend(str(x) for x in q_raw["notes"])

        handled_keys = {
            "__mqtools_type__",
            "id",
            "case_id",
            "label",
            "quiver",
            "hilbert_series",
            "hs",
            "coulomb_hs",
            "higgs_hs",
            "wreathed_hs",
            "hs_refined",
            "pl",
            "pl_refined",
            "hwg",
            "pl_hwg",
            "hasse_diagram",
            "algebra",
            "manifest_algebra",
            "hs_kwargs",
            "order",
            "paper",
            "arxiv",
            "parameters",
            "category",
            "database_category",
            "status",
            "elapsed_seconds",
            "notes",
        }
        extra_meta: dict[str, Any] = {}
        if isinstance(data.get("metadata"), Mapping):
            for mk, mv in data["metadata"].items():
                extra_meta[mk] = _decode_mqtools_value(
                    mv, keep_benchmark_info=keep_benchmark_info
                )
        for k, v in data.items():
            if k in handled_keys or k == "metadata":
                continue
            if not keep_benchmark_info and k in _BENCHMARK_CLUTTER_KEYS:
                continue
            extra_meta[k] = _decode_mqtools_value(
                v, keep_benchmark_info=keep_benchmark_info
            )

        if keep_benchmark_info and isinstance(hs_raw, Mapping):
            for b_key in (
                "matches_database_v1",
                "mismatch_detail",
                "literature_coefficients",
            ):
                if b_key in hs_raw and b_key not in extra_meta:
                    extra_meta[b_key] = hs_raw[b_key]

        hs_clean: Any = hs_raw
        if isinstance(hs_raw, Mapping):
            if (
                "coefficients" in hs_raw
                and "expr" not in hs_raw
                and "srepr" not in hs_raw
                and "decompositions" not in hs_raw
                and "algebra" not in hs_raw
                and not hs_raw.get("slansky", False)
                and not hs_raw.get("double_charge", False)
            ):
                hs_clean = {
                    "branch": hs_raw.get("branch", "coulomb"),
                    "order": (
                        hs_raw.get("order")
                        if hs_raw.get("order") is not None
                        else order
                    ),
                    "coefficients": [int(x) for x in hs_raw["coefficients"]],
                }
            else:
                hs_clean = dict(hs_raw)

        return cls(
            id=rec_id,
            quiver=q_raw,
            hilbert_series=hs_clean,
            label=label,
            order=order,
            hs_kwargs=hs_kwargs_in if hs_kwargs_in else None,
            coulomb_hs=data.get("coulomb_hs"),
            higgs_hs=data.get("higgs_hs"),
            wreathed_hs=data.get("wreathed_hs"),
            hs_refined=data.get("hs_refined"),
            pl=data.get("pl") if "pl" in data else data.get("pl_unrefined"),
            pl_refined=data.get("pl_refined"),
            hwg=data.get("hwg"),
            pl_hwg=data.get("pl_hwg"),
            hasse_diagram=data.get("hasse_diagram"),
            algebra=data.get("algebra"),
            manifest_algebra=data.get("manifest_algebra"),
            paper=paper_dict if paper_dict else None,
            arxiv=str(arxiv) if arxiv else None,
            parameters=(
                parameters if isinstance(parameters, Mapping) else None
            ),
            category=category,
            status=status,
            elapsed_seconds=elapsed_s,
            notes=notes_list_rec if notes_list_rec else None,
            metadata=extra_meta if extra_meta else None,
        )

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save this `QuiverRecord` to disk.

        Args:
            path (str | Path): Destination file path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, `"pkl"`). Defaults to `None`.
            **kwargs (Any): Additional keyword arguments passed to `save`.

        Returns:
            Path: Resolved output file path.
        """
        return save(self, path, format=format, **kwargs)

    def __getitem__(self, key: str) -> Any:
        """Return record attribute or metadata field `key`.

        Args:
            key (str): Attribute or metadata key.

        Returns:
            Any: Corresponding field value.

        Raises:
            KeyError: If `key` is not present.
        """
        if key in ("id", "case_id"):
            return self.id
        if key == "label":
            return self.label
        if key == "quiver":
            return self.quiver
        if key in ("hilbert_series", "hs"):
            return self.hilbert_series
        if key == "coulomb_hs":
            return self.coulomb_hs
        if key == "higgs_hs":
            return self.higgs_hs
        if key == "wreathed_hs":
            return self.wreathed_hs
        if key == "hs_refined":
            return self.hs_refined
        if key == "pl":
            return self.pl
        if key == "pl_refined":
            return self.pl_refined
        if key == "hwg":
            return self.hwg
        if key == "pl_hwg":
            return self.pl_hwg
        if key == "hasse_diagram":
            return self.hasse_diagram
        if key == "algebra":
            return self.algebra
        if key == "manifest_algebra":
            return self.manifest_algebra
        if key == "coefficients":
            return self.coefficients
        if key == "order":
            return self.order
        if key in ("hs_kwargs", "coulomb_hs_kwargs"):
            return self.hs_kwargs
        if key == "paper":
            return self.paper
        if key == "arxiv":
            return self.arxiv
        if key == "parameters":
            return self.parameters
        if key in ("category", "database_category"):
            return self.category
        if key == "status":
            return self.status
        if key == "elapsed_seconds":
            return self.elapsed_seconds
        if key == "notes":
            return self.notes
        if key in self.metadata:
            return self.metadata[key]
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        """Return record attribute or metadata entry `key` if present.

        Args:
            key (str): Attribute or metadata key.
            default (Any, optional): Fallback value if `key` is absent.
                Defaults to `None`.

        Returns:
            Any: Attribute/metadata value or `default`.
        """
        try:
            return self[key]
        except KeyError:
            # Key absent from record attributes and metadata; return caller
            # default.
            return default

    def __contains__(self, key: object) -> bool:
        """Return whether `key` is an attribute or metadata key of this record.

        Args:
            key (object): Candidate key object.

        Returns:
            bool: `True` if `key` resolves on this record.
        """
        if not isinstance(key, str):
            return False
        try:
            _ = self[key]
            return True
        except KeyError:
            # Missing key signals non-membership in Mapping-like __contains__.
            return False

    def keys(self) -> list[str]:
        """Return the keys present in `self.to_dict()`.

        Returns:
            list[str]: List of serialized record keys.
        """
        return list(self.to_dict().keys())

    def items(self) -> list[tuple[str, Any]]:
        """Return `(key, value)` pairs from `self.to_dict()`.

        Returns:
            list[tuple[str, Any]]: Serialized key-value pairs.
        """
        return list(self.to_dict().items())

    def copy(self) -> QuiverRecord:
        """Create an independent clone of this `QuiverRecord`.

        Copies mutable metadata containers and any hydrated `Quiver` instance
        so mutating the returned record never modifies `self`.

        Returns:
            QuiverRecord: Cloned `QuiverRecord` instance.
        """
        cloned = copy.copy(self)
        cloned.paper = dict(self.paper)
        cloned.parameters = dict(self.parameters)
        cloned.notes = list(self.notes)
        cloned.metadata = copy.deepcopy(self.metadata)
        cloned._quiver_obj = (
            self._quiver_obj.copy() if self._quiver_obj is not None else None
        )
        cloned._quiver_dict = copy.deepcopy(self._quiver_dict)
        cloned._hs_dict = copy.deepcopy(self._hs_dict)
        cloned._coeffs = (
            list(self._coeffs) if self._coeffs is not None else None
        )
        return cloned

    def __repr__(self) -> str:
        """Return a concise developer representation of the `QuiverRecord`.

        Returns:
            str: Formatted summary string.
        """
        lbl = self.label or self._format_quiver_label(self.quiver)
        return (
            f"QuiverRecord(id={self.id!r}, label={lbl!r}, "
            f"order={self.order!r}, status={self.status!r})"
        )


class QuiverDatabase:
    """Indexed collection of `QuiverRecord` entries with multi-format I/O.

    Acts as both an ordered sequence (supporting integer and slice indexing)
    and a mapping keyed by string record `id` (or `case_id`). Supports
    filtering, deduplication by quiver topology and `hs_kwargs`, and direct
    conversion between `.mqdb`, `.json`, `.csv`, `.pkl`, and
    `pandas.DataFrame`.

    Attributes:
        records (list[QuiverRecord]): Ordered list of `QuiverRecord` entries.
        metadata (dict[str, Any]): Database-level provenance and summary
            metadata.
    """

    def __init__(
        self,
        records: (
            Iterable[QuiverRecord | Mapping[str, Any] | Quiver] | None
        ) = None,
        metadata: Mapping[str, Any] | None = None,
        *,
        keep_benchmark_info: bool = False,
    ) -> None:
        """Initialize a `QuiverDatabase`.

        Args:
            records (Iterable[QuiverRecord | Mapping | Quiver] | None):
                Initial sequence of `QuiverRecord` objects, raw dictionaries,
                or `Quiver` instances. Defaults to `None`.
            metadata (Mapping[str, Any] | None, optional): Database-level
                metadata dictionary. Defaults to `None`.
            keep_benchmark_info (bool, optional): Whether to preserve legacy
                benchmark comparison fields when converting dictionary records.
                Defaults to `False`.

        Raises:
            TypeError: If an element of `records` is not a `QuiverRecord`,
                `Quiver`, or `Mapping`.
        """
        from .quiver import Quiver

        self.records: list[QuiverRecord] = []
        self._id_index: dict[str, int] = {}
        self.metadata: dict[str, Any] = dict(metadata) if metadata else {}

        if records is not None:
            for idx, item in enumerate(records):
                if isinstance(item, QuiverRecord):
                    rec = item if item.id else item.copy()
                elif isinstance(item, Quiver):
                    rec = QuiverRecord(id=f"quiver_{idx}", quiver=item)
                elif isinstance(item, Mapping):
                    rec = QuiverRecord.from_dict(
                        item, keep_benchmark_info=keep_benchmark_info
                    )
                else:
                    raise TypeError(
                        f"Unsupported record type {type(item).__name__} in "
                        "QuiverDatabase."
                    )
                if not rec.id:
                    rec.id = f"record_{idx}"
                self._append_record(rec)

    def _append_record(self, rec: QuiverRecord) -> None:
        """Append `rec` to `self.records` and update `self._id_index`.

        When `rec.id` duplicates an existing record ID, emits an
        `MqtoolsWarning` and replaces the previous entry in-place so string
        lookup and `self.records` remain consistent without shadowed entries.

        Args:
            rec (QuiverRecord): Record to append or update.
        """
        if rec.id and rec.id in self._id_index:
            old_idx = self._id_index[rec.id]
            _emit_user_warning(
                f"Duplicate record id {rec.id!r} in QuiverDatabase; "
                f"replacing previous entry at index {old_idx}.",
                stacklevel=3,
            )
            self.records[old_idx] = rec
            return
        idx = len(self.records)
        self.records.append(rec)
        if rec.id:
            self._id_index[rec.id] = idx

    def _rebuild_index(self) -> None:
        """Rebuild the internal `_id_index` lookup mapping from `records`."""
        self._id_index = {}
        for idx, rec in enumerate(self.records):
            if rec.id and rec.id not in self._id_index:
                self._id_index[rec.id] = idx

    def __len__(self) -> int:
        """Return the number of `QuiverRecord` entries in the database.

        Returns:
            int: Total record count.
        """
        return len(self.records)

    def __iter__(self) -> Iterator[QuiverRecord]:
        """Iterate over the `QuiverRecord` entries in insertion order.

        Returns:
            Iterator[QuiverRecord]: Record iterator.
        """
        return iter(self.records)

    def __contains__(self, item: object) -> bool:
        """Return whether a record `id` string or `QuiverRecord` is present.

        Args:
            item (object): Record `id` string or `QuiverRecord` instance.

        Returns:
            bool: `True` if `item` belongs to the database.
        """
        if isinstance(item, str):
            return item in self._id_index
        if isinstance(item, QuiverRecord):
            return item in self.records
        return False

    def __getitem__(
        self, key: int | slice | str
    ) -> QuiverRecord | QuiverDatabase:
        """Look up a `QuiverRecord` by integer index/ID or slice a sub-database.

        Args:
            key (int | slice | str): Integer position, slice object, or string
                record `id`.

        Returns:
            QuiverRecord | QuiverDatabase: Single `QuiverRecord` for `int`/`str`
            keys, or a sliced `QuiverDatabase` for `slice` keys.

        Raises:
            KeyError: If a string `key` is not found.
            TypeError: If `key` is not an `int`, `slice`, or `str`.
        """
        if isinstance(key, int):
            return self.records[key]
        if isinstance(key, slice):
            return QuiverDatabase(
                self.records[key], metadata=dict(self.metadata)
            )
        if isinstance(key, str):
            if key in self._id_index:
                return self.records[self._id_index[key]]
            raise KeyError(f"No QuiverRecord with id={key!r} in database.")
        raise TypeError(
            f"QuiverDatabase indices must be int, slice, or str, not "
            f"{type(key).__name__}."
        )

    def get(self, record_id: str, default: Any = None) -> QuiverRecord | Any:
        """Look up a `QuiverRecord` by string `id` / `case_id`.

        Args:
            record_id (str): Record identifier string.
            default (Any, optional): Fallback value if `record_id` is not
                found. Defaults to `None`.

        Returns:
            QuiverRecord | Any: Matching `QuiverRecord` or `default`.
        """
        idx = self._id_index.get(record_id)
        return self.records[idx] if idx is not None else default

    def ids(self) -> list[str]:
        """Return the ordered list of record identifiers in the database.

        Returns:
            list[str]: Record `id` strings.
        """
        return [r.id for r in self.records]

    def quivers(self) -> list[Quiver]:
        """Return the list of hydrated `Quiver` objects for all records.

        Returns:
            list[Quiver]: Hydrated `mqtools.Quiver` instances.
        """
        return [r.quiver for r in self.records]

    def hilbert_series(self) -> list[SeriesResult | None]:
        """Return the list of hydrated `SeriesResult` objects for all records.

        Returns:
            list[SeriesResult | None]: Hydrated `SeriesResult` instances.
        """
        return [r.hilbert_series for r in self.records]

    def add(
        self,
        quiver_or_record: QuiverRecord | Quiver | Mapping[str, Any],
        *,
        id: str | None = None,
        hilbert_series: (
            SeriesResult | Mapping[str, Any] | Sequence[int] | None
        ) = None,
        label: str = "",
        order: int | float | None = None,
        hs_kwargs: Mapping[str, Any] | None = None,
        coulomb_hs: Any = None,
        higgs_hs: Any = None,
        wreathed_hs: Any = None,
        hs_refined: Any = None,
        pl: Any = None,
        pl_refined: Any = None,
        hwg: Any = None,
        pl_hwg: Any = None,
        hasse_diagram: Any = None,
        algebra: str | None = None,
        manifest_algebra: str | None = None,
        paper: Mapping[str, Any] | None = None,
        arxiv: str | None = None,
        parameters: Mapping[str, Any] | None = None,
        category: str = "",
        status: str | None = None,
        elapsed_seconds: float | None = None,
        notes: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        **extra_fields: Any,
    ) -> QuiverRecord:
        """Append a `QuiverRecord`, `Quiver`, or dictionary to the database.

        Args:
            quiver_or_record (QuiverRecord | Quiver | Mapping[str, Any]):
                Record instance, `Quiver` object, or serialized dictionary.
            id (str | None, optional): Record identifier override. Defaults to
                `None`.
            hilbert_series (SeriesResult | Mapping | Sequence[int] | None):
                Associated Hilbert series result or coefficient list. Defaults
                to `None`.
            label (str, optional): Human-readable quiver label. Defaults to
                `""`.
            order (int | float | None, optional): Truncation order in `t`.
                Defaults to `None`.
            hs_kwargs (Mapping[str, Any] | None, optional): Universal Hilbert
                series keyword arguments bound to the quiver. Defaults to
                `None`.
            coulomb_hs (Any, optional): Coulomb-branch Hilbert series. Defaults
                to `None`.
            higgs_hs (Any, optional): Higgs-branch Hilbert series. Defaults to
                `None`.
            wreathed_hs (Any, optional): Wreathed Hilbert series. Defaults to
                `None`.
            hs_refined (Any, optional): Refined Hilbert series. Defaults to
                `None`.
            pl (Any, optional): Plethystic logarithm series. Defaults to
                `None`.
            pl_refined (Any, optional): Refined plethystic logarithm series.
                Defaults to `None`.
            hwg (Any, optional): Highest Weight Generating Function series.
                Defaults to `None`.
            pl_hwg (Any, optional): Plethystic logarithm of the HWG. Defaults
                to `None`.
            hasse_diagram (Any, optional): Precomputed `HasseDiagram`. Defaults
                to `None`.
            algebra (str | None, optional): Identified global symmetry algebra.
                Defaults to `None`.
            manifest_algebra (str | None, optional): Manifest global symmetry
                algebra. Defaults to `None`.
            paper (Mapping[str, Any] | None, optional): Source paper metadata.
                Defaults to `None`.
            arxiv (str | None, optional): Source arXiv identifier. Defaults to
                `None`.
            parameters (Mapping[str, Any] | None, optional): Parameter
                substitutions. Defaults to `None`.
            category (str, optional): Structural category tag. Defaults to `""`.
            status (str | None, optional): Status string override (`"OK"` by
                default when creating a record from a `Quiver`). Defaults to
                `None`.
            elapsed_seconds (float | None, optional): Evaluation time in
                seconds. Defaults to `None`.
            notes (Sequence[str] | None, optional): Notes strings. Defaults to
                `None`.
            metadata (Mapping[str, Any] | None, optional): Extra metadata
                fields. Defaults to `None`.
            **extra_fields (Any): Additional arbitrary fields stored in
                `rec.metadata`.

        Returns:
            QuiverRecord: The appended `QuiverRecord`.
        """
        is_record = isinstance(quiver_or_record, QuiverRecord)
        is_record_mapping = isinstance(quiver_or_record, Mapping) and (
            "quiver" in quiver_or_record
            or "id" in quiver_or_record
            or "case_id" in quiver_or_record
            or "adjacency_matrix" in quiver_or_record
            or "partitions" in quiver_or_record
        )
        if is_record or is_record_mapping:
            rec = (
                quiver_or_record.copy()
                if is_record
                else QuiverRecord.from_dict(quiver_or_record)
            )
            if id is not None:
                rec.id = str(id)
            if label:
                rec.label = str(label)
            if order is not None:
                rec.order = order
            if hs_kwargs is not None:
                cleaned_kw = _clean_hs_kwargs(hs_kwargs)
                if rec._quiver_obj is not None:
                    merged_kw = dict(rec._quiver_obj.hs_kwargs)
                    merged_kw.update(_restore_hs_kwargs(cleaned_kw))
                    rec._quiver_obj.hs_kwargs = merged_kw
                elif rec._quiver_dict is not None:
                    existing_kw = dict(rec._quiver_dict.get("hs_kwargs") or {})
                    existing_kw.update(cleaned_kw)
                    rec._quiver_dict["hs_kwargs"] = existing_kw
                else:
                    rec._quiver_dict = {
                        "nodes": [],
                        "edges": [],
                        "hs_kwargs": cleaned_kw,
                    }
            if hilbert_series is not None:
                rec.hilbert_series = hilbert_series
            if coulomb_hs is not None:
                rec.coulomb_hs = coulomb_hs
            if higgs_hs is not None:
                rec.higgs_hs = higgs_hs
            if wreathed_hs is not None:
                rec.wreathed_hs = wreathed_hs
            if hs_refined is not None:
                rec.hs_refined = hs_refined
            if pl is not None:
                rec.pl = pl
            if pl_refined is not None:
                rec.pl_refined = pl_refined
            if hwg is not None:
                rec.hwg = hwg
            if pl_hwg is not None:
                rec.pl_hwg = pl_hwg
            if hasse_diagram is not None:
                rec.hasse_diagram = (
                    _decode_mqtools_value(hasse_diagram)
                    if isinstance(hasse_diagram, Mapping)
                    else hasse_diagram
                )
            if algebra is not None:
                rec.algebra = str(algebra)
            if manifest_algebra is not None:
                rec.manifest_algebra = str(manifest_algebra)
            if paper is not None:
                rec.paper.update(dict(paper))
            if arxiv is not None:
                rec.paper["arxiv"] = str(arxiv)
            if parameters is not None:
                rec.parameters.update(dict(parameters))
            if category:
                rec.category = str(category)
            if status is not None:
                rec.status = str(status)
            if elapsed_seconds is not None:
                rec.elapsed_seconds = round(float(elapsed_seconds), 4)
            if notes is not None:
                rec.notes = [str(n) for n in notes]
            if metadata is not None:
                rec.metadata.update(dict(metadata))
            if extra_fields:
                rec.metadata.update(extra_fields)
        else:
            rec = QuiverRecord(
                id=id or f"record_{len(self.records)}",
                quiver=quiver_or_record,
                hilbert_series=hilbert_series,
                label=label,
                order=order,
                hs_kwargs=hs_kwargs,
                coulomb_hs=coulomb_hs,
                higgs_hs=higgs_hs,
                wreathed_hs=wreathed_hs,
                hs_refined=hs_refined,
                pl=pl,
                pl_refined=pl_refined,
                hwg=hwg,
                pl_hwg=pl_hwg,
                hasse_diagram=hasse_diagram,
                algebra=algebra,
                manifest_algebra=manifest_algebra,
                paper=paper,
                arxiv=arxiv,
                parameters=parameters,
                category=category,
                status=status if status is not None else "OK",
                elapsed_seconds=elapsed_seconds,
                notes=notes,
                metadata=metadata,
                **extra_fields,
            )
        if not rec.id:
            rec.id = f"record_{len(self.records)}"
        self._append_record(rec)
        return rec

    def filter(
        self,
        predicate: Callable[[QuiverRecord], bool] | None = None,
        *,
        arxiv: str | None = None,
        category: str | None = None,
        status: str | None = None,
        algebra: str | None = None,
        min_order: int | float | None = None,
        has_flavor: bool | None = None,
    ) -> QuiverDatabase:
        """Filter records by a callable predicate and/or metadata criteria.

        Args:
            predicate (Callable[[QuiverRecord], bool] | None, optional): Custom
                filter function taking a `QuiverRecord`. Defaults to `None`.
            arxiv (str | None, optional): Substring or exact match against
                `record.arxiv`. Defaults to `None`.
            category (str | None, optional): Exact match against
                `record.category`. Defaults to `None`.
            status (str | None, optional): Exact match against `record.status`.
                Defaults to `None`.
            algebra (str | None, optional): Require at least one node with
                gauge/flavor algebra `algebra` (e.g. `"SO"`, `"USp"`, `"U"`).
                Defaults to `None`.
            min_order (int | float | None, optional): Minimum truncation order
                `record.order >= min_order`. Defaults to `None`.
            has_flavor (bool | None, optional): If `True` (`False`), retain
                only quivers with (without) flavor nodes. Defaults to `None`.

        Returns:
            QuiverDatabase: Filtered `QuiverDatabase` view.
        """
        matched: list[QuiverRecord] = []
        for rec in self.records:
            if arxiv is not None and arxiv not in rec.arxiv:
                continue
            if category is not None and rec.category != category:
                continue
            if status is not None and rec.status != status:
                continue
            if min_order is not None and rec.order < min_order:
                continue
            if algebra is not None:
                q = rec.quiver
                algs = {
                    getattr(q.graph.nodes[u]["data"], "algebra", "U")
                    for u in q.graph.nodes()
                }
                if algebra not in algs:
                    continue
            if has_flavor is not None:
                q = rec.quiver
                flav = any(
                    getattr(q.graph.nodes[u]["data"], "is_flavor", False)
                    for u in q.graph.nodes()
                )
                if flav != has_flavor:
                    continue
            if predicate is not None and not predicate(rec):
                continue
            matched.append(rec)
        return QuiverDatabase(matched, metadata=dict(self.metadata))

    def unique(self, *, by: str = "quiver") -> QuiverDatabase:
        """Deduplicate records by quiver isomorphism or Hilbert series.

        When `by="quiver"`, records whose quivers are graph-isomorphic
        (including rebalancing flags and `free_hypers`) and share identical
        normalized `hs_kwargs` are collapsed to the highest-order
        representative. Whenever two or more records collapse into a single
        entry, `"occurrence_count"`, `"occurrence_ids"`, and `"occurrences"`
        (`[{"id": r.id, "arxiv": r.arxiv, "paper": ...}, ...]`) are recorded
        in `record.metadata`.

        Args:
            by (str, optional): Deduplication key (`"quiver"`,
                `"coefficients"`, or `"hs"`). Defaults to `"quiver"`.

        Returns:
            QuiverDatabase: Deduplicated `QuiverDatabase`.

        Raises:
            ValueError: If `by` is not `"quiver"`, `"coefficients"`, or `"hs"`.
        """
        from .analysis import are_isomorphic

        if by not in ("quiver", "coefficients", "hs"):
            raise ValueError(
                f"Unsupported deduplication key by={by!r}. "
                "Expected 'quiver', 'coefficients', or 'hs'."
            )

        ordered_groups: list[list[QuiverRecord]] = []
        if by == "quiver":
            wl_buckets: dict[tuple[str, str], list[list[QuiverRecord]]] = {}
            for rec in self.records:
                wl_hash = rec.quiver.get_wl_hash(
                    include_rebalancing=True, include_free_hypers=True
                )
                kw_key = json.dumps(
                    _clean_hs_kwargs(rec.hs_kwargs), sort_keys=True
                )
                buckets = wl_buckets.setdefault((wl_hash, kw_key), [])
                matched_bucket: list[QuiverRecord] | None = None
                for b_list in buckets:
                    if are_isomorphic(
                        rec.quiver,
                        b_list[0].quiver,
                        include_rebalancing=True,
                        include_free_hypers=True,
                    ):
                        matched_bucket = b_list
                        break
                if matched_bucket is not None:
                    matched_bucket.append(rec)
                else:
                    new_bucket = [rec]
                    buckets.append(new_bucket)
                    ordered_groups.append(new_bucket)
        else:
            coeff_groups: dict[str, list[QuiverRecord]] = {}
            for rec in self.records:
                key = json.dumps(rec.coefficients)
                if key not in coeff_groups:
                    new_grp = [rec]
                    coeff_groups[key] = new_grp
                    ordered_groups.append(new_grp)
                else:
                    coeff_groups[key].append(rec)

        deduped: list[QuiverRecord] = []
        for recs in ordered_groups:
            best = max(
                recs, key=lambda r: (float(r.order), len(r.coefficients))
            )
            rep_dict = best.to_dict(compact=True)
            if len(recs) > 1:
                rep_dict.setdefault("metadata", {})
                rep_dict["metadata"] = dict(best.metadata)
                rep_dict["metadata"]["occurrence_count"] = len(recs)
                rep_dict["metadata"]["occurrence_ids"] = [r.id for r in recs]
                rep_dict["metadata"]["occurrences"] = [
                    {
                        "id": r.id,
                        "arxiv": r.arxiv,
                        "paper": dict(r.paper) if r.paper else None,
                    }
                    for r in recs
                ]
            deduped.append(QuiverRecord.from_dict(rep_dict))

        meta = dict(self.metadata)
        meta["total_records"] = len(deduped)
        meta["deduplicated_by"] = by
        return QuiverDatabase(deduped, metadata=meta)

    def summary(self, max_rows: int = 25) -> str:
        """Format a concise ASCII summary table of the database.

        Args:
            max_rows (int, optional): Maximum number of records to display in
                the preview table. Defaults to `25`.

        Returns:
            str: Formatted summary table string.
        """
        lines = [
            f"QuiverDatabase ({len(self.records)} records)",
        ]
        if self.metadata:
            src = self.metadata.get("source_reference") or self.metadata.get(
                "source_database"
            )
            if src:
                lines.append(f"Source: {src}")
        lines.append("-" * 80)
        header = (
            f"{'#':>4}  {'ID':<32}  {'Label':<26}  {'Order':>5}  {'Status':<6}"
        )
        lines.append(header)
        lines.append("-" * 80)
        for idx, rec in enumerate(self.records[:max_rows]):
            cid = rec.id[:30] + ".." if len(rec.id) > 32 else rec.id
            lbl = rec.label or rec._format_quiver_label(rec.quiver)
            lbl_s = lbl[:24] + ".." if len(lbl) > 26 else lbl
            lines.append(
                f"{idx:>4}  {cid:<32}  {lbl_s:<26}  {str(rec.order):>5}  "
                f"{rec.status:<6}"
            )
        if len(self.records) > max_rows:
            lines.append(
                f"... ({len(self.records) - max_rows} more records omitted)"
            )
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        """Render an HTML summary table for Jupyter notebooks.

        Returns:
            str: HTML table representation of the database.
        """
        max_rows = 25
        rows_html: list[str] = []
        for idx, rec in enumerate(self.records[:max_rows]):
            lbl = rec.label or rec._format_quiver_label(rec.quiver)
            coeffs_preview = ", ".join(str(c) for c in rec.coefficients[:6])
            if len(rec.coefficients) > 6:
                coeffs_preview += ", ..."
            rows_html.append(
                "<tr>"
                f"<td>{idx}</td>"
                f"<td><code>{html.escape(rec.id)}</code></td>"
                f"<td><code>{html.escape(lbl)}</code></td>"
                f"<td>{html.escape(rec.arxiv)}</td>"
                f"<td>{html.escape(str(rec.order))}</td>"
                f"<td><code>[{html.escape(coeffs_preview)}]</code></td>"
                f"<td>{html.escape(rec.status)}</td>"
                "</tr>"
            )
        more = (
            f"<p><em>Showing {max_rows} of {len(self.records)} "
            "records.</em></p>"
            if len(self.records) > max_rows
            else ""
        )
        return (
            "<div>"
            f"<strong>QuiverDatabase</strong> ({len(self.records)} records)"
            "<table>"
            "<thead><tr>"
            "<th>#</th><th>ID</th><th>Quiver</th><th>arXiv</th>"
            "<th>Order</th><th>Coefficients</th><th>Status</th>"
            "</tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
            f"{more}"
            "</div>"
        )

    def _to_envelope(self, *, compact: bool = True) -> dict[str, Any]:
        """Build the top-level serialized dictionary envelope.

        Args:
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.

        Returns:
            dict[str, Any]: Top-level database envelope dictionary.
        """
        ver = _mqtools_version()
        meta = dict(self.metadata)
        meta.setdefault("schema", MQDB_SCHEMA)
        meta.setdefault("format_version", MQDB_FORMAT_VERSION)
        meta.setdefault("mqtools_version", ver)
        meta["total_records"] = len(self.records)
        if "generated_at_utc" not in meta:
            meta["generated_at_utc"] = _utc_now_iso()
        return {
            "__mqtools_type__": "QuiverDatabase",
            "schema": MQDB_SCHEMA,
            "format_version": MQDB_FORMAT_VERSION,
            "mqtools_version": ver,
            "metadata": meta,
            "records": [r.to_dict(compact=compact) for r in self.records],
        }

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation of the database.

        Args:
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.

        Returns:
            dict[str, Any]: Serialized database dictionary.
        """
        env = self._to_envelope(compact=compact)
        env.pop("__mqtools_type__", None)
        return env

    def to_records(self, *, compact: bool = True) -> list[dict[str, Any]]:
        """Return the list of serialized record dictionaries.

        Args:
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.

        Returns:
            list[dict[str, Any]]: List of record dictionaries.
        """
        return [r.to_dict(compact=compact) for r in self.records]

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        keep_benchmark_info: bool = False,
    ) -> QuiverDatabase:
        """Reconstruct a `QuiverDatabase` from a serialized dict or record list.

        Supports the v2 `mqtools_database` schema (`"records"`), the legacy
        `mqtools_quiver_database_v1` schema (`"quivers"` or `"cases"`),
        `DatabaseGraph` node-link dicts (`"nodes"` and `"links"`/`"edges"`),
        and flat lists of record dicts from `generate_quiver_db.py` or
        `generate_{A,B,C,D}_star_wreathed_db.py`.

        Args:
            data (Mapping[str, Any] | Sequence[Mapping[str, Any]]): Serialized
                database dictionary or sequence of record dictionaries.
            keep_benchmark_info (bool, optional): Whether to retain legacy
                benchmark comparison fields in each record's `metadata`.
                Defaults to `False`.

        Returns:
            QuiverDatabase: Hydrated `QuiverDatabase` instance.
        """
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            recs = [
                QuiverRecord.from_dict(
                    r, keep_benchmark_info=keep_benchmark_info
                )
                for r in data
                if isinstance(r, Mapping)
            ]
            return cls(recs)

        if (
            "nodes" in data
            and ("links" in data or "edges" in data)
            and "records" not in data
            and "quivers" not in data
        ):
            from .generation_worker import DatabaseGraph

            db_g = DatabaseGraph.from_dict(data)
            recs_g = [
                QuiverRecord(id=str(qid), quiver=q)
                for qid, q in db_g.quivers().items()
            ]
            return cls(recs_g, metadata={"source_type": "DatabaseGraph"})

        raw_meta = dict(data.get("metadata") or {})
        if not keep_benchmark_info:
            for k in (
                "supported_quivers",
                "unsupported_quivers",
                "matches_database_v1",
                "mismatches_database_v1",
            ):
                raw_meta.pop(k, None)

        if (
            "records" not in data
            and "quivers" not in data
            and "cases" not in data
            and data
            and all(
                isinstance(v, Mapping)
                and (
                    "quiver" in v
                    or "adjacency_matrix" in v
                    or "partitions" in v
                )
                for v in data.values()
            )
        ):
            recs_map = []
            for rec_id, rec_val in data.items():
                r_copy = dict(rec_val)
                r_copy.setdefault("id", str(rec_id))
                recs_map.append(
                    QuiverRecord.from_dict(
                        r_copy, keep_benchmark_info=keep_benchmark_info
                    )
                )
            return cls(recs_map)

        raw_records = (
            data.get("records")
            if "records" in data
            else (
                data.get("quivers")
                if "quivers" in data
                else data.get("cases", [])
            )
        )
        recs = [
            QuiverRecord.from_dict(r, keep_benchmark_info=keep_benchmark_info)
            for r in raw_records
        ]
        return cls(recs, metadata=raw_meta)

    @classmethod
    def load(
        cls,
        path: str | Path,
        format: str | None = None,
        *,
        keep_benchmark_info: bool = False,
    ) -> QuiverDatabase:
        """Load a `QuiverDatabase` from `.mqdb`, `.json`, `.csv`, or `.pkl`.

        Coerces single `QuiverRecord`, `Quiver`, `DatabaseGraph`, or flat
        record lists into a `QuiverDatabase`.

        Args:
            path (str | Path): Source file path on disk.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, `"csv"`, `"pkl"`). Defaults to `None`.
            keep_benchmark_info (bool, optional): Whether to preserve legacy
                benchmark comparison fields. Defaults to `False`.

        Returns:
            QuiverDatabase: Loaded `QuiverDatabase` instance.

        Raises:
            TypeError: If the loaded object cannot be coerced into a
                `QuiverDatabase`.
        """
        from .generation_worker import DatabaseGraph
        from .quiver import Quiver

        obj = load(path, format=format, keep_benchmark_info=keep_benchmark_info)
        if isinstance(obj, QuiverDatabase):
            return obj
        if isinstance(obj, QuiverRecord):
            return cls([obj])
        if isinstance(obj, Quiver):
            return cls([QuiverRecord(id="quiver_0", quiver=obj)])
        if isinstance(obj, DatabaseGraph):
            return cls(
                [
                    QuiverRecord(id=str(qid), quiver=q)
                    for qid, q in obj.quivers().items()
                ],
                metadata={"source_type": "DatabaseGraph"},
            )
        if hasattr(obj, "to_database") and callable(obj.to_database):
            db_coerced = obj.to_database()
            if isinstance(db_coerced, QuiverDatabase):
                return db_coerced
        cat_db = _catalog_to_database_for_csv(obj)
        if cat_db is not None:
            return cat_db
        if isinstance(obj, (Mapping, Sequence)) and not isinstance(
            obj, (str, bytes)
        ):
            return cls.from_dict(obj, keep_benchmark_info=keep_benchmark_info)
        raise TypeError(
            f"Loaded object of type {type(obj).__name__} cannot be converted "
            "to QuiverDatabase."
        )

    def save(
        self,
        path: str | Path,
        format: str | None = None,
        *,
        compact: bool = True,
        **kwargs: Any,
    ) -> Path:
        """Save the database to disk in `.mqdb`, `.json`, `.csv`, or `.pkl`.

        Args:
            path (str | Path): Destination file path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, `"csv"`, `"pkl"`). Inferred from `path` extension
                when `None`. Defaults to `None`.
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.
            **kwargs (Any): Additional format-specific keyword arguments.

        Returns:
            Path: Resolved output file path.
        """
        return save(self, path, format=format, compact=compact, **kwargs)

    def to_mqdb(self, path: str | Path, *, compact: bool = True) -> Path:
        """Write the database to a compressed `.mqdb` archive file.

        Args:
            path (str | Path): Destination `.mqdb` path.
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.

        Returns:
            Path: Resolved output file path.
        """
        return save(self, path, format="mqdb", compact=compact)

    def to_json(
        self,
        path: str | Path | None = None,
        *,
        compact: bool = True,
        indent: int | None = 2,
    ) -> str | Path:
        """Serialize the database to JSON, writing to `path` if provided.

        Args:
            path (str | Path | None, optional): Output JSON file path, or
                `None` to return the JSON string. Defaults to `None`.
            compact (bool, optional): Whether to serialize standard quiver
                nodes as concise label strings. Defaults to `True`.
            indent (int | None, optional): JSON indentation spaces. Defaults to
                `2`.

        Returns:
            str | Path: JSON string when `path is None`, otherwise the resolved
            output `Path`.
        """
        payload = self.to_dict(compact=compact)
        text = json.dumps(payload, indent=indent) + "\n"
        if path is None:
            return text
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.name.lower().endswith(".gz"):
            out_path.write_bytes(
                gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)
            )
        else:
            out_path.write_text(text, encoding="utf-8")
        return out_path

    def to_csv(self, path: str | Path | None = None) -> str | Path:
        """Export the database to a CSV table with lossless record payloads.

        Columns written: `id`, `label`, `arxiv`, `title`, `year`, `category`,
        `order`, `status`, `elapsed_seconds`, `graph_type`, `free_hypers`,
        `double_charge`, `nodes_json`, `edges_json`, `foldings_json`,
        `hs_kwargs_json`, `coefficients_json`, `parameters_json`, `paper_json`,
        `record_json`, `db_metadata_json`.

        Args:
            path (str | Path | None, optional): Output CSV file path, or `None`
                to return the CSV text string. Defaults to `None`.

        Returns:
            str | Path: CSV string when `path is None`, otherwise the resolved
            output `Path`.
        """
        fieldnames = [
            "id",
            "label",
            "arxiv",
            "title",
            "year",
            "category",
            "order",
            "status",
            "elapsed_seconds",
            "graph_type",
            "free_hypers",
            "free_twisted_hypers",
            "double_charge",
            "nodes_json",
            "edges_json",
            "foldings_json",
            "hs_kwargs_json",
            "coefficients_json",
            "parameters_json",
            "paper_json",
            "record_json",
            "db_metadata_json",
        ]
        buf = _io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=fieldnames)
        writer.writeheader()
        db_meta_json = (
            json.dumps(_encode_mqtools_value(self.metadata, compact=True))
            if self.metadata
            else ""
        )
        for idx, rec in enumerate(self.records):
            q_d = rec.to_dict(compact=True)["quiver"]
            hs_main = rec.hilbert_series
            dc_val = (
                bool(hs_main.double_charge)
                if hs_main is not None
                else bool(rec.hs_kwargs.get("double_charge", False))
            )
            writer.writerow(
                {
                    "id": rec.id,
                    "label": rec.label or rec._format_quiver_label(rec.quiver),
                    "arxiv": rec.arxiv,
                    "title": rec.paper.get("title", ""),
                    "year": rec.paper.get("year", ""),
                    "category": rec.category,
                    "order": rec.order,
                    "status": rec.status,
                    "elapsed_seconds": (
                        rec.elapsed_seconds
                        if rec.elapsed_seconds is not None
                        else ""
                    ),
                    "graph_type": q_d.get("graph_type", "A"),
                    "free_hypers": int(q_d.get("free_hypers", 0)),
                    "free_twisted_hypers": int(
                        q_d.get("free_twisted_hypers", 0)
                    ),
                    "double_charge": dc_val,
                    "nodes_json": json.dumps(q_d.get("nodes", [])),
                    "edges_json": json.dumps(q_d.get("edges", [])),
                    "foldings_json": json.dumps(q_d.get("foldings", [])),
                    "hs_kwargs_json": json.dumps(q_d.get("hs_kwargs", {})),
                    "coefficients_json": json.dumps(rec.coefficients),
                    "parameters_json": json.dumps(rec.parameters),
                    "paper_json": json.dumps(rec.paper),
                    "record_json": json.dumps(
                        _encode_mqtools_value(rec, compact=True)
                    ),
                    "db_metadata_json": db_meta_json if idx == 0 else "",
                }
            )
        csv_text = buf.getvalue()
        if path is None:
            return csv_text
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(csv_text, encoding="utf-8")
        return out_path

    def to_pickle(self, path: str | Path, *, compress: bool = False) -> Path:
        """Serialize the database to a Python pickle file.

        Args:
            path (str | Path): Destination `.pkl` or `.pkl.gz` file path.
            compress (bool, optional): Whether to apply gzip compression.
                Defaults to `False`.

        Returns:
            Path: Resolved output file path.
        """
        return to_pickle(self, path, compress=compress)

    def to_dataframe(self) -> Any:
        """Convert the database to a `pandas.DataFrame`.

        Returns:
            Any: `pandas.DataFrame` with one row per `QuiverRecord`, including
            live `quiver` and `hilbert_series` object columns alongside
            metadata and `coefficients`.

        Raises:
            ImportError: If `pandas` is not installed.
        """
        try:
            import pandas as pd
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "pandas is required for QuiverDatabase.to_dataframe(). "
                "Install it with 'pip install mqtools[dataframe]' or "
                "'pip install pandas'."
            ) from exc

        rows: list[dict[str, Any]] = []
        for rec in self.records:
            rows.append(
                {
                    "id": rec.id,
                    "label": rec.label or rec._format_quiver_label(rec.quiver),
                    "arxiv": rec.arxiv,
                    "title": rec.paper.get("title", ""),
                    "year": rec.paper.get("year"),
                    "category": rec.category,
                    "order": rec.order,
                    "status": rec.status,
                    "elapsed_seconds": rec.elapsed_seconds,
                    "coefficients": rec.coefficients,
                    "hs_kwargs": rec.hs_kwargs,
                    "parameters": rec.parameters,
                    "quiver": rec.quiver,
                    "hilbert_series": rec.hilbert_series,
                }
            )
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        """Return a concise developer representation of the `QuiverDatabase`.

        Returns:
            str: Formatted summary string.
        """
        return f"QuiverDatabase(records={len(self.records)})"


def _encode_mqtools_value(obj: Any, *, compact: bool = True) -> Any:
    """Recursively encode `mqtools` objects with `__mqtools_type__` descriptors.

    Args:
        obj (Any): Input `mqtools` object or Python container.
        compact (bool, optional): Whether to serialize standard quiver nodes
            as concise label strings. Defaults to `True`.

    Returns:
        Any: JSON-serializable structure with embedded type tags.
    """
    from fractions import Fraction

    import numpy as np

    from .analysis import SubgroupList, SymmetryGroup
    from .core import CoreQuiver, EdgeList, QuiverNode
    from .deformation.base import SubtractionMatch, SubtractionMatchList
    from .deformation.decay_fission import DecayTransition
    from .deformation.polymerization import PolymerizationLeg
    from .deformation.subquiver import SubQuiver
    from .diagrams.base import BaseDiagram
    from .generation.connected import ConnectedQuiverDatabase
    from .generation.dynkin import AffineDynkinQuivers, DynkinDiagram
    from .generation.quotients import QuotientQuivers
    from .generation.search import StarQuiverDatabase
    from .generation.slices import (
        ElementarySliceQuivers,
        OrthosymplecticSliceQuivers,
    )
    from .generation_worker import DatabaseGraph
    from .hilbert_series.branches.higgs.utils import ResPoly
    from .hilbert_series.result import SeriesResult
    from .hilbert_series.utils.plethystics import PolySeries
    from .liealgebras.anomalies import LiftingObstruction
    from .liealgebras.automorphisms import (
        AffineDiagramHomomorphism,
        KacAutomorphism,
    )
    from .liealgebras.characters import AlgebraMatch
    from .liealgebras.groups import GlobalLieGroup, LieGroupCenter
    from .liealgebras.nilpotent_orbits import (
        NilpotentOrbit,
        NilpotentOrbitList,
        OrbitHasseDiagram,
    )
    from .liealgebras.representations import (
        HighestWeight,
        Representation,
        RepresentationList,
    )
    from .liealgebras.root_space import RootSpace
    from .liealgebras.tensor_products import RepSum
    from .quiver import Quiver
    from .union import QuiverUnion

    if isinstance(obj, QuiverDatabase):
        return obj._to_envelope(compact=compact)
    if isinstance(obj, QuiverRecord):
        d = obj.to_dict(compact=compact)
        d["__mqtools_type__"] = "QuiverRecord"
        return d
    if isinstance(obj, SubQuiver):
        return {
            "__mqtools_type__": "SubQuiver",
            "parent_quiver": _encode_mqtools_value(obj.quiver, compact=compact),
            "node_indices": [int(x) for x in obj.node_indices],
            "mapping": (
                {str(k): int(v) for k, v in obj.mapping.items()}
                if getattr(obj, "mapping", None)
                else None
            ),
        }
    if isinstance(obj, Quiver):
        d = obj.to_dict(compact=compact)
        d["__mqtools_type__"] = "Quiver"
        gp = obj.__dict__.get(
            "_generating_partitions",
            obj.__dict__.get("generating_partitions"),
        )
        if gp is not None:
            d["generating_partitions"] = gp
        return d
    if isinstance(obj, QuiverUnion):
        d_union = obj.to_dict(compact=compact)
        d_union["__mqtools_type__"] = "QuiverUnion"
        return d_union
    if isinstance(obj, CoreQuiver):
        d = obj.to_dict(compact=compact)
        d["__mqtools_type__"] = "CoreQuiver"
        return d
    if isinstance(obj, QuiverNode):
        return {
            "__mqtools_type__": "QuiverNode",
            "label": obj.label,
            "rank": int(obj.rank),
            "N": int(obj.N),
            "is_flavor": bool(obj.is_flavor),
            "is_rebalancing": bool(obj.is_rebalancing),
            "algebra": str(obj.algebra),
            "global_form": obj.global_form,
            "discrete_theta": obj.discrete_theta,
            "decoration": obj.decoration,
            "epsilon": (int(obj.epsilon) if obj.epsilon is not None else None),
        }
    if isinstance(obj, EdgeList):
        return {
            "__mqtools_type__": "EdgeList",
            "items": [
                _encode_mqtools_value(list(e), compact=compact) for e in obj
            ],
        }
    if isinstance(obj, SeriesResult):
        d = obj.to_dict()
        d["__mqtools_type__"] = "SeriesResult"
        if "coefficients" not in d:
            d["srepr"] = sp.srepr(obj.expr)
        if obj.decompositions is not None:
            d["decompositions"] = _encode_mqtools_value(
                obj.decompositions, compact=compact
            )
        if obj.algebra is not None:
            d["algebra"] = obj.algebra
        return d
    if isinstance(obj, PolySeries):
        return {
            "__mqtools_type__": "PolySeries",
            "coeffs": [
                [
                    [list(k), _encode_mqtools_value(v, compact=compact)]
                    for k, v in c.items()
                ]
                for c in obj.coeffs
            ],
            "order": int(obj.order),
            "fugacities": (
                [str(s) for s in obj.fugacities] if obj.fugacities else []
            ),
            "min_free_gb": float(obj.min_free_gb),
            "max_terms": int(obj.max_terms),
        }
    if isinstance(obj, ResPoly):
        return {
            "__mqtools_type__": "ResPoly",
            "fugacities": [str(s) for s in obj.fugacities],
            "terms": [
                [
                    [int(e) for e in exps],
                    _encode_mqtools_value(coeff, compact=compact),
                ]
                for exps, coeff in obj.data_dict.items()
            ],
        }
    if isinstance(obj, OrbitHasseDiagram):
        return {
            "__mqtools_type__": "OrbitHasseDiagram",
            "algebra": str(obj.algebra),
            "root_orbit": _encode_mqtools_value(
                obj.root_orbit_spec, compact=compact
            ),
            "min_dim": int(obj.min_dim),
            "built": bool(obj._built),
        }
    if isinstance(obj, BaseDiagram):
        obj._ensure_built()
        return {
            "__mqtools_type__": type(obj).__name__,
            "quiver": _encode_mqtools_value(obj.quiver, compact=compact),
            "built": bool(obj._built),
            "build_kwargs": _encode_mqtools_value(
                obj._build_kwargs, compact=compact
            ),
            "node_counter": int(obj._node_counter),
            "theories": {
                str(nid): _encode_mqtools_value(q, compact=compact)
                for nid, q in obj.theory_store.items()
            },
            "nodes": [
                [
                    int(nid),
                    _encode_mqtools_value(dict(attrs), compact=compact),
                ]
                for nid, attrs in obj.graph.nodes(data=True)
            ],
            "edges": [
                [
                    int(u),
                    int(v),
                    _encode_mqtools_value(dict(attrs), compact=compact),
                ]
                for u, v, attrs in obj.graph.edges(data=True)
            ],
            "hash_map": {
                str(h): [int(i) for i in ids] for h, ids in obj.hash_map.items()
            },
        }
    if isinstance(obj, DatabaseGraph):
        d = obj.to_dict()
        d["__mqtools_type__"] = "DatabaseGraph"
        return d
    if isinstance(obj, SubtractionMatch):
        mat_res = obj.result
        return {
            "__mqtools_type__": "SubtractionMatch",
            "items": [
                _encode_mqtools_value(x, compact=compact) for x in list(obj)
            ],
            "mode": str(obj.mode),
            "multiplicity": int(obj.multiplicity),
            "result": (
                _encode_mqtools_value(mat_res, compact=compact)
                if mat_res is not None
                else None
            ),
            "parent": (
                _encode_mqtools_value(obj.parent, compact=compact)
                if obj.parent is not None
                else None
            ),
        }
    if isinstance(obj, SubtractionMatchList):
        return {
            "__mqtools_type__": "SubtractionMatchList",
            "items": [_encode_mqtools_value(m, compact=compact) for m in obj],
        }
    if isinstance(obj, SymmetryGroup):
        payload_sg: dict[str, Any] = {
            "__mqtools_type__": "SymmetryGroup",
            "elements": [
                [[int(x) for x in cyc] for cyc in elem] for elem in obj
            ],
            "nodes": [int(n) for n in obj.nodes],
        }
        if getattr(obj, "_algebra", None) is not None:
            payload_sg["algebra"] = str(obj._algebra)
            payload_sg["slansky"] = bool(getattr(obj, "_slansky", False))
        return payload_sg
    if isinstance(obj, SubgroupList):
        payload_sl: dict[str, Any] = {
            "__mqtools_type__": "SubgroupList",
            "subgroups": [
                _encode_mqtools_value(sg, compact=compact) for sg in obj
            ],
        }
        if getattr(obj, "ambient", None) is not None:
            payload_sl["ambient"] = _encode_mqtools_value(
                obj.ambient, compact=compact
            )
        return payload_sl
    if isinstance(obj, RootSpace):
        return {
            "__mqtools_type__": "RootSpace",
            "algebra": str(obj.algebra),
            "slansky": bool(obj.slansky),
        }
    if isinstance(obj, HighestWeight):
        return {
            "__mqtools_type__": "HighestWeight",
            "coords": [int(x) for x in obj],
            "name": obj.name,
            "dim": int(obj.dim) if obj.dim is not None else None,
            "algebra": obj.algebra,
            "slansky": bool(
                getattr(obj, "slansky", getattr(obj, "_slansky", False))
            ),
        }
    if isinstance(obj, Representation):
        return {
            "__mqtools_type__": "Representation",
            "algebra": str(obj.root_space.algebra),
            "highest_weight": [int(x) for x in obj.highest_weight],
            "slansky": bool(getattr(obj, "slansky", obj.root_space.slansky)),
        }
    if isinstance(obj, RepresentationList):
        return {
            "__mqtools_type__": "RepresentationList",
            "weights": [_encode_mqtools_value(w, compact=compact) for w in obj],
            "algebra": obj.algebra,
            "target_dim": obj.target_dim,
        }
    if isinstance(obj, RepSum):
        return {
            "__mqtools_type__": "RepSum",
            "root_space": (
                _encode_mqtools_value(obj.root_space, compact=compact)
                if obj.root_space is not None
                else None
            ),
            "items": [
                [
                    _encode_mqtools_value(w, compact=compact),
                    int(m),
                ]
                for w, m in obj.items()
            ],
        }
    if isinstance(obj, AlgebraMatch):
        return {
            "__mqtools_type__": "AlgebraMatch",
            "data": _encode_mqtools_value(dict(obj), compact=compact),
            "series": (
                _encode_mqtools_value(obj._series, compact=compact)
                if getattr(obj, "_series", None) is not None
                else None
            ),
        }
    if isinstance(obj, NilpotentOrbit):
        return {
            "__mqtools_type__": "NilpotentOrbit",
            "algebra": str(obj.algebra),
            "label": str(obj.label),
            "dim": int(obj.dim),
            "weighted_dynkin": [int(x) for x in obj.weighted_dynkin],
            "centralizer": str(obj.centralizer),
            "partition": (
                [int(x) for x in obj.partition]
                if obj.partition is not None
                else None
            ),
            "spinor": obj.spinor,
        }
    if isinstance(obj, NilpotentOrbitList):
        return {
            "__mqtools_type__": "NilpotentOrbitList",
            "algebra": str(obj.algebra),
            "orbits": [_encode_mqtools_value(o, compact=compact) for o in obj],
        }
    if isinstance(obj, LieGroupCenter):
        return {
            "__mqtools_type__": "LieGroupCenter",
            "algebra": str(obj.algebra),
            "slansky": bool(obj.slansky),
        }
    if isinstance(obj, GlobalLieGroup):
        return {
            "__mqtools_type__": "GlobalLieGroup",
            "algebra": str(obj.algebra),
            "quotient": [[int(x) for x in z] for z in obj.quotient_subgroup],
            "name": str(obj.name),
            "slansky": bool(obj.slansky),
        }
    if isinstance(obj, KacAutomorphism):
        return {
            "__mqtools_type__": "KacAutomorphism",
            "algebra": str(obj.algebra),
            "order": int(obj.order),
            "effective_order": int(obj.effective_order),
            "twist": int(obj.twist),
            "kac_labels": [int(x) for x in obj.kac_labels],
            "slansky": bool(obj.slansky),
        }
    if isinstance(obj, AffineDiagramHomomorphism):
        return {
            "__mqtools_type__": "AffineDiagramHomomorphism",
            "algebra": str(obj.algebra),
            "allow_factor_permutations": bool(obj.allow_factor_permutations),
            "slansky": bool(obj.slansky),
        }
    if isinstance(obj, LiftingObstruction):
        return {
            "__mqtools_type__": "LiftingObstruction",
            "global_group": _encode_mqtools_value(
                obj.global_group, compact=compact
            ),
            "order": int(obj.order),
            "raw_center_element": (
                [int(x) for x in obj.raw_center_element]
                if obj.raw_center_element is not None
                else None
            ),
            "lands_in_group": bool(obj.lands_in_group),
            "cohomology_group_factors": [
                int(x) for x in obj.cohomology_group_factors
            ],
            "cohomology_group_name": str(obj.cohomology_group_name),
            "obstruction_class": (
                [int(x) for x in obj.obstruction_class]
                if obj.obstruction_class is not None
                else None
            ),
            "lifts_to_simply_connected": bool(obj.lifts_to_simply_connected),
            "is_anomaly_free": obj.is_anomaly_free,
            "inner_subgroup_order": int(obj.inner_subgroup_order),
            "outer_quotient_order": int(obj.outer_quotient_order),
            "cyclic_obstructions": [
                _encode_mqtools_value(c, compact=compact)
                for c in obj.cyclic_obstructions
            ],
        }
    if isinstance(obj, DecayTransition):
        return {
            "__mqtools_type__": "DecayTransition",
            "kind": str(obj.kind),
            "slice": str(obj.slice),
            "parent": _encode_mqtools_value(obj.parent, compact=compact),
            "children": [
                _encode_mqtools_value(c, compact=compact) for c in obj.children
            ],
            "delta_cb": int(obj.delta_cb),
        }
    if isinstance(obj, PolymerizationLeg):
        return {
            "__mqtools_type__": "PolymerizationLeg",
            "group": str(obj.group),
            "family": str(obj.family),
            "nodes": [int(u) for u in obj.nodes],
            "ranks": [int(r) for r in obj.ranks],
            "peak_node": int(obj.peak_node),
            "lacing_ratio": [
                int(obj.lacing_ratio.numerator),
                int(obj.lacing_ratio.denominator),
            ],
        }
    if isinstance(obj, ElementarySliceQuivers):
        return {
            "__mqtools_type__": "ElementarySliceQuivers",
            "rank_limit": obj.rank_limit,
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "algebra": obj.algebra,
            "unique": bool(obj.unique),
            "k": int(obj.k),
            "include_non_normal": bool(obj.include_non_normal),
        }
    if isinstance(obj, OrthosymplecticSliceQuivers):
        return {
            "__mqtools_type__": "OrthosymplecticSliceQuivers",
            "rank_limit": obj.rank_limit,
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "algebra": obj.algebra,
            "unique": bool(obj.unique),
            "k": int(obj.k),
            "framed": str(obj.framed_mode),
            "subtraction_chains": bool(obj.subtraction_chains),
        }
    if isinstance(obj, (DynkinDiagram, AffineDynkinQuivers)):
        payload_dyn: dict[str, Any] = {
            "__mqtools_type__": type(obj).__name__,
            "rank_limit": obj.rank_limit,
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "algebra": obj.algebra,
            "unique": bool(obj.unique),
            "k": int(obj.k),
        }
        if isinstance(obj, DynkinDiagram):
            payload_dyn["unit_ranks"] = bool(obj.unit_ranks)
        elif hasattr(obj, "include_twisted"):
            payload_dyn["include_twisted"] = bool(obj.include_twisted)
        return payload_dyn
    if isinstance(obj, QuotientQuivers):
        return {
            "__mqtools_type__": "QuotientQuivers",
            "rank_limit": obj.rank_limit,
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "algebra": obj.algebra,
            "orthosymplectic": bool(obj.orthosymplectic),
            "unique": bool(obj.unique),
            "k": int(obj.k),
            "framed": bool(getattr(obj, "framed", False)),
        }
    if isinstance(obj, ConnectedQuiverDatabase):
        return {
            "__mqtools_type__": "ConnectedQuiverDatabase",
            "n_nodes": int(obj.n_nodes),
            "max_rank": int(obj.max_rank),
            "max_edges": int(obj.max_edges),
            "with_flavors": bool(obj.with_flavors),
            "canonical_flavors": bool(obj.canonical_flavors),
            "include_ugly": bool(obj.include_ugly),
            "exclude_scaled_affine": bool(obj.exclude_scaled_affine),
            "max_loops": obj.max_loops,
            "max_total_edges": obj.max_total_edges,
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "as_quivers": bool(obj.as_quivers),
            "sort": bool(obj.sort),
        }
    if isinstance(obj, StarQuiverDatabase):
        return {
            "__mqtools_type__": type(obj).__name__,
            "N": int(obj.N),
            "k": int(obj.k),
            "min_hb": obj.min_hb,
            "max_hb": obj.max_hb,
            "min_cb": obj.min_cb,
            "max_cb": obj.max_cb,
            "central_node_type": str(obj.central_node_type),
            "as_quivers": bool(obj.as_quivers),
            "good_only": bool(obj.good_only),
            "unique": bool(obj.unique),
            "ortho_global_form": _encode_mqtools_value(
                obj.ortho_global_form, compact=compact
            ),
            "central_global_form": obj.central_global_form,
            "central_discrete_theta": obj.central_discrete_theta,
        }
    if isinstance(obj, sp.MatrixBase):
        return {
            "__mqtools_type__": "SymPyMatrix",
            "rows": [
                [_encode_mqtools_value(val, compact=compact) for val in row]
                for row in obj.tolist()
            ],
        }
    if isinstance(obj, sp.Symbol):
        return {
            "__mqtools_type__": "SymPySymbol",
            "name": str(obj.name),
            "positive": obj.is_positive,
        }
    if isinstance(obj, sp.Basic):
        return {
            "__mqtools_type__": "SymPyExpr",
            "srepr": sp.srepr(obj),
            "expr": str(obj),
        }
    if isinstance(obj, Fraction):
        return {
            "__mqtools_type__": "Fraction",
            "num": int(obj.numerator),
            "den": int(obj.denominator),
        }
    if isinstance(obj, np.ndarray):
        return {
            "__mqtools_type__": "ndarray",
            "dtype": str(obj.dtype),
            "data": obj.tolist(),
        }
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, dict):
        if all(isinstance(k, str) for k in obj):
            return {
                k: _encode_mqtools_value(v, compact=compact)
                for k, v in obj.items()
            }
        return {
            "__mqtools_type__": "TypedDict",
            "entries": [
                [
                    _encode_mqtools_value(k, compact=compact),
                    _encode_mqtools_value(v, compact=compact),
                ]
                for k, v in obj.items()
            ],
        }
    if isinstance(obj, tuple):
        return {
            "__mqtools_type__": "tuple",
            "items": [_encode_mqtools_value(v, compact=compact) for v in obj],
        }
    if isinstance(obj, set):
        return {
            "__mqtools_type__": "set",
            "items": [_encode_mqtools_value(v, compact=compact) for v in obj],
        }
    if isinstance(obj, frozenset):
        return {
            "__mqtools_type__": "frozenset",
            "items": [_encode_mqtools_value(v, compact=compact) for v in obj],
        }
    if isinstance(obj, list):
        return [_encode_mqtools_value(v, compact=compact) for v in obj]
    return obj


def _decode_mqtools_value(
    data: Any, *, keep_benchmark_info: bool = False
) -> Any:
    """Recursively hydrate tagged JSON structures into live `mqtools` objects.

    Args:
        data (Any): Decoded JSON value.
        keep_benchmark_info (bool, optional): Whether to preserve legacy
            benchmark comparison fields on database records. Defaults to
            `False`.

    Returns:
        Any: Hydrated `mqtools` object or Python container.
    """
    from fractions import Fraction

    import numpy as np

    from .analysis import SubgroupList, SymmetryGroup
    from .core import CoreQuiver, EdgeList, QuiverNode
    from .deformation.base import SubtractionMatch, SubtractionMatchList
    from .deformation.decay_fission import DecayTransition
    from .deformation.polymerization import PolymerizationLeg
    from .deformation.subquiver import SubQuiver
    from .diagrams.base import BaseDiagram
    from .diagrams.deformer import DeformerDiagram
    from .diagrams.hasse import HasseDiagram
    from .generation.connected import ConnectedQuiverDatabase
    from .generation.dynkin import AffineDynkinQuivers, DynkinDiagram
    from .generation.quotients import QuotientQuivers
    from .generation.search import (
        E7QuiverDatabase,
        E8QuiverDatabase,
        StarQuiverDatabase,
    )
    from .generation.slices import (
        ElementarySliceQuivers,
        OrthosymplecticSliceQuivers,
    )
    from .generation_worker import DatabaseGraph
    from .hilbert_series.branches.higgs.utils import ResPoly
    from .hilbert_series.result import SeriesResult
    from .hilbert_series.utils.plethystics import PolySeries
    from .liealgebras.anomalies import LiftingObstruction
    from .liealgebras.automorphisms import (
        AffineDiagramHomomorphism,
        KacAutomorphism,
    )
    from .liealgebras.characters import AlgebraMatch
    from .liealgebras.groups import GlobalLieGroup, LieGroupCenter
    from .liealgebras.nilpotent_orbits import (
        NilpotentOrbit,
        NilpotentOrbitList,
        OrbitHasseDiagram,
    )
    from .liealgebras.representations import (
        HighestWeight,
        Representation,
        RepresentationList,
    )
    from .liealgebras.root_space import RootSpace
    from .liealgebras.tensor_products import RepSum
    from .quiver import Quiver
    from .union import QuiverUnion

    if isinstance(data, list):
        if (
            data
            and all(isinstance(x, dict) for x in data)
            and any(
                ("adjacency_matrix" in x and "ranks" in x)
                or (
                    "__mqtools_type__" not in x
                    and "partitions" in x
                    and "quiver" not in x
                )
                for x in data
            )
        ):
            return QuiverDatabase.from_dict(
                data, keep_benchmark_info=keep_benchmark_info
            )
        return [
            _decode_mqtools_value(x, keep_benchmark_info=keep_benchmark_info)
            for x in data
        ]
    if not isinstance(data, dict):
        return data

    mtype = data.get("__mqtools_type__")
    if mtype == "envelope" and "payload" in data:
        return _decode_mqtools_value(
            data["payload"], keep_benchmark_info=keep_benchmark_info
        )
    if mtype == "TypedDict":
        return {
            _decode_mqtools_value(
                k, keep_benchmark_info=keep_benchmark_info
            ): _decode_mqtools_value(v, keep_benchmark_info=keep_benchmark_info)
            for k, v in data.get("entries", [])
        }
    if mtype == "tuple":
        return tuple(
            _decode_mqtools_value(x, keep_benchmark_info=keep_benchmark_info)
            for x in data.get("items", [])
        )
    if mtype == "set":
        return {
            _decode_mqtools_value(x, keep_benchmark_info=keep_benchmark_info)
            for x in data.get("items", [])
        }
    if mtype == "frozenset":
        return frozenset(
            _decode_mqtools_value(x, keep_benchmark_info=keep_benchmark_info)
            for x in data.get("items", [])
        )
    if mtype == "ndarray":
        return np.array(data["data"], dtype=data.get("dtype"))
    if mtype == "SymPyMatrix":
        return sp.Matrix(
            [
                [
                    _decode_mqtools_value(
                        val, keep_benchmark_info=keep_benchmark_info
                    )
                    for val in row
                ]
                for row in data.get("rows", [])
            ]
        )
    if mtype == "SymPySymbol":
        if data.get("positive"):
            return sp.Symbol(data["name"], positive=True)
        return sp.Symbol(data["name"])
    if mtype == "SymPyExpr":
        if "srepr" in data:
            return sp.sympify(data["srepr"])
        return sp.sympify(data["expr"])
    if mtype == "QuiverDatabase" or data.get("schema") in (
        MQDB_SCHEMA,
        "mqtools_quiver_database_v1",
    ):
        return QuiverDatabase.from_dict(
            data, keep_benchmark_info=keep_benchmark_info
        )
    if mtype == "QuiverRecord" or (
        "quiver" in data
        and ("id" in data or "case_id" in data)
        and "nodes" not in data
    ):
        return QuiverRecord.from_dict(
            data, keep_benchmark_info=keep_benchmark_info
        )
    if mtype == "SubQuiver":
        parent_q = _decode_mqtools_value(
            data["parent_quiver"], keep_benchmark_info=keep_benchmark_info
        )
        mapping = (
            {int(k): int(v) for k, v in data["mapping"].items()}
            if data.get("mapping")
            else None
        )
        return SubQuiver(
            parent_q,
            [int(x) for x in data["node_indices"]],
            mapping=mapping,
        )
    if mtype == "CoreQuiver":
        q_norm = _normalize_quiver_dict(data, compact=True)
        return CoreQuiver(q_norm)
    if mtype == "DatabaseGraph" or (
        "nodes" in data
        and ("links" in data or "edges" in data)
        and isinstance(data["nodes"], list)
        and (
            data.get("directed") is True
            or (
                data["nodes"]
                and isinstance(data["nodes"][0], dict)
                and (
                    "adj" in data["nodes"][0]
                    or (
                        "quiver" in data["nodes"][0]
                        and "id" in data["nodes"][0]
                    )
                )
            )
        )
    ):
        return DatabaseGraph.from_dict(data)
    if mtype == "Fraction":
        return Fraction(int(data["num"]), int(data["den"]))
    if mtype == "QuiverUnion" or (
        data.get("type") == "QuiverUnion" and "cones" in data
    ):
        return QuiverUnion.from_dict(data)
    if mtype == "Quiver" or (
        "nodes" in data
        and "edges" in data
        and isinstance(data["nodes"], list)
        and isinstance(data["edges"], list)
        and "theories" not in data
    ):
        q_norm = _normalize_quiver_dict(data, compact=True)
        q_out = Quiver(q_norm)
        if "generating_partitions" in data:
            q_out.generating_partitions = data["generating_partitions"]
        return q_out
    if mtype == "QuiverNode":
        if "label" in data:
            nd = QuiverNode.from_str(data["label"])
            if (
                data.get("discrete_theta") is not None
                and nd.discrete_theta is None
            ) or (
                data.get("decoration") is not None
                and nd.decoration != data.get("decoration")
            ):
                nd = QuiverNode(
                    rank=nd.rank,
                    N=nd.N,
                    is_flavor=nd.is_flavor,
                    is_rebalancing=bool(data.get("is_rebalancing", False)),
                    algebra=nd.algebra,
                    epsilon=nd.epsilon,
                    global_form=nd.global_form,
                    discrete_theta=(
                        data["discrete_theta"]
                        if data.get("discrete_theta") is not None
                        else nd.discrete_theta
                    ),
                    decoration=(
                        data["decoration"]
                        if data.get("decoration") is not None
                        else nd.decoration
                    ),
                )
            else:
                nd.is_rebalancing = bool(data.get("is_rebalancing", False))
            return nd
        raw_n = data.get("N")
        raw_rank = data.get("rank")
        raw_eps = data.get("epsilon")
        return QuiverNode(
            rank=(
                int(raw_rank)
                if raw_rank is not None
                else (None if raw_n is not None else 1)
            ),
            N=int(raw_n) if raw_n is not None else None,
            is_flavor=bool(data.get("is_flavor", False)),
            is_rebalancing=bool(data.get("is_rebalancing", False)),
            algebra=str(data.get("algebra", "U")),
            global_form=data.get("global_form"),
            discrete_theta=data.get("discrete_theta"),
            decoration=data.get("decoration"),
            epsilon=int(raw_eps) if raw_eps is not None else None,
        )
    if mtype == "EdgeList":
        return EdgeList(
            [
                tuple(
                    _decode_mqtools_value(
                        x, keep_benchmark_info=keep_benchmark_info
                    )
                    for x in e
                )
                for e in data.get("items", [])
            ]
        )
    if mtype == "SeriesResult" or (
        ("expr" in data or "coefficients" in data or "srepr" in data)
        and ("grading_var" in data or "order" in data or "branch" in data)
        and "quiver" not in data
    ):
        raw_dec = data.get("decompositions")
        has_tagged_dec = (
            isinstance(raw_dec, dict) and "__mqtools_type__" in raw_dec
        ) or isinstance(raw_dec, list)
        sr_data = {
            k: v
            for k, v in data.items()
            if k != "__mqtools_type__"
            and not (has_tagged_dec and k == "decompositions")
        }
        sr = SeriesResult.from_dict(sr_data)
        if has_tagged_dec:
            sr._decompositions = _decode_mqtools_value(
                raw_dec,
                keep_benchmark_info=keep_benchmark_info,
            )
        if "algebra" in data and data["algebra"] is not None:
            sr.algebra = data["algebra"]
        return sr
    if mtype == "PolySeries":
        coeffs = [
            {
                tuple(int(e) for e in k): _decode_mqtools_value(
                    v, keep_benchmark_info=keep_benchmark_info
                )
                for k, v in deg_items
            }
            for deg_items in data.get("coeffs", [])
        ]
        fugs = [sp.Symbol(s, positive=True) for s in data.get("fugacities", [])]
        return PolySeries(
            coeffs,
            int(data.get("order", max(0, len(coeffs) - 1))),
            min_free_gb=float(data.get("min_free_gb", 0.0)),
            max_terms=int(data.get("max_terms", 10_000_000)),
            fugacities=fugs if fugs else None,
        )
    if mtype == "ResPoly":
        fugs = tuple(
            sp.Symbol(s, positive=True) for s in data.get("fugacities", [])
        )
        terms = {
            tuple(int(e) for e in exps): _decode_mqtools_value(
                coeff, keep_benchmark_info=keep_benchmark_info
            )
            for exps, coeff in data.get("terms", [])
        }
        return ResPoly(terms, fugs)
    if mtype == "OrbitHasseDiagram":
        return OrbitHasseDiagram(
            data["algebra"],
            root_orbit=_decode_mqtools_value(
                data.get("root_orbit"),
                keep_benchmark_info=keep_benchmark_info,
            ),
            min_dim=int(data.get("min_dim", 0)),
            auto_build=bool(data.get("built", True)),
        )
    if mtype in ("BaseDiagram", "HasseDiagram", "DeformerDiagram"):
        if mtype == "HasseDiagram":
            diag_cls: type[BaseDiagram] = HasseDiagram
        elif mtype == "DeformerDiagram":
            diag_cls = DeformerDiagram
        else:
            diag_cls = BaseDiagram
        root_q = _decode_mqtools_value(
            data["quiver"], keep_benchmark_info=keep_benchmark_info
        )
        b_kw = _decode_mqtools_value(
            data.get("build_kwargs", {}),
            keep_benchmark_info=keep_benchmark_info,
        )
        diag = diag_cls(root_q, auto_build=False, **b_kw)
        diag._built = bool(data.get("built", True))
        diag._node_counter = int(data.get("node_counter", 0))
        for nid_str, q_enc in data.get("theories", {}).items():
            diag.theory_store[int(nid_str)] = _decode_mqtools_value(
                q_enc, keep_benchmark_info=keep_benchmark_info
            )
        for nid, attrs in data.get("nodes", []):
            diag.graph.add_node(
                int(nid),
                **_decode_mqtools_value(
                    attrs, keep_benchmark_info=keep_benchmark_info
                ),
            )
        for u, v, attrs in data.get("edges", []):
            diag.graph.add_edge(
                int(u),
                int(v),
                **_decode_mqtools_value(
                    attrs, keep_benchmark_info=keep_benchmark_info
                ),
            )
        diag.hash_map = {
            str(h): [int(i) for i in ids]
            for h, ids in data.get("hash_map", {}).items()
        }
        return diag
    if mtype == "SubtractionMatch":
        items = [
            _decode_mqtools_value(x, keep_benchmark_info=keep_benchmark_info)
            for x in data.get("items", [])
        ]
        res_q = (
            _decode_mqtools_value(
                data["result"], keep_benchmark_info=keep_benchmark_info
            )
            if data.get("result") is not None
            else None
        )
        parent_q = (
            _decode_mqtools_value(
                data["parent"], keep_benchmark_info=keep_benchmark_info
            )
            if data.get("parent") is not None
            else None
        )
        return SubtractionMatch(
            items,
            mode=str(data.get("mode", "subtract")),
            multiplicity=data.get("multiplicity"),
            result=res_q,
            parent=parent_q,
        )
    if mtype == "SubtractionMatchList":
        return SubtractionMatchList(
            [
                _decode_mqtools_value(
                    m, keep_benchmark_info=keep_benchmark_info
                )
                for m in data.get("items", [])
            ]
        )
    if mtype == "SymmetryGroup":
        sg_obj = SymmetryGroup(
            [
                [tuple(int(x) for x in cyc) for cyc in elem]
                for elem in data.get("elements", [])
            ],
            nodes=[int(n) for n in data.get("nodes", [])],
        )
        if "algebra" in data and data["algebra"] is not None:
            sg_obj._algebra = str(data["algebra"])
            sg_obj._slansky = bool(data.get("slansky", False))
        return sg_obj
    if mtype == "SubgroupList":
        slist = SubgroupList(
            [
                _decode_mqtools_value(
                    sg, keep_benchmark_info=keep_benchmark_info
                )
                for sg in data.get("subgroups", [])
            ]
        )
        if data.get("ambient") is not None:
            slist.ambient = _decode_mqtools_value(
                data["ambient"], keep_benchmark_info=keep_benchmark_info
            )
        return slist
    if mtype == "RootSpace":
        return RootSpace(
            data["algebra"], slansky=bool(data.get("slansky", False))
        )
    if mtype == "HighestWeight":
        return HighestWeight(
            data["coords"],
            name=data.get("name"),
            dim=data.get("dim"),
            algebra=data.get("algebra"),
            slansky=bool(data.get("slansky", False)),
        )
    if mtype == "Representation":
        return Representation(
            data["algebra"],
            data["highest_weight"],
            slansky=bool(data.get("slansky", False)),
        )
    if mtype == "RepresentationList":
        return RepresentationList(
            [
                _decode_mqtools_value(
                    w, keep_benchmark_info=keep_benchmark_info
                )
                for w in data.get("weights", [])
            ],
            algebra=data.get("algebra"),
            target_dim=data.get("target_dim"),
        )
    if mtype == "RepSum":
        rs = (
            _decode_mqtools_value(
                data["root_space"], keep_benchmark_info=keep_benchmark_info
            )
            if data.get("root_space") is not None
            else None
        )
        mapping_rs = {}
        for w_enc, mult in data.get("items", []):
            w_dec = _decode_mqtools_value(
                w_enc, keep_benchmark_info=keep_benchmark_info
            )
            if isinstance(w_dec, list):
                w_dec = (
                    tuple(tuple(int(x) for x in sub) for sub in w_dec)
                    if w_dec and isinstance(w_dec[0], (list, tuple))
                    else tuple(int(x) for x in w_dec)
                )
            mapping_rs[w_dec] = int(mult)
        return RepSum(rs, mapping_rs)
    if mtype == "AlgebraMatch":
        inner = _decode_mqtools_value(
            data.get("data", {}), keep_benchmark_info=keep_benchmark_info
        )
        sr_bound = (
            _decode_mqtools_value(
                data["series"], keep_benchmark_info=keep_benchmark_info
            )
            if data.get("series") is not None
            else None
        )
        return AlgebraMatch(inner, series=sr_bound)
    if mtype == "NilpotentOrbit":
        return NilpotentOrbit(
            algebra=data["algebra"],
            label=data["label"],
            dim=int(data["dim"]),
            weighted_dynkin=[int(x) for x in data["weighted_dynkin"]],
            centralizer=data["centralizer"],
            partition=data.get("partition"),
            spinor=data.get("spinor"),
        )
    if mtype == "NilpotentOrbitList":
        return NilpotentOrbitList(
            [
                _decode_mqtools_value(
                    o, keep_benchmark_info=keep_benchmark_info
                )
                for o in data.get("orbits", [])
            ],
            algebra=data.get("algebra", ""),
        )
    if mtype == "LieGroupCenter":
        return LieGroupCenter(
            data["algebra"], slansky=bool(data.get("slansky", False))
        )
    if mtype == "GlobalLieGroup":
        return GlobalLieGroup(
            data["algebra"],
            quotient=[
                tuple(int(x) for x in z) for z in data.get("quotient", [])
            ],
            name=data.get("name"),
            slansky=bool(data.get("slansky", False)),
        )
    if mtype == "KacAutomorphism":
        return KacAutomorphism(
            algebra=data["algebra"],
            order=int(data["order"]),
            effective_order=int(data["effective_order"]),
            twist=int(data["twist"]),
            kac_labels=tuple(int(x) for x in data["kac_labels"]),
            slansky=bool(data.get("slansky", False)),
        )
    if mtype == "AffineDiagramHomomorphism":
        return AffineDiagramHomomorphism(
            data["algebra"],
            allow_factor_permutations=bool(
                data.get("allow_factor_permutations", False)
            ),
            slansky=bool(data.get("slansky", False)),
        )
    if mtype == "LiftingObstruction":
        return LiftingObstruction(
            global_group=_decode_mqtools_value(
                data["global_group"], keep_benchmark_info=keep_benchmark_info
            ),
            order=int(data["order"]),
            raw_center_element=(
                tuple(int(x) for x in data["raw_center_element"])
                if data.get("raw_center_element") is not None
                else None
            ),
            lands_in_group=bool(data["lands_in_group"]),
            cohomology_group_factors=tuple(
                int(x) for x in data.get("cohomology_group_factors", [])
            ),
            cohomology_group_name=str(data.get("cohomology_group_name", "1")),
            obstruction_class=(
                tuple(int(x) for x in data["obstruction_class"])
                if data.get("obstruction_class") is not None
                else None
            ),
            lifts_to_simply_connected=bool(data["lifts_to_simply_connected"]),
            is_anomaly_free=data.get("is_anomaly_free"),
            inner_subgroup_order=int(data.get("inner_subgroup_order", 1)),
            outer_quotient_order=int(data.get("outer_quotient_order", 1)),
            cyclic_obstructions=tuple(
                _decode_mqtools_value(
                    c, keep_benchmark_info=keep_benchmark_info
                )
                for c in data.get("cyclic_obstructions", [])
            ),
        )
    if mtype == "DecayTransition":
        return DecayTransition(
            kind=str(data["kind"]),
            slice=str(data["slice"]),
            parent=_decode_mqtools_value(
                data["parent"], keep_benchmark_info=keep_benchmark_info
            ),
            children=tuple(
                _decode_mqtools_value(
                    c, keep_benchmark_info=keep_benchmark_info
                )
                for c in data.get("children", [])
            ),
            delta_cb=int(data["delta_cb"]),
        )
    if mtype == "PolymerizationLeg":
        lr = data.get("lacing_ratio", [1, 1])
        ratio = (
            Fraction(int(lr[0]), int(lr[1]))
            if isinstance(lr, (list, tuple)) and len(lr) == 2
            else Fraction(str(lr))
        )
        return PolymerizationLeg(
            group=str(data["group"]),
            family=str(data["family"]),
            nodes=tuple(int(u) for u in data.get("nodes", [])),
            ranks=tuple(int(r) for r in data.get("ranks", [])),
            peak_node=int(data["peak_node"]),
            lacing_ratio=ratio,
        )
    if mtype == "ElementarySliceQuivers":
        return ElementarySliceQuivers(
            rank_limit=data.get("rank_limit"),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            algebra=data.get("algebra"),
            unique=bool(data.get("unique", True)),
            k=int(data.get("k", 1)),
            include_non_normal=bool(data.get("include_non_normal", True)),
        )
    if mtype == "OrthosymplecticSliceQuivers":
        return OrthosymplecticSliceQuivers(
            rank_limit=data.get("rank_limit"),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            algebra=data.get("algebra"),
            unique=bool(data.get("unique", True)),
            k=int(data.get("k", 1)),
            framed=data.get("framed", "both"),
            subtraction_chains=bool(data.get("subtraction_chains", False)),
        )
    if mtype in ("DynkinDiagram", "AffineDynkinQuivers"):
        if mtype == "DynkinDiagram":
            return DynkinDiagram(
                rank_limit=data.get("rank_limit"),
                min_hb=data.get("min_hb"),
                max_hb=data.get("max_hb"),
                min_cb=data.get("min_cb"),
                max_cb=data.get("max_cb"),
                algebra=data.get("algebra"),
                unique=bool(data.get("unique", True)),
                unit_ranks=bool(data.get("unit_ranks", False)),
                k=int(data.get("k", 1)),
            )
        return AffineDynkinQuivers(
            rank_limit=data.get("rank_limit"),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            algebra=data.get("algebra"),
            unique=bool(data.get("unique", True)),
            k=int(data.get("k", 1)),
            include_twisted=bool(data.get("include_twisted", False)),
        )
    if mtype == "QuotientQuivers":
        return QuotientQuivers(
            rank_limit=data.get("rank_limit"),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            algebra=data.get("algebra"),
            orthosymplectic=bool(data.get("orthosymplectic", False)),
            unique=bool(data.get("unique", True)),
            k=int(data.get("k", 1)),
            framed=bool(data.get("framed", False)),
        )
    if mtype == "ConnectedQuiverDatabase":
        return ConnectedQuiverDatabase(
            n_nodes=int(data["n_nodes"]),
            max_rank=int(data["max_rank"]),
            max_edges=int(data.get("max_edges", 1)),
            with_flavors=bool(data.get("with_flavors", False)),
            canonical_flavors=bool(data.get("canonical_flavors", True)),
            include_ugly=bool(data.get("include_ugly", False)),
            exclude_scaled_affine=bool(data.get("exclude_scaled_affine", True)),
            max_loops=data.get("max_loops"),
            max_total_edges=data.get("max_total_edges"),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            as_quivers=bool(data.get("as_quivers", True)),
            sort=bool(data.get("sort", True)),
        )
    if mtype in ("StarQuiverDatabase", "E7QuiverDatabase", "E8QuiverDatabase"):
        dec_ogf = (
            _decode_mqtools_value(
                data["ortho_global_form"],
                keep_benchmark_info=keep_benchmark_info,
            )
            if data.get("ortho_global_form") is not None
            else None
        )
        if mtype == "StarQuiverDatabase":
            return StarQuiverDatabase(
                N=int(data["N"]),
                k=int(data["k"]),
                min_hb=data.get("min_hb"),
                max_hb=data.get("max_hb"),
                min_cb=data.get("min_cb"),
                max_cb=data.get("max_cb"),
                central_node_type=str(data.get("central_node_type", "U")),
                as_quivers=bool(data.get("as_quivers", True)),
                good_only=bool(data.get("good_only", True)),
                unique=bool(data.get("unique", True)),
                ortho_global_form=dec_ogf,
                central_global_form=data.get("central_global_form"),
                central_discrete_theta=data.get("central_discrete_theta"),
            )
        e_cls = (
            E7QuiverDatabase
            if mtype == "E7QuiverDatabase"
            else E8QuiverDatabase
        )
        return e_cls(
            N=int(data["N"]),
            min_hb=data.get("min_hb"),
            max_hb=data.get("max_hb"),
            min_cb=data.get("min_cb"),
            max_cb=data.get("max_cb"),
            central_node_type=str(data.get("central_node_type", "U")),
            as_quivers=bool(data.get("as_quivers", True)),
            good_only=bool(data.get("good_only", True)),
            unique=bool(data.get("unique", True)),
            ortho_global_form=dec_ogf,
            central_global_form=data.get("central_global_form"),
            central_discrete_theta=data.get("central_discrete_theta"),
        )
    if (
        "quivers" in data
        and "metadata" in data
        and isinstance(data["quivers"], list)
    ):
        return QuiverDatabase.from_dict(
            data, keep_benchmark_info=keep_benchmark_info
        )
    if (
        "cases" in data
        and isinstance(data["cases"], list)
        and data["cases"]
        and isinstance(data["cases"][0], dict)
        and "case_id" in data["cases"][0]
        and "quiver" in data["cases"][0]
    ):
        return QuiverDatabase.from_dict(
            data, keep_benchmark_info=keep_benchmark_info
        )

    return {
        k: _decode_mqtools_value(v, keep_benchmark_info=keep_benchmark_info)
        for k, v in data.items()
    }


def _infer_format(path: Path, format: str | None) -> str:
    """Infer serialization format from explicit override or file suffix.

    Args:
        path (Path): Target or source file path.
        format (str | None): Explicit format string or `None`.

    Returns:
        str: Normalized format identifier (`"mqdb"`, `"json"`, `"csv"`, or
        `"pkl"`).

    Raises:
        ValueError: If `format` is an unrecognized format string.
    """
    if format is not None:
        fmt = format.lower().lstrip(".")
        if fmt in ("mqdb", "mqtools"):
            return "mqdb"
        if fmt == "json":
            return "json"
        if fmt == "csv":
            return "csv"
        if fmt in ("pkl", "pickle", "pkl.gz"):
            return "pkl"
        raise ValueError(
            f"Unsupported format={format!r}. "
            "Expected 'mqdb', 'json', 'csv', or 'pkl'."
        )

    name_lower = path.name.lower()
    if name_lower.endswith(".mqdb"):
        return "mqdb"
    if name_lower.endswith(".json") or name_lower.endswith(".json.gz"):
        return "json"
    if name_lower.endswith(".csv"):
        return "csv"
    if (
        name_lower.endswith(".pkl")
        or name_lower.endswith(".pickle")
        or name_lower.endswith(".pkl.gz")
    ):
        return "pkl"
    return "mqdb"


def _catalog_to_database_for_csv(
    obj: Any, *, compact: bool = True
) -> QuiverDatabase | None:
    """Materialize a quiver catalog into a `QuiverDatabase` for CSV export.

    Supports all built-in `mqtools.generation` catalog classes
    (`ElementarySliceQuivers`, `OrthosymplecticSliceQuivers`, `DynkinDiagram`,
    `AffineDynkinQuivers`, `QuotientQuivers`, `ConnectedQuiverDatabase`,
    `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`) as well as
    any non-mapping catalog object whose `.items()` yields `(name, Quiver)`
    pairs.

    Args:
        obj (Any): Candidate quiver catalog instance.
        compact (bool, optional): Compact encoding flag for catalog metadata.
            Defaults to `True`.

    Returns:
        QuiverDatabase | None: Materialized database, or `None` if `obj` is
        not a recognized quiver catalog.
    """
    from .generation.connected import ConnectedQuiverDatabase
    from .generation.dynkin import AffineDynkinQuivers, DynkinDiagram
    from .generation.quotients import QuotientQuivers
    from .generation.search import (
        E7QuiverDatabase,
        E8QuiverDatabase,
        StarQuiverDatabase,
    )
    from .generation.slices import (
        ElementarySliceQuivers,
        OrthosymplecticSliceQuivers,
    )
    from .quiver import Quiver

    named_cats: tuple[tuple[type[Any], str], ...] = (
        (ElementarySliceQuivers, "elementary_slice"),
        (OrthosymplecticSliceQuivers, "os_slice"),
        (DynkinDiagram, "dynkin"),
        (AffineDynkinQuivers, "affine_dynkin"),
        (QuotientQuivers, "quotient"),
    )

    def _meta_from_obj(cat_obj: Any) -> dict[str, Any]:
        """Extract catalog descriptor metadata dictionary for `QuiverDatabase`.

        Args:
            cat_obj (Any): Catalog object.

        Returns:
            dict[str, Any]: Metadata dictionary with `"catalog_type"`.
        """
        enc = _encode_mqtools_value(cat_obj, compact=compact)
        meta: dict[str, Any] = {"catalog_type": type(cat_obj).__name__}
        if isinstance(enc, Mapping):
            for k, v in enc.items():
                if k != "__mqtools_type__":
                    meta[str(k)] = v
        return meta

    def _make_unique_id(base_id: str, seen: set[str]) -> str:
        """Disambiguate duplicate record IDs when `unique=False`.

        Args:
            base_id (str): Candidate record identifier.
            seen (set[str]): Already assigned record IDs.

        Returns:
            str: Unique record identifier registered in `seen`.
        """
        cand = base_id if base_id else "record"
        if cand not in seen:
            seen.add(cand)
            return cand
        suffix = 1
        while f"{cand}_{suffix}" in seen:
            suffix += 1
        uniq = f"{cand}_{suffix}"
        seen.add(uniq)
        return uniq

    for cls_cat, cat_tag in named_cats:
        if isinstance(obj, cls_cat):
            seen_ids: set[str] = set()
            records = [
                QuiverRecord(
                    id=_make_unique_id(str(nm), seen_ids),
                    label=str(nm),
                    quiver=q,
                    category=cat_tag,
                )
                for nm, q in obj.items()
            ]
            return QuiverDatabase(records, metadata=_meta_from_obj(obj))

    if isinstance(obj, ConnectedQuiverDatabase):
        records = [
            QuiverRecord(
                id=f"connected_{idx}",
                label=f"connected_{idx}",
                quiver=q,
                category="connected_quiver",
            )
            for idx, q in enumerate(obj.iter_quivers())
        ]
        return QuiverDatabase(records, metadata=_meta_from_obj(obj))

    if isinstance(obj, StarQuiverDatabase):
        if isinstance(obj, E7QuiverDatabase):
            prefix, cat_tag = "e7_star", "e7_star_quiver"
        elif isinstance(obj, E8QuiverDatabase):
            prefix, cat_tag = "e8_star", "e8_star_quiver"
        else:
            prefix, cat_tag = "star", "star_quiver"
        records = [
            QuiverRecord(
                id=f"{prefix}_{idx}",
                label=str(parts),
                quiver=q,
                category=cat_tag,
            )
            for idx, (parts, q) in enumerate(obj._iter_configs_and_quivers())
        ]
        return QuiverDatabase(records, metadata=_meta_from_obj(obj))

    if (
        not isinstance(obj, Mapping)
        and hasattr(obj, "items")
        and callable(obj.items)
    ):
        raw_items = list(obj.items())
        if all(
            isinstance(pair, tuple)
            and len(pair) == 2
            and isinstance(pair[0], str)
            and isinstance(pair[1], Quiver)
            for pair in raw_items
        ):
            seen_gen: set[str] = set()
            cat_tag = type(obj).__name__.lower()
            records = [
                QuiverRecord(
                    id=_make_unique_id(nm, seen_gen),
                    label=nm,
                    quiver=q,
                    category=cat_tag,
                )
                for nm, q in raw_items
            ]
            return QuiverDatabase(records, metadata=_meta_from_obj(obj))

    return None


def save(
    obj: Any,
    path: str | Path,
    format: str | None = None,
    *,
    compact: bool = True,
    indent: int | None = 2,
    compress: bool = False,
) -> Path:
    """Save an `mqtools` object or database to disk.

    Supports `QuiverDatabase`, `QuiverRecord`, `Quiver`, `SeriesResult`,
    `DatabaseGraph`, and arbitrary Python dicts/lists containing `mqtools`
    objects.

    Args:
        obj (Any): Object to serialize.
        path (str | Path): Destination file path.
        format (str | None, optional): Explicit format (`"mqdb"`, `"json"`,
            `"csv"`, or `"pkl"`). Inferred from `path` extension when `None`.
            Defaults to `None`.
        compact (bool, optional): Whether to serialize standard quiver nodes
            as concise label strings. Defaults to `True`.
        indent (int | None, optional): Indentation level when writing `.json`.
            Defaults to `2`.
        compress (bool, optional): Whether to gzip-compress `.pkl` files.
            Defaults to `False`.

    Returns:
        Path: Resolved destination file path.

    Raises:
        ValueError: If `format="csv"` is requested for an object that cannot
            be represented as a `QuiverDatabase`.
    """
    from .quiver import Quiver

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = _infer_format(out_path, format)

    if fmt == "mqdb":
        if isinstance(obj, QuiverDatabase):
            envelope = obj._to_envelope(compact=compact)
        else:
            envelope = {
                "__mqtools_type__": "envelope",
                "format_version": MQDB_FORMAT_VERSION,
                "mqtools_version": _mqtools_version(),
                "created_at_utc": _utc_now_iso(),
                "payload": _encode_mqtools_value(obj, compact=compact),
            }
        raw_bytes = json.dumps(
            envelope, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        comp_bytes = gzip.compress(raw_bytes, compresslevel=6, mtime=0)
        out_path.write_bytes(MQDB_MAGIC + comp_bytes)
        return out_path

    if fmt == "json":
        if isinstance(obj, QuiverDatabase):
            obj.to_json(out_path, compact=compact, indent=indent)
            return out_path
        if isinstance(obj, Quiver):
            payload = obj.to_dict(compact=compact)
            gp = obj.__dict__.get(
                "_generating_partitions",
                obj.__dict__.get("generating_partitions"),
            )
            if gp is not None:
                payload["generating_partitions"] = gp
        elif isinstance(obj, QuiverRecord):
            payload = obj.to_dict(compact=compact)
            payload["__mqtools_type__"] = "QuiverRecord"
        else:
            payload = _encode_mqtools_value(obj, compact=compact)
        text = json.dumps(payload, indent=indent) + "\n"
        if out_path.name.lower().endswith(".gz"):
            out_path.write_bytes(
                gzip.compress(text.encode("utf-8"), compresslevel=6, mtime=0)
            )
        else:
            out_path.write_text(text, encoding="utf-8")
        return out_path

    if fmt == "csv":
        if isinstance(obj, QuiverDatabase):
            obj.to_csv(out_path)
            return out_path
        if isinstance(obj, QuiverRecord):
            QuiverDatabase([obj]).to_csv(out_path)
            return out_path
        if isinstance(obj, Quiver):
            QuiverDatabase([QuiverRecord(id="quiver_0", quiver=obj)]).to_csv(
                out_path
            )
            return out_path
        if hasattr(obj, "to_database") and callable(obj.to_database):
            obj.to_database().to_csv(out_path)
            return out_path
        cat_db = _catalog_to_database_for_csv(obj, compact=compact)
        if cat_db is not None:
            cat_db.to_csv(out_path)
            return out_path
        raise ValueError(
            f"Cannot export object of type {type(obj).__name__} to CSV."
        )

    if fmt == "pkl":
        return to_pickle(obj, out_path, compress=compress)

    raise ValueError(f"Unsupported format: {fmt!r}")


def read_mqdb(path: str | Path, *, keep_benchmark_info: bool = False) -> Any:
    """Read a native `.mqdb` archive file and reconstruct `mqtools` objects.

    Args:
        path (str | Path): Path to the `.mqdb` file.
        keep_benchmark_info (bool, optional): Whether to preserve legacy
            benchmark comparison fields on database records. Defaults to
            `False`.

    Returns:
        Any: Hydrated `QuiverDatabase`, `QuiverRecord`, `Quiver`,
        `SeriesResult`, `DatabaseGraph`, or container.

    Raises:
        ValueError: If the file is not a valid `.mqdb` or compressed JSON
            container.
    """
    in_path = Path(path)
    raw = in_path.read_bytes()
    try:
        if raw.startswith(MQDB_MAGIC):
            payload_bytes = gzip.decompress(raw[len(MQDB_MAGIC) :])
        elif raw.startswith(b"\x1f\x8b"):
            payload_bytes = gzip.decompress(raw)
        else:
            payload_bytes = raw
        data = json.loads(payload_bytes.decode("utf-8"))
    except (
        OSError,
        EOFError,
        zlib.error,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ) as exc:
        raise ValueError(
            f"Invalid .mqdb container at {in_path}: {exc}"
        ) from exc
    return _decode_mqtools_value(data, keep_benchmark_info=keep_benchmark_info)


def read_json(path: str | Path, *, keep_benchmark_info: bool = False) -> Any:
    """Read a JSON file and hydrate embedded `mqtools` objects.

    Automatically detects `QuiverDatabase` (including legacy
    `mqtools_quiver_database_v1` files), `QuiverRecord`, `Quiver`,
    `SeriesResult`, and `DatabaseGraph` schemas.

    Args:
        path (str | Path): Path to the `.json` or `.json.gz` file.
        keep_benchmark_info (bool, optional): Whether to preserve legacy
            benchmark comparison fields on database records. Defaults to
            `False`.

    Returns:
        Any: Hydrated `mqtools` object or Python structure.
    """
    in_path = Path(path)
    raw = in_path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        text = gzip.decompress(raw).decode("utf-8")
    else:
        text = raw.decode("utf-8")
    data = json.loads(text)
    return _decode_mqtools_value(data, keep_benchmark_info=keep_benchmark_info)


def read_csv(path: str | Path) -> QuiverDatabase:
    """Read a CSV file into a `QuiverDatabase`.

    Hydrates full `QuiverRecord` payloads from `record_json` (and database
    metadata from `db_metadata_json`) when exported by `QuiverDatabase.to_csv`,
    while falling back to flat tabular columns (`nodes_json`, `edges_json`,
    `hs_kwargs_json`, `coefficients_json`, `graph_type`, `free_hypers`,
    `double_charge`) for external flat CSV files.

    Args:
        path (str | Path): Path to the `.csv` file.

    Returns:
        QuiverDatabase: Hydrated `QuiverDatabase` instance.
    """
    in_path = Path(path)
    records: list[QuiverRecord] = []
    restored_db_meta: dict[str, Any] | None = None
    with in_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            raw_db_meta = row.get("db_metadata_json")
            if restored_db_meta is None and raw_db_meta:
                dec_meta = _decode_mqtools_value(json.loads(raw_db_meta))
                if isinstance(dec_meta, Mapping):
                    restored_db_meta = dict(dec_meta)

            raw_rec_json = row.get("record_json")
            if raw_rec_json:
                dec_rec = _decode_mqtools_value(json.loads(raw_rec_json))
                if isinstance(dec_rec, QuiverRecord):
                    records.append(dec_rec)
                    continue
                if isinstance(dec_rec, Mapping):
                    records.append(QuiverRecord.from_dict(dec_rec))
                    continue

            nodes = json.loads(row.get("nodes_json") or "[]")
            edges = json.loads(row.get("edges_json") or "[]")
            foldings = json.loads(row.get("foldings_json") or "[]")
            hs_kwargs = _restore_hs_kwargs(
                json.loads(row.get("hs_kwargs_json") or "{}")
            )
            coeffs = json.loads(row.get("coefficients_json") or "[]")
            params = json.loads(row.get("parameters_json") or "{}")
            paper_str = row.get("paper_json")
            if paper_str:
                paper = json.loads(paper_str)
            else:
                paper = {}
                if row.get("arxiv"):
                    paper["arxiv"] = row["arxiv"]
                if row.get("title"):
                    paper["title"] = row["title"]
                if row.get("year"):
                    try:
                        paper["year"] = int(row["year"])
                    except ValueError:
                        # Non-integer year labels (e.g. '2024a') stay strings
                        paper["year"] = row["year"]

            raw_order = row.get("order", "")
            order_val: int | float | None = None
            if raw_order != "":
                try:
                    f_ord = float(raw_order)
                    order_val = int(f_ord) if f_ord.is_integer() else f_ord
                except ValueError:
                    # Non-numeric order cell falls back to coefficient length
                    order_val = None

            raw_el = row.get("elapsed_seconds", "")
            elapsed_val = float(raw_el) if raw_el not in ("", None) else None

            raw_fh = row.get("free_hypers", "")
            free_hypers_val = (
                int(raw_fh) if raw_fh not in ("", None) else 0
            )
            raw_fth = row.get("free_twisted_hypers", "")
            free_twisted_val = (
                int(raw_fth) if raw_fth not in ("", None) else 0
            )
            raw_gt = row.get("graph_type", "")
            if raw_gt:
                graph_type_val = str(raw_gt)
            else:
                has_os_node = any(
                    (
                        any(
                            tok in str(nd).upper()
                            for tok in (
                                "SO(",
                                "USP(",
                                "SPIN(",
                                "PIN",
                                "O+",
                                "O-",
                            )
                        )
                        if isinstance(nd, str)
                        else (
                            isinstance(nd, Mapping)
                            and str(nd.get("algebra", "")) in ("SO", "USp")
                        )
                    )
                    for nd in nodes
                )
                graph_type_val = "OS" if has_os_node else "A"

            raw_dc = row.get("double_charge", "")
            if raw_dc not in ("", None):
                dc_bool = str(raw_dc).strip().lower() in ("true", "1", "yes")
            else:
                dc_bool = bool(hs_kwargs.get("double_charge", False))

            q_dict: dict[str, Any] = {
                "nodes": nodes,
                "edges": edges,
                "graph_type": graph_type_val,
                "free_hypers": free_hypers_val,
                "free_twisted_hypers": free_twisted_val,
            }
            if foldings:
                q_dict["foldings"] = foldings
            if hs_kwargs:
                q_dict["hs_kwargs"] = hs_kwargs

            flat_hs = (
                _coerce_series_field(
                    coeffs,
                    default_branch=str(hs_kwargs.get("branch", "coulomb")),
                    default_order=order_val,
                    double_charge=dc_bool,
                )
                if coeffs
                else None
            )

            records.append(
                QuiverRecord(
                    id=row.get("id") or f"record_{idx}",
                    quiver=q_dict,
                    hilbert_series=flat_hs,
                    label=row.get("label") or "",
                    order=order_val,
                    paper=paper,
                    parameters=params,
                    category=row.get("category") or "",
                    status=row.get("status") or "OK",
                    elapsed_seconds=elapsed_val,
                )
            )
    eff_meta = (
        restored_db_meta
        if restored_db_meta is not None
        else {
            "schema": MQDB_SCHEMA,
            "format_version": MQDB_FORMAT_VERSION,
            "source_file": in_path.name,
        }
    )
    return QuiverDatabase(records, metadata=eff_meta)


def to_pickle(obj: Any, path: str | Path, *, compress: bool = False) -> Path:
    """Serialize an `mqtools` object to a Python pickle file.

    Args:
        obj (Any): Object to pickle.
        path (str | Path): Destination `.pkl` or `.pkl.gz` file path.
        compress (bool, optional): Whether to apply gzip compression
            (automatically enabled if `path` ends with `.gz`). Defaults to
            `False`.

    Returns:
        Path: Resolved destination file path.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if compress or out_path.name.lower().endswith(".gz"):
        raw = gzip.compress(raw, compresslevel=6, mtime=0)
    out_path.write_bytes(raw)
    return out_path


def read_pickle(path: str | Path) -> Any:
    """Read a Python pickle file (plain `.pkl` or gzip-compressed `.pkl.gz`).

    Args:
        path (str | Path): Path to the pickle file.

    Returns:
        Any: Unpickled Python / `mqtools` object.
    """
    in_path = Path(path)
    raw = in_path.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    return pickle.loads(raw)


def load(
    path: str | Path,
    format: str | None = None,
    *,
    keep_benchmark_info: bool = False,
) -> Any:
    """Load an `mqtools` database, quiver, or Hilbert series from disk.

    Automatically detects `.mqdb` magic bytes, `.json` schemas (including
    legacy `mqtools_quiver_database_v1`), `.csv` tables, and `.pkl` files,
    hydrating the contents into live `mqtools` objects.

    Args:
        path (str | Path): Path to the file on disk.
        format (str | None, optional): Explicit format override (`"mqdb"`,
            `"json"`, `"csv"`, `"pkl"`). Auto-detected when `None`. Defaults
            to `None`.
        keep_benchmark_info (bool, optional): Whether to preserve legacy
            benchmark comparison fields on database records. Defaults to
            `False`.

    Returns:
        Any: Hydrated `QuiverDatabase`, `QuiverRecord`, `Quiver`,
        `SeriesResult`, `DatabaseGraph`, or container.

    Raises:
        ValueError: If `format` is unsupported.
    """
    in_path = Path(path)
    if format is not None:
        fmt = _infer_format(in_path, format)
    else:
        head = in_path.read_bytes()[:16]
        if head.startswith(MQDB_MAGIC):
            fmt = "mqdb"
        else:
            fmt = _infer_format(in_path, None)
            if fmt == "mqdb" and head.lstrip().startswith(b"{"):
                fmt = "json"

    if fmt == "mqdb":
        return read_mqdb(in_path, keep_benchmark_info=keep_benchmark_info)
    if fmt == "json":
        return read_json(in_path, keep_benchmark_info=keep_benchmark_info)
    if fmt == "csv":
        return read_csv(in_path)
    if fmt == "pkl":
        return read_pickle(in_path)
    raise ValueError(f"Unsupported format: {fmt!r}")


def convert_database(
    source_path: str | Path,
    target_path: str | Path,
    format: str | None = None,
    *,
    compact: bool = True,
    keep_benchmark_info: bool = False,
    **kwargs: Any,
) -> Path:
    """Convert an `mqtools` database between `.mqdb`, `.json`, `.csv`, `.pkl`.

    Args:
        source_path (str | Path): Input database path (`.mqdb`, `.json`,
            `.csv`, or `.pkl`).
        target_path (str | Path): Destination database path.
        format (str | None, optional): Explicit target format override.
            Inferred from `target_path` extension when `None`. Defaults to
            `None`.
        compact (bool, optional): Whether to serialize standard quiver nodes
            as concise label strings. Defaults to `True`.
        keep_benchmark_info (bool, optional): Whether to retain legacy
            benchmark comparison fields during conversion. Defaults to
            `False`.
        **kwargs (Any): Additional keyword arguments forwarded to `save`.

    Returns:
        Path: Resolved destination file path.
    """
    db = load(source_path, keep_benchmark_info=keep_benchmark_info)
    return save(db, target_path, format=format, compact=compact, **kwargs)


__all__ = [
    "MQDB_FORMAT_VERSION",
    "MQDB_MAGIC",
    "MQDB_SCHEMA",
    "QuiverDatabase",
    "QuiverRecord",
    "convert_database",
    "load",
    "read_csv",
    "read_json",
    "read_mqdb",
    "read_pickle",
    "save",
    "to_pickle",
]
