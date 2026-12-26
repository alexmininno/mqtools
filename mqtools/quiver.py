"""User-facing Quiver class integrating topological, physical, and plot tools.

Extends the core quiver graph representation with methods for computing moduli
space dimensions, balance vectors, unframing operations, and visual rendering.
"""

from __future__ import annotations

import copy
import functools
import inspect
import re
from collections.abc import Mapping, Sequence
from typing import Any, Self

import networkx as nx
import numpy as np

# Re-export QuiverNode and CoreQuiver functionality
from . import analysis, physics, plotting, utils
from .core import (
    CoreQuiver,
    QuiverNode,
    _remap_hs_kwargs,
    _require_int_not_bool,
)


def _quiver_hs_dispatch(mode: str) -> Any:
    """Forward only caller-supplied arguments from `Quiver.*_hs` methods.

    Preserves the decorated method's exact `inspect.signature` via
    `functools.wraps` so `self.hs_kwargs` populates omitted defaults without
    being shadowed by method-level default parameter values.

    Args:
        mode (str): Dispatch target (`"hilbert_series"`, `"coulomb_hs"`,
            `"hall_littlewood_hs"`, `"higgs_hs"`, or `"wreathed_hs"`).

    Returns:
        Any: Method decorator preserving `inspect.signature`.
    """

    def _decorator(fn: Any) -> Any:
        """Wrap `Quiver` method `fn` for signature-preserving dispatch.

        Args:
            fn (Any): Public `Quiver` Hilbert series method stub.

        Returns:
            Any: Wrapped method forwarding explicit caller arguments.
        """
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def _wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
            """Bind explicit arguments on `self` and dispatch to engine.

            Args:
                self (Any): `Quiver` instance.
                *args (Any): Positional arguments passed by the caller.
                **kwargs (Any): Keyword arguments passed by the caller.

            Returns:
                Any: Evaluated Hilbert series or coefficient list.

            Raises:
                ValueError: If an unrecognized `branch` selector is passed to
                    `wreathed_hs`.
            """
            bound = sig.bind_partial(self, *args, **kwargs)
            call_kw = dict(bound.arguments)
            call_kw.pop("self", None)
            extra_kw = dict(call_kw.pop("kwargs", {}))
            call_kw.update(extra_kw)

            if mode == "hilbert_series":
                from .hilbert_series.core import hilbert_series as _hs

                q_kw_hs = getattr(self, "hs_kwargs", None) or {}
                b_hs = str(
                    call_kw.get("branch", q_kw_hs.get("branch", "coulomb"))
                ).strip().lower()
                if b_hs in (
                    "both",
                    "all",
                    "wreathed_both",
                    "wreathed_all",
                ) and (
                    "cyclic_quotient" in call_kw
                    or "baryonic_flux" in call_kw
                    or "method" in call_kw
                    or "cyclic_quotient" in q_kw_hs
                    or "baryonic_flux" in q_kw_hs
                    or "method" in q_kw_hs
                ):
                    cb_only_hs = {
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
                    hb_only_hs = {"max_terms", "verbose", "slansky"}
                    is_w_both = b_hs.startswith("wreathed")
                    cb_b = "wreathed_coulomb" if is_w_both else "coulomb"
                    hb_b = "wreathed_higgs" if is_w_both else "higgs"
                    cb_call = {
                        k: v
                        for k, v in call_kw.items()
                        if k != "branch" and k not in hb_only_hs
                    }
                    hb_call = {
                        k: v
                        for k, v in call_kw.items()
                        if k != "branch" and k not in cb_only_hs
                    }
                    hs_params = inspect.signature(_hs).parameters
                    if "method" in q_kw_hs and "method" in hs_params:
                        hb_call["method"] = "auto"
                    has_var_kw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in hs_params.values()
                    )
                    if not has_var_kw:
                        for opt_k in ("cyclic_quotient", "baryonic_flux"):
                            if (
                                opt_k in cb_call
                                and cb_call[opt_k] is None
                                and opt_k not in hs_params
                            ):
                                cb_call.pop(opt_k, None)
                    return (
                        _hs(self, branch=cb_b, **cb_call),
                        _hs(self, branch=hb_b, **hb_call),
                    )
                return _hs(self, **call_kw)

            if mode in ("coulomb_hs", "hall_littlewood_hs", "higgs_hs"):
                if (
                    "wreathing" in call_kw
                    or "wreath_group" in call_kw
                    or "subgroup" in call_kw
                ):
                    grp = call_kw.pop(
                        "subgroup",
                        call_kw.pop(
                            "wreathing", call_kw.pop("wreath_group", None)
                        ),
                    )
                    call_kw.setdefault("group", grp)
                if mode in ("coulomb_hs", "hall_littlewood_hs"):
                    if mode == "hall_littlewood_hs":
                        call_kw["method"] = "hall_littlewood"
                    from .hilbert_series.branches.coulomb import (
                        hilbert_series_coulomb_branch,
                    )

                    cb_params = inspect.signature(
                        hilbert_series_coulomb_branch
                    ).parameters
                    has_cb_varkw = any(
                        p.kind == inspect.Parameter.VAR_KEYWORD
                        for p in cb_params.values()
                    )
                    if not has_cb_varkw:
                        for opt_k in ("cyclic_quotient", "baryonic_flux"):
                            if (
                                opt_k in call_kw
                                and call_kw[opt_k] is None
                                and opt_k not in cb_params
                            ):
                                call_kw.pop(opt_k, None)
                    return hilbert_series_coulomb_branch(self, **call_kw)
                from .hilbert_series.branches.higgs import (
                    hilbert_series_higgs_branch,
                )

                return hilbert_series_higgs_branch(self, **call_kw)

            if (
                "group" in call_kw
                and isinstance(call_kw["group"], (int, float))
                and not isinstance(call_kw["group"], bool)
            ):
                pos_ord = call_kw.pop("group")
                prev_ord = call_kw.get("order")
                call_kw["order"] = pos_ord
                if prev_ord is not None and not (
                    isinstance(prev_ord, (int, float)) and prev_ord == 10
                ):
                    call_kw["group"] = prev_ord

            if "subgroup" in call_kw and call_kw.get("group") is None:
                sub_g = call_kw.pop("subgroup")
                if sub_g is not None:
                    call_kw["group"] = sub_g
            if "wreathing" in call_kw or "wreath_group" in call_kw:
                w_kw = call_kw.pop(
                    "wreathing", call_kw.pop("wreath_group", None)
                )
                if call_kw.get("group") is None:
                    call_kw["group"] = w_kw

            q_kw = getattr(self, "hs_kwargs", None) or {}
            b_raw = call_kw.pop("branch", q_kw.get("branch", "coulomb"))
            b_str = str(b_raw).strip().lower()

            if b_str in ("higgs", "hb", "wreathed_higgs", "wreathed_hb"):
                eff_cq = call_kw.get(
                    "cyclic_quotient", q_kw.get("cyclic_quotient")
                )
                if eff_cq is not None:
                    raise ValueError(
                        "cyclic_quotient is only supported on the Coulomb "
                        "branch ('coulomb'), not 'higgs'."
                    )
                eff_m = call_kw.get("method", q_kw.get("method"))
                if eff_m not in (None, "auto"):
                    raise ValueError(
                        "method is only supported on the Coulomb branch "
                        "('coulomb'), not 'higgs'."
                    )
                call_kw.pop("cyclic_quotient", None)
                call_kw.pop("method", None)
                from .hilbert_series.branches.higgs import (
                    hilbert_series_higgs_branch_wreathed,
                )

                if "order" in call_kw and call_kw["order"] is not None:
                    call_kw["order"] = int(call_kw["order"])
                return hilbert_series_higgs_branch_wreathed(self, **call_kw)

            if b_str in ("both", "all", "wreathed_both", "wreathed_all"):
                from .hilbert_series.branches.coulomb import (
                    hilbert_series_coulomb_branch_wreathed,
                )
                from .hilbert_series.branches.higgs import (
                    hilbert_series_higgs_branch_wreathed,
                )

                cb_kw = {
                    k: v
                    for k, v in call_kw.items()
                    if k not in ("max_terms", "verbose", "slansky")
                }
                wcb_params = inspect.signature(
                    hilbert_series_coulomb_branch_wreathed
                ).parameters
                if (
                    "cyclic_quotient" in cb_kw
                    and cb_kw["cyclic_quotient"] is None
                    and "cyclic_quotient" not in wcb_params
                ):
                    cb_kw.pop("cyclic_quotient", None)
                hb_kw = {
                    k: v
                    for k, v in call_kw.items()
                    if k
                    not in (
                        "cyclic_quotient",
                        "baryonic_flux",
                        "method",
                        "max_flux",
                        "dp_width_threshold",
                        "dp_state_threshold",
                        "num_cpus",
                        "force_dfs",
                        "half_integer",
                        "parity",
                        "discrete_theta",
                    )
                }
                if "order" in hb_kw and hb_kw["order"] is not None:
                    hb_kw["order"] = int(hb_kw["order"])
                return (
                    hilbert_series_coulomb_branch_wreathed(self, **cb_kw),
                    hilbert_series_higgs_branch_wreathed(self, **hb_kw),
                )

            if b_str in (
                "coulomb",
                "cb",
                "wreathed",
                "wreathed_coulomb",
                "wreathed_cb",
            ):
                from .hilbert_series.branches.coulomb import (
                    hilbert_series_coulomb_branch_wreathed,
                )

                wcb_p = inspect.signature(
                    hilbert_series_coulomb_branch_wreathed
                ).parameters
                if (
                    "cyclic_quotient" in call_kw
                    and call_kw["cyclic_quotient"] is None
                    and "cyclic_quotient" not in wcb_p
                ):
                    call_kw.pop("cyclic_quotient", None)
                return hilbert_series_coulomb_branch_wreathed(self, **call_kw)

            raise ValueError(
                f"Unknown branch={b_raw!r} for wreathed_hs; expected "
                "'coulomb', 'higgs', or 'both'."
            )

        return _wrapped

    return _decorator


class _CallableInt(int):
    """Integer value that can also be called as a zero-argument method."""

    def __call__(self) -> int:
        """Returns the integer value when called as a method.

        Returns:
            int: Evaluated integer value.
        """
        return int(self)


class Quiver(CoreQuiver):
    """Full-featured Quiver class for analytical, physical, and visual logic.

    This class inherits from `CoreQuiver` and acts as the primary user-facing
    class for Quiver representations. It integrates logic from the `physics`,
    `analysis`, and `plotting` modules directly as instance methods.
    """

    def __init__(
        self,
        node_list: list[QuiverNode | int | str | dict] | dict[str, Any] | str,
        edges_list: list[tuple[int, int] | tuple[int, int, int | tuple] | Any]
        | None = None,
        strict: bool = False,
        graph_type: str = "A",
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> None:
        """Initializes the Quiver, computing node excesses and connectivity.

        Args:
            node_list (list[QuiverNode | int | str | dict] | dict | str): Node
                specifications defining gauge algebras, ranks, and flavor
                types, a serialized quiver dictionary, or a linear quiver
                string (e.g. `"[3]-(2)-(1)"`) when `edges_list` is omitted.
            edges_list (list[tuple | Any] | None): Edge connections and
                associated hypermultiplet multiplicities. Optional when
                `node_list` is a string or dictionary.
            strict (bool): If True, raises on underbalanced gauge
                nodes. Defaults to False.
            graph_type (str): Dynkin classification or family identifier
                (e.g., `'A'`, `'B'`, `'C'`, `'D'`). Defaults to `'A'`.
            hyperedges (Sequence[Any] | None, optional): Optional sequence of
                multi-node hyperedge specifications (e.g. trifundamental or
                p-fundamental hypermultiplets or half-hypermultiplets).
                Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluation across Coulomb,
                Higgs, and wreathed branches (e.g. `branch`, `wreathed`,
                `group`, `subgroup`, `generators`, `refined`,
                `unrefine_nodes`, `fugacities`, `decoupling_node`,
                `double_charge`, `half_integer`, `cyclic_quotient`,
                `baryonic_flux`, `ungauge_mode`, `lattice_constraints`,
                `discrete_gauging`, `max_flux`, `slansky`). Defaults to None.
            free_hypers (int, optional): Number of decoupled Higgs-branch free
                hypermultiplets (`>= 0`) accompanying the quiver. Contributes
                `+free_hypers` to `dim_hb` and convolved free-hyper series to
                `higgs_hs`. Defaults to 0.
            free_twisted_hypers (int, optional): Number of decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`).
                Contributes `+free_twisted_hypers` to `dim_cb` and convolved
                free-hyper series to `coulomb_hs`. Defaults to 0.
            free_hypers_quotient (Any, optional): Optional finite abelian
                symplectic quotient specification acting on `free_hypers`.
                Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional finite
                abelian symplectic quotient specification acting on
                `free_twisted_hypers`. Defaults to `None`.

        Raises:
            TypeError: If `free_hypers` or `free_twisted_hypers` is a boolean
                or non-integer, or if a node, edge, or quotient specification
                has an unsupported type.
            ValueError: If `node_list` is a string while `edges_list` is also
                supplied, if `free_hypers < 0` or `free_twisted_hypers < 0`,
                if a quiver string, quotient, or edge specification is invalid,
                or if `strict=True` fails on underbalanced nodes.
        """
        from .core import _normalize_free_sector_quotient

        fh_explicit = _require_int_not_bool(free_hypers, "free_hypers")
        if fh_explicit < 0:
            raise ValueError(
                f"free_hypers must be non-negative, got {free_hypers}"
            )
        fth_explicit = _require_int_not_bool(
            free_twisted_hypers, "free_twisted_hypers"
        )
        if fth_explicit < 0:
            raise ValueError(
                "free_twisted_hypers must be non-negative, "
                f"got {free_twisted_hypers}"
            )
        parsed_from_str = False
        if isinstance(node_list, str):
            if edges_list is not None:
                raise ValueError(
                    "Cannot pass explicit edges_list when node_list is a "
                    "quiver string specification."
                )
            (
                parsed_nodes,
                parsed_edges,
                parsed_fh,
                parsed_fth,
                parsed_fh_q,
                parsed_fth_q,
            ) = utils._parse_quiver_string_with_free_sectors(node_list)
            node_list = parsed_nodes
            edges_list = parsed_edges
            free_hypers = fh_explicit + parsed_fh
            free_twisted_hypers = fth_explicit + parsed_fth
            if free_hypers_quotient is not None and parsed_fh_q is not None:
                if (
                    _normalize_free_sector_quotient(
                        free_hypers_quotient, n_hypers=free_hypers
                    )
                    != parsed_fh_q
                ):
                    raise ValueError(
                        "Explicit free_hypers_quotient conflicts with quiver "
                        f"string {node_list!r}."
                    )
            elif parsed_fh_q is not None:
                free_hypers_quotient = parsed_fh_q
            if (
                free_twisted_hypers_quotient is not None
                and parsed_fth_q is not None
            ):
                if (
                    _normalize_free_sector_quotient(
                        free_twisted_hypers_quotient,
                        n_hypers=free_twisted_hypers,
                    )
                    != parsed_fth_q
                ):
                    raise ValueError(
                        "Explicit free_twisted_hypers_quotient conflicts with "
                        f"quiver string {node_list!r}."
                    )
            elif parsed_fth_q is not None:
                free_twisted_hypers_quotient = parsed_fth_q
            parsed_from_str = True
        else:
            free_hypers = fh_explicit
            free_twisted_hypers = fth_explicit
            if edges_list is None and not isinstance(node_list, dict):
                edges_list = []

        super().__init__(
            node_list,
            edges_list,
            graph_type=graph_type,
            hyperedges=hyperedges,
            hs_kwargs=hs_kwargs,
            free_hypers=free_hypers,
            free_twisted_hypers=free_twisted_hypers,
            free_hypers_quotient=free_hypers_quotient,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )
        if parsed_from_str and not self.graph.graph.get("decoration_groups"):
            dec_buckets: dict[str, list[int]] = {}
            for nid in sorted(self.graph.nodes()):
                dec_id = self.graph.nodes[nid]["data"].decoration
                if dec_id is not None:
                    dec_buckets.setdefault(dec_id, []).append(nid)
            self.graph.graph["decoration_groups"] = [
                {"id": gid, "nodes": tuple(g_nids), "color": None}
                for gid, g_nids in dec_buckets.items()
                if len(g_nids) >= 2
            ]
        self.compute_excess()
        self.compute_connection()

        self.validate_excess(strict=strict)

    def interacting_quiver(self) -> Quiver:
        """Return a deep copy with all decoupled free-hyper sectors cleared.

        Returns:
            Quiver: Deep copy of `self` with `free_hypers == 0`,
            `free_twisted_hypers == 0`, and `None` free-sector quotients.
        """
        return super().interacting_quiver()

    def add_node(
        self, node_spec: QuiverNode | int | str | dict[str, Any]
    ) -> int:
        """Append a gauge or flavor node and refresh excess and connectivity.

        Inserts `node_spec` at the next contiguous integer vertex index
        (`max(self.graph.nodes()) + 1` when non-empty, else `0`), recomputes
        node excess numbers and connected-component cluster assignments, and
        returns the new vertex identifier.

        Args:
            node_spec (QuiverNode | int | str | dict[str, Any]): `QuiverNode`
                instance, integer Cartan rank `r` for a `U(r)` gauge node,
                node string parsed via `QuiverNode.from_str`, or `QuiverNode`
                keyword dictionary.

        Returns:
            int: Newly assigned integer vertex identifier.
        """
        new_id = super().add_node(node_spec)
        self.compute_excess()
        self.compute_connection()
        return new_id

    def remove_node(
        self,
        node_id: int,
        *,
        reindex: bool = True,
        inplace: bool = True,
    ) -> Self:
        """Remove a vertex, update hyperedges/options, and refresh invariants.

        Prunes `node_id` together with all incident 2-node edges, self-loops,
        and multi-node `hyperedges`, compacts (when `reindex=True`) or filters
        (when `reindex=False`) node-indexed `hs_kwargs` entries, and refreshes
        `compute_excess()` and `compute_connection()`.

        Args:
            node_id (int): Target integer vertex index to remove.
            reindex (bool, optional): If `True`, relabel surviving vertices to
                `0..n-1` in sorted order. Defaults to `True`.
            inplace (bool, optional): If `True`, mutate `self` in place and
                return `self`; otherwise return a modified copy. Defaults to
                `True`.

        Returns:
            Self: Modified quiver with updated excess and connectivity.
        """
        target = super().remove_node(node_id, reindex=reindex, inplace=inplace)
        target.compute_excess()
        target.compute_connection()
        return target

    def add_edge(
        self,
        u_or_spec: Any,
        v_or_mult: Any = None,
        weight: Any = 1,
        *,
        charges: Sequence[int] | None = None,
        matter: str | None = None,
        reps: Sequence[str | None] | None = None,
    ) -> Quiver:
        """Add a 2-node edge, self-loop, or multi-node hyperedge to the quiver.

        Args:
            u_or_spec (Any): First endpoint node index `u`, node sequence
                `[u_1, ..., u_p]`, or complete edge/hyperedge specification.
            v_or_mult (Any, optional): Second endpoint node index `v` (when
                `u_or_spec` is an integer node index) or hyperedge multiplicity
                (when `u_or_spec` is a node sequence). Defaults to `None`.
            weight (Any, optional): Edge weight or multiplicity when adding a
                2-node edge `(u, v, weight)`. Defaults to `1`.
            charges (Sequence[int] | None, optional): Per-leg charges when
                adding a hyperedge. Defaults to `None`.
            matter (str | None, optional): Matter content (`"full"` or
                `"half"`) when adding a hyperedge. Defaults to `None`.
            reps (Sequence[str | None] | None, optional): Per-leg
                representations when adding a hyperedge. Defaults to `None`.

        Returns:
            Quiver: `self` with updated excess numbers and connectivity.
        """
        super().add_edge(
            u_or_spec,
            v_or_mult=v_or_mult,
            weight=weight,
            charges=charges,
            matter=matter,
            reps=reps,
        )
        self.compute_excess()
        self.compute_connection()
        return self

    def add_hyperedge(
        self,
        nodes: Sequence[int] | dict[str, Any],
        multiplicity: int = 1,
        charges: Sequence[int] | None = None,
        matter: str = "full",
        reps: Sequence[str | None] | None = None,
        kind: str | None = None,
    ) -> Quiver:
        """Add a multi-node hypermultiplet or half-hypermultiplet hyperedge.

        Args:
            nodes (Sequence[int] | dict[str, Any]): Ordered sequence of `>= 2`
                node indices `(u_1, ..., u_p)` or a full hyperedge dictionary.
            multiplicity (int, optional): Number of copies of the hyperedge.
                Defaults to 1.
            charges (Sequence[int] | None, optional): Per-leg charges
                `(q_1, ..., q_p)`. Defaults to `(1, ..., 1)`.
            matter (str, optional): `"full"` for a full hypermultiplet or
                `"half"` for a half-hypermultiplet. Defaults to `"full"`.
            reps (Sequence[str | None] | None, optional): Per-leg
                representation labels (`"fundamental"`, `"adjoint"`,
                `"antisymmetric"`, `"symmetric"`, `"determinant"`, etc.).
                Defaults to `("fundamental", ..., "fundamental")`.
            kind (str | None, optional): Alias for `matter` (`"full"` or
                `"half"`). Defaults to `None`.

        Returns:
            Quiver: `self` with updated excess numbers and connectivity.
        """
        super().add_hyperedge(
            nodes,
            multiplicity=multiplicity,
            charges=charges,
            matter=matter,
            reps=reps,
            kind=kind,
        )
        self.compute_excess()
        self.compute_connection()
        return self

    def add_matter(
        self,
        node: int,
        rep: str = "adjoint",
        count: int = 1,
        *,
        charge: int = 1,
        traceless: bool = False,
        flavor_algebra: str = "U",
    ) -> Quiver:
        """Attach `count` hypermultiplets in representation `rep` to `node`.

        For single-node rank-2 or abelian representations (`"adjoint"`,
        `"antisymmetric"`, `"symmetric"`, `"determinant"`), merges the matter
        channel into the self-loop on `(node, node)`. For `"fundamental"` or
        `"antifundamental"`, appends a new flavor node `[flavor_algebra(count)]`
        linked to `node`. Automatically refreshes node excess numbers and
        connected components.

        Args:
            node (int): Target gauge node index in `self.graph`.
            rep (str, optional): Representation identifier (`"adjoint"` /
                `"adj"`, `"antisymmetric"` / `"asym"`, `"symmetric"` /
                `"sym"`, `"determinant"` / `"det"`, `"fundamental"` /
                `"fund"`, or `"antifundamental"` / `"antifund"`). Defaults to
                `"adjoint"`.
            count (int, optional): Number of hypermultiplets `>= 1` to add.
                Defaults to 1.
            charge (int, optional): Abelian or U(1) baryonic charge `q` of the
                hypermultiplet channel. Defaults to 1.
            traceless (bool, optional): If True, removes the neutral trace
                singlet from `"adjoint"`, `"antisymmetric"`, or `"symmetric"`
                self-loop channels. Defaults to False.
            flavor_algebra (str, optional): Flavor node algebra (`"U"`,
                `"SO"`, `"USp"`) used when `rep` is `"fundamental"` or
                `"antifundamental"`. Defaults to `"U"`.

        Returns:
            Quiver: `self` with updated excess numbers and connectivity.
        """
        super().add_matter(
            node,
            rep=rep,
            count=count,
            charge=charge,
            traceless=traceless,
            flavor_algebra=flavor_algebra,
        )
        self.compute_excess()
        self.compute_connection()
        return self

    @classmethod
    def from_string(
        cls,
        spec: str,
        strict: bool = False,
        graph_type: str = "A",
        *,
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> Quiver:
        """Construct a Quiver from a concise ASCII string notation.

        Supports:
        * Gauge nodes `(2)`, `(U(2))`, `(U(3)/Z3)`, `(SU(3))`, `(PSU(3))`,
          `(SU(4)/Z2)`, orthogonal/Pin global forms `(SO(5))`, `(Spin(7))`,
          `(O(2))`, `(O+(4))`, `(O-(4))`, `(Pin+(4))`, `(Pin-(6))`,
          symplectic `(USp(4))`, and exceptional `(G2)`, `(F4)`, `(E6)`,
          `(E6_Ad)`, `(E7)`, `(E7_Ad)`, `(E8)`.
        * Standalone flavor nodes `[3]`, `[U(3)]`, `[PSU(3)]`, `[SO(8)]`,
          `[E6_Ad]` and inline flavor attachments `([M])` such as `(2)([3])`
          or `(USp(2))([SO(4)])`.
        * Self-loops `@`, `@m`, and representation/traceless/charged suffixes
          `@adj`, `@asym`, `@sym`, `@det`, `@tradj`, `@(q=2)`.
        * Edge connectors `-` (single), `=` (double), `===` (triple), `=m=`
          (multiplicity `m`), and non-simply-laced bonds `~k~`, `<=k=`,
          `=k=>`, `=(q_u,q_v)=`, `=mx(q_u,q_v)=`, or `=... + ...=`.
        * Decoupled singlet suffixes `+ k free` and `+ k twisted_free` with
          optional abelian quotients `/ Z{k}`, `/ (Z{k1} x Z{k2})`, or
          `{quot=...}`.

        Args:
            spec (str): Quiver specification string.
            strict (bool): If True, raises on underbalanced gauge nodes.
                Defaults to False.
            graph_type (str): Quiver family label. Defaults to `"A"`.
            hyperedges (Sequence[Any] | None, optional): Additional multi-node
                hyperedge specifications merged onto the parsed quiver.
                Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluators. Defaults to
                None.
            free_hypers (int, optional): Additional decoupled Higgs-branch free
                hypermultiplets (`>= 0`) added to any `+ k free` count parsed
                from `spec`. Defaults to 0.
            free_twisted_hypers (int, optional): Additional decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`) added to
                any `+ k twisted_free` count parsed from `spec`. Defaults to 0.
            free_hypers_quotient (Any, optional): Optional abelian quotient on
                `free_hypers`. Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional abelian
                quotient on `free_twisted_hypers`. Defaults to `None`.

        Returns:
            Quiver: Constructed quiver instance.

        Raises:
            TypeError: If `free_hypers` or `free_twisted_hypers` is a boolean
                or non-integer, or if a quotient specification has an invalid
                type.
            ValueError: If `free_hypers < 0`, `free_twisted_hypers < 0`, `spec`
                or a quotient is malformed, or `strict=True` fails on
                underbalanced gauge nodes.
        """
        return cls(
            spec,
            strict=strict,
            graph_type=graph_type,
            hyperedges=hyperedges,
            hs_kwargs=hs_kwargs,
            free_hypers=free_hypers,
            free_twisted_hypers=free_twisted_hypers,
            free_hypers_quotient=free_hypers_quotient,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )

    from_str = from_string

    @classmethod
    def linear(
        cls,
        nodes: list[int | str | QuiverNode | dict],
        flavors: dict[int, int | str | QuiverNode | list] | None = None,
        edges: list[int | tuple[int, int]] | None = None,
        strict: bool = False,
        graph_type: str = "A",
        *,
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> Quiver:
        """Construct a linear chain quiver with optional flavors and weights.

        Args:
            nodes (list[int | str | QuiverNode | dict]): Sequence of spine
                nodes along the chain.
            flavors (dict[int, int | str | QuiverNode | list] | None): Optional
                mapping `{spine_idx: flavor_spec}` attaching flavor nodes to
                specific spine positions. Defaults to None.
            edges (list[int | tuple[int, int]] | None): Optional list of
                `len(nodes) - 1` edge weights along the spine. Defaults to 1
                on every link.
            strict (bool): If True, raises on underbalanced gauge nodes.
                Defaults to False.
            graph_type (str): Quiver family label. Defaults to `"A"`.
            hyperedges (Sequence[Any] | None, optional): Optional multi-node
                hyperedge specifications. Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluators. Defaults to
                None.
            free_hypers (int, optional): Number of decoupled Higgs-branch free
                hypermultiplets (`>= 0`). Defaults to 0.
            free_twisted_hypers (int, optional): Number of decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`). Defaults
                to 0.
            free_hypers_quotient (Any, optional): Optional abelian quotient on
                `free_hypers`. Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional abelian
                quotient on `free_twisted_hypers`. Defaults to `None`.

        Returns:
            Quiver: Constructed linear quiver.

        Raises:
            TypeError: If `nodes` is a string/bytes or a node/flavor entry has
                an unsupported type (such as `bool` or `float`).
            ValueError: If `edges` length does not match `len(nodes) - 1`, a
                flavor attachment index is out of range, or `free_hypers < 0`.
        """
        if isinstance(nodes, (str, bytes)):
            raise TypeError(
                "Quiver.linear nodes must be a sequence of node specs, "
                "not a string or bytes."
            )
        node_list: list[Any] = list(nodes)
        n_spine = len(node_list)
        if edges is not None and len(edges) != max(0, n_spine - 1):
            raise ValueError(
                f"Expected {max(0, n_spine - 1)} spine edge weights, "
                f"got {len(edges)}."
            )
        edge_list: list[tuple[int, int, Any]] = []
        for i in range(n_spine - 1):
            w = edges[i] if edges is not None else 1
            edge_list.append((i, i + 1, w))

        if flavors:
            for spine_idx, f_spec in flavors.items():
                if not (0 <= spine_idx < n_spine):
                    raise ValueError(
                        f"Flavor attachment index {spine_idx} out of range "
                        f"[0, {n_spine - 1}]."
                    )
                specs = f_spec if isinstance(f_spec, list) else [f_spec]
                for item in specs:
                    if isinstance(item, QuiverNode):
                        fnode = copy.copy(item)
                        fnode.is_flavor = True
                    elif isinstance(item, (int, np.integer)) and not isinstance(
                        item, bool
                    ):
                        fnode = QuiverNode(N=int(item), is_flavor=True)
                    elif isinstance(item, str):
                        fnode = QuiverNode.from_str(item)
                        fnode.is_flavor = True
                    elif isinstance(item, dict):
                        fnode = QuiverNode(**{**item, "is_flavor": True})
                    else:
                        raise TypeError(f"Unsupported flavor spec {item!r}.")
                    f_idx = len(node_list)
                    node_list.append(fnode)
                    edge_list.append((spine_idx, f_idx, 1))

        return cls(
            node_list,
            edge_list,
            strict=strict,
            graph_type=graph_type,
            hyperedges=hyperedges,
            hs_kwargs=hs_kwargs,
            free_hypers=free_hypers,
            free_twisted_hypers=free_twisted_hypers,
            free_hypers_quotient=free_hypers_quotient,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )

    @classmethod
    def star(
        cls,
        center: int | str | QuiverNode | dict,
        legs: list[list[int | str | QuiverNode | dict]],
        strict: bool = False,
        graph_type: str = "A",
        *,
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> Quiver:
        """Construct a star-shaped quiver with a central node and outward legs.

        Args:
            center (int | str | QuiverNode | dict): Central node specification
                (placed at node index 0).
            legs (list[list[int | str | QuiverNode | dict]]): List of legs,
                each ordered outward from the neighbor of the central node to
                the leaf.
            strict (bool): If True, raises on underbalanced gauge nodes.
                Defaults to False.
            graph_type (str): Quiver family label. Defaults to `"A"`.
            hyperedges (Sequence[Any] | None, optional): Optional multi-node
                hyperedge specifications. Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluators. Defaults to
                None.
            free_hypers (int, optional): Number of decoupled Higgs-branch free
                hypermultiplets (`>= 0`). Defaults to 0.
            free_twisted_hypers (int, optional): Number of decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`). Defaults
                to 0.
            free_hypers_quotient (Any, optional): Optional abelian quotient on
                `free_hypers`. Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional abelian
                quotient on `free_twisted_hypers`. Defaults to `None`.

        Returns:
            Quiver: Constructed star-shaped quiver.
        """
        node_list: list[Any] = [center]
        edge_list: list[tuple[int, int, int]] = []
        for leg in legs:
            prev_idx = 0
            for item in leg:
                cur_idx = len(node_list)
                node_list.append(item)
                edge_list.append((prev_idx, cur_idx, 1))
                prev_idx = cur_idx
        return cls(
            node_list,
            edge_list,
            strict=strict,
            graph_type=graph_type,
            hyperedges=hyperedges,
            hs_kwargs=hs_kwargs,
            free_hypers=free_hypers,
            free_twisted_hypers=free_twisted_hypers,
            free_hypers_quotient=free_hypers_quotient,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )

    @classmethod
    def affine(
        cls,
        label: str | tuple[str, int],
        rank_or_scale: int | None = None,
        scale: int | None = None,
        *,
        n: int | None = None,
        k: int | None = None,
        twist: int = 1,
    ) -> Quiver:
        """Construct an untwisted or twisted affine Dynkin quiver.

        Supports `Quiver.affine("D4", scale=2)`, `Quiver.affine("D", 4, k=2)`,
        `Quiver.affine("D4", twist=2)`, `Quiver.affine("D4^(2)")`, and physics
        group names such as `Quiver.affine("SU(4)")`.

        Args:
            label (str | tuple[str, int]): Affine Dynkin label (e.g. `"A3"`,
                `"D4"`, `"E6"`, `"E6^(1)"`, `"D4^(2)"`, `"SU(4)"`), Cartan
                series letter (`"A"`, `"D"`, `"E"`), or `(family, rank)` pair.
            rank_or_scale (int | None, optional): Either the Cartan rank (when
                `label` is a bare series letter like `"D"`) or the
                multiplicative scale factor (when `label` includes the rank
                like `"D4"`). Defaults to `None` (`1` when scale).
            scale (int | None, optional): Explicit multiplicative scale factor
                applied to all node ranks. Defaults to `None`.
            n (int | None, optional): Explicit Cartan rank override when
                `label` is a series letter. Defaults to `None`.
            k (int | None, optional): Alias for `scale`. Defaults to `None`.
            twist (int, optional): Affine Kac diagram twist `r in {1, 2, 3}`.
                Defaults to `1`.

        Returns:
            Quiver: Affine Dynkin magnetic quiver.

        Raises:
            ValueError: If the scale factor, twist, or Dynkin label is invalid.
        """
        from .generation.dynkin import AffineDynkinQuivers

        if k is not None:
            scale = k
        if isinstance(label, tuple):
            n_val = n
            eff_scale = (
                (1 if rank_or_scale is None else rank_or_scale)
                if scale is None
                else scale
            )
            return AffineDynkinQuivers.get(
                label, n=n_val, k=eff_scale, twist=twist
            )
        clean = re.sub(r"\^\(\d+\)$", "", label.strip()).strip()
        if n is not None:
            n_val = n
            eff_scale = (
                (1 if rank_or_scale is None else rank_or_scale)
                if scale is None
                else scale
            )
        elif re.match(r"^[A-Za-z_]+$", clean):
            if rank_or_scale is None:
                raise ValueError(
                    f"Cartan rank must be provided for series label {label!r}."
                )
            n_val = rank_or_scale
            eff_scale = 1 if scale is None else scale
        else:
            n_val = None
            eff_scale = (
                (1 if rank_or_scale is None else rank_or_scale)
                if scale is None
                else scale
            )
        return AffineDynkinQuivers.get(
            label, n=n_val, k=eff_scale, twist=twist
        )

    @classmethod
    def from_dynkin(
        cls,
        algebra: str,
        affine: bool = False,
        k: int = 1,
        *,
        n: int | None = None,
        unit_ranks: bool = False,
    ) -> Quiver:
        """Construct a quiver from a finite or affine Dynkin diagram.

        Matches `mqtools.dynkin_quiver` by constructing the finite Dynkin
        quiver by default (`affine=False`), while `affine=True`, an explicit
        `"^(1)"` suffix (e.g. `"E6^(1)"`), or `Quiver.affine(algebra)`
        constructs the untwisted affine Dynkin quiver.

        Args:
            algebra (str): Lie algebra or group label such as `"A3"`,
                `"D4"`, `"E6"`, `"E6^(1)"`, or `"SU(4)"`.
            affine (bool): If True (or if `algebra` contains `"^(1)"`),
                construct the untwisted affine Dynkin quiver; if False,
                construct the finite Dynkin quiver (with dual Kac comarks by
                default, or unit ranks when `unit_ranks=True`). Defaults to
                False.
            k (int): Rank scaling factor. Defaults to 1.
            n (int | None): Optional Cartan rank when `algebra` is a series
                letter. Defaults to None.
            unit_ranks (bool): If True (with `affine=False`), assign unit rank
                `1` (scaled by `k`) to every node of the finite Dynkin quiver.
                Defaults to False.

        Returns:
            Quiver: The resulting Dynkin quiver.
        """
        from .generation.dynkin import dynkin_quiver

        eff_affine = affine or (
            isinstance(algebra, str) and "^(1)" in algebra
        )
        return dynkin_quiver(
            algebra, n=n, affine=eff_affine, k=k, unit_ranks=unit_ranks
        )

    @classmethod
    def from_adjacency(
        cls,
        adj_matrix: Any,
        nodes: list[QuiverNode | int | str | dict[str, Any]],
        strict: bool = False,
        graph_type: str = "A",
        *,
        hyperedges: Sequence[Any] | None = None,
        hs_kwargs: dict[str, Any] | None = None,
        free_hypers: int = 0,
        free_twisted_hypers: int = 0,
        free_hypers_quotient: Any = None,
        free_twisted_hypers_quotient: Any = None,
    ) -> Quiver:
        """Construct a Quiver from a 2D adjacency matrix and a node list.

        Supports numeric weights (with `0` or `np.inf` denoting absent
        edges, and diagonal entries encoding self-loops) as well as 2-tuples
        `(q_u, q_v)` for directed hypermultiplet charges.

        Args:
            adj_matrix (Any): Square 2D list or NumPy array of edge weights or
                charge tuples `(q_u, q_v)`.
            nodes (list[QuiverNode | int | str | dict[str, Any]]): Node
                specifications corresponding to the rows/columns of
                `adj_matrix`.
            strict (bool): If True, raises on underbalanced gauge nodes.
                Defaults to False.
            graph_type (str): Quiver family label. Defaults to `"A"`.
            hyperedges (Sequence[Any] | None, optional): Optional multi-node
                hyperedge specifications. Defaults to None.
            hs_kwargs (dict[str, Any] | None, optional): Default keyword
                arguments forwarded to Hilbert series evaluators. Defaults to
                None.
            free_hypers (int, optional): Number of decoupled Higgs-branch free
                hypermultiplets (`>= 0`). Defaults to 0.
            free_twisted_hypers (int, optional): Number of decoupled
                Coulomb-branch free twisted hypermultiplets (`>= 0`). Defaults
                to 0.
            free_hypers_quotient (Any, optional): Optional abelian quotient on
                `free_hypers`. Defaults to `None`.
            free_twisted_hypers_quotient (Any, optional): Optional abelian
                quotient on `free_twisted_hypers`. Defaults to `None`.

        Returns:
            Quiver: Constructed Quiver instance.

        Raises:
            ValueError: If `adj_matrix` is not a square `len(nodes) x
                len(nodes)` matrix, `free_hypers < 0`, or `strict=True` fails
                on underbalanced nodes.
        """
        import math

        rows = [list(row) for row in adj_matrix]
        node_seq = list(nodes)
        n = len(node_seq)
        if len(rows) != n or any(len(r) != n for r in rows):
            raise ValueError(
                f"adj_matrix must be an {n}x{n} square matrix matching "
                f"len(nodes)={n}."
            )

        def _scalar_weight(entry: Any) -> int:
            """Extract a non-negative integer edge weight from a matrix entry.

            Args:
                entry (Any): Scalar matrix cell (`None`, `np.inf`, or number).

            Returns:
                int: Rounded non-negative integer weight (`0` if absent).

            Raises:
                ValueError: If `entry` is finite and negative.
            """
            if entry is None:
                return 0
            val = float(entry)
            if math.isinf(val) or math.isnan(val):
                return 0
            if val < 0:
                raise ValueError(
                    f"Adjacency matrix entry cannot be negative, got {entry!r}."
                )
            return int(round(val))

        edges: list[tuple[int, int, Any]] = []
        for i in range(n):
            diag = rows[i][i]
            if isinstance(diag, (tuple, list)) and len(diag) == 2:
                q_u, q_v = int(diag[0]), int(diag[1])
                if q_u > 0 and q_v > 0:
                    edges.append((i, i, (1, q_u, q_v)))
            else:
                w_ii = _scalar_weight(diag)
                if w_ii > 0:
                    edges.append((i, i, w_ii))
            for j in range(i + 1, n):
                e_ij = rows[i][j]
                e_ji = rows[j][i]
                if isinstance(e_ij, (tuple, list)) and len(e_ij) == 2:
                    q_u, q_v = int(e_ij[0]), int(e_ij[1])
                    if q_u != 0 and q_v != 0:
                        edges.append((i, j, (q_u, q_v)))
                elif isinstance(e_ji, (tuple, list)) and len(e_ji) == 2:
                    q_v, q_u = int(e_ji[0]), int(e_ji[1])
                    if q_u != 0 and q_v != 0:
                        edges.append((i, j, (q_u, q_v)))
                else:
                    w_ij = _scalar_weight(e_ij)
                    w_ji = _scalar_weight(e_ji)
                    if w_ij > 0 and w_ji > 0:
                        if w_ij == w_ji:
                            edges.append((i, j, w_ij))
                        else:
                            g = math.gcd(w_ij, w_ji)
                            edges.append((i, j, (g, w_ij // g, w_ji // g)))
                    elif w_ij > 0 or w_ji > 0:
                        edges.append((i, j, max(w_ij, w_ji)))
        return cls(
            node_seq,
            edges,
            strict=strict,
            graph_type=graph_type,
            hyperedges=hyperedges,
            hs_kwargs=hs_kwargs,
            free_hypers=free_hypers,
            free_twisted_hypers=free_twisted_hypers,
            free_hypers_quotient=free_hypers_quotient,
            free_twisted_hypers_quotient=free_twisted_hypers_quotient,
        )

    @classmethod
    def t_rho_sigma(
        cls,
        rho: list[int] | int | None = None,
        sigma: list[int] | None = None,
        algebra: str = "SU",
        n: int | None = None,
        framed: bool = True,
        *,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
    ) -> Quiver:
        """Construct a T_rho^sigma[G] magnetic quiver for classical G.

        Args:
            rho (list[int] | int | None): Electric partition rho, or integer
                group parameter N for T[G] with trivial partitions.
            sigma (list[int] | None): Magnetic partition sigma. Defaults to
                the trivial partition when omitted.
            algebra (str): Classical group or Cartan identifier
                (`"SU"`/`"A"`, `"SO_even"`/`"D"`, `"USp"`/`"C"`,
                `"SO_odd"`/`"B"`, `"USp_prime"`, or explicit group
                labels such as `"SU(4)"`). Defaults to `"SU"`.
            n (int | None): Optional group parameter N (or 2N / 2N+1).
            framed (bool): If True, retains flavor nodes; if False (supported
                only for unitary `"SU"` quivers), unframes the resulting
                quiver. Defaults to True.
            ortho_global_form: Global group form for orthogonal gauge nodes on
                orthosymplectic families (`None` / `"SO"` default, `"O+"` for
                Variant (I), or a per-node sequence/mapping). Defaults to
                `None`.
            flavor_global_form: Global group form for orthogonal flavor nodes
                on orthosymplectic families. Defaults to `None`.

        Returns:
            Quiver: The T_rho^sigma[G] magnetic quiver.

        Raises:
            ValueError: If `algebra` or global-form arguments are invalid.
        """
        from .generation.t_rho_sigma import t_rho_sigma as _t_rho_sigma

        return _t_rho_sigma(
            rho=rho,
            sigma=sigma,
            algebra=algebra,
            n=n,
            framed=framed,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )

    @classmethod
    def t_su(
        cls,
        rho: list[int] | int,
        sigma: list[int] | None = None,
        _sigma: list[int] | None = None,
        *,
        n: int | None = None,
    ) -> Quiver:
        """Construct the unitary T_rho^sigma[SU(N)] quiver.

        Args:
            rho (list[int] | int): Partition rho of N, or integer N.
            sigma (list[int] | None): Partition sigma of N. Defaults to
                `[1^N]` when omitted.
            _sigma (list[int] | None): Optional third positional argument for
                sigma in the legacy (N, rho, sigma) calling convention when the
                first argument is an integer N.
            n (int | None): Optional explicit N validation parameter.

        Returns:
            Quiver: The T_rho^sigma[SU(N)] magnetic quiver.
        """
        from .generation.t_rho_sigma import t_su as _t_su

        return _t_su(rho, sigma, _sigma, n=n)

    @classmethod
    def t_so_even(
        cls,
        rho: list[int] | int,
        sigma: list[int] | None = None,
        _sigma: list[int] | None = None,
        *,
        n: int | None = None,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
    ) -> Quiver:
        """Construct the T_rho^sigma[SO(2n)] magnetic quiver.

        Args:
            rho (list[int] | int): D-partition rho of 2n, or even integer
                2n.
            sigma (list[int] | None): D-partition sigma of 2n. Defaults to
                `[1^(2n)]` when omitted.
            _sigma (list[int] | None): Optional third positional argument for
                sigma in the legacy (N, rho, sigma) calling convention when the
                first argument is an integer N.
            n (int | None): Optional explicit 2n validation parameter.
            ortho_global_form: Global group form for orthogonal gauge nodes.
                Defaults to `None`.
            flavor_global_form: Global group form for orthogonal flavor nodes.
                Defaults to `None`.

        Returns:
            Quiver: The T_rho^sigma[SO(2n)] magnetic quiver.
        """
        from .generation.t_rho_sigma import t_so_even as _t_so_even

        return _t_so_even(
            rho,
            sigma,
            _sigma,
            n=n,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )

    @classmethod
    def t_usp(
        cls,
        rho: list[int] | int,
        sigma: list[int] | None = None,
        _sigma: list[int] | None = None,
        *,
        n: int | None = None,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
    ) -> Quiver:
        """Construct the T_rho^sigma[USp(2n)] magnetic quiver.

        Args:
            rho (list[int] | int): B-partition rho of 2n + 1, or integer
                2n (or 2n + 1).
            sigma (list[int] | None): C-partition sigma of 2n. Defaults to
                `[1^(2n)]` when omitted.
            _sigma (list[int] | None): Optional third positional argument for
                sigma in the legacy (N, rho, sigma) calling convention when the
                first argument is an integer N.
            n (int | None): Optional explicit rank validation parameter.
            ortho_global_form: Global group form for orthogonal gauge nodes.
                Defaults to `None`.
            flavor_global_form: Global group form for orthogonal flavor nodes.
                Defaults to `None`.

        Returns:
            Quiver: The T_rho^sigma[USp(2n)] magnetic quiver.
        """
        from .generation.t_rho_sigma import t_usp as _t_usp

        return _t_usp(
            rho,
            sigma,
            _sigma,
            n=n,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )

    @classmethod
    def t_so_odd(
        cls,
        rho: list[int] | int,
        sigma: list[int] | None = None,
        _sigma: list[int] | None = None,
        *,
        n: int | None = None,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
    ) -> Quiver:
        """Construct the T_rho^sigma[SO(2n+1)] magnetic quiver.

        Args:
            rho (list[int] | int): C-partition rho of 2n, or integer
                2n + 1 (or 2n).
            sigma (list[int] | None): B-partition sigma of 2n + 1. Defaults
                to `[1^(2n+1)]` when omitted.
            _sigma (list[int] | None): Optional third positional argument for
                sigma in the legacy (N, rho, sigma) calling convention when the
                first argument is an integer N.
            n (int | None): Optional explicit rank validation parameter.
            ortho_global_form: Global group form for orthogonal gauge nodes.
                Defaults to `None`.
            flavor_global_form: Global group form for orthogonal flavor nodes.
                Defaults to `None`.

        Returns:
            Quiver: The T_rho^sigma[SO(2n+1)] magnetic quiver.
        """
        from .generation.t_rho_sigma import t_so_odd as _t_so_odd

        return _t_so_odd(
            rho,
            sigma,
            _sigma,
            n=n,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )

    @classmethod
    def t_usp_prime(
        cls,
        rho: list[int] | int,
        sigma: list[int] | None = None,
        _sigma: list[int] | None = None,
        *,
        n: int | None = None,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
    ) -> Quiver:
        """Construct the T_rho^sigma[USp'(2n)] magnetic quiver.

        Args:
            rho (list[int] | int): C-partition rho of 2n, or even integer
                2n.
            sigma (list[int] | None): C-partition sigma of 2n. Defaults to
                `[1^(2n)]` when omitted.
            _sigma (list[int] | None): Optional third positional argument for
                sigma in the legacy (N, rho, sigma) calling convention when the
                first argument is an integer N.
            n (int | None): Optional explicit 2n validation parameter.
            ortho_global_form: Global group form for orthogonal gauge nodes.
                Defaults to `None`.
            flavor_global_form: Global group form for orthogonal flavor nodes.
                Defaults to `None`.

        Returns:
            Quiver: The T_rho^sigma[USp'(2n)] magnetic quiver.
        """
        from .generation.t_rho_sigma import t_usp_prime as _t_usp_prime

        return _t_usp_prime(
            rho,
            sigma,
            _sigma,
            n=n,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )

    @classmethod
    def star_quiver(
        cls,
        partitions: Sequence[Sequence[int] | Quiver] | Quiver,
        central_node_type: str = "U",
        *,
        algebra: str | None = None,
        ortho_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        flavor_global_form: (
            str | Sequence[str | None] | Mapping[int, str | None] | None
        ) = None,
        central_global_form: str | None = None,
        central_discrete_theta: str | int | bool | None = None,
    ) -> Quiver:
        """Construct a star-shaped quiver by gauging T_rho[G] tails.

        Args:
            partitions (Sequence[Sequence[int] | Quiver] | Quiver): Sequence of
                partitions (or pre-constructed tail `Quiver` objects) defining
                the T_rho[G] legs attached to the central gauge node.
            central_node_type (str): Lie algebra or group type of the central
                gauge node. Defaults to `"U"`.
            algebra (str | None): Alias for `central_node_type`.
            ortho_global_form: Global group form forwarded to orthogonal gauge
                nodes of partition-generated tails. Defaults to `None`.
            flavor_global_form: Global group form forwarded to orthogonal
                flavor nodes of partition-generated tails. Defaults to `None`.
            central_global_form (str | None): Global group form for the central
                gauge node. Defaults to `None`.
            central_discrete_theta (str | int | bool | None): Discrete theta
                angle for the central gauge node. Defaults to `None`.

        Returns:
            Quiver: The merged star-shaped magnetic quiver.
        """
        from .generation.merging import star_quiver as _star_quiver

        return _star_quiver(
            partitions,
            central_node_type=central_node_type,
            algebra=algebra,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
            central_global_form=central_global_form,
            central_discrete_theta=central_discrete_theta,
        )

    def validate_excess(self, strict: bool = False) -> bool:
        """Validates if the quiver has any underbalanced gauge nodes.

        Args:
            strict (bool): If True, raises a ValueError when underbalanced
                nodes are present. Defaults to False.

        Returns:
            bool: True if all gauge nodes have non-negative excess, False
            otherwise.
        """
        return physics.validate_excess(self, strict)

    def classify_quiver(self) -> str:
        """Classify quiver balance ('Good', 'Bad', or 'Ugly') from excess.

        Returns:
            str: The classification.
        """
        return physics.classify_quiver(self)

    @property
    def status(self) -> str:
        """Returns the balance classification ('Good', 'Ugly', or 'Bad').

        Returns:
            str: Balance classification ('Good', 'Ugly', or 'Bad').
        """
        return self.classify_quiver()

    @property
    def classification(self) -> str:
        """Returns the balance classification alias for `status`.

        Returns:
            str: Balance classification ('Good', 'Ugly', or 'Bad').
        """
        return self.classify_quiver()

    @property
    def is_good(self) -> bool:
        """Checks whether the quiver classification is 'Good'.

        Returns:
            bool: True if `self.classify_quiver() == 'Good'`, False otherwise.
        """
        return self.classify_quiver() == "Good"

    @property
    def is_ugly(self) -> bool:
        """Checks whether the quiver classification is 'Ugly'.

        Returns:
            bool: True if the quiver classification is 'Ugly'.
        """
        return self.classify_quiver() == "Ugly"

    @property
    def is_bad(self) -> bool:
        """Checks whether the quiver classification is 'Bad'.

        Returns:
            bool: True if the quiver classification is 'Bad'.
        """
        return self.classify_quiver() == "Bad"

    @property
    def is_stable(self) -> bool:
        """Return True if the quiver has no valid decays or fissions.

        Delegates to `mqtools.deformation.decay_fission.is_quiver_stable`,
        identifying isolated Coulomb-branch singularities (`arXiv:2404.14480`).

        Returns:
            bool: True when `self` admits neither decays nor fissions.
        """
        from .deformation.decay_fission import is_quiver_stable

        return is_quiver_stable(self)

    def is_isolated_singularity(self) -> bool:
        """Return True if the Coulomb branch is an isolated singularity.

        Returns:
            bool: True when `self` admits neither decays nor fissions.
        """
        from .deformation.decay_fission import is_isolated_singularity

        return is_isolated_singularity(self)

    @property
    def dim_hb(self) -> _CallableInt | None:
        """Return the quaternionic dimension of the Higgs branch.

        Emits an `MqtoolsWarning` (`UserWarning`) and returns `None` if the
        quiver contains a non-Lagrangian non-simply-laced bond or is not
        completely Higgsed (`n_H - n_V < 0`).

        Returns:
            _CallableInt | None: Quaternionic dimension of the Higgs branch, or
            `None` when undefined.
        """
        val, reason = physics._diagnose_higgs_branch(self)
        if val is None:
            if reason is not None:
                utils._emit_user_warning(reason, stacklevel=2)
            return None
        return _CallableInt(val)

    @property
    def higgs_dim(self) -> int | None:
        """Return the quaternionic dimension of the Higgs branch.

        Emits an `MqtoolsWarning` (`UserWarning`) and returns `None` if the
        quiver contains a non-Lagrangian non-simply-laced bond or is not
        completely Higgsed (`n_H - n_V < 0`).

        Returns:
            int | None: Quaternionic dimension of the Higgs branch, or `None`
            when undefined.
        """
        val, reason = physics._diagnose_higgs_branch(self)
        if val is None:
            if reason is not None:
                utils._emit_user_warning(reason, stacklevel=2)
            return None
        return int(val)

    @property
    def dim_cb(self) -> _CallableInt:
        """Returns the quaternionic dimension of the Coulomb branch.

        Returns:
            _CallableInt: Quaternionic dimension of the Coulomb branch.
        """
        return _CallableInt(physics.dim_cb(self))

    @property
    def coulomb_dim(self) -> int:
        """Returns the quaternionic dimension of the Coulomb branch.

        Returns:
            int: Quaternionic dimension of the Coulomb branch.
        """
        return int(physics.dim_cb(self))

    def get_node_excess(self, node_idx: int) -> int | float | None:
        """Return the excess number of a single gauge node.

        Args:
            node_idx (int): Graph index of the node.

        Returns:
            int | float | None: Computed excess number for a gauge node, or
            `None` if `node_idx` is a flavor node.

        Raises:
            KeyError: If `node_idx` is not found in the quiver.
        """
        if node_idx not in self.graph:
            raise KeyError(f"Node index {node_idx} not found in quiver.")
        node = self.graph.nodes[node_idx]["data"]
        if node.is_flavor:
            return None
        return physics._compute_node_excess(self, node_idx)

    def compute_excess(self) -> dict[int, int | float]:
        """Compute and assign excess numbers to all gauge nodes in the quiver.

        Returns:
            dict[int, int | float]: Mapping `{gauge_node_id: excess_number}`.
        """
        return physics.compute_excess(self)

    @property
    def excess(self) -> dict[int, int | float]:
        """Returns mapping of gauge node indices to excess numbers.

        Returns:
            dict[int, int | float]: Mapping of gauge node indices to excess
            numbers.
        """
        return self.compute_excess()

    @property
    def balances(self) -> dict[int, int | float]:
        """Returns alias for `excess` on gauge nodes.

        Returns:
            dict[int, int | float]: Mapping of gauge node indices to excess
            numbers.
        """
        return self.excess

    @property
    def ncc(self) -> int:
        """Return the number of connected components in the quiver.

        Accounts for both 2-node edges and multi-node hyperedges.

        Returns:
            int: Total number of connected components.
        """
        cached = self.__dict__.get("_ncc")
        if cached is None:
            return self.compute_connection()
        return int(cached)

    @ncc.setter
    def ncc(self, value: int) -> None:
        """Store the precomputed number of connected components.

        Args:
            value (int): Non-negative connected component count.
        """
        self.__dict__["_ncc"] = int(value)

    def compute_connection(self) -> int:
        """Assigns cluster IDs to connected components of the quiver graph.

        Updates `self.ncc` with the total number of connected components.

        Returns:
            int: Total number of connected components.
        """
        self.ncc = analysis.compute_connection(self)
        return self.ncc

    def connected_components(self) -> list[Quiver]:
        """Split the quiver into independent `Quiver` connected components.

        Extracts each connected component of `self.graph` (further merging
        components linked by multi-node `hyperedges`) as a standalone `Quiver`
        with re-indexed `0..k-1` vertices, preserving node metadata, edges, and
        hyperedges.

        Returns:
            list[Quiver]: Connected component `Quiver` instances ordered by
            their smallest original vertex index.
        """
        raw_empty_fhs = self.graph.graph.get("_empty_branch_free_hypers")
        empty_fhs = (
            [int(x) for x in raw_empty_fhs if int(x) > 0]
            if isinstance(raw_empty_fhs, list)
            else []
        )
        raw_hs_kw = self.hs_kwargs
        if self.n == 0:
            if empty_fhs:
                empty_kw = (
                    _remap_hs_kwargs(raw_hs_kw, {}) if raw_hs_kw else None
                )
                return [
                    Quiver(
                        [],
                        graph_type=self.graph_type,
                        hs_kwargs=empty_kw,
                        free_hypers=fh,
                    )
                    for fh in empty_fhs
                ]
            return []

        aux_g = nx.Graph()
        aux_g.add_nodes_from(self.graph.nodes())
        aux_g.add_edges_from(self.graph.edges())
        raw_hes = self.graph.graph.get("hyperedges", [])
        for he in raw_hes:
            he_nodes = list(he.get("nodes", ()))
            for i_pos in range(len(he_nodes) - 1):
                aux_g.add_edge(he_nodes[i_pos], he_nodes[i_pos + 1])

        comps = sorted(
            (sorted(comp) for comp in nx.connected_components(aux_g)),
            key=lambda c: c[0],
        )
        if len(comps) == 1 and not empty_fhs:
            return [self.copy()]

        comp_fh_map = self.graph.graph.get("_component_free_hypers")
        has_comp_fh = isinstance(comp_fh_map, dict)
        out: list[Quiver] = []
        for comp_idx, comp in enumerate(comps):
            loc_map = {orig_id: loc_i for loc_i, orig_id in enumerate(comp)}
            c_nodes = [
                copy.deepcopy(self.graph.nodes[orig_id]["data"])
                for orig_id in comp
            ]
            c_edges = []
            for u, v, d in self.graph.edges(data=True):
                if u in loc_map and v in loc_map:
                    u_lo, u_hi = (u, v) if u <= v else (v, u)
                    c_edges.append(
                        (loc_map[u_lo], loc_map[u_hi], d.get("weight", 1))
                    )
            c_hes = []
            for he in raw_hes:
                if all(n_id in loc_map for n_id in he.get("nodes", ())):
                    he_cp = copy.deepcopy(he)
                    he_cp["nodes"] = tuple(
                        loc_map[n_id] for n_id in he["nodes"]
                    )
                    c_hes.append(he_cp)
            if has_comp_fh:
                c_fh = int(comp_fh_map.get(comp[0], 0))
            else:
                rem_fh = max(0, int(self.free_hypers) - sum(empty_fhs))
                c_fh = rem_fh if comp_idx == 0 else 0
            c_fth = int(self.free_twisted_hypers) if comp_idx == 0 else 0
            c_fh_q = self.free_hypers_quotient if comp_idx == 0 else None
            c_fth_q = (
                self.free_twisted_hypers_quotient if comp_idx == 0 else None
            )
            c_hs_kw = (
                _remap_hs_kwargs(raw_hs_kw, loc_map) if raw_hs_kw else None
            )
            out.append(
                Quiver(
                    c_nodes,
                    c_edges,
                    graph_type=self.graph_type,
                    hyperedges=c_hes or None,
                    hs_kwargs=c_hs_kw,
                    free_hypers=c_fh,
                    free_twisted_hypers=c_fth,
                    free_hypers_quotient=c_fh_q,
                    free_twisted_hypers_quotient=c_fth_q,
                )
            )
        empty_tail_kw = _remap_hs_kwargs(raw_hs_kw, {}) if raw_hs_kw else None
        for fh in empty_fhs:
            out.append(
                Quiver(
                    [],
                    graph_type=self.graph_type,
                    hs_kwargs=empty_tail_kw,
                    free_hypers=fh,
                )
            )
        return out

    def drop_zeros(self, inplace: bool = True) -> Quiver:
        """Remove nodes with defining dimension N == 0 and re-index the graph.

        Orthogonal `SO(1)` / `O+(1)` nodes carry Cartan `rank == 0` with
        defining dimension `N == 1` and are retained.

        Args:
            inplace (bool): If True, mutate `self` in place and return
                `self`. If False, return a pruned copy. Defaults to True.

        Returns:
            Quiver: The pruned quiver with updated excess and connectivity.
        """
        target = self if inplace else copy.deepcopy(self)
        super(Quiver, target).drop_zeros(inplace=True)
        target.compute_excess()
        target.compute_connection()
        return target

    def frame(self, node_ids: int | list[int], inplace: bool = False) -> Quiver:
        """Convert one or more gauge nodes into flavor nodes.

        Args:
            node_ids (int | list[int]): Single node index or list of node
                indices to mark as flavor nodes (`is_flavor = True`).
            inplace (bool): If True, mutate `self` in place; otherwise return
                a modified copy. Defaults to False.

        Returns:
            Quiver: Quiver with the specified nodes converted to flavor nodes.

        Raises:
            KeyError: If any specified node index is not found in the quiver.
        """
        target = self if inplace else copy.deepcopy(self)
        ids = [node_ids] if isinstance(node_ids, int) else list(node_ids)
        for nid in ids:
            if nid not in target.graph:
                raise KeyError(f"Node index {nid} not found in quiver.")
            target.graph.nodes[nid]["data"].is_flavor = True
            target.graph.nodes[nid]["data"].excess_number = None
        target.compute_excess()
        target.compute_connection()
        return target

    def gauge_node(self, node_id: int) -> Quiver:
        """Promote a flavor node `node_id` (`[G] -> (G)`) on a copy of `self`.

        Args:
            node_id (int): Vertex identifier of the flavor node to gauge.

        Returns:
            Quiver: Deep copy of `self` with `node_id` promoted to a dynamical
            gauge node and updated excess and connectivity.

        Raises:
            TypeError: If `node_id` is not an integer.
            KeyError: If `node_id` is not present in `self.graph`.
            ValueError: If `node_id` is already a gauge node.
        """
        nid = _require_int_not_bool(node_id, "node_id")
        if nid not in self.graph:
            raise KeyError(f"Node index {nid} not found in quiver.")
        if not self.graph.nodes[nid]["data"].is_flavor:
            raise ValueError(f"Node {nid} is already a gauge node.")
        target = copy.deepcopy(self)
        target.graph.nodes[nid]["data"].is_flavor = False
        target.compute_excess()
        target.compute_connection()
        return target

    def ungauge_node(self, node_id: int) -> Quiver:
        """Convert a gauge node `node_id` (`(G) -> [G]`) into a flavor node.

        Args:
            node_id (int): Vertex identifier of the gauge node to ungauge.

        Returns:
            Quiver: Deep copy of `self` with `node_id` converted to a flavor
            node and updated excess and connectivity.

        Raises:
            TypeError: If `node_id` is not an integer.
            KeyError: If `node_id` is not present in `self.graph`.
            ValueError: If `node_id` is already a flavor node.
        """
        nid = _require_int_not_bool(node_id, "node_id")
        if nid not in self.graph:
            raise KeyError(f"Node index {nid} not found in quiver.")
        if self.graph.nodes[nid]["data"].is_flavor:
            raise ValueError(f"Node {nid} is already a flavor node.")
        target = copy.deepcopy(self)
        target.graph.nodes[nid]["data"].is_flavor = True
        target.graph.nodes[nid]["data"].excess_number = None
        target.compute_excess()
        target.compute_connection()
        return target

    def unframe(self, decouple_node: int | None = None) -> Quiver:
        """Map a framed unitary quiver Q to its unframed form.

        If `decouple_node` is None and flavor nodes are present, replaces all
        flavor nodes with a single long-root gauge U(1) node connected with
        root-length-preserving edge multiplicities and charges. If
        `decouple_node` is an explicit node index, converts that flavor node
        into a gauge node in a new copy of the quiver.

        Args:
            decouple_node (int | None): Optional specific flavor node index to
                convert into a gauge node. Defaults to None.

        Returns:
            Quiver: New unframed Quiver instance.

        Raises:
            KeyError: If `decouple_node` is not found in the quiver graph.
            ValueError: If `decouple_node` is None on an orthosymplectic or
                non-unitary framed quiver, or if a multi-node hyperedge is
                incident to a flavor node.
        """
        import copy

        if decouple_node is not None:
            if decouple_node not in self.graph:
                raise KeyError(
                    f"Node index {decouple_node} not found in quiver."
                )
            q_copy = copy.deepcopy(self)
            q_copy.graph.nodes[decouple_node]["data"].is_flavor = False
            q_copy.compute_excess()
            q_copy.compute_connection()
            return q_copy

        node_ids = sorted(self.graph.nodes())
        if not any(self.graph.nodes[i]["data"].is_flavor for i in node_ids):
            return copy.deepcopy(self)

        ok, err_reason = self._check_crawley_boevey_unframe()
        if not ok:
            raise ValueError(err_reason)

        _, signed_int_lacing, _ = physics._compute_gauge_lacing_ratios(
            self, include_hyperedges=False
        )

        new_nodes: list[QuiverNode] = []
        gauge_mapping: dict[int, int] = {}
        for i in node_ids:
            node = self.graph.nodes[i]["data"]
            if not node.is_flavor:
                gauge_mapping[i] = len(new_nodes)
                new_nodes.append(copy.copy(node))

        u1_idx = len(new_nodes)
        new_nodes.append(QuiverNode(1, is_flavor=False, algebra="U"))

        new_edges: list[Any] = []
        u1_channels: dict[int, dict[tuple[int, int], int]] = {}
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            u_node = self.graph.nodes[u]["data"]
            v_node = self.graph.nodes[v]["data"]
            if not u_node.is_flavor and not v_node.is_flavor:
                u_lo, v_hi = (u, v) if u <= v else (v, u)
                new_edges.append((gauge_mapping[u_lo], gauge_mapping[v_hi], w))
            elif u_node.is_flavor != v_node.is_flavor:
                g_old, f_old = (v, u) if u_node.is_flavor else (u, v)
                f_node = self.graph.nodes[f_old]["data"]
                if f_node.N <= 0:
                    continue
                g_new = gauge_mapping[g_old]
                k_g = abs(int(signed_int_lacing.get(g_old, 1))) or 1
                ch_map = u1_channels.setdefault(g_new, {})
                for m_c, q_g, _ in physics._unpack_edge_channels(
                    w, g_old, f_old, False, True
                ):
                    if m_c > 0:
                        q_pair = (abs(int(q_g)), abs(int(q_g)) * k_g)
                        ch_map[q_pair] = (
                            ch_map.get(q_pair, 0) + int(m_c) * f_node.N
                        )

        for g_new in sorted(u1_channels):
            ch_map = {k: m for k, m in u1_channels[g_new].items() if m > 0}
            if not ch_map:
                continue
            if len(ch_map) == 1:
                (q_g, q_cb), total_m = next(iter(ch_map.items()))
                if (q_g, q_cb) == (1, 1):
                    new_edges.append((g_new, u1_idx, total_m))
                else:
                    new_edges.append((g_new, u1_idx, (total_m, q_g, q_cb)))
            else:
                new_edges.append(
                    (
                        g_new,
                        u1_idx,
                        tuple(
                            (m_val, q_g, q_cb)
                            for (q_g, q_cb), m_val in sorted(ch_map.items())
                        ),
                    )
                )

        for he in physics._get_quiver_hyperedges(self):
            he_nodes = tuple(gauge_mapping[u] for u in he["nodes"])
            new_edges.append(
                (
                    he_nodes,
                    int(he["multiplicity"]),
                    tuple(he["charges"]),
                    str(he["matter"]),
                    tuple(he["reps"]),
                )
            )

        remapped_hs_kw = (
            _remap_hs_kwargs(self.hs_kwargs, gauge_mapping)
            if self.hs_kwargs
            else None
        )
        return self.__class__(
            new_nodes,
            new_edges,
            graph_type=self.graph_type,
            hs_kwargs=remapped_hs_kw,
            free_hypers=self.free_hypers,
            free_twisted_hypers=self.free_twisted_hypers,
            free_hypers_quotient=self.free_hypers_quotient,
            free_twisted_hypers_quotient=self.free_twisted_hypers_quotient,
        )

    def _check_crawley_boevey_unframe(self) -> tuple[bool, str]:
        """Validate whether single-node Crawley--Boevey unframing is exact.

        Returns:
            tuple[bool, str]: `(is_eligible, error_reason)` where `is_eligible`
            is `True` iff all gauge and flavor nodes are unitary `U(N)` and all
            edges, self-loops, and hyperedges preserve diagonal `U(1)`
            neutrality.
        """
        node_ids = sorted(self.graph.nodes())
        gauge_ids = [
            i for i in node_ids if not self.graph.nodes[i]["data"].is_flavor
        ]
        if not gauge_ids:
            return (
                False,
                "Quiver.unframe() without decouple_node requires at least "
                "one unitary U(N) gauge node.",
            )
        if self.graph_type == "OS" or any(
            self.graph.nodes[i]["data"].algebra != "U" for i in node_ids
        ):
            return (
                False,
                "Quiver.unframe() without decouple_node applies only to "
                "unitary quivers and requires at least one unitary U(N) "
                "gauge node; non-unitary nodes cannot be absorbed into a "
                "single U(1) gauge node.",
            )
        gauge_set = set(gauge_ids)
        for u, v, data in self.graph.edges(data=True):
            w = data.get("weight", 1)
            u_node = self.graph.nodes[u]["data"]
            v_node = self.graph.nodes[v]["data"]
            if u == v:
                if u_node.is_flavor:
                    return (
                        False,
                        "Quiver.unframe() without decouple_node cannot "
                        f"absorb self-loop on flavor node {u}.",
                    )
                for mult_s, q_s, rep_s, _ in physics._unpack_self_loop_channels(
                    w, u_node.algebra
                ):
                    if mult_s > 0 and (
                        rep_s not in (None, "adjoint") or abs(q_s) != 1
                    ):
                        return (
                            False,
                            "Quiver.unframe() without decouple_node requires "
                            "U(1)_diag-neutral self-loops; non-adjoint or "
                            f"non-unit-charge self-loop on node {u} carries "
                            "non-zero overall U(1) charge.",
                        )
            else:
                if u_node.is_flavor and v_node.is_flavor:
                    return (
                        False,
                        "Quiver.unframe() without decouple_node cannot absorb "
                        f"edge ({u}, {v}) connecting two flavor nodes.",
                    )
                for mult_e, q_u, q_v in physics._unpack_edge_channels(
                    w, u, v, u_node.is_flavor, v_node.is_flavor
                ):
                    if mult_e > 0 and (q_u <= 0 or q_v <= 0):
                        return (
                            False,
                            "Quiver.unframe() without decouple_node requires "
                            "opposite-charge bifundamental edges; edge "
                            f"({u}, {v}) carries non-neutral charges "
                            f"({q_u}, {q_v}) under U(1)_diag.",
                        )
        for he in physics._get_quiver_hyperedges(self):
            he_nodes = tuple(he.get("nodes", ()))
            if any(nid not in gauge_set for nid in he_nodes):
                fl_ids = sorted(
                    {nid for nid in he_nodes if nid not in gauge_set}
                )
                return (
                    False,
                    "Quiver.unframe() without decouple_node cannot absorb "
                    f"multi-node hyperedges incident to flavor nodes {fl_ids} "
                    "into a single center-of-mass U(1) gauge node without "
                    "breaking overall U(1) decoupling; use "
                    f"unframe(decouple_node={fl_ids[0]}) instead.",
                )
        _, signed_int_lacing, comps = physics._compute_gauge_lacing_ratios(
            self, include_hyperedges=False
        )
        if not all(c_ok for _, c_ok in comps) or any(
            signed_int_lacing.get(u, 0) <= 0 for u in gauge_ids
        ):
            return (
                False,
                "Quiver.unframe() without decouple_node requires cycle-"
                "consistent positive lacing ratios across all gauge nodes.",
            )
        return True, ""

    def find_center_node(self) -> int | None:
        """Identifies the central node of a star-shaped quiver.

        Returns:
            int | None: Graph index of the central node, or `None` if not
                star-shaped.
        """
        return analysis.find_center_node(self)

    def is_star_shaped(self) -> bool:
        """Checks if the quiver is star-shaped.

        Returns:
            bool: True if the quiver is a tree with at most one node of degree
                greater than 2.
        """
        return analysis.is_star_shaped(self)

    def get_legs_lengths(self) -> list[int]:
        """Returns sorted list of leg lengths connected to central node.

        Returns:
            list[int]: Sorted leg lengths radiating from the central node.
        """
        return analysis.get_legs_lengths(self)

    def is_scaled_affine(self) -> bool:
        """Checks if quiver is a non-trivially scaled affine Dynkin diagram.

        Returns:
            bool: True if `gcd` of node dimensions is greater than 1 and
            normalizing ranks by that common divisor matches an untwisted
            affine Dynkin template.
        """
        return analysis.is_scaled_affine(self)

    def is_e_shaped(self, algebra: str) -> bool:
        """Checks if quiver matches the finite E-series Dynkin leg structure.

        Args:
            algebra (str): Target E-series identifier (`"E6"`, `"E7"`, or
                `"E8"`).

        Returns:
            bool: True if the quiver leg lengths match the finite E_n
            topology (`[1, 2, 2]`, `[1, 2, 3]`, or `[1, 2, 4]`).
        """
        return analysis.is_e_shaped(self, algebra)

    def find_cut_vertices(self) -> set[int]:
        """Find all gauge articulation points (cut vertices) of the quiver.

        Returns:
            set[int]: Gauge node indices acting as articulation points.
        """
        from .hilbert_series.utils import factorization

        return factorization.find_cut_vertices(self)

    def get_best_cut_vertex(self) -> int | None:
        """Identify the gauge articulation point maximizing branch count.

        Returns:
            int | None: Optimal cut-vertex node index, or `None` if no gauge
            articulation point exists.
        """
        from .hilbert_series.utils import factorization

        return factorization.get_best_cut_vertex(self)

    def decompose_branches(self, cut_vertex: int) -> list[set[int]]:
        """Decompose `cut_vertex`'s gauge component into branch node sets.

        Args:
            cut_vertex (int): Articulation gauge node index.

        Returns:
            list[set[int]]: Node index sets for each branch sharing
            `cut_vertex`.
        """
        from .hilbert_series.utils import factorization

        return factorization.decompose_branches(self, cut_vertex)

    def group_isomorphic_branches(
        self,
        branches: list[set[int]],
        cut_vertex: int | None = None,
    ) -> list[tuple[set[int], list[dict[int, int]]]]:
        """Group structurally isomorphic branches sharing a cut vertex.

        Args:
            branches (list[set[int]]): Branch node sets returned by
                `decompose_branches`.
            cut_vertex (int | None, optional): Optional shared cut-vertex
                anchor. Defaults to `None`.

        Returns:
            list[tuple[set[int], list[dict[int, int]]]]: Representative branch
            sets paired with node isomorphism mappings.
        """
        from .hilbert_series.utils import factorization

        return factorization.group_isomorphic_branches(
            self, branches, cut_vertex=cut_vertex
        )

    def estimate_hs_complexity(
        self,
        max_flux: int | dict[int, int] | None = None,
        force_dfs: bool = False,
        decoupling_node: int | bool | None = None,
        dp_width_threshold: int = 5,
        dp_state_threshold: int = 1000000,
        order: int | float = 10,
        **kwargs: Any,
    ) -> bool:
        """Estimate whether Coulomb-branch routing selects DFS over DP.

        Args:
            max_flux (int | dict[int, int] | None, optional): Per-node flux
                cutoff or `{node_id: bound}` mapping. Defaults to `None`.
            force_dfs (bool, optional): If `True`, forces DFS routing.
                Defaults to `False`.
            decoupling_node (int | bool | None, optional): Gauge node index or
                flag for overall `U(1)` decoupling. Defaults to `None`.
            dp_width_threshold (int, optional): Maximum frontier cutwidth
                before switching to DFS. Defaults to `5`.
            dp_state_threshold (int, optional): Maximum unpruned state estimate
                before switching to DFS. Defaults to `1000000`.
            order (int | float, optional): Truncation degree in `t` used when
                `max_flux` is `None`. Defaults to `10`.
            **kwargs (Any): Additional keyword options forwarded to
                `mqtools.estimate_hs_complexity`.

        Returns:
            bool: `True` if routing selects DFS, `False` if routing selects DP.
        """
        from .hilbert_series.branches.coulomb.utils import (
            estimate_hs_complexity as _estimate_hs_complexity,
        )

        return _estimate_hs_complexity(
            self,
            max_flux=max_flux,
            force_dfs=force_dfs,
            decoupling_node=decoupling_node,
            dp_width_threshold=dp_width_threshold,
            dp_state_threshold=dp_state_threshold,
            order=order,
            **kwargs,
        )

    def get_generating_partitions(self) -> list[list[int]]:
        """Recovers the partitions rho that generate the tails (legs).

        Returns:
            list[list[int]]: Generating partitions rho for each leg of the
                star-shaped quiver.
        """
        return analysis.get_generating_partitions(self)

    @property
    def generating_partitions(self) -> list[list[int]]:
        """Return the generating partitions rho for each leg of the quiver.

        Returns:
            list[list[int]]: Generating partitions rho for each leg.
        """
        cached = self.__dict__.get("_generating_partitions")
        if cached is not None:
            return cached
        return self.get_generating_partitions()

    @generating_partitions.setter
    def generating_partitions(self, value: list[list[int]]) -> None:
        """Store explicit generating partitions on the quiver instance.

        Args:
            value (list[list[int]]): Generating partitions rho for each leg.
        """
        self.__dict__["_generating_partitions"] = value

    def plot(
        self,
        ax: Any = None,
        layout: str | dict[int, tuple[float, float]] = "auto",
        label: str = "N",
        show_legend: bool | None = None,
        title: str | None = None,
        figsize: tuple[float, float] | None = None,
        filename: str | None = None,
        save_to: str | None = None,
        dpi: int = 300,
        show: bool = True,
        return_fig: bool = False,
        layout_seed: int = 42,
        node_size: (
            int | float | Sequence[int | float] | dict[int, int | float]
        ) = 900,
        flavor_node_size: int | float | None = None,
        font_size: int = 10,
        gauge_shape: str = "o",
        flavor_shape: str = "s",
        edge_color: Any = "black",
        edge_width: float = 1.5,
        node_color: Any = None,
        node_alpha: float | None = None,
    ) -> Any:
        """Plot the quiver graph using NetworkX and Matplotlib.

        Args:
            ax (Any, optional): Target Matplotlib `Axes`. If a string is
                passed positionally, it is interpreted as `label`. Defaults
                to None.
            layout (str | dict): Graph layout mode (`"auto"`, `"linear"`,
                `"kamada_kawai"`, `"spring"`, `"spectral"`,
                `"circular"`) or a coordinate dictionary. Defaults to
                `"auto"`.
            label (str): Node label mode (`"N"`, `"algebra"`, `"index"`,
                `"excess"`, `"rank"`, `"excess_number"`, `"cluster"`,
                or `"count"`). Defaults to `"N"`.
            show_legend (bool | None, optional): Whether to display a color and
                shape legend. Defaults to None (auto-enabled when multiple
                algebras are present).
            title (str | None, optional): Optional figure/axes title. Defaults
                to None.
            figsize (tuple[float, float] | None, optional): Figure dimensions
                `(width, height)` in inches. Defaults to None.
            filename (str | None, optional): Output path to save the figure.
                Defaults to None.
            save_to (str | None, optional): Alias for `filename`. Defaults to
                None.
            dpi (int): Resolution in dots per inch when saving. Defaults to 300.
            show (bool): Whether to call `plt.show()` when `ax` is None.
                Defaults to True.
            return_fig (bool): If True, return the `matplotlib.figure.Figure`
                instance. Defaults to False.
            layout_seed (int): Random seed for spring layout. Defaults to 42.
            node_size (int | float | Sequence | dict): Marker area in `pt^2`
                for quiver nodes (uniform scalar, sequence aligned with node
                order, or `{node_id: area}` dictionary). Reduce (e.g.
                `250..400`) on dense quivers so edges remain visible. Defaults
                to `900`.
            flavor_node_size (int | float | None, optional): Optional separate
                marker area in `pt^2` for flavor framing nodes. When `None`,
                uses `node_size`. Defaults to `None`.
            font_size (int): Font size for node and edge labels. Defaults to 10.
            gauge_shape (str): Matplotlib marker style for gauge nodes (e.g.
                `"o"`, `"h"`, `"d"`). Defaults to `"o"`.
            flavor_shape (str): Matplotlib marker style for flavor nodes (e.g.
                `"s"`, `"D"`, `"^"`). Defaults to `"s"`.
            edge_color (Any): Stroke color of graph edges (`xcolor` name/mix,
                HTML hex, or RGB tuple). Defaults to `"black"`.
            edge_width (float): Line width of graph edges in points. Defaults
                to `1.5`.
            node_color (Any, optional): Custom node fill color specification
                (single color, per-node sequence, or dictionary keyed by node
                ID, non-empty tuple/frozenset of node IDs, `"rebalancing"`,
                algebra `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, `"G2"`,
                `"F4"`, `"E6"`, `"E7"`, `"E8"`, role `"gauge"`, `"flavor"`, or
                `"default"` / `"all"`). Accepts `xcolor` base and `dvipsnames`
                names, `"color1!p[!color2]"` mixes, HTML hex strings
                (`"#RRGGBB"`), 8-bit integer RGB triples `(R, G, B)` in
                `[0, 255]`, or normalized float RGB triples `(r, g, b)` in
                `[0.0, 1.0]`. Defaults to `None` (`0.35`-alpha red/blue for
                `SO`/`USp` and `#a5dff3` for `U`/`SU`).
            node_alpha (float | None, optional): Explicit node fill opacity in
                `[0.0, 1.0]` overriding default and custom fill alphas while
                keeping node borders opaque black. Defaults to `None`.

        Returns:
            Figure | None: The Matplotlib `Figure` if `return_fig=True`,
            else None.
        """
        return plotting.plot_quiver(
            self,
            ax=ax,
            layout=layout,
            label=label,
            show_legend=show_legend,
            title=title,
            figsize=figsize,
            filename=filename,
            save_to=save_to,
            dpi=dpi,
            show=show,
            return_fig=return_fig,
            layout_seed=layout_seed,
            node_size=node_size,
            flavor_node_size=flavor_node_size,
            font_size=font_size,
            gauge_shape=gauge_shape,
            flavor_shape=flavor_shape,
            edge_color=edge_color,
            edge_width=edge_width,
            node_color=node_color,
            node_alpha=node_alpha,
        )

    def get_subgroups(self) -> analysis.SubgroupList:
        """Compute graph automorphism subgroups of the quiver.

        Each subgroup is represented as a `SymmetryGroup` of
        permutations (disjoint cycle tuples), sorted by subgroup order.

        Returns:
            SubgroupList: A list of all closed subgroups.
        """
        from .analysis import find_all_subgroups, get_symmetries

        group_cycles = get_symmetries(self)
        nodes = list(self.graph.nodes())
        return find_all_subgroups(group_cycles, nodes)

    def find_all_subgroups(self) -> analysis.SubgroupList:
        """Return all closed automorphism subgroups of the quiver.

        Returns:
            SubgroupList: List of closed subgroups of the automorphism group.
        """
        return self.get_subgroups()

    @property
    def subgroups(self) -> analysis.SubgroupList:
        """Return all closed automorphism subgroups of the quiver.

        Returns:
            SubgroupList: List of closed subgroups of the automorphism group.
        """
        return self.get_subgroups()

    def get_symmetries(
        self,
        include_rebalancing: bool = True,
        include_decoration: bool = True,
    ) -> analysis.SymmetryGroup:
        """Compute the graph automorphism group of the quiver.

        Args:
            include_rebalancing (bool, optional): Whether automorphisms must
                preserve `is_rebalancing`. Defaults to `True`.
            include_decoration (bool, optional): Whether automorphisms must
                preserve node `decoration` labels. Defaults to `True`.

        Returns:
            SymmetryGroup: Automorphism group permutations in disjoint cycle
            notation.
        """
        return analysis.get_symmetries(
            self,
            include_rebalancing=include_rebalancing,
            include_decoration=include_decoration,
        )

    @property
    def symmetries(self) -> analysis.SymmetryGroup:
        """Return the graph automorphism group of the quiver.

        Returns:
            SymmetryGroup: Automorphism group of the quiver.
        """
        return self.get_symmetries()

    def get_wl_hash(
        self,
        include_rebalancing: bool = True,
        include_free_hypers: bool = True,
        include_decoration: bool = True,
    ) -> str:
        """Computes the Weisfeiler--Lehman graph hash of the quiver.

        Args:
            include_rebalancing (bool, optional): Whether to include
                `is_rebalancing` in node labels. Defaults to True.
            include_free_hypers (bool, optional): Whether to include non-zero
                free/twisted-free hypermultiplet sectors and quotients in the
                graph hash. Defaults to True.
            include_decoration (bool, optional): Whether to include non-`None`
                node `decoration` labels in the graph hash. Defaults to True.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash string.
        """
        return analysis.get_wl_hash(
            self,
            include_rebalancing=include_rebalancing,
            include_free_hypers=include_free_hypers,
            include_decoration=include_decoration,
        )

    def is_isomorphic(
        self,
        other: Quiver,
        include_rebalancing: bool = True,
        include_free_hypers: bool = True,
        include_decoration: bool = True,
    ) -> bool:
        """Checks whether this quiver is graph-isomorphic to `other`.

        Args:
            other (Quiver): The quiver to compare against.
            include_rebalancing (bool, optional): Whether nodes must also match
                on `is_rebalancing`. Defaults to True.
            include_free_hypers (bool, optional): Whether the two quivers must
                also match on `free_hypers`, `free_twisted_hypers`, and their
                abelian quotients. Defaults to True.
            include_decoration (bool, optional): Whether nodes must also match
                on `decoration`. Defaults to True.

        Returns:
            bool: True if the quivers are isomorphic, False otherwise.
        """
        return analysis.are_isomorphic(
            self,
            other,
            include_rebalancing=include_rebalancing,
            include_free_hypers=include_free_hypers,
            include_decoration=include_decoration,
        )

    def equals(self, other: Quiver, up_to_isomorphism: bool = True) -> bool:
        """Compare this quiver with another quiver.

        Args:
            other (Quiver): The quiver to compare against.
            up_to_isomorphism (bool): If True, check graph isomorphism; if
                False, check exact node and edge equality. Defaults to True.

        Returns:
            bool: True if the two quivers match.
        """
        if up_to_isomorphism:
            return self.is_isomorphic(other)
        if (
            self.free_hypers != other.free_hypers
            or self.free_twisted_hypers != other.free_twisted_hypers
            or self.free_hypers_quotient != other.free_hypers_quotient
            or self.free_twisted_hypers_quotient
            != other.free_twisted_hypers_quotient
        ):
            return False
        self_ids = sorted(self.graph.nodes())
        other_ids = sorted(other.graph.nodes())
        if self_ids != other_ids:
            return False
        for i in self_ids:
            n1 = self.graph.nodes[i]["data"]
            n2 = other.graph.nodes[i]["data"]
            if analysis._canonical_quiver_node_key(
                n1, include_rebalancing=True
            ) != analysis._canonical_quiver_node_key(
                n2, include_rebalancing=True
            ):
                return False

        def _canon_edges(
            q_obj: Quiver,
        ) -> tuple[
            dict[tuple[int, int], Any],
            list[Any],
        ]:
            """Extract canonicalized 2-node/self-loop and hyperedge keys.

            Args:
                q_obj (Quiver): Quiver whose edges are canonicalized.

            Returns:
                tuple: Canonical `(edge_dict, sorted_hyperedges)` pair.
            """
            edge_map: dict[tuple[int, int], Any] = {}
            for u, v, d in q_obj.graph.edges(data=True):
                w = d.get("weight", 1)
                nu = q_obj.graph.nodes[u]["data"]
                if u == v:
                    ch_s = analysis._canonicalize_self_loop_channels(
                        w, nu.algebra
                    )
                    if ch_s:
                        edge_map[(u, u)] = ch_s
                else:
                    u_lo, v_hi = (u, v) if u < v else (v, u)
                    n_lo = q_obj.graph.nodes[u_lo]["data"]
                    n_hi = q_obj.graph.nodes[v_hi]["data"]
                    ch_e = analysis._canonicalize_two_node_channels(
                        w, u_lo, v_hi, n_lo.is_flavor, n_hi.is_flavor
                    )
                    if ch_e:
                        edge_map[(u_lo, v_hi)] = ch_e
            he_list = []
            for he in physics._get_quiver_hyperedges(q_obj):
                m_he = int(he["multiplicity"])
                if m_he <= 0:
                    continue
                legs_by_u: dict[int, list[tuple[int, str]]] = {}
                for a, u_a in enumerate(he["nodes"]):
                    legs_by_u.setdefault(int(u_a), []).append(
                        (int(he["charges"][a]), str(he["reps"][a]))
                    )
                he_key = (
                    m_he,
                    str(he["matter"]),
                    tuple(
                        (u_a, tuple(sorted(legs)))
                        for u_a, legs in sorted(legs_by_u.items())
                    ),
                )
                he_list.append(he_key)
            he_list.sort()
            return edge_map, he_list

        return _canon_edges(self) == _canon_edges(other)

    @_quiver_hs_dispatch("hilbert_series")
    def hilbert_series(
        self,
        branch: str = "coulomb",
        order: int | float = 10,
        refined: bool | Sequence[int] | set[int] | str | None = None,
        *,
        warn: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the Hilbert series of this quiver on the requested branch.

        Args:
            branch (str): Target moduli space branch (`"coulomb"`,
                `"higgs"`, `"wreathed_coulomb"`, `"wreathed_higgs"`, or
                `"both"`). Defaults to `"coulomb"`.
            order (int | float): Maximum degree in t. Defaults to 10.
            refined (bool | Sequence[int] | set[int] | str | None): If True,
                retain global symmetry fugacities (or `'w'` for discrete `Z_2`
                parity only on the Coulomb branch). When `None`, inherits from
                `self.hs_kwargs.get("refined", False)`. Defaults to None.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices. Defaults to `True`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.hilbert_series`.

        Returns:
            Any: Evaluated Hilbert series (`SeriesResult`, `list`, `tuple`,
            or `None` with an `MqtoolsWarning` when the Higgs branch is
            undefined).
        """
        return (branch, order, refined, warn, kwargs)

    @_quiver_hs_dispatch("coulomb_hs")
    def coulomb_hs(
        self,
        order: int | float = 10,
        refined: bool | Sequence[int] | set[int] | str | None = None,
        *,
        cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
        baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
        method: str = "auto",
        warn: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the Coulomb branch Hilbert series of this quiver.

        Args:
            order (int | float): Maximum degree in t. Defaults to 10.
            refined (bool | Sequence[int] | set[int] | str | None): If True,
                retain topological fugacities (or `'w'` for discrete `Z_2`
                parity only). When `None`, inherits from
                `self.hs_kwargs.get("refined", False)`. Defaults to None.
            cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
                Optional cyclic center-quotient magnetic flux coset selector.
                Defaults to `None`.
            baryonic_flux (Mapping[int, int] | Sequence[int] | bool | None):
                Optional baryonic `U(1)_B` background flux sector or refinement
                selector on `SU(N)` gauge nodes. Defaults to `None`.
            method (str, optional): Coulomb branch evaluation strategy
                (`"auto"`, `"monopole"`, or `"hall_littlewood"`). Defaults to
                `"auto"`.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices on mixed
                orthosymplectic-unitary refinement. Defaults to `True`.
            **kwargs (Any): Additional keyword arguments (including
                `max_flux`, `decoupling_node`, `wreathed`, `group`,
                `subgroup`, and `generators`) forwarded to
                `mqtools.hilbert_series_coulomb_branch`.

        Returns:
            Any: Evaluated Coulomb branch Hilbert series.
        """
        return (
            order,
            refined,
            cyclic_quotient,
            baryonic_flux,
            method,
            warn,
            kwargs,
        )

    @_quiver_hs_dispatch("hall_littlewood_hs")
    def hall_littlewood_hs(
        self,
        order: int | float = 10,
        refined: bool | Sequence[int] | set[int] | str | None = None,
        *,
        cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
        baryonic_flux: Mapping[int, int] | Sequence[int] | bool | None = None,
        warn: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the Coulomb branch Hilbert series via Hall--Littlewood.

        Dispatches to `mqtools.hilbert_series_coulomb_branch` with
        `method="hall_littlewood"`, collapsing all recognized `T_rho[G]`
        linear tails via Hall--Littlewood gluing or evaluating standalone
        `T_rho^sigma[G]` and `[SO(2N+1)]`-bridged quivers directly over the
        dual root lattice.

        Args:
            order (int | float): Maximum degree in `t`. Defaults to `10`.
            refined (bool | Sequence[int] | set[int] | str | None): If `True`,
                retain topological and Hall--Littlewood tail fugacities (or
                `'w'` for discrete `Z_2` parity only). When `None`, inherits
                from `self.hs_kwargs.get("refined", False)`. Defaults to
                `None`.
            cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
                Optional cyclic center-quotient magnetic flux coset selector.
                Defaults to `None`.
            baryonic_flux (Mapping[int, int] | Sequence[int] | bool | None):
                Optional baryonic `U(1)_B` background flux sector or refinement
                selector on `SU(N)` gauge nodes. Defaults to `None`.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices. Defaults to `True`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.hilbert_series_coulomb_branch`.

        Returns:
            Any: Evaluated Coulomb branch Hilbert series.
        """
        return (
            order,
            refined,
            cyclic_quotient,
            baryonic_flux,
            warn,
            kwargs,
        )

    @_quiver_hs_dispatch("higgs_hs")
    def higgs_hs(
        self,
        order: int = 10,
        refined: bool | Sequence[int] | set[int] | None = None,
        *,
        warn: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the Higgs branch Hilbert series of this quiver.

        Args:
            order (int): Maximum degree in t. Defaults to 10.
            refined (bool | Sequence[int] | set[int] | None): If True, retain
                flavor fugacities. When `None`, inherits from
                `self.hs_kwargs.get("refined", False)`. Defaults to None.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices when returning `None`.
                Defaults to `True`.
            **kwargs (Any): Additional keyword arguments (including
                `wreathed`, `group`, `subgroup`, and `generators`) forwarded to
                `mqtools.hilbert_series_higgs_branch`.

        Returns:
            Any: Evaluated Higgs branch Hilbert series (`SeriesResult` or
            `list`), or `None` (with an `MqtoolsWarning`) if the quiver is
            non-Lagrangian or not completely Higgsed.
        """
        return (order, refined, warn, kwargs)

    @_quiver_hs_dispatch("wreathed_hs")
    def wreathed_hs(
        self,
        group: Any = None,
        order: int | float = 10,
        refined: bool | Sequence[int] | set[int] | str | None = None,
        branch: str = "coulomb",
        subgroup: Any = None,
        *,
        cyclic_quotient: int | Sequence[int] | Mapping[int, int] | None = None,
        method: str = "auto",
        warn: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Evaluate the wreathed Hilbert series of this quiver.

        Args:
            group (Any): Discrete symmetry subgroup Gamma to wreath by (or
                maximum degree in t when passed positionally as an integer or
                float). Defaults to None (full automorphism group).
            order (int | float): Maximum degree in t. Defaults to 10.
            refined (bool | Sequence[int] | set[int] | str | None): If True
                (or a collection of node indices, or `'w'`), retain global
                symmetry fugacities. When `None`, inherits from
                `self.hs_kwargs.get("refined", False)`. Defaults to None.
            branch (str): Target moduli space branch (`"coulomb"`,
                `"higgs"`, or `"both"`). Defaults to `"coulomb"`.
            subgroup (Any): Alias for `group` specifying the discrete symmetry
                subgroup Gamma to wreath by. Defaults to None.
            cyclic_quotient (int | Sequence[int] | Mapping[int, int] | None):
                Optional cyclic center-quotient magnetic flux coset selector
                for the Coulomb branch. Defaults to `None`.
            method (str, optional): Coulomb branch evaluation strategy
                (`"auto"`, `"monopole"`, or `"hall_littlewood"`). Defaults to
                `"auto"`.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices. Defaults to `True`.
            **kwargs (Any): Additional keyword arguments forwarded to the
                underlying wreathed branch evaluator.

        Returns:
            Any: Evaluated wreathed Hilbert series (or a 2-tuple of Coulomb
            and Higgs wreathed series when `branch="both"`).

        Raises:
            ValueError: If `group` / `subgroup` is not a valid automorphism
                subgroup, has a discrete wreathing anomaly on the Coulomb
                chiral ring, or `cyclic_quotient` or non-default `method` is
                passed with `branch="higgs"`.
        """
        return (
            group,
            order,
            refined,
            branch,
            subgroup,
            cyclic_quotient,
            method,
            warn,
            kwargs,
        )

    def hasse_diagram(
        self,
        build: bool = True,
        *,
        mode: str | None = None,
        branch: str | None = None,
        wreathing: Any = None,
        mitosis: bool | None = None,
        transitive_reduction: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Construct and build the `HasseDiagram` of this quiver.

        Args:
            build (bool, optional): If True, immediately run `hd.build(...)`.
                Defaults to `True`.
            mode (str | None, optional): Hasse construction mode
                (`"subtraction"`, `"decorated"`, `"decay_fission"`,
                `"addition"`). Defaults to `None` (`"subtraction"`).
            branch (str | None, optional): Moduli branch selector (`"coulomb"`
                or `"higgs"`). Defaults to `None` (`"coulomb"`).
            wreathing (Any, optional): Optional symmetry group or permutation
                specification for wreathed Hasse diagrams. Defaults to `None`.
            mitosis (bool | None, optional): Enable mitosis intersection
                reduction when supported. Defaults to `None`.
            transitive_reduction (bool | None, optional): Apply DAG transitive
                reduction to covering edges. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `HasseDiagram` and `hd.build()`.

        Returns:
            HasseDiagram: Hasse diagram instance for this quiver.
        """
        from .diagrams.hasse import HasseDiagram

        call_kw = dict(kwargs)
        if mode is not None:
            call_kw["mode"] = mode
        if branch is not None:
            call_kw["branch"] = branch
        if wreathing is not None:
            call_kw["wreathing"] = wreathing
        if mitosis is not None:
            call_kw["mitosis"] = mitosis
        if transitive_reduction is not None:
            call_kw["transitive_reduction"] = transitive_reduction

        hd = HasseDiagram(self, auto_build=False, **call_kw)
        if build:
            hd.build(**call_kw)
        return hd

    def deformer_diagram(self, build: bool = True, **kwargs: Any) -> Any:
        """Construct and build the `DeformerDiagram` of this quiver.

        Args:
            build (bool): If True, immediately run `dd.build(**kwargs)`.
                Defaults to True.
            **kwargs (Any): Keyword arguments forwarded to `dd.build()`.

        Returns:
            DeformerDiagram: Deformer diagram instance for this quiver.
        """
        from .diagrams.deformer import DeformerDiagram

        dd = DeformerDiagram(self, auto_build=False, **kwargs)
        if build:
            dd.build(**kwargs)
        return dd

    def deformation_diagram(self, build: bool = True, **kwargs: Any) -> Any:
        """Alias for `deformer_diagram`.

        Args:
            build (bool): If True, immediately run `dd.build(**kwargs)`.
                Defaults to True.
            **kwargs (Any): Keyword arguments forwarded to `dd.build()`.

        Returns:
            DeformerDiagram: Deformer diagram instance for this quiver.
        """
        return self.deformer_diagram(build=build, **kwargs)

    def _prepare_for_deformation_with_map(
        self,
    ) -> tuple[Quiver, dict[int, int]]:
        """Prepare a deformation copy and return the gauge-node index map.

        Unitary framed quivers eligible for single-node Crawley--Boevey
        unframing are mapped via `unframe()`, whereas unframed,
        orthosymplectic, non-unitary, or non-neutral framed quivers retain
        their nodes intact.

        Returns:
            tuple[Quiver, dict[int, int]]: `(prepared_quiver, index_map)`
            mapping non-flavor node indices of `self` to `prepared_quiver`.
        """
        import copy

        node_ids = sorted(self.graph.nodes())
        has_flavor = any(
            self.graph.nodes[i]["data"].is_flavor for i in node_ids
        )
        if not has_flavor or not self._check_crawley_boevey_unframe()[0]:
            idx_map = {
                i: i
                for i in node_ids
                if not self.graph.nodes[i]["data"].is_flavor
            }
            return copy.deepcopy(self), idx_map

        idx_map = {}
        g_cnt = 0
        for i in node_ids:
            if not self.graph.nodes[i]["data"].is_flavor:
                idx_map[i] = g_cnt
                g_cnt += 1
        return self.unframe(), idx_map

    def _remap_deformation_indices(
        self,
        idx_map: dict[int, int],
        *,
        mapping: dict[int, int] | None = None,
        fi_nodes: Sequence[int] | Mapping[int, int] | None = None,
        target: Any = None,
    ) -> tuple[dict[int, int] | None, list[int] | dict[int, int] | None, Any]:
        """Remap user node indices after flavor stripping in `unframe()`.

        Args:
            idx_map (dict[int, int]): Mapping from original non-flavor node
                indices to prepared quiver node indices.
            mapping (dict[int, int] | None): Optional parent-to-template map.
            fi_nodes (Sequence[int] | Mapping[int, int] | None): Optional active
                FI node indices or `{node_idx: weight}` mapping.
            target (Any): Optional subtraction/deformation target.

        Returns:
            tuple[dict | None, list[int] | dict[int, int] | None, Any]: Remapped
            `(mapping, fi_nodes, target)`.

        Raises:
            ValueError: If any supplied index is out of range or refers to a
                flavor node.
        """

        def _tr(q_idx: int) -> int:
            """Translate a parent gauge node index into its unframed index.

            Args:
                q_idx (int): Node index on the pre-unframe parent quiver.

            Returns:
                int: Corresponding gauge node index on the unframed quiver.

            Raises:
                ValueError: If `q_idx` is non-integer, out of bounds, or
                    refers to a flavor node.
            """
            if not isinstance(q_idx, int) or isinstance(q_idx, bool):
                raise ValueError(
                    f"Invalid gauge node index {q_idx!r}; expected integer."
                )
            if q_idx not in idx_map:
                if 0 <= q_idx < self.n and self.nodes[q_idx].is_flavor:
                    raise ValueError(
                        f"Node index {q_idx} is a flavor node and cannot "
                        "participate in gauge subtraction or FI deformation."
                    )
                raise ValueError(
                    f"Node index {q_idx} is out of range for quiver with "
                    f"{self.n} nodes."
                )
            return idx_map[q_idx]

        new_mapping = (
            {_tr(k): v for k, v in mapping.items()}
            if mapping is not None
            else None
        )
        new_fi: list[int] | dict[int, int] | None
        if fi_nodes is None:
            new_fi = None
        elif isinstance(fi_nodes, Mapping):
            new_fi = {_tr(int(k)): int(v) for k, v in fi_nodes.items()}
        else:
            new_fi = [_tr(idx) for idx in fi_nodes]
        new_target = (
            {_tr(k): v for k, v in target.items()}
            if isinstance(target, dict)
            else target
        )
        return new_mapping, new_fi, new_target

    def _prepare_for_deformation(self) -> Quiver:
        """Prepare a copy of the quiver for subtraction or quotient engines.

        Unitary framed quivers with `U(N)` gauge nodes are mapped to their
        unframed form via `unframe()`, whereas orthosymplectic and pure-`SU`
        or exceptional quivers retain their framing intact.

        Returns:
            Quiver: Prepared quiver copy ready for deformation matching.
        """
        return self._prepare_for_deformation_with_map()[0]

    def reset_rebalancing(self, inplace: bool = False) -> Quiver:
        """Clear `is_rebalancing` flags on all nodes of the quiver.

        Used after completing a multi-step Fayet--Iliopoulos (FI) deformation
        with `freeze_rebalancing=True` so that newly introduced `U(m)` nodes
        participate as standard gauge nodes in subsequent transitions.

        Args:
            inplace (bool): If `True`, mutate `self` in place and return
                `self`; otherwise return a modified deep copy. Defaults to
                `False`.

        Returns:
            Quiver: Quiver with `is_rebalancing=False` on every node.
        """
        import copy

        target = self if inplace else copy.deepcopy(self)
        for nd in target.nodes:
            nd.is_rebalancing = False
        return target

    def available_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: Any = None,
        include_kleinian: bool = False,
        include_submultiplicity: bool | None = None,
        include_exotic_slices: bool | None = None,
        allow_bad_quivers: bool = False,
        decorated: bool = False,
        branch: str = "coulomb",
        keep_free_loops: bool = False,
        reframe: bool | None = None,
        include_node_merging: bool = True,
        rebalancing_mode: str = "unitary",
        warn: bool = True,
    ) -> Any:
        """Return a `SubtractionMatchList` of valid quiver subtractions.

        Routes automatically to Higgs-branch subtraction when
        `branch == "higgs"` and to decorated Coulomb-branch subtraction when
        `decorated=True` or `self.decorations` is non-empty.

        Args:
            rank_limit (int | None, optional): Maximum rank of templates to
                consider. If `None`, scales to `max(10, self.n)`. Defaults to
                `None`.
            algebra (str | list[str] | None, optional): Optional algebra or
                slice filter. Defaults to `None`.
            keep_connected (bool, optional): If True, retain only subtractions
                that leave the parent graph connected. Defaults to `False`.
            templates (Any, optional): Optional custom template `Quiver` or
                list of `(name, Quiver)` pairs. Defaults to `None`.
            include_kleinian (bool, optional): If True, include two-node
                multi-edge Kleinian surface singularity slices `A_{k-1}`.
                Defaults to `False`.
            include_submultiplicity (bool | None, optional): Enable
                loop-tolerant `U(1)` and NSL multi-edge matching. Defaults to
                `None` (`True` in decorated mode, `False` otherwise).
            include_exotic_slices (bool | None, optional): Include twisted
                affine and ICSS elementary slices. Defaults to `None` (`True`
                in decorated mode, `False` otherwise).
            allow_bad_quivers (bool, optional): If False, exclude subtractions
                when the parent or resulting child quiver is classified as
                `"Bad"`. Defaults to `False`.
            decorated (bool, optional): If True (or if `self.decorations` is
                non-empty on the Coulomb branch), dispatch to
                `available_decorated_subtractions`. Defaults to `False`.
            branch (str, optional): Target moduli space branch (`"coulomb"` or
                `"higgs"`). Defaults to `"coulomb"`.
            keep_free_loops (bool, optional): Forwarded when `branch == "higgs"`
                to preserve free hypermultiplet loops. Defaults to `False`.
            reframe (bool | None, optional): Forwarded when `branch == "higgs"`
                to control post-subtraction unframing/reframing. Defaults to
                `None`.
            include_node_merging (bool, optional): Forwarded to decorated
                subtraction to include Rule 3 decorated node merges. Defaults
                to `True`.
            rebalancing_mode (str, optional): Rebalancing convention
                (`"unitary"`, `"orthosymplectic"`, or `"flavor"`). Defaults to
                `"unitary"`.
            warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
                (`UserWarning`) notices. Defaults to `True`.

        Returns:
            SubtractionMatchList: List of `SubtractionMatch` objects.

        Raises:
            ValueError: If `branch` is neither `"coulomb"` nor `"higgs"`.
        """
        b_norm = branch.strip().lower()
        if b_norm in ("higgs", "hb"):
            return self.available_higgs_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                reframe=reframe,
                warn=warn,
            )
        if b_norm not in ("coulomb", "cb"):
            raise ValueError(
                f"Unsupported branch={branch!r}; expected 'coulomb' or 'higgs'."
            )
        if decorated or bool(self.decorations):
            eff_submult = (
                True
                if include_submultiplicity is None
                else bool(include_submultiplicity)
            )
            eff_exotic = (
                True
                if include_exotic_slices is None
                else bool(include_exotic_slices)
            )
            return self.available_decorated_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
                include_kleinian=True,
                include_submultiplicity=eff_submult,
                include_exotic_slices=eff_exotic,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
                rebalancing_mode=rebalancing_mode,
                warn=warn,
            )

        eff_submult = (
            False
            if include_submultiplicity is None
            else bool(include_submultiplicity)
        )
        eff_exotic = (
            False
            if include_exotic_slices is None
            else bool(include_exotic_slices)
        )

        from contextlib import nullcontext

        from .deformation.subtraction import QuiverSubtraction

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            engine = QuiverSubtraction(
                self._prepare_for_deformation(),
                rebalancing_mode=rebalancing_mode,
                warn=warn,
            )
            return engine.find_subtractions(
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                templates=templates,
                include_kleinian=include_kleinian,
                include_submultiplicity=eff_submult,
                include_exotic_slices=eff_exotic,
                allow_bad_quivers=allow_bad_quivers,
            )

    def available_decorated_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        templates: Any = None,
        include_kleinian: bool = True,
        include_submultiplicity: bool = True,
        include_exotic_slices: bool = True,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
        rebalancing_mode: str = "unitary",
        warn: bool = True,
    ) -> Any:
        """Return valid decorated Coulomb-branch subtractions and node merges.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank bound.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice or
                algebra filter. Defaults to `None`.
            keep_connected (bool, optional): Retain only connected results.
                Defaults to `False`.
            templates (Any, optional): Custom template `Quiver` or list of
                `(name, Quiver)` pairs. Defaults to `None`.
            include_kleinian (bool, optional): Include Kleinian slices.
                Defaults to `True`.
            include_submultiplicity (bool, optional): Enable loop-tolerant
                `U(1)` and NSL multi-edge matching. Defaults to `True`.
            include_exotic_slices (bool, optional): Include twisted affine and
                ICSS elementary slices. Defaults to `True`.
            include_node_merging (bool, optional): Include Rule 3 decorated
                node merges. Defaults to `True`.
            allow_bad_quivers (bool, optional): Exclude `"Bad"` quivers when
                `False`. Defaults to `False`.
            rebalancing_mode (str, optional): Rebalancing convention. Defaults
                to `"unitary"`.
            warn (bool, optional): Emit diagnostic `MqtoolsWarning` notices.
                Defaults to `True`.

        Returns:
            SubtractionMatchList: Valid decorated `SubtractionMatch` objects.
        """
        from .deformation.decorated_subtraction import (
            available_decorated_subtractions,
        )

        return available_decorated_subtractions(
            self,
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            templates=templates,
            include_kleinian=include_kleinian,
            include_submultiplicity=include_submultiplicity,
            include_exotic_slices=include_exotic_slices,
            include_node_merging=include_node_merging,
            allow_bad_quivers=allow_bad_quivers,
            rebalancing_mode=rebalancing_mode,
            warn=warn,
        )

    def available_higgs_subtractions(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        keep_free_loops: bool = False,
        reframe: bool | None = None,
        warn: bool = True,
    ) -> Any:
        """Return valid Higgs-branch minimal-degeneration subtractions.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank bound.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice filter.
                Defaults to `None`.
            keep_connected (bool, optional): Retain only connected results.
                Defaults to `False`.
            keep_free_loops (bool, optional): Retain free hypermultiplet loops
                instead of stripping them into `free_hypers`. Defaults to
                `False`.
            reframe (bool | None, optional): Reframe child quivers when input
                was framed. Defaults to `None` (matches input framing).
            warn (bool, optional): Emit diagnostic `MqtoolsWarning` notices.
                Defaults to `True`.

        Returns:
            SubtractionMatchList: Valid Higgs-branch `SubtractionMatch` items.
        """
        from .deformation.higgs_subtraction import available_higgs_subtractions

        return available_higgs_subtractions(
            self,
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            keep_free_loops=keep_free_loops,
            reframe=reframe,
            warn=warn,
        )

    def namikawa_weyl_group(
        self,
        *,
        branch: str = "higgs",
        rank_limit: int | None = None,
    ) -> dict[str, Any]:
        """Compute the Namikawa Weyl group from codimension-1 top slices.

        Args:
            branch (str, optional): Target moduli branch (`"higgs"` or
                `"coulomb"`). Defaults to `"higgs"`.
            rank_limit (int | None, optional): Maximum template Cartan rank.
                Defaults to `None`.

        Returns:
            dict[str, Any]: Dictionary describing `factors`, `label`, `order`,
            and codimension-1 slice multiplicities.
        """
        from .deformation.higgs_subtraction import namikawa_weyl_group

        return namikawa_weyl_group(self, branch=branch, rank_limit=rank_limit)

    def available_deformations(
        self,
        multiplicity: int | None = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
        *,
        templates: Any = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
        unit_ranks: bool | str = False,
        warn: bool = True,
    ) -> Any:
        """Return a `SubtractionMatchList` of valid quiver deformations.

        Args:
            multiplicity (int | None): Optional fixed multiplier `m`. Defaults
                to None.
            rank_limit (int | None): Maximum rank of Dynkin templates. If
                `None`, scales automatically to `max(10, self.n)`. Defaults to
                None.
            algebra (str | list[str] | None): Optional algebra or slice filter
                (e.g. `"D5"`, `"E6^(1)"`, `"A"`). Defaults to None.
            keep_connected (bool): If True, keep only connected results.
                Defaults to False.
            include_affine (bool): Whether to include affine templates.
                Defaults to True.
            check_hb (bool): Whether to enforce Higgs branch dimension
                conservation. Defaults to True.
            templates (Any): Optional custom (non-necessarily-good) template
                `Quiver` or list of templates. Defaults to None.
            fi_only (bool): If True, restrict built-in templates strictly to
                finite (non-good) FI templates. Defaults to False.
            freeze_rebalancing (bool): If True, freeze prior rebalancing nodes
                (`is_rebalancing=True`) during matching and `U(m)` excess
                restoration. Defaults to False.
            allow_bad_quivers (bool): When `check_hb=True`, if False, return an
                empty list when the parent quiver is `"Bad"`. Defaults to
                False.
            allow_bad_leaves (bool): When `check_hb=True`, if False, discard
                candidate results classified as `"Bad"`. Defaults to False.
            unit_ranks (bool | str): Controls finite non-A Dynkin template node
                ranks (`False` for dual Kac comarks, `True` for all-unit ranks,
                or `"both"` for their deduplicated union). Defaults to False.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices. Defaults to `True`.

        Returns:
            SubtractionMatchList: List of `SubtractionMatch` objects.
        """
        from contextlib import nullcontext

        from .deformation.deformer import QuiverDeformer

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            engine = QuiverDeformer(self._prepare_for_deformation(), warn=warn)
            return engine.find_subtractions(
                multiplicity=multiplicity,
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
                templates=templates,
                fi_only=fi_only,
                freeze_rebalancing=freeze_rebalancing,
                allow_bad_quivers=allow_bad_quivers,
                allow_bad_leaves=allow_bad_leaves,
                unit_ranks=unit_ranks,
            )

    @staticmethod
    def _classify_quotient_token(token: str) -> str:
        """Classify a quotient group token into its engine family identifier.

        Recognizes `'OS'` (including `'_framed'`, `'G2'`, `'Spin(...)'`),
        `'U_product'` (`'U(n)xU(n')'`), `'SU_product'` (`'SU(n)xSU(n')'`),
        `'USp_half'` (`'USp(2n)+1/2F'`, `'Sp(n)+1/2F'`), `'U'` (`'U(1)'`,
        `'U(n)'`), `'USp'`, `'SO'`, and `'SU'`.

        Args:
            token (str): Quotient group or Cartan series identifier.

        Returns:
            str: Canonical quotient engine family key.
        """
        compact = re.sub(r"\s+", "", token.strip())
        u_comp = compact.upper()
        if (
            u_comp.endswith(("_OS", "_FRAMED"))
            or u_comp in ("G2", "G_2")
            or u_comp.startswith("SPIN")
        ):
            return "OS"
        norm_prod = re.sub(r"\\times", "x", compact, flags=re.IGNORECASE)
        if u_comp in ("UXU", "U*U", "U_PRODUCT") or re.match(
            r"^U\(\d+\)(?:x|\*)U\(\d+\)$", norm_prod, re.IGNORECASE
        ):
            return "U_product"
        if (
            u_comp in ("SUXSU", "SU*SU", "SU_PRODUCT", "AXA")
            or re.match(
                r"^(?:SU|SL)\(\d+\)(?:x|\*)(?:SU|SL)\(\d+\)$",
                norm_prod,
                re.IGNORECASE,
            )
            or re.match(
                r"^A_?\d+(?:x|\*)A_?\d+$",
                norm_prod,
                re.IGNORECASE,
            )
        ):
            return "SU_product"
        if u_comp in (
            "USP_HALF",
            "USP+1/2F",
            "SP+1/2F",
            "C+1/2F",
            "USP+1/2",
            "SP+1/2",
            "C+1/2",
            "USP(2N)+1/2F",
            "SP(N)+1/2F",
            "C_N+1/2F",
        ) or re.match(
            r"^(?:USP|SP|C_?)\(?\d+\)?\+(?:1/2|0\.5)F?$",
            u_comp,
        ):
            return "USp_half"
        if u_comp in ("U", "U(N)") or re.match(r"^U\(\d+\)$", u_comp):
            return "U"
        if u_comp.startswith(("USP", "SP", "C")):
            return "USp"
        if u_comp.startswith(("SO", "O(", "B", "D")):
            return "SO"
        return "SU"

    def available_quotients(
        self,
        templates: Any = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
        *,
        algebra: str | list[str] | None = None,
        allow_bad_quivers: bool = False,
        framed: bool | None = None,
        warn: bool = True,
    ) -> Any:
        """Return a `SubtractionMatchList` of quotient subtractions.

        Automatically dispatches to `OrthosymplecticQuotientSubtraction` on
        orthosymplectic quivers, and routes `SU(n)`, `U(1)`/`U(n)`,
        `U(n)xU(n')`/`SU(n)xSU(n')`, `USp(2n)`, `USp(2n)+1/2F`, and `SO(m)`
        quotient specifications on unitary quivers to
        `UnitaryQuotientSubtraction`, `ProductGroupQuotientSubtraction`, and
        `ClassicalQuotientSubtraction`.

        Args:
            templates (Any, optional): Optional template specification (`None`,
                a slice name `str`, a `list[str]`, a single `Quiver`, or a
                `list[tuple[str, Quiver]]`). Defaults to `None`.
            rank_limit (int, optional): Maximum template rank when `templates`
                is `None`. Defaults to `10`.
            keep_connected (bool, optional): If True, keep only connected
                results. Defaults to `False`.
            algebra (str | list[str] | None, optional): Optional algebra family
                filter (e.g. `"SU"`, `"U"`, `"USp"`, `"USp_half"`, `"SO"`,
                `"UxU"`, `"SUxSU"`). Defaults to `None`.
            allow_bad_quivers (bool, optional): If False, discard matches whose
                resulting branch quiver is `"Bad"`. Defaults to `False`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.
            warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
                (`UserWarning`) notices. Defaults to `True`.

        Returns:
            SubtractionMatchList: List of `SubtractionMatch` objects.
        """
        from contextlib import nullcontext

        from .deformation.base import SubtractionMatchList
        from .deformation.quotient import (
            ClassicalQuotientSubtraction,
            OrthosymplecticQuotientSubtraction,
            ProductGroupQuotientSubtraction,
            UnitaryQuotientSubtraction,
        )

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            prepared = self._prepare_for_deformation()
            raw_copy = copy.deepcopy(self)
            is_os = prepared.graph_type == "OS" or any(
                n.algebra in ("SO", "USp") for n in prepared.nodes
            )

            def make_engine(fam: str) -> Any:
                """Instantiate the quotient subtraction engine for family `fam`.

                Args:
                    fam (str): Quotient family token (`"SU"`, `"U"`,
                        `"U_product"`, `"SU_product"`, `"USp"`, `"USp_half"`,
                        `"SO"`, or `"OS"`).

                Returns:
                    Any: Configured `BaseQuotientSubtraction` subclass instance.
                """
                if is_os or fam == "OS":
                    return OrthosymplecticQuotientSubtraction(
                        prepared,
                        warn=warn,
                        framed=bool(framed),
                    )
                if fam in ("USp", "USp_half", "SO"):
                    eng_cl = ClassicalQuotientSubtraction(
                        prepared, subtraction_type=fam
                    )
                    eng_cl.warn = warn
                    return eng_cl
                if fam == "U_product":
                    return ProductGroupQuotientSubtraction(
                        raw_copy, product_family="U", warn=warn
                    )
                if fam == "SU_product":
                    return ProductGroupQuotientSubtraction(
                        prepared, product_family="SU", warn=warn
                    )
                if fam == "U":
                    return UnitaryQuotientSubtraction(raw_copy, warn=warn)
                return UnitaryQuotientSubtraction(prepared, warn=warn)

            if is_os:
                return make_engine("OS").find_subtractions(
                    templates=templates,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    allow_bad_quivers=allow_bad_quivers,
                    framed=framed,
                )

            if isinstance(templates, str):
                fam = self._classify_quotient_token(templates)
                return make_engine(fam).find_subtractions(
                    templates=templates,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                    allow_bad_quivers=allow_bad_quivers,
                    framed=framed,
                )

            if isinstance(templates, list) and templates:
                combined: list[Any] = []
                if isinstance(templates[0], str):
                    grouped_str: dict[str, list[str]] = {}
                    for tok in templates:
                        fam = self._classify_quotient_token(tok)
                        grouped_str.setdefault(fam, []).append(tok)
                    for fam, toks in grouped_str.items():
                        combined.extend(
                            make_engine(fam).find_subtractions(
                                templates=toks,
                                keep_connected=keep_connected,
                                rank_limit=rank_limit,
                                allow_bad_quivers=allow_bad_quivers,
                                framed=framed,
                            )
                        )
                    return SubtractionMatchList(combined)
                if isinstance(templates[0], tuple):
                    grouped_pairs: dict[str, list[tuple[str, Quiver]]] = {}
                    for name, tmpl in templates:
                        t_os = tmpl.graph_type == "OS" or any(
                            n.algebra in ("SO", "USp") for n in tmpl.nodes
                        )
                        fam = (
                            "OS"
                            if t_os
                            else self._classify_quotient_token(str(name))
                        )
                        grouped_pairs.setdefault(fam, []).append((name, tmpl))
                    for fam, pairs in grouped_pairs.items():
                        combined.extend(
                            make_engine(fam).find_subtractions(
                                templates=pairs,
                                keep_connected=keep_connected,
                                rank_limit=rank_limit,
                                allow_bad_quivers=allow_bad_quivers,
                                framed=framed,
                            )
                        )
                    return SubtractionMatchList(combined)

            if isinstance(templates, Quiver):
                t_os = templates.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in templates.nodes
                )
                t_kind = templates.graph.graph.get("quotient_kind")
                if t_os:
                    fam = "OS"
                elif t_kind in (
                    "U_product",
                    "SU_product",
                    "USp_half",
                    "U",
                ):
                    fam = str(t_kind)
                elif t_kind == "U(1)":
                    fam = "U"
                elif isinstance(algebra, str):
                    fam = self._classify_quotient_token(algebra)
                else:
                    fam = "SU"
                return make_engine(fam).find_subtractions(
                    templates=templates,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                    allow_bad_quivers=allow_bad_quivers,
                    framed=framed,
                )

            if isinstance(algebra, str):
                fam = self._classify_quotient_token(algebra)
                return make_engine(fam).find_subtractions(
                    templates=None,
                    keep_connected=keep_connected,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    allow_bad_quivers=allow_bad_quivers,
                    framed=framed,
                )

            if isinstance(algebra, list) and algebra:
                combined_alg: list[Any] = []
                grouped_alg: dict[str, list[str]] = {}
                for tok in algebra:
                    fam = self._classify_quotient_token(tok)
                    grouped_alg.setdefault(fam, []).append(tok)
                for fam, toks in grouped_alg.items():
                    combined_alg.extend(
                        make_engine(fam).find_subtractions(
                            templates=None,
                            keep_connected=keep_connected,
                            rank_limit=rank_limit,
                            algebra=toks,
                            allow_bad_quivers=allow_bad_quivers,
                            framed=framed,
                        )
                    )
                return SubtractionMatchList(combined_alg)

            return make_engine("SU").find_subtractions(
                templates=templates,
                keep_connected=keep_connected,
                rank_limit=rank_limit,
                algebra=algebra,
                allow_bad_quivers=allow_bad_quivers,
                framed=framed,
            )

    def subquivers(
        self,
        k: int | None = None,
        connected: bool = True,
        *,
        min_nodes: int = 1,
        max_nodes: int | None = None,
    ) -> list[Any]:
        """Enumerate induced `SubQuiver` instances of this quiver.

        Args:
            k (int | None): Optional exact node count filter. If None,
                enumerates sizes `min_nodes <= size <= max_nodes` (defaulting
                to `1 <= size <= self.n`). Defaults to None.
            connected (bool): If True, restrict to connected induced subgraphs.
                Defaults to True.
            min_nodes (int): Minimum node count when `k` is None. Defaults to
                1.
            max_nodes (int | None): Maximum node count when `k` is None.
                Defaults to None (`self.n`).

        Returns:
            list[SubQuiver]: List of `SubQuiver` instances (each a subclass of
            `Quiver`).
        """
        from .deformation.subquiver import SubQuiverIterator

        if self.n == 0:
            return []
        if k is not None:
            if k < 1 or k > self.n:
                return []
            iterator = SubQuiverIterator(self, min_nodes=k, max_nodes=k)
            return list(iterator.get_subquivers_of_size(k, connected=connected))

        lo = max(1, min_nodes)
        hi = self.n if max_nodes is None else min(self.n, max_nodes)
        if lo > hi:
            return []
        iterator = SubQuiverIterator(self, min_nodes=lo, max_nodes=hi)
        if connected:
            return list(iterator.get_all_connected_subquivers())
        results = []
        for size in range(lo, hi + 1):
            results.extend(
                iterator.get_subquivers_of_size(size, connected=False)
            )
        return results

    def subtract(
        self,
        target: Any = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        template: Quiver | None = None,
        mapping: dict[int, int] | None = None,
        templates: Any = None,
        include_kleinian: bool = False,
        include_submultiplicity: bool | None = None,
        include_exotic_slices: bool | None = None,
        allow_bad_quivers: bool = False,
        decorated: bool = False,
        branch: str = "coulomb",
        keep_free_loops: bool = False,
        reframe: bool | None = None,
        include_node_merging: bool = True,
        rebalancing_mode: str = "unitary",
        warn: bool = True,
    ) -> Any:
        """Apply a quiver subtraction or return all valid subtractions.

        Dispatches to `higgs_subtract` when `branch == "higgs"` and to
        `decorated_subtract` when `decorated=True` or `self.decorations` is
        non-empty on the Coulomb branch.

        Args:
            target (str | int | Quiver | SubtractionMatch | dict | None):
                Optional slice name (e.g. `"e8"`, `"D6^(1)"`, `"2a2"`, `"m"`),
                match index, template `Quiver`, mapping `dict`, or
                `SubtractionMatch`. If `None`, returns all valid
                `(slice_name, child_quiver)` pairs.
            rank_limit (int | None, optional): Maximum rank of templates to
                consider. If `None`, scales to `max(10, self.n)`. Defaults to
                `None`.
            algebra (str | list[str] | None, optional): Optional algebra or
                slice filter. Defaults to `None`.
            keep_connected (bool, optional): If True, retain only subtractions
                that leave the parent graph connected. Defaults to `False`.
            template (Quiver | None, optional): Explicit template quiver when
                `target` is a mapping `dict` or `SubQuiver`. Defaults to
                `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}` when `target` is a template `Quiver`. Defaults
                to `None`.
            templates (Any, optional): Optional custom template catalog when
                `target` is `None`. Defaults to `None`.
            include_kleinian (bool, optional): If True, include two-node
                multi-edge Kleinian surface singularity slices `A_{k-1}`.
                Defaults to `False`.
            include_submultiplicity (bool | None, optional): Enable
                loop-tolerant `U(1)` and NSL multi-edge matching. Defaults to
                `None` (`True` in decorated mode, `False` otherwise).
            include_exotic_slices (bool | None, optional): Include twisted
                affine and ICSS elementary slices. Defaults to `None` (`True`
                in decorated mode, `False` otherwise).
            allow_bad_quivers (bool, optional): If False, reject subtractions
                when the parent or resulting child quiver is classified as
                `"Bad"`. Defaults to `False`.
            decorated (bool, optional): If True (or if `self.decorations` is
                non-empty on the Coulomb branch), dispatch to
                `decorated_subtract`. Defaults to `False`.
            branch (str, optional): Target moduli space branch (`"coulomb"` or
                `"higgs"`). Defaults to `"coulomb"`.
            keep_free_loops (bool, optional): Forwarded when `branch == "higgs"`
                to preserve free hypermultiplet loops. Defaults to `False`.
            reframe (bool | None, optional): Forwarded when `branch == "higgs"`
                to control post-subtraction unframing/reframing. Defaults to
                `None`.
            include_node_merging (bool, optional): Forwarded to decorated
                subtraction to include Rule 3 decorated node merges. Defaults
                to `True`.
            rebalancing_mode (str, optional): Rebalancing convention
                (`"unitary"`, `"orthosymplectic"`, or `"flavor"`). Defaults to
                `"unitary"`.
            warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
                (`UserWarning`) notices. Defaults to `True`.

        Returns:
            Quiver | list[tuple[str, Quiver]]: Residual `Quiver` when `target`
            is provided, or list of `(slice_name, child_quiver)` pairs when
            `target` is `None`.

        Raises:
            ValueError: If `branch` is neither `"coulomb"` nor `"higgs"`.
        """
        b_norm = branch.strip().lower()
        if b_norm in ("higgs", "hb"):
            return self.higgs_subtract(
                target=target,
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                keep_free_loops=keep_free_loops,
                reframe=reframe,
                warn=warn,
            )
        if b_norm not in ("coulomb", "cb"):
            raise ValueError(
                f"Unsupported branch={branch!r}; expected 'coulomb' or 'higgs'."
            )
        if decorated or bool(self.decorations):
            eff_submult = (
                True
                if include_submultiplicity is None
                else bool(include_submultiplicity)
            )
            eff_exotic = (
                True
                if include_exotic_slices is None
                else bool(include_exotic_slices)
            )
            return self.decorated_subtract(
                target=target,
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                template=template,
                mapping=mapping,
                templates=templates,
                include_kleinian=True,
                include_submultiplicity=eff_submult,
                include_exotic_slices=eff_exotic,
                include_node_merging=include_node_merging,
                allow_bad_quivers=allow_bad_quivers,
                rebalancing_mode=rebalancing_mode,
                warn=warn,
            )

        eff_submult = (
            False
            if include_submultiplicity is None
            else bool(include_submultiplicity)
        )
        eff_exotic = (
            False
            if include_exotic_slices is None
            else bool(include_exotic_slices)
        )

        from contextlib import nullcontext

        from .deformation.subtraction import QuiverSubtraction

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            prepared, idx_map = self._prepare_for_deformation_with_map()
            remapped_map, _, remapped_target = self._remap_deformation_indices(
                idx_map, mapping=mapping, target=target
            )
            engine = QuiverSubtraction(
                prepared, rebalancing_mode=rebalancing_mode, warn=warn
            )
            eff_target = (
                remapped_target if remapped_target is not None else template
            )
            if eff_target is not None:
                return engine.apply_subtraction(
                    eff_target,
                    template=template if remapped_target is not None else None,
                    mapping=remapped_map,
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=eff_submult,
                    include_exotic_slices=eff_exotic,
                    allow_bad_quivers=allow_bad_quivers,
                )
            return [
                (m.name, m.apply())
                for m in engine.find_subtractions(
                    rank_limit=rank_limit,
                    algebra=algebra,
                    keep_connected=keep_connected,
                    templates=templates,
                    include_kleinian=include_kleinian,
                    include_submultiplicity=eff_submult,
                    include_exotic_slices=eff_exotic,
                    allow_bad_quivers=allow_bad_quivers,
                )
            ]

    def decorated_subtract(
        self,
        target: Any = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        template: Quiver | None = None,
        mapping: dict[int, int] | None = None,
        templates: Any = None,
        include_kleinian: bool = True,
        include_submultiplicity: bool = True,
        include_exotic_slices: bool = True,
        include_node_merging: bool = True,
        allow_bad_quivers: bool = False,
        rebalancing_mode: str = "unitary",
        warn: bool = True,
    ) -> Any:
        """Apply a decorated quiver subtraction or decorated node merge.

        Args:
            target (Any, optional): Target slice name, match index, template
                `Quiver`, mapping `dict`, or `SubtractionMatch`. Defaults to
                `None`.
            rank_limit (int | None, optional): Maximum Cartan rank bound.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice filter
                when `target` is `None`. Defaults to `None`.
            keep_connected (bool, optional): Retain only connected results.
                Defaults to `False`.
            template (Quiver | None, optional): Explicit template `Quiver`.
                Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                `{q_idx: t_idx}`. Defaults to `None`.
            templates (Any, optional): Custom template catalog when `target` is
                `None`. Defaults to `None`.
            include_kleinian (bool, optional): Include Kleinian slices.
                Defaults to `True`.
            include_submultiplicity (bool, optional): Enable loop-tolerant
                `U(1)` and NSL multi-edge matching. Defaults to `True`.
            include_exotic_slices (bool, optional): Include twisted affine and
                ICSS elementary slices. Defaults to `True`.
            include_node_merging (bool, optional): Include Rule 3 decorated
                node merges. Defaults to `True`.
            allow_bad_quivers (bool, optional): Reject `"Bad"` quivers when
                `False`. Defaults to `False`.
            rebalancing_mode (str, optional): Rebalancing convention. Defaults
                to `"unitary"`.
            warn (bool, optional): Emit diagnostic `MqtoolsWarning` notices.
                Defaults to `True`.

        Returns:
            Quiver | list[tuple[str, Quiver]]: Residual `Quiver` when `target`
            is provided, or list of `(transition_name, child_quiver)` pairs.
        """
        from .deformation.decorated_subtraction import decorated_subtract

        return decorated_subtract(
            self,
            target=target,
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            template=template,
            mapping=mapping,
            templates=templates,
            include_kleinian=include_kleinian,
            include_submultiplicity=include_submultiplicity,
            include_exotic_slices=include_exotic_slices,
            include_node_merging=include_node_merging,
            allow_bad_quivers=allow_bad_quivers,
            rebalancing_mode=rebalancing_mode,
            warn=warn,
        )

    def higgs_subtract(
        self,
        target: Any = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        *,
        keep_free_loops: bool = False,
        reframe: bool | None = None,
        warn: bool = True,
    ) -> Any:
        """Apply a Higgs-branch subtraction via Crawley--Boevey rank reduction.

        Args:
            target (SubtractionMatch | str | int | None, optional): Target
                slice name, match index, or `SubtractionMatch`. Defaults to
                `None`.
            rank_limit (int | None, optional): Maximum Cartan rank bound.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice filter
                when `target` is `None`. Defaults to `None`.
            keep_connected (bool, optional): Retain only connected results.
                Defaults to `False`.
            keep_free_loops (bool, optional): Retain free hypermultiplet loops
                instead of stripping them into `free_hypers`. Defaults to
                `False`.
            reframe (bool | None, optional): Reframe child quivers when input
                was framed. Defaults to `None`.
            warn (bool, optional): Emit diagnostic `MqtoolsWarning` notices.
                Defaults to `True`.

        Returns:
            Quiver | list[tuple[str, Quiver]]: Residual `Quiver` when `target`
            is provided, or list of `(slice_name, child_quiver)` pairs.
        """
        from .deformation.higgs_subtraction import higgs_subtract

        return higgs_subtract(
            self,
            target=target,
            rank_limit=rank_limit,
            algebra=algebra,
            keep_connected=keep_connected,
            keep_free_loops=keep_free_loops,
            reframe=reframe,
            warn=warn,
        )

    def deform(
        self,
        target: Any = None,
        multiplicity: int | None = None,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
        *,
        template: Quiver | None = None,
        mapping: dict[int, int] | None = None,
        templates: Any = None,
        fi_nodes: Any = None,
        fi_only: bool = False,
        freeze_rebalancing: bool = False,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
        unit_ranks: bool | str = False,
        return_all: bool = False,
        warn: bool = True,
    ) -> Any:
        """Apply a quiver deformation or FI flow, or return all deformations.

        Supports finite and affine Dynkin transitions, arbitrary user-supplied
        (non-necessarily-good) template subtractions, and multi-node
        Fayet--Iliopoulos (FI) deformations via `fi_nodes`.

        Args:
            target (str | int | Quiver | SubtractionMatch | dict | None):
                Optional slice name (e.g. `"D5"`, `"A6"`, `"D4^(1)"`), match
                index, custom template `Quiver`, mapping `dict`, or
                `SubtractionMatch`. If None (and `fi_nodes` is None), returns
                all valid `(algebra_name, multiplicity, deformed_quiver)`
                triples.
            multiplicity (int | None): Optional fixed multiplier `m`. When
                None, matches any valid `m >= 1` (or defaults to `1` for raw
                mappings). Defaults to None.
            rank_limit (int | None): Maximum rank of Dynkin templates. If None,
                scales automatically to `max(10, self.n)`. Defaults to None.
            algebra (str | list[str] | None): Optional algebra filter. Defaults
                to None.
            keep_connected (bool): If True, keep only connected results.
                Defaults to False.
            include_affine (bool): Whether to include affine templates.
                Defaults to True.
            check_hb (bool): Whether to enforce Higgs branch dimension
                conservation. Defaults to True.
            template (Quiver | None): Explicit template quiver when `target` is
                a mapping `dict` or `SubQuiver`. Defaults to None.
            mapping (dict[int, int] | None): Explicit node mapping
                `{q_idx: t_idx}` when `target` is a template `Quiver`. Defaults
                to None.
            templates (Any): Optional custom template catalog when `target` is
                None. Defaults to None.
            fi_nodes (Sequence[int] | Mapping[int, int] | None): Sequence of
                `>= 2` active unitary gauge node indices, or mapping
                `{node_idx: zeta_i}` satisfying `sum_i N_i * zeta_i == 0`.
                Defaults to None.
            fi_only (bool): If True, restrict built-in searches strictly to
                finite (non-good) FI templates. Defaults to False.
            freeze_rebalancing (bool): If True, freeze prior rebalancing nodes
                (`is_rebalancing=True`) during matching and `U(m)` excess
                restoration. Defaults to False.
            allow_bad_quivers (bool): When `check_hb=True`, if False, reject
                `"Bad"` parent quivers. Defaults to False.
            allow_bad_leaves (bool): When `check_hb=True`, if False, discard
                `"Bad"` candidate results. Defaults to False.
            unit_ranks (bool | str): Controls finite non-A Dynkin template node
                ranks (`False` for dual Kac comarks, `True` for all-unit ranks,
                or `"both"` for their deduplicated union). Defaults to False.
            return_all (bool): When `fi_nodes` is provided, if True, return
                `list[Quiver]` containing all non-isomorphic extremal FI
                branches instead of packing multiple branches into a disjoint
                union. Defaults to False.
            warn (bool, optional): If `True`, emit diagnostic
                `MqtoolsWarning` (`UserWarning`) notices when `U(m)`
                rebalancing encounters non-divisible excess differences or a
                quotient group token is passed to `deform()`. Defaults to
                `True`.

        Returns:
            Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]:
            Deformed `Quiver` (or `list[Quiver]` when `return_all=True`) when
            `target` or `fi_nodes` is provided, or list of
            `(algebra_name, multiplicity, deformed_quiver)` triples otherwise.
        """
        from contextlib import nullcontext

        from .deformation.deformer import QuiverDeformer

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            prepared, idx_map = self._prepare_for_deformation_with_map()
            remapped_map, remapped_fi, remapped_target = (
                self._remap_deformation_indices(
                    idx_map, mapping=mapping, fi_nodes=fi_nodes, target=target
                )
            )
            engine = QuiverDeformer(prepared, warn=warn)
            if remapped_fi is not None:
                return engine.deform_fi(
                    remapped_fi,
                    check_hb=check_hb,
                    freeze_rebalancing=freeze_rebalancing,
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    return_all=return_all,
                )
            eff_target = (
                remapped_target if remapped_target is not None else template
            )
            if eff_target is not None:
                return engine.apply_subtraction(
                    eff_target,
                    template=template if remapped_target is not None else None,
                    multiplicity=multiplicity,
                    check_hb=check_hb,
                    mapping=remapped_map,
                    fi_only=fi_only,
                    freeze_rebalancing=freeze_rebalancing,
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    unit_ranks=unit_ranks,
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    include_affine=include_affine,
                    warn=warn,
                )
            return [
                (m.name, m.multiplicity, m.apply())
                for m in engine.find_subtractions(
                    multiplicity=multiplicity,
                    rank_limit=rank_limit,
                    algebra=algebra,
                    keep_connected=keep_connected,
                    include_affine=include_affine,
                    check_hb=check_hb,
                    templates=templates,
                    fi_only=fi_only,
                    freeze_rebalancing=freeze_rebalancing,
                    allow_bad_quivers=allow_bad_quivers,
                    allow_bad_leaves=allow_bad_leaves,
                    unit_ranks=unit_ranks,
                )
            ]

    def quotient(
        self,
        templates: Any = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
        *,
        target: Any = None,
        algebra: str | list[str] | None = None,
        mapping: dict[int, int] | None = None,
        return_all: bool = False,
        return_union: bool = True,
        framed: bool | None = None,
        warn: bool = True,
    ) -> Any:
        """Apply a single quotient subtraction or return all valid quotients.

        Args:
            templates (Any, optional): Optional quotient group or slice name
                (e.g. `"SU(2)"`, `"U(1)"`, `"U(2)"`, `"USp(4)"`,
                `"USp(2)+1/2F"`, `"SO(2)"`, `"U(2)xU(1)"`, `"SU(3)xSU(2)"`,
                `"SO(3)_framed"`), match index, `SubtractionMatch`, template
                `Quiver`, or explicit template list
                `list[tuple[str, Quiver]]`. Defaults to `None`.
            rank_limit (int, optional): Maximum template rank when `templates`
                is `None`. Defaults to `10`.
            keep_connected (bool, optional): If True, keep only connected
                results. Defaults to `False`.
            target (str | int | Quiver | SubtractionMatch | None, optional):
                Explicit single-step target selector. Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional algebra family
                filter (e.g. `"USp"`, `"SO"`, `"SU"`, `"U"`, `"UxU"`,
                `"SUxSU"`). Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping
                when subtracting a standalone template `Quiver`. Defaults to
                `None`.
            return_all (bool, optional): When a single target yields multiple
                non-isomorphic branches, if True, return `list[Quiver]` of
                individual cones. Defaults to `False`.
            return_union (bool, optional): When `return_all=False` and two or
                more cones are produced, if True, return a `QuiverUnion`
                container; if False, pack cones into a disjoint `Quiver`.
                Defaults to `True`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.
            warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
                (`UserWarning`) notices. Defaults to `True`.

        Returns:
            Quiver | QuiverUnion | list[Quiver] | list[tuple[str, Any]]:
            Quotiented `Quiver` or `QuiverUnion` (or `list[Quiver]` when
            `return_all=True`) when a single target is supplied, or list of
            `(quotient_name, child_result)` pairs otherwise.
        """
        from contextlib import nullcontext

        ctx = nullcontext() if warn else utils.mute_warnings()
        with ctx:
            return self._quotient_impl(
                templates=templates,
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                target=target,
                algebra=algebra,
                mapping=mapping,
                return_all=return_all,
                return_union=return_union,
                framed=framed,
            )

    def quotient_subtract(
        self,
        templates: Any = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
        *,
        target: Any = None,
        algebra: str | list[str] | None = None,
        mapping: dict[int, int] | None = None,
        return_all: bool = False,
        return_union: bool = True,
        framed: bool | None = None,
        warn: bool = True,
    ) -> Any:
        """Alias for `quotient` mirroring `mqtools.quotient_subtract`.

        Args:
            templates (Any, optional): Target quotient group name, index,
                `SubtractionMatch`, template `Quiver`, or template list.
                Defaults to `None`.
            rank_limit (int, optional): Maximum template rank. Defaults to
                `10`.
            keep_connected (bool, optional): Retain only connected results.
                Defaults to `False`.
            target (Any, optional): Explicit single-step target selector.
                Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional algebra family
                filter. Defaults to `None`.
            mapping (dict[int, int] | None, optional): Explicit node mapping.
                Defaults to `None`.
            return_all (bool, optional): Return `list[Quiver]` of cones when
                `True`. Defaults to `False`.
            return_union (bool, optional): Return `QuiverUnion` when `>= 2`
                cones are produced. Defaults to `True`.
            framed (bool | None, optional): Optional framed-OS template flag
                override. Defaults to `None`.
            warn (bool, optional): Emit diagnostic `MqtoolsWarning` notices.
                Defaults to `True`.

        Returns:
            Quiver | QuiverUnion | list[Quiver] | list[tuple[str, Any]]:
            Evaluated quotient result or list of `(name, result)` pairs.
        """
        return self.quotient(
            templates=templates,
            rank_limit=rank_limit,
            keep_connected=keep_connected,
            target=target,
            algebra=algebra,
            mapping=mapping,
            return_all=return_all,
            return_union=return_union,
            framed=framed,
            warn=warn,
        )

    def _quotient_impl(
        self,
        *,
        templates: Any,
        rank_limit: int,
        keep_connected: bool,
        target: Any,
        algebra: str | list[str] | None,
        mapping: dict[int, int] | None,
        return_all: bool = False,
        return_union: bool = True,
        framed: bool | None = None,
    ) -> Any:
        """Internal implementation helper for `Quiver.quotient`.

        Args:
            templates (Any): Quotient slice selector or template list.
            rank_limit (int): Maximum template rank.
            keep_connected (bool): Connectivity filter.
            target (Any): Explicit single-step target selector.
            algebra (str | list[str] | None): Algebra family filter.
            mapping (dict[int, int] | None): Explicit node mapping.
            return_all (bool, optional): Return all branches as `list[Quiver]`.
                Defaults to `False`.
            return_union (bool, optional): Return `QuiverUnion` for multi-cone
                unions when `return_all=False`. Defaults to `True`.
            framed (bool | None, optional): Optional framed-OS flag override.
                Defaults to `None`.

        Returns:
            Any: Quotiented `Quiver`, `QuiverUnion`, `list[Quiver]`, or list
            of `(name, result)` pairs.
        """
        from .deformation.base import SubtractionMatch, pack_disjoint_quivers
        from .deformation.quotient import (
            ClassicalQuotientSubtraction,
            OrthosymplecticQuotientSubtraction,
            ProductGroupQuotientSubtraction,
            UnitaryQuotientSubtraction,
        )

        prepared, idx_map = self._prepare_for_deformation_with_map()
        raw_copy = copy.deepcopy(self)
        is_os = prepared.graph_type == "OS" or any(
            n.algebra in ("SO", "USp") for n in prepared.nodes
        )

        def _apply_match_with_flags(match_obj: SubtractionMatch) -> Any:
            """Apply `match_obj` honoring `return_all` and `return_union`.

            Args:
                match_obj (SubtractionMatch): Matched quotient transition.

            Returns:
                Any: `list[Quiver]`, `QuiverUnion`, or `Quiver`.
            """
            if return_all:
                return match_obj.branches()
            if not return_union:
                if match_obj._deformer is not None and hasattr(
                    match_obj._deformer, "apply_branches"
                ):
                    return match_obj.apply(return_union=False)
                brs = match_obj.branches()
                return pack_disjoint_quivers(brs) if brs else match_obj.apply()
            return match_obj.apply()

        single_target = (
            target
            if target is not None
            else (
                templates
                if isinstance(templates, (str, int, SubtractionMatch, Quiver))
                and not isinstance(templates, bool)
                else None
            )
        )
        if single_target is not None:
            if isinstance(single_target, SubtractionMatch):
                res = _apply_match_with_flags(single_target)
                if res is not None:
                    return res
            if isinstance(single_target, int):
                matches = self.available_quotients(
                    rank_limit=rank_limit,
                    keep_connected=keep_connected,
                    algebra=algebra,
                    framed=framed,
                )
                return _apply_match_with_flags(matches[single_target])

            keep_raw_framing = False
            if is_os:
                eff_fr = bool(framed) or (
                    isinstance(single_target, str)
                    and single_target.strip().upper().endswith("_FRAMED")
                )
                engine: Any = OrthosymplecticQuotientSubtraction(
                    prepared, framed=eff_fr
                )
            elif isinstance(single_target, str):
                fam = self._classify_quotient_token(single_target)
                if fam == "OS":
                    eff_fr = bool(
                        framed
                    ) or single_target.strip().upper().endswith("_FRAMED")
                    engine = OrthosymplecticQuotientSubtraction(
                        prepared, framed=eff_fr
                    )
                elif fam in ("USp", "USp_half", "SO"):
                    engine = ClassicalQuotientSubtraction(
                        prepared, subtraction_type=fam
                    )
                elif fam == "U_product":
                    keep_raw_framing = True
                    engine = ProductGroupQuotientSubtraction(
                        raw_copy, product_family="U"
                    )
                elif fam == "SU_product":
                    engine = ProductGroupQuotientSubtraction(
                        prepared, product_family="SU"
                    )
                elif fam == "U":
                    keep_raw_framing = True
                    engine = UnitaryQuotientSubtraction(raw_copy)
                else:
                    engine = UnitaryQuotientSubtraction(prepared)
            elif isinstance(single_target, Quiver):
                t_os = single_target.graph_type == "OS" or any(
                    n.algebra in ("SO", "USp") for n in single_target.nodes
                )
                t_kind = single_target.graph.graph.get("quotient_kind")
                if t_os:
                    engine = OrthosymplecticQuotientSubtraction(
                        prepared,
                        framed=bool(framed) or t_kind == "OS_framed",
                    )
                elif t_kind == "U_product":
                    keep_raw_framing = True
                    engine = ProductGroupQuotientSubtraction(
                        raw_copy, product_family="U"
                    )
                elif t_kind == "SU_product":
                    engine = ProductGroupQuotientSubtraction(
                        prepared, product_family="SU"
                    )
                elif t_kind in ("U", "U(1)"):
                    keep_raw_framing = True
                    engine = UnitaryQuotientSubtraction(raw_copy)
                elif t_kind == "USp_half":
                    engine = ClassicalQuotientSubtraction(
                        prepared, subtraction_type="USp_half"
                    )
                elif isinstance(algebra, str):
                    alg_fam = self._classify_quotient_token(algebra)
                    if alg_fam in ("USp", "USp_half", "SO"):
                        engine = ClassicalQuotientSubtraction(
                            prepared, subtraction_type=alg_fam
                        )
                    elif alg_fam == "U_product":
                        keep_raw_framing = True
                        engine = ProductGroupQuotientSubtraction(
                            raw_copy, product_family="U"
                        )
                    elif alg_fam == "SU_product":
                        engine = ProductGroupQuotientSubtraction(
                            prepared, product_family="SU"
                        )
                    elif alg_fam == "U":
                        keep_raw_framing = True
                        engine = UnitaryQuotientSubtraction(raw_copy)
                    else:
                        engine = UnitaryQuotientSubtraction(prepared)
                else:
                    engine = UnitaryQuotientSubtraction(prepared)
            else:
                engine = UnitaryQuotientSubtraction(prepared)

            if keep_raw_framing:
                eff_map = dict(mapping) if mapping is not None else None
            else:
                eff_map, _, _ = self._remap_deformation_indices(
                    idx_map, mapping=mapping
                )
            return engine.apply_subtraction(
                single_target,
                mapping=eff_map,
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                return_all=return_all,
                return_union=return_union,
                framed=framed,
            )

        matches = self.available_quotients(
            templates=templates,
            rank_limit=rank_limit,
            keep_connected=keep_connected,
            algebra=algebra,
            framed=framed,
        )
        return [(m.name, _apply_match_with_flags(m)) for m in matches]

    def decay_and_fission(
        self,
        *,
        max_depth: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Build the Coulomb-branch decay and fission `HasseDiagram` of `self`.

        Args:
            max_depth (int | None, optional): Optional maximum transition depth.
                Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.deformation.decay_fission.decay_and_fission`.

        Returns:
            HasseDiagram: Decay and fission Hasse diagram rooted at `self`.
        """
        from .deformation.decay_fission import decay_and_fission

        return decay_and_fission(self, max_depth=max_depth, **kwargs)

    def decay_fission(
        self,
        *,
        max_depth: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Alias for `decay_and_fission`.

        Args:
            max_depth (int | None, optional): Optional maximum transition depth.
                Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `decay_and_fission`.

        Returns:
            HasseDiagram: Decay and fission Hasse diagram rooted at `self`.
        """
        return self.decay_and_fission(max_depth=max_depth, **kwargs)

    def available_decays(self, **kwargs: Any) -> list[Any]:
        """Return all valid single-step single-component decays of `self`.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to
                `mqtools.deformation.decay_fission.available_decays`.

        Returns:
            list[DecayTransition]: Available decay transitions.
        """
        from .deformation.decay_fission import available_decays

        return available_decays(self, **kwargs)

    def available_fissions(self, **kwargs: Any) -> list[Any]:
        """Return all valid single-step multi-component fissions of `self`.

        Args:
            **kwargs (Any): Optional keyword arguments forwarded to
                `mqtools.deformation.decay_fission.available_fissions`.

        Returns:
            list[DecayTransition]: Available fission transitions.
        """
        from .deformation.decay_fission import available_fissions

        return available_fissions(self, **kwargs)

    def polymerize(
        self,
        other: Quiver | str | None = None,
        group: str | None = None,
        **kwargs: Any,
    ) -> Quiver:
        """Polymerize `self` with `other` (chain) or self-cyclically (`None`).

        Args:
            other (Quiver | str | None, optional): Second quiver for chain
                polymerization, or `None` for cyclic self-polymerization.
                Defaults to `None`.
            group (str | None, optional): Target Lie group (`"SU(k)"`,
                `"U(k)"`, `"SO(N)"`, `"USp(2r)"`, `"Spin(K)"`). Defaults to
                `None`.
            **kwargs (Any): Additional keyword options (`leg1`, `leg2`, `mode`,
                `extend`).

        Returns:
            Quiver: Polymerized magnetic quiver.
        """
        from .deformation.polymerization import polymerize_quivers

        return polymerize_quivers(self, other, group=group, **kwargs)

    def chain_polymerize(
        self,
        other: Quiver | str,
        group: str | None = None,
        **kwargs: Any,
    ) -> Quiver:
        """Chain-polymerize `self` and `other` along compatible external legs.

        Args:
            other (Quiver | str): Second magnetic quiver or quiver string.
            group (str | None, optional): Target Lie group specification.
                Defaults to `None`.
            **kwargs (Any): Additional keyword options (`leg1`, `leg2`, `mode`)
                forwarded to `chain_polymerize`.

        Returns:
            Quiver: Chain-polymerized magnetic quiver.
        """
        from .deformation.polymerization import chain_polymerize

        return chain_polymerize(self, other, group=group, **kwargs)

    def cyclic_polymerize(
        self,
        group: str | None = None,
        **kwargs: Any,
    ) -> Quiver:
        """Cyclic-polymerize two distinct external legs on `self`.

        Args:
            group (str | None, optional): Target Lie group specification.
                Defaults to `None`.
            **kwargs (Any): Additional keyword options (`leg1`, `leg2`,
                `extend`) forwarded to `cyclic_polymerize`.

        Returns:
            Quiver: Cyclic-polymerized magnetic quiver.
        """
        from .deformation.polymerization import cyclic_polymerize

        return cyclic_polymerize(self, group=group, **kwargs)

    def available_polymerizations(
        self,
        other: Quiver | str | None = None,
    ) -> list[dict[str, Any]]:
        """Enumerate valid chain (`other != None`) or cyclic polymerizations.

        Args:
            other (Quiver | str | None, optional): Optional second quiver for
                chain mode. Defaults to `None` (cyclic mode).

        Returns:
            list[dict[str, Any]]: Discovered polymerization match descriptors.
        """
        from .deformation.polymerization import available_polymerizations

        return available_polymerizations(self, other)

    def maximal_legs(self, group: str | None = None) -> list[Any]:
        """Find maximal external balanced legs on `self`.

        Args:
            group (str | None, optional): Optional Lie group filter. Defaults
                to `None`.

        Returns:
            list[PolymerizationLeg]: Discovered `PolymerizationLeg` instances.
        """
        from .deformation.polymerization import find_maximal_legs

        return find_maximal_legs(self, group=group)

    def quiver_extend(
        self,
        peak_node: int | None = None,
        **kwargs: Any,
    ) -> Quiver:
        """Extend a shared central `U(k)` hub into a `U(k) - U(k)` bond.

        Args:
            peak_node (int | None, optional): Target `U(k)` hub node index.
                Defaults to `None`.
            **kwargs (Any): Additional keyword arguments (`split_legs`,
                `split_loops`) forwarded to `quiver_extend`.

        Returns:
            Quiver: Extended `Quiver` ready for cyclic polymerization.
        """
        from .deformation.polymerization import quiver_extend

        return quiver_extend(self, peak_node=peak_node, **kwargs)

    def hk_quotient(
        self,
        group: str,
        other: Quiver | str | None = None,
        *,
        mode: str = "auto",
        **kwargs: Any,
    ) -> Any:
        """Compute a unified Coulomb-branch hyper-Kahler quotient by `group`.

        Args:
            group (str): Quotient Lie group specification.
            other (Quiver | str | None, optional): Optional second quiver for
                diagonal chain polymerization. Defaults to `None`.
            mode (str, optional): Dispatch selector (`"auto"`, `"quotient"`,
                `"cyclic"`, or `"chain"`). Defaults to `"auto"`.
            **kwargs (Any): Mode-specific keyword options forwarded to
                `hk_quotient`.

        Returns:
            Any: Quotiented `Quiver`, `QuiverUnion`, or `list[Quiver]`.
        """
        from .deformation.polymerization import hk_quotient

        return hk_quotient(self, group, other=other, mode=mode, **kwargs)

    def fold(
        self,
        orbits: analysis.SymmetryGroup | Sequence[Sequence[int]],
        *,
        copy_quiver: bool = True,
        clear_folded_decoration: bool = False,
    ) -> Quiver:
        """Diagrammatically fold node orbits into a non-simply-laced quiver.

        Args:
            orbits (SymmetryGroup | Sequence[Sequence[int]]): `SymmetryGroup`
                (whose non-trivial `.legs` orbits are folded) or disjoint
                symmetry orbits of node indices to fold.
            copy_quiver (bool, optional): If True, return a folded copy; if
                False, mutate `self` in place. Defaults to `True`.
            clear_folded_decoration (bool, optional): Clear shared decoration
                tags on folded orbit nodes when True. Defaults to `False`.

        Returns:
            Quiver: Folded `Quiver` instance.
        """
        return analysis.fold_quiver(
            self,
            orbits,
            copy_quiver=copy_quiver,
            clear_folded_decoration=clear_folded_decoration,
        )

    def fuse(
        self,
        other: Quiver | str,
        flavor_node_self: int,
        flavor_node_other: int,
    ) -> Quiver:
        """Fuse `self` and `other` by gauging a shared flavor node `[G] -> (G)`.

        Args:
            other (Quiver | str): Second quiver or linear quiver string.
            flavor_node_self (int): Node index of `[G]` in `self`.
            flavor_node_other (int): Node index of `[G]` in `other`.

        Returns:
            Quiver: Fused `Quiver` with `(G)` promoted to a gauge node.
        """
        from .deformation.polymerization import fuse_quivers

        return fuse_quivers(self, other, flavor_node_self, flavor_node_other)

    def add_slice(
        self,
        slice_name: str | Quiver,
        *,
        rebalancing_node: int | None = None,
        return_all: bool = False,
    ) -> Quiver | list[Quiver]:
        """Grow `self` bottom-up by adding an elementary slice `slice_name`.

        Args:
            slice_name (str | Quiver): Elementary slice label or template
                `Quiver`.
            rebalancing_node (int | None, optional): Target `U(1)` anchor node
                index. Defaults to `None`.
            return_all (bool, optional): Return all non-isomorphic grown
                quivers when True. Defaults to `False`.

        Returns:
            Quiver | list[Quiver]: Grown parent `Quiver` or list of candidates.
        """
        from .deformation.addition import add_slice

        return add_slice(
            self,
            slice_name,
            rebalancing_node=rebalancing_node,
            return_all=return_all,
        )

    def available_additions(
        self,
        slice_name: str | Sequence[str] | None = None,
        *,
        rebalancing_node: int | None = None,
        rank_limit: int = 8,
    ) -> list[tuple[str, Quiver]]:
        """Enumerate valid bottom-up elementary slice additions on `self`.

        Args:
            slice_name (str | Sequence[str] | None, optional): Optional slice
                filter. Defaults to `None`.
            rebalancing_node (int | None, optional): Optional `U(1)` anchor
                node index. Defaults to `None`.
            rank_limit (int, optional): Maximum template Cartan rank. Defaults
                to `8`.

        Returns:
            list[tuple[str, Quiver]]: Valid `(slice_label, grown_quiver)` pairs.
        """
        from .deformation.addition import available_additions

        return available_additions(
            self,
            slice_name=slice_name,
            rebalancing_node=rebalancing_node,
            rank_limit=rank_limit,
        )

    def identify_slice(self) -> str | None:
        """Identify `self` if it is isomorphic to an elementary slice quiver.

        Returns:
            str | None: Canonical slice label (e.g. `"a2"`, `"e6"`, `"c3"`) or
            `None` if `self` is not a cataloged elementary slice.
        """
        from .generation.slices import identify_elementary_slice

        return identify_elementary_slice(self)

    def brane_lock_cones(
        self,
        lock_sets: Sequence[Sequence[int]] | None = None,
    ) -> Any:
        """Construct the multi-cone `QuiverUnion` from NS5/D3 brane locking.

        Args:
            lock_sets (Sequence[Sequence[int]] | None, optional): Explicit node
                sets to lock into merged `U(N)` nodes. Defaults to `None`.

        Returns:
            QuiverUnion: Multi-cone Coulomb-branch union across lock patterns.
        """
        from .deformation.orbifolds import brane_lock_cones

        return brane_lock_cones(self, lock_sets=lock_sets)

    def coulomb_orbifold(
        self,
        quotient_order: int,
        *,
        cycle_nodes: Sequence[int] | None = None,
    ) -> Quiver:
        """Apply a discrete `Z_q` orbifold quotient on a quiver cycle.

        Args:
            quotient_order (int): Positive integer cyclic quotient order `q`.
            cycle_nodes (Sequence[int] | None, optional): Explicit cycle node
                indices. Defaults to `None`.

        Returns:
            Quiver: Orbifolded magnetic quiver.
        """
        from .deformation.orbifolds import coulomb_orbifold_quiver

        return coulomb_orbifold_quiver(
            self, quotient_order, cycle_nodes=cycle_nodes
        )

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
        r"""Export the quiver diagram as a standalone LaTeX TikZ code block.

        Args:
            include_preamble (bool): If True, prepend standard LaTeX package
                and `\tikzset` definitions. Defaults to False.
            baseline (str): TikZ baseline option. Defaults to `"0"`.
            font (str): TikZ font command. Defaults to `r"\footnotesize"`.
            style (str): Visual style preset (`"hanany-witten"`,
                `"minimal"`, or `"colored"`). Defaults to
                `"hanany-witten"`.
            scale (float): Coordinate spacing in centimeters between adjacent
                nodes. Defaults to `1.5`.
            show_excess (bool): If True, annotate each gauge node with its
                excess number e_i below the node. Defaults to False.
            filename (str | None): Optional file path to save the generated
                TikZ snippet. Defaults to None.
            node_color (Any, optional): Custom node fill color specification
                (single color, per-node sequence, or dictionary keyed by node
                ID, non-empty tuple/frozenset of node IDs, `"rebalancing"`,
                algebra `"U"`, `"SU"`, `"U/SU"`, `"SO"`, `"USp"`, `"G2"`,
                `"F4"`, `"E6"`, `"E7"`, `"E8"`, role `"gauge"`, `"flavor"`, or
                `"default"` / `"all"`). Supports `xcolor` base and `dvipsnames`
                names, `"color1!p[!color2]"` mixes, HTML hex codes
                (`"#RRGGBB"`), 8-bit integer RGB triples `(R, G, B)` in
                `[0, 255]`, and normalized float RGB triples `(r, g, b)` in
                `[0.0, 1.0]`. Base `xcolor` names/mixes emit `fill=<name>`
                directly, whereas HTML, RGB, and `dvipsnames` colors emit
                scoped `\definecolor` declarations inside the `tikzpicture`
                environment. Defaults to None (opaque `"red"` for `SO`, opaque
                `"blue"` for `USp`, and `"green!35"` for exceptional `G2`..`E8`
                nodes).

        Returns:
            str: LaTeX `tikzpicture` environment string.
        """
        return utils._export_quiver_tikz(
            self,
            include_preamble=include_preamble,
            baseline=baseline,
            font=font,
            style=style,
            scale=scale,
            show_excess=show_excess,
            filename=filename,
            node_color=node_color,
        )

    def to_latex(
        self,
        tikz: bool = True,
        include_preamble: bool = False,
        **kwargs: Any,
    ) -> str:
        """Export the quiver to LaTeX (TikZ diagram or inline math expression).

        Args:
            tikz (bool): If True, return a `tikzpicture` block via
                `to_tikz`; if False, return an inline math string encoding
                edges, self-loops, hyperedges, disconnected components, and
                decoupled `free_hypers`. Defaults to True.
            include_preamble (bool): If True and `tikz=True`, prepend the
                standard TikZ preamble. Defaults to False.
            **kwargs (Any): Additional keyword arguments forwarded to
                `to_tikz`.

        Returns:
            str: LaTeX representation of the quiver.
        """
        if tikz:
            return self.to_tikz(include_preamble=include_preamble, **kwargs)
        return utils._format_quiver_inline_latex(self)

    def to_mathematica(self) -> str:
        """Export the quiver graph and matter data in Mathematica syntax.

        Returns:
            str: Mathematica `Association` encoding `"Nodes"`, `"Adjacency"`,
            `"Edges"`, `"Hyperedges"`, `"FreeHypers"`, and (when present)
            `"DiscreteTheta"`.
        """
        node_ids = sorted(self.graph.nodes())
        idx_map = {nid: pos for pos, nid in enumerate(node_ids)}
        ordered_nodes = [self.graph.nodes[nid]["data"] for nid in node_ids]
        adj = self.adjacency_matrix().astype(int).tolist()
        nodes_str = ", ".join(f'"{nd.label}"' for nd in ordered_nodes)
        rows_str = ", ".join(
            "{" + ", ".join(str(x) for x in row) + "}" for row in adj
        )

        edge_entries: list[str] = []
        for u, v, data in sorted(
            self.graph.edges(data=True),
            key=lambda e: (min(e[0], e[1]), max(e[0], e[1])),
        ):
            w = data.get("weight", 1)
            u_lo, v_hi = (u, v) if u <= v else (v, u)
            iu, iv = idx_map[u_lo], idx_map[v_hi]
            nd_u = self.graph.nodes[u_lo]["data"]
            nd_v = self.graph.nodes[v_hi]["data"]
            if u_lo == v_hi:
                for m_c, q_c, r_c, tr_c in physics._unpack_self_loop_channels(
                    w, nd_u.algebra
                ):
                    if m_c <= 0:
                        continue
                    if r_c is None and not tr_c and q_c == 1:
                        edge_entries.append(f"{{{iu}, {iu}, {m_c}}}")
                    else:
                        rep_m = f'"{r_c}"' if r_c is not None else "None"
                        tr_m = "True" if tr_c else "False"
                        edge_entries.append(
                            f"{{{iu}, {iu}, {m_c}, {q_c}, {rep_m}, {tr_m}}}"
                        )
            else:
                for m_e, q_u, q_v in physics._unpack_edge_channels(
                    w, u_lo, v_hi, nd_u.is_flavor, nd_v.is_flavor
                ):
                    if m_e <= 0:
                        continue
                    if (q_u, q_v) == (1, 1):
                        edge_entries.append(f"{{{iu}, {iv}, {m_e}}}")
                    else:
                        edge_entries.append(
                            f"{{{iu}, {iv}, {m_e}, {{{q_u}, {q_v}}}}}"
                        )

        he_entries: list[str] = []
        for he in self.hyperedges:
            he_nodes_m = ", ".join(
                str(idx_map[int(u)]) for u in he["nodes"] if int(u) in idx_map
            )
            he_charges_m = ", ".join(str(int(q)) for q in he["charges"])
            he_reps_m = ", ".join(f'"{r}"' for r in he["reps"])
            he_entries.append(
                f'<|"Nodes" -> {{{he_nodes_m}}}, '
                f'"Multiplicity" -> {int(he["multiplicity"])}, '
                f'"Charges" -> {{{he_charges_m}}}, '
                f'"Matter" -> "{he["matter"]}", '
                f'"Reps" -> {{{he_reps_m}}}|>'
            )

        theta_entries = [
            f'{pos} -> "{nd.discrete_theta}"'
            for pos, nd in enumerate(ordered_nodes)
            if nd.discrete_theta is not None
        ]
        def _fmt_math_quotient(q_val: Any) -> str:
            """Format a normalized free-sector quotient for Mathematica.

            Args:
                q_val (Any): Normalized free-sector quotient.

            Returns:
                str: Mathematica expression string.
            """
            if isinstance(q_val, int):
                return str(q_val)
            if isinstance(q_val, tuple):
                return "{" + ", ".join(str(k) for k in q_val) + "}"
            if isinstance(q_val, Mapping):
                ords_m = (
                    "{" + ", ".join(str(k) for k in q_val["orders"]) + "}"
                )
                chgs_m = (
                    "{"
                    + ", ".join(
                        "{" + ", ".join(str(x) for x in r_c) + "}"
                        for r_c in q_val["charges"]
                    )
                    + "}"
                )
                return f'<|"Orders" -> {ords_m}, "Charges" -> {chgs_m}|>'
            return "None"

        extra_math: list[str] = []
        if self.free_twisted_hypers > 0:
            extra_math.append(
                f'"FreeTwistedHypers" -> {int(self.free_twisted_hypers)}'
            )
        if self.free_hypers_quotient is not None:
            extra_math.append(
                '"FreeHypersQuotient" -> '
                f"{_fmt_math_quotient(self.free_hypers_quotient)}"
            )
        if self.free_twisted_hypers_quotient is not None:
            extra_math.append(
                '"FreeTwistedHypersQuotient" -> '
                f"{_fmt_math_quotient(self.free_twisted_hypers_quotient)}"
            )
        if theta_entries:
            extra_math.append(
                f'"DiscreteTheta" -> <|{", ".join(theta_entries)}|>'
            )
        extra_part = f", {', '.join(extra_math)}" if extra_math else ""
        return (
            f'<|"Nodes" -> {{{nodes_str}}}, '
            f'"Adjacency" -> {{{rows_str}}}, '
            f'"Edges" -> {{{", ".join(edge_entries)}}}, '
            f'"Hyperedges" -> {{{", ".join(he_entries)}}}, '
            f'"FreeHypers" -> {int(self.free_hypers)}{extra_part}|>'
        )

    def summary(self) -> str:
        """Return a human-readable physical summary of the quiver.

        Returns:
            str: Formatted summary string.
        """
        return str(self)

    def __repr__(self) -> str:
        """Return a concise single-line summary of the quiver.

        Returns:
            str: Single-line summary representation of the quiver.
        """
        return utils._format_quiver_repr(self)

    def __str__(self) -> str:
        """Return a human-readable ASCII diagram and dimension summary.

        Returns:
            str: Multi-line ASCII diagram and moduli space summary.
        """
        return utils._format_quiver_str(self)

    def _repr_html_(self) -> str:
        """Render an HTML summary table for Jupyter notebooks.

        Returns:
            str: HTML table markup of the quiver properties.
        """
        return utils._format_quiver_html(self)

    def save(
        self,
        path: Any,
        format: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Save this quiver to `.mqdb`, `.json`, or `.pkl` on disk.

        Args:
            path (str | Path): Destination file path.
            format (str | None, optional): Explicit format selector
                (`"mqdb"`, `"json"`, or `"pickle"`). Inferred from `path`
                extension when `None`. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.save`.

        Returns:
            Path: Resolved output path written to disk.
        """
        from .io import save as _save

        return _save(self, path, format=format, **kwargs)

    def to_json(
        self,
        path: Any = None,
        *,
        compact: bool = True,
        indent: int = 2,
    ) -> str:
        """Export this quiver to a JSON string or file.

        Args:
            path (str | Path | None, optional): Output JSON file path. When
                `None`, returns the serialized JSON string without writing to
                disk. Defaults to `None`.
            compact (bool, optional): If `True`, serializes standard nodes as
                concise label strings (e.g. `"U(2)"`). Defaults to `True`.
            indent (int, optional): JSON indentation width. Defaults to `2`.

        Returns:
            str: Serialized JSON string (or saved file path string when `path`
            is provided).
        """
        import json
        from pathlib import Path

        payload = self.to_dict(compact=compact)
        text = json.dumps(payload, indent=indent)
        if path is not None:
            out_p = Path(path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(text + "\n", encoding="utf-8")
            return str(out_p)
        return text

    def to_pickle(self, path: Any, *, compress: bool = False) -> Any:
        """Serialize this quiver to a Python pickle file.

        Args:
            path (str | Path): Destination `.pkl` or `.pkl.gz` file path.
            compress (bool, optional): If `True`, compresses the pickle stream
                with `gzip`. Defaults to `False`.

        Returns:
            Path: Resolved output file path.
        """
        from .io import to_pickle as _to_pickle

        return _to_pickle(self, path, compress=compress)


def add_matter(
    quiver: Quiver,
    node: int,
    rep: str = "adjoint",
    count: int = 1,
    *,
    charge: int = 1,
    traceless: bool = False,
    flavor_algebra: str = "U",
) -> Quiver:
    """Attach `count` hypermultiplets in representation `rep` to `node`.

    Functional wrapper around `Quiver.add_matter`.

    Args:
        quiver (Quiver): Target `Quiver` instance to mutate and return.
        node (int): Target gauge node index in `quiver.graph`.
        rep (str, optional): Representation identifier (`"adjoint"` / `"adj"`,
            `"antisymmetric"` / `"asym"`, `"symmetric"` / `"sym"`,
            `"determinant"` / `"det"`, `"fundamental"` / `"fund"`, or
            `"antifundamental"` / `"antifund"`). Defaults to `"adjoint"`.
        count (int, optional): Number of hypermultiplets `>= 1` to add.
            Defaults to 1.
        charge (int, optional): Abelian or U(1) baryonic charge `q` of the
            hypermultiplet channel. Defaults to 1.
        traceless (bool, optional): If True, removes the neutral trace singlet
            from `"adjoint"`, `"antisymmetric"`, or `"symmetric"` self-loop
            channels. Defaults to False.
        flavor_algebra (str, optional): Flavor node algebra (`"U"`, `"SO"`,
            `"USp"`) used when `rep` is `"fundamental"` or `"antifundamental"`.
            Defaults to `"U"`.

    Returns:
        Quiver: `quiver` with updated excess numbers and connectivity.
    """
    return quiver.add_matter(
        node,
        rep=rep,
        count=count,
        charge=charge,
        traceless=traceless,
        flavor_algebra=flavor_algebra,
    )
