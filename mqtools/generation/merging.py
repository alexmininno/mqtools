"""Star quiver merger combining multiple T_rho_sigma theories.

Glues multiple 3d N=4 boundary theories into star-shaped quivers by identifying
common gauge and flavor nodes across shared junctions.
"""

import copy
import re
from collections.abc import Mapping, Sequence
from typing import Any

from ..core import _NODE_INDEXED_HS_DICT_KEYS, _remap_hs_kwargs
from ..quiver import Quiver, QuiverNode
from ..utils import _emit_user_warning
from .t_rho_sigma import (
    OrthoGlobalFormSpec,
    _expand_ortho_gf_schedule,
    _validate_partition,
    t_so_even,
    t_so_odd,
    t_su,
    t_usp,
    t_usp_prime,
)


def _normalize_central_node_type(
    central_node_type: str,
    *,
    hint_n: int | None = None,
) -> str:
    """Normalize central node algebra aliases to canonical merger keys.

    Args:
        central_node_type (str): Raw central gauge group type string (e.g.,
            `'u'`, `'su'`, `'so_even'`, `'so_odd'`, `'usp'`,
            `'usp_prime'`, `'O+(5)'`, `'Spin(8)'`).
        hint_n (int | None, optional): Optional defining dimension `N` used to
            disambiguate parity-neutral orthogonal tokens (`'SO'`, `'Spin'`,
            `'O'`, `'O+'`, `'O-'`, `'Pin'`, `'Pin+'`, `'Pin-'`) between
            `'SO_even'` and `'SO_odd'`. Defaults to `None`.

    Returns:
        str: Canonical central node type key (`'U'`, `'SO_even'`,
        `'SO_odd'`, `'USp'`, or `'USp_prime'`).

    Raises:
        ValueError: If `central_node_type` is empty or not a supported gauge
            group alias.
    """
    if not isinstance(central_node_type, str) or not central_node_type.strip():
        raise ValueError(f"Unknown central_node_type: {central_node_type!r}")
    compact = re.sub(r"\s+", "", central_node_type.strip().upper())
    if (
        compact in ("U", "SU", "SL", "A")
        or re.match(r"^A_?\d+$", compact)
        or re.match(r"^(?:U|SU|SL)\(\d+\)$", compact)
    ):
        return "U"
    if compact in ("SO", "O", "O+", "O-", "SPIN", "PIN", "PIN+", "PIN-"):
        if hint_n is not None and hint_n % 2 == 1:
            return "SO_odd"
        return "SO_even"
    if compact in (
        "SO_EVEN",
        "D",
        "SO(2N)",
        "O_EVEN",
        "O+_EVEN",
        "O-_EVEN",
        "SPIN_EVEN",
        "PIN+_EVEN",
        "PIN-_EVEN",
        "O(2N)",
        "O+(2N)",
        "O-(2N)",
        "SPIN(2N)",
        "PIN+(2N)",
        "PIN-(2N)",
    ) or re.match(r"^D_?\d+$", compact):
        return "SO_even"
    if compact in ("USP_PRIME", "C_PRIME", "USP'", "SP'") or re.match(
        r"^(?:USP_PRIME|C_PRIME|USP'|SP')\(\d+\)$", compact
    ):
        return "USp_prime"
    if (
        compact in ("USP", "SP", "C", "USP(2N)", "SP(2N)")
        or re.match(r"^C_?\d+$", compact)
        or re.match(r"^(?:USP|SP)\(\d+\)$", compact)
    ):
        return "USp"
    if compact in (
        "SO_ODD",
        "B",
        "SO(2N+1)",
        "O_ODD",
        "O+_ODD",
        "O-_ODD",
        "SPIN_ODD",
        "PIN+_ODD",
        "PIN-_ODD",
        "O(2N+1)",
        "O+(2N+1)",
        "O-(2N+1)",
        "SPIN(2N+1)",
        "PIN+(2N+1)",
        "PIN-(2N+1)",
    ) or re.match(r"^B_?\d+$", compact):
        return "SO_odd"
    m_ortho = re.match(r"^(?:SO|SPIN|O[+-]?|PIN[+-]?)\((\d+)\)$", compact)
    if m_ortho:
        return "SO_odd" if int(m_ortho.group(1)) % 2 == 1 else "SO_even"
    raise ValueError(f"Unknown central_node_type: {central_node_type}")


def _parse_central_node_metadata(
    raw_type: str,
) -> tuple[str | None, int | None]:
    """Extract optional global form and defining dimension from `raw_type`.

    Args:
        raw_type (str): Raw central gauge group string prior to canonical
            normalization.

    Returns:
        tuple[str | None, int | None]: `(inferred_global_form, explicit_N)`
        where either entry is `None` when not encoded in `raw_type`.

    Raises:
        ValueError: If an explicit Cartan rank or defining dimension in
            `raw_type` violates family rank or parity constraints.
    """
    compact = re.sub(r"\s+", "", raw_type.strip().upper())
    gf_map = {
        "O": "O",
        "O+": "O+",
        "O-": "O-",
        "SPIN": "Spin",
        "PIN": "Pin",
        "PIN+": "Pin+",
        "PIN-": "Pin-",
    }
    inferred_gf: str | None = None
    for prefix, canon_gf in sorted(gf_map.items(), key=lambda kv: -len(kv[0])):
        if (
            compact == prefix
            or compact.startswith(prefix + "(")
            or compact.startswith(prefix + "_")
        ):
            inferred_gf = canon_gf
            break

    explicit_n: int | None = None
    m_paren = re.match(
        r"^(?:U|SU|SL|SO|SPIN|O[+-]?|PIN[+-]?|USP_PRIME|C_PRIME|"
        r"USP'|SP'|USP|SP)\((\d+)\)$",
        compact,
    )
    if m_paren:
        explicit_n = int(m_paren.group(1))
    else:
        m_a = re.match(r"^A_?(\d+)$", compact)
        m_b = re.match(r"^B_?(\d+)$", compact)
        m_c = re.match(r"^C_?(\d+)$", compact)
        m_d = re.match(r"^D_?(\d+)$", compact)
        if m_a:
            rk_a = int(m_a.group(1))
            if rk_a < 1:
                raise ValueError(
                    f"Cartan rank in central_node_type={raw_type!r} "
                    "must be >= 1."
                )
            explicit_n = rk_a + 1
        elif m_b:
            rk_b = int(m_b.group(1))
            if rk_b < 1:
                raise ValueError(
                    f"Cartan rank in central_node_type={raw_type!r} "
                    "must be >= 1."
                )
            explicit_n = 2 * rk_b + 1
        elif m_c:
            rk_c = int(m_c.group(1))
            if rk_c < 1:
                raise ValueError(
                    f"Cartan rank in central_node_type={raw_type!r} "
                    "must be >= 1."
                )
            explicit_n = 2 * rk_c
        elif m_d:
            rk_d = int(m_d.group(1))
            if rk_d < 1:
                raise ValueError(
                    f"Cartan rank in central_node_type={raw_type!r} "
                    "must be >= 1."
                )
            explicit_n = 2 * rk_d

    return inferred_gf, explicit_n


def _parse_central_hub_spec(
    raw_type: str,
    *,
    hint_n: int | None = None,
) -> tuple[str, str | None, int | None]:
    """Parse and cross-validate central hub family, global form, and dimension.

    Args:
        raw_type (str): Raw `central_node_type` specification.
        hint_n (int | None, optional): Expected central defining dimension `N`
            (from `StarQuiverDatabase` or partition sum). Defaults to `None`.

    Returns:
        tuple[str, str | None, int | None]: `(central_key, inferred_gf,
        explicit_n)`.

    Raises:
        ValueError: If `raw_type` is unrecognized, carries a non-positive or
            parity-invalid explicit dimension, or conflicts with `hint_n`.
    """
    central_key = _normalize_central_node_type(raw_type, hint_n=hint_n)
    inferred_gf, explicit_n = _parse_central_node_metadata(raw_type)
    if explicit_n is not None:
        if explicit_n < 1:
            raise ValueError(
                f"Explicit central dimension in central_node_type={raw_type!r} "
                f"must be >= 1, got {explicit_n}."
            )
        if (
            central_key in ("SO_even", "USp", "USp_prime")
            and explicit_n % 2 != 0
        ):
            raise ValueError(
                f"Explicit central dimension in central_node_type={raw_type!r} "
                f"must be even for {central_key!r}, got {explicit_n}."
            )
        if central_key == "SO_odd" and explicit_n % 2 != 1:
            raise ValueError(
                f"Explicit central dimension in central_node_type={raw_type!r} "
                f"must be odd for 'SO_odd', got {explicit_n}."
            )
        if hint_n is not None and explicit_n != hint_n:
            raise ValueError(
                f"Explicit dimension {explicit_n} in "
                f"central_node_type={raw_type!r} conflicts with N={hint_n}."
            )
    return central_key, inferred_gf, explicit_n


def _merge_remapped_hs_kwargs(
    acc: dict[str, Any],
    incoming: Mapping[str, Any],
) -> None:
    """Merge a leg's remapped `hs_kwargs` into `acc`, rejecting conflicts.

    Args:
        acc (dict[str, Any]): Mutable accumulator dictionary for merged
            `hs_kwargs`.
        incoming (Mapping[str, Any]): Remapped `hs_kwargs` from a single leg.

    Raises:
        ValueError: If two legs specify conflicting values for the same global
            option or the same remapped vertex index.
    """
    for k, v in incoming.items():
        if k not in acc:
            acc[k] = copy.deepcopy(v)
            continue
        prev = acc[k]
        if (
            k in _NODE_INDEXED_HS_DICT_KEYS
            and isinstance(prev, Mapping)
            and isinstance(v, Mapping)
        ):
            merged_sub = dict(prev)
            for nk, nv in v.items():
                if nk in merged_sub and merged_sub[nk] != nv:
                    raise ValueError(
                        f"Conflicting hs_kwargs[{k!r}][{nk!r}] across merged "
                        f"Quiver legs: {merged_sub[nk]!r} vs {nv!r}."
                    )
                merged_sub[nk] = copy.deepcopy(nv)
            acc[k] = merged_sub
        elif prev != v:
            raise ValueError(
                f"Conflicting hs_kwargs[{k!r}] across merged Quiver legs: "
                f"{prev!r} vs {v!r}."
            )


class TRhoSigmaMerger:
    """Utility to merge multiple T_rho^sigma[G] quivers into a star quiver."""

    @staticmethod
    def merge(
        partitions: Sequence[Sequence[int] | Quiver] | Quiver,
        central_node_type: str = "U",
        *,
        algebra: str | None = None,
        ortho_global_form: OrthoGlobalFormSpec = None,
        flavor_global_form: OrthoGlobalFormSpec = None,
        central_global_form: str | None = None,
        central_discrete_theta: str | int | bool | None = None,
    ) -> Quiver:
        """Merges `T_rho[G]` partitions or tail quivers into a star Quiver.

        Preserves all `QuiverNode` attributes (`global_form`, `discrete_theta`,
        `is_rebalancing`, `cluster`), 2-node edge charge channels, single-node
        self-loop matter, multi-node or half-hypermultiplet `hyperedges`, and
        `free_hypers` across every merged leg. When pre-constructed `Quiver`
        legs share multiple common flavor dimensions without an explicit
        dimension in `central_node_type`, the largest shared flavor dimension
        `max(common_dims)` is gauged (pass an explicit token such as `"U(1)"`
        in `central_node_type` to select a smaller shared flavor factor). On
        each leg, `flavor_node_ids[-1]` selects the terminal flavor head under
        the tail-to-head vertex ordering of `t_*` chains, emitting an
        `MqtoolsWarning` if a pre-constructed `Quiver` leg carries multiple
        matching flavor nodes of the target dimension.

        Args:
            partitions (Sequence[Sequence[int] | Quiver] | Quiver): Sequence of
                integer partitions `rho` (or pre-constructed tail `Quiver`
                instances carrying a matching flavor node):
                - `"U"`: A-partitions of `N` for `T_rho[SU(N)]`.
                - `"SO_even"`: D-partitions of `2N` for `T_rho[SO(2N)]`.
                - `"USp"`: B-partitions of `2N+1` for `T_rho[USp(2N)]`.
                - `"SO_odd"`: C-partitions of `2N` for `T_rho[SO(2N+1)]`.
                - `"USp_prime"`: C-partitions of `2N` for `T_rho[USp'(2N)]`.
                If a single `Quiver` instance is passed, a copy is returned.
            central_node_type (str, optional): Type of the central node.
                Accepts `"U"` (`"SU"`, `"A"`), `"SO_even"` (`"D"`), `"USp"`
                (`"C"`), `"SO_odd"` (`"B"`), `"USp_prime"`, or explicit group
                tokens such as `"U(1)"`, `"O+(5)"`, or `"Spin(8)"`. Defaults to
                `"U"`.
            algebra (str | None, optional): Alias for `central_node_type`.
            ortho_global_form (OrthoGlobalFormSpec, optional): Global group
                form forwarded to orthogonal gauge nodes of partition-generated
                tails (`None` / `"SO"` default, `"O+"`, `"O-"`, `"Spin"`,
                `"Pin+"`, `"Pin-"`, `"odd_O+"`, or a per-node sequence/dict).
                Defaults to `None`.
            flavor_global_form (OrthoGlobalFormSpec, optional): Global group
                form forwarded to orthogonal flavor nodes of
                partition-generated tails. Defaults to `None`.
            central_global_form (str | None, optional): Global group form for
                the central gauge node (overrides any form inferred from
                `central_node_type`). Defaults to `None`.
            central_discrete_theta (str | int | bool | None, optional):
                Discrete theta angle (`"+"`, `"-"`, or `None`) for the central
                gauge node. Defaults to `None`.

        Returns:
            Quiver: A merged `Quiver` representing the star-shaped theory.

        Raises:
            TypeError: If `partitions` or any partition element has an invalid
                type.
            ValueError: If `partitions` is empty, if partition sums disagree,
                or if any leg lacks a matching flavor node to gauge.
        """
        if isinstance(partitions, Quiver):
            q_copy = partitions.copy()
            if hasattr(partitions, "generating_partitions"):
                q_copy.generating_partitions = [
                    list(p) for p in partitions.generating_partitions
                ]
            return q_copy

        if isinstance(partitions, (str, bytes)) or not isinstance(
            partitions, Sequence
        ):
            raise TypeError(
                "partitions must be a sequence of partitions or Quiver "
                f"instances, got {type(partitions).__name__}."
            )
        if not partitions:
            raise ValueError("partitions cannot be empty")

        raw_central = algebra if algebra is not None else central_node_type
        central_key, inferred_central_gf, explicit_flavor_n = (
            _parse_central_hub_spec(raw_central)
        )
        eff_central_gf = (
            central_global_form
            if central_global_form is not None
            else inferred_central_gf
        )

        flavor_alg_map = {
            "U": "U",
            "SO_even": "SO",
            "USp": "USp",
            "SO_odd": "SO",
            "USp_prime": "USp",
        }
        tail_func_map = {
            "U": t_su,
            "SO_even": t_so_even,
            "USp": t_usp,
            "SO_odd": t_so_odd,
            "USp_prime": t_usp_prime,
        }
        part_alg_map = {
            "U": "A",
            "SO_even": "D",
            "USp": "B",
            "SO_odd": "C",
            "USp_prime": "C",
        }
        flavor_alg = flavor_alg_map[central_key]
        tail_func = tail_func_map[central_key]

        part_items: list[tuple[int, list[int]]] = []
        quiver_items: list[Quiver] = []
        for idx, item in enumerate(partitions):
            if isinstance(item, Quiver):
                quiver_items.append(item)
            else:
                if isinstance(item, (str, bytes)) or not isinstance(
                    item, Sequence
                ):
                    raise TypeError(
                        f"partitions[{idx}] must be an integer partition "
                        f"sequence or Quiver, got {type(item).__name__}."
                    )
                if len(item) == 0:
                    raise ValueError(f"partitions[{idx}] cannot be empty.")
                clean_part: list[int] = []
                for x in item:
                    if isinstance(x, bool) or not isinstance(x, int):
                        raise TypeError(
                            f"partitions[{idx}] elements must be integers, "
                            f"got {type(x).__name__}: {x!r}."
                        )
                    if x < 0:
                        raise ValueError(
                            f"partitions[{idx}] elements must be non-negative, "
                            f"got {x}."
                        )
                    clean_part.append(int(x))
                part_items.append((idx, clean_part))

        if part_items:
            n_val = sum(part_items[0][1])
            for idx, rho in part_items:
                if sum(rho) != n_val:
                    raise ValueError(
                        f"All partitions must sum to the same N={n_val}. "
                        f"partitions[{idx}] sums to {sum(rho)}."
                    )
            if central_key == "USp":
                flavor_n_val = n_val - 1
            elif central_key == "SO_odd":
                flavor_n_val = n_val + 1
            else:
                flavor_n_val = n_val
            if (
                explicit_flavor_n is not None
                and explicit_flavor_n != flavor_n_val
            ):
                raise ValueError(
                    f"Explicit central dimension {explicit_flavor_n} in "
                    f"central_node_type={raw_central!r} conflicts with "
                    f"partition flavor dimension {flavor_n_val}."
                )
        elif explicit_flavor_n is not None:
            flavor_n_val = explicit_flavor_n
        else:
            common_dims: set[int] | None = None
            req_parity = 1 if central_key == "SO_odd" else 0
            for sub_q in quiver_items:
                dims_q = {
                    nd.N
                    for nd in sub_q.nodes
                    if nd.is_flavor
                    and nd.algebra == flavor_alg
                    and (
                        central_key not in ("SO_even", "SO_odd")
                        or int(nd.N) % 2 == req_parity
                    )
                }
                common_dims = (
                    dims_q if common_dims is None else (common_dims & dims_q)
                )
            if not common_dims:
                raise ValueError(
                    "No common flavor node found across supplied Quiver "
                    f"tails for alg={flavor_alg}. Cannot gauge."
                )
            # Select the largest shared flavor symmetry across pre-built legs
            # unless overridden by an explicit dimension in `central_node_type`
            # (such as `"U(1)"` or `"SO(4)"`).
            flavor_n_val = max(common_dims)

        if central_key == "U":
            if ortho_global_form is not None or flavor_global_form is not None:
                raise ValueError(
                    "ortho_global_form and flavor_global_form are only "
                    "supported for orthosymplectic star quivers, not 'U'."
                )
            central_node = QuiverNode(
                rank=flavor_n_val,
                is_flavor=False,
                algebra="U",
                global_form=eff_central_gf,
                discrete_theta=central_discrete_theta,
            )
        else:
            if (
                ortho_global_form is not None
                and not part_items
                and isinstance(ortho_global_form, str)
            ):
                _expand_ortho_gf_schedule(
                    ortho_global_form, [], "ortho_global_form"
                )
            if (
                flavor_global_form is not None
                and not part_items
                and isinstance(flavor_global_form, str)
            ):
                _expand_ortho_gf_schedule(
                    flavor_global_form, [], "flavor_global_form"
                )
            if central_key == "SO_even":
                central_node = QuiverNode(
                    rank=flavor_n_val // 2,
                    is_flavor=False,
                    algebra="SO",
                    epsilon=0,
                    global_form=eff_central_gf,
                    discrete_theta=central_discrete_theta,
                )
            elif central_key == "SO_odd":
                central_node = QuiverNode(
                    rank=flavor_n_val // 2,
                    is_flavor=False,
                    algebra="SO",
                    epsilon=1,
                    global_form=eff_central_gf,
                    discrete_theta=central_discrete_theta,
                )
            else:
                central_node = QuiverNode(
                    rank=flavor_n_val // 2,
                    is_flavor=False,
                    algebra="USp",
                    global_form=eff_central_gf,
                    discrete_theta=central_discrete_theta,
                )

        merged_nodes = [central_node]
        merged_edges: list[Any] = []
        merged_hyperedges: list[dict[str, Any]] = []
        merged_free_hypers = 0
        merged_hs_kwargs: dict[str, Any] = {}
        extra_edge_attrs: list[tuple[tuple[int, int], dict[str, Any]]] = []
        has_os_subquiver = False
        central_idx = 0

        for item in partitions:
            is_prebuilt_q = isinstance(item, Quiver)
            if is_prebuilt_q:
                sub_q = item
            elif central_key == "U":
                sub_q = t_su(item)
            else:
                sub_q = tail_func(
                    item,
                    ortho_global_form=ortho_global_form,
                    flavor_global_form=flavor_global_form,
                )

            if getattr(sub_q, "graph_type", "A") == "OS":
                has_os_subquiver = True

            if not is_prebuilt_q and sub_q.n == 0:
                _validate_partition(
                    [int(x) for x in item],
                    algebra=part_alg_map[central_key],
                    name="rho",
                )
                continue

            sub_node_ids = sorted(sub_q.graph.nodes())
            flavor_node_ids = [
                nid
                for nid in sub_node_ids
                if sub_q.graph.nodes[nid]["data"].is_flavor
                and int(sub_q.graph.nodes[nid]["data"].N) == flavor_n_val
                and sub_q.graph.nodes[nid]["data"].algebra == flavor_alg
            ]

            if not flavor_node_ids:
                tail_desc = (
                    "Quiver tail"
                    if is_prebuilt_q
                    else f"{tail_func.__name__}({item})"
                )
                raise ValueError(
                    f"No flavor nodes found in {tail_desc} "
                    f"with N={flavor_n_val} and alg={flavor_alg}. "
                    "Cannot gauge."
                )

            # `t_*` constructors emit vertices from tail to head, placing the
            # terminal flavor head last (`flavor_node_ids[-1]`). On pre-built
            # `Quiver` legs carrying multiple matching flavor vertices of equal
            # dimension, warn that the highest-indexed flavor node is gauged.
            flavor_idx = flavor_node_ids[-1]
            if is_prebuilt_q and len(flavor_node_ids) > 1:
                _emit_user_warning(
                    f"Quiver leg has {len(flavor_node_ids)} [{flavor_alg}"
                    f"({flavor_n_val})] flavor nodes {flavor_node_ids}; "
                    f"gauging terminal node {flavor_idx} under the "
                    "tail-to-head ordering convention.",
                    stacklevel=2,
                )

            q_g_sched: list[str | None] | None = None
            q_f_sched: list[str | None] | None = None
            if is_prebuilt_q and central_key != "U":
                if ortho_global_form is not None:
                    g_dims_sub = [
                        int(sub_q.graph.nodes[nid]["data"].N)
                        for nid in sub_node_ids
                        if nid != flavor_idx
                        and not sub_q.graph.nodes[nid]["data"].is_flavor
                        and sub_q.graph.nodes[nid]["data"].algebra == "SO"
                    ]
                    q_g_sched = _expand_ortho_gf_schedule(
                        ortho_global_form, g_dims_sub, "ortho_global_form"
                    )
                if flavor_global_form is not None:
                    f_dims_sub = [
                        int(sub_q.graph.nodes[nid]["data"].N)
                        for nid in sub_node_ids
                        if nid != flavor_idx
                        and sub_q.graph.nodes[nid]["data"].is_flavor
                        and sub_q.graph.nodes[nid]["data"].algebra == "SO"
                    ]
                    q_f_sched = _expand_ortho_gf_schedule(
                        flavor_global_form, f_dims_sub, "flavor_global_form"
                    )

            g_sched_idx = 0
            f_sched_idx = 0
            mapping: dict[int, int] = {}
            for nid in sub_node_ids:
                if nid == flavor_idx:
                    continue
                new_node = copy.deepcopy(sub_q.graph.nodes[nid]["data"])
                new_node.excess_number = None
                if new_node.algebra == "SO":
                    if not new_node.is_flavor and q_g_sched is not None:
                        target_gf = q_g_sched[g_sched_idx]
                        g_sched_idx += 1
                        new_node = QuiverNode(
                            rank=new_node.rank,
                            is_flavor=False,
                            is_rebalancing=new_node.is_rebalancing,
                            algebra="SO",
                            epsilon=new_node.epsilon,
                            global_form=target_gf,
                            discrete_theta=(
                                new_node.discrete_theta
                                if target_gf == new_node.global_form
                                else None
                            ),
                            cluster=new_node.cluster,
                        )
                    elif new_node.is_flavor and q_f_sched is not None:
                        target_gf = q_f_sched[f_sched_idx]
                        f_sched_idx += 1
                        new_node = QuiverNode(
                            rank=new_node.rank,
                            is_flavor=True,
                            is_rebalancing=new_node.is_rebalancing,
                            algebra="SO",
                            epsilon=new_node.epsilon,
                            global_form=target_gf,
                            discrete_theta=(
                                new_node.discrete_theta
                                if target_gf == new_node.global_form
                                else None
                            ),
                            cluster=new_node.cluster,
                        )
                merged_nodes.append(new_node)
                mapping[nid] = len(merged_nodes) - 1

            full_map: dict[int, int] = {**mapping, flavor_idx: central_idx}

            if is_prebuilt_q and sub_q.hs_kwargs:
                remapped_kw = _remap_hs_kwargs(sub_q.hs_kwargs, full_map)
                _merge_remapped_hs_kwargs(merged_hs_kwargs, remapped_kw)

            for u, v, data in sub_q.graph.edges(data=True):
                if u not in full_map or v not in full_map:
                    continue
                w = copy.deepcopy(data.get("weight", 1))
                extra = {
                    k: copy.deepcopy(val)
                    for k, val in data.items()
                    if k != "weight"
                }
                if u == v:
                    nu = full_map[u]
                    merged_edges.append((nu, nu, w))
                    if extra:
                        extra_edge_attrs.append(((nu, nu), extra))
                else:
                    u_lo, u_hi = (u, v) if u < v else (v, u)
                    nu, nv = full_map[u_lo], full_map[u_hi]
                    merged_edges.append((nu, nv, w))
                    if extra:
                        e_key = (nu, nv) if nu <= nv else (nv, nu)
                        extra_edge_attrs.append((e_key, extra))

            for he in sub_q.hyperedges:
                if all(u_h in full_map for u_h in he["nodes"]):
                    remapped_he = copy.deepcopy(he)
                    remapped_he["nodes"] = tuple(
                        full_map[u_h] for u_h in he["nodes"]
                    )
                    merged_hyperedges.append(remapped_he)

            merged_free_hypers += sub_q.free_hypers

        g_type = (
            "OS"
            if has_os_subquiver
            or any(n.algebra in ("SO", "USp") for n in merged_nodes)
            else "A"
        )
        q = Quiver(
            merged_nodes,
            merged_edges,
            strict=False,
            graph_type=g_type,
            hyperedges=merged_hyperedges or None,
            free_hypers=merged_free_hypers,
            hs_kwargs=merged_hs_kwargs or None,
        )
        for (eu, ev), extra in extra_edge_attrs:
            if q.graph.has_edge(eu, ev):
                q.graph.edges[eu, ev].update(extra)
        if not quiver_items:
            q.generating_partitions = [list(p) for _, p in part_items]
        return q


def star_quiver(
    partitions: Sequence[Sequence[int] | Quiver] | Quiver,
    central_node_type: str = "U",
    *,
    algebra: str | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
    central_global_form: str | None = None,
    central_discrete_theta: str | int | bool | None = None,
) -> Quiver:
    """Construct a star-shaped quiver by gauging `T_rho[G]` tail flavors.

    Convenience wrapper around `TRhoSigmaMerger.merge`.

    Args:
        partitions (Sequence[Sequence[int] | Quiver] | Quiver): Sequence of
            integer partitions (or pre-constructed tail `Quiver` objects)
            defining the `T_rho[G]` legs attached to the central gauge node.
        central_node_type (str, optional): Lie algebra or group type of the
            central gauge node (`"U"`/`"SU"`, `"SO_even"`/`"D"`, `"USp"`/`"C"`,
            `"SO_odd"`/`"B"`, `"USp_prime"`, or explicit group tokens such as
            `"O+(5)"` or `"Spin(8)"`). Defaults to `"U"`.
        algebra (str | None, optional): Alias for `central_node_type`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthogonal gauge nodes of partition-generated tails.
            Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthogonal flavor nodes of partition-generated tails.
            Defaults to `None`.
        central_global_form (str | None, optional): Global group form for the
            central gauge node. Defaults to `None`.
        central_discrete_theta (str | int | bool | None, optional): Discrete
            theta angle (`"+"`, `"-"`, or `None`) for the central gauge node.
            Defaults to `None`.

    Returns:
        Quiver: The merged star-shaped `Quiver`.
    """
    return TRhoSigmaMerger.merge(
        partitions,
        central_node_type=central_node_type,
        algebra=algebra,
        ortho_global_form=ortho_global_form,
        flavor_global_form=flavor_global_form,
        central_global_form=central_global_form,
        central_discrete_theta=central_discrete_theta,
    )
