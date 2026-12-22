"""Deformation, Kraft--Procesi subtraction, FI flow, and quotient tools.

Provides engines, match containers, and functional entry points for enumerating
induced subquivers, performing affine Kraft--Procesi subtractions, executing
scaled Dynkin and Fayet--Iliopoulos (FI) deformations, and computing unitary,
classical, and orthosymplectic hyper-Kahler quotient subtractions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..quiver import Quiver
from .addition import (
    QuiverAddition,
    add_slice,
    affine_grassmannian_quiver,
    available_additions,
)
from .base import BaseDeformer, SubtractionMatch, SubtractionMatchList
from .decay_fission import (
    DecayAndFission,
    DecayTransition,
    available_decays,
    available_fissions,
    decay_and_fission,
    growth_and_fusion,
    is_isolated_singularity,
    is_quiver_stable,
)
from .decorated_subtraction import (
    DecoratedQuiverSubtraction,
    available_decorated_subtractions,
    decorated_subtract,
)
from .deformer import QuiverDeformer
from .higgs_subtraction import (
    HiggsBranchSubtraction,
    available_higgs_subtractions,
    higgs_subtract,
    namikawa_weyl_group,
)
from .orbifolds import brane_lock_cones, coulomb_orbifold_quiver
from .polymerization import (
    PolymerizationLeg,
    available_polymerizations,
    chain_polymerize,
    cyclic_polymerize,
    find_maximal_legs,
    fuse_quivers,
    hk_quotient,
    polymerize_quivers,
    quiver_extend,
)
from .quotient import (
    BaseQuotientSubtraction,
    ClassicalQuotientSubtraction,
    OrthosymplecticQuotientSubtraction,
    ProductGroupQuotientSubtraction,
    UnitaryQuotientSubtraction,
)
from .subquiver import SubQuiver, SubQuiverIterator
from .subtraction import QuiverSubtraction


def _coerce_quiver(quiver: Quiver | str) -> Quiver:
    """Coerce a `Quiver` instance or linear quiver string into a `Quiver`.

    Args:
        quiver (Quiver | str): Input `Quiver` object or string specification.

    Returns:
        Quiver: Validated `Quiver` instance.

    Raises:
        TypeError: If `quiver` is neither a `Quiver` instance nor a `str`.
    """
    if isinstance(quiver, str):
        return Quiver(quiver)
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"Expected Quiver instance or quiver string, "
            f"got {type(quiver).__name__}."
        )
    return quiver


def subquivers(
    quiver: Quiver | str,
    k: int | None = None,
    connected: bool = True,
    *,
    min_nodes: int = 1,
    max_nodes: int | None = None,
) -> list[SubQuiver]:
    """Enumerate induced `SubQuiver` instances of `quiver`.

    Args:
        quiver (Quiver | str): Parent quiver or linear quiver specification.
        k (int | None): Optional exact node count filter. If `None`, enumerates
            all sizes in `[min_nodes, max_nodes]`. Defaults to `None`.
        connected (bool): If `True`, restrict to connected induced subgraphs.
            Defaults to `True`.
        min_nodes (int): Minimum node count when `k` is `None`. Defaults to 1.
        max_nodes (int | None): Maximum node count when `k` is `None`. Defaults
            to `None` (`quiver.n`).

    Returns:
        list[SubQuiver]: Induced `SubQuiver` instances (subclasses of `Quiver`).
    """
    q = _coerce_quiver(quiver)
    return q.subquivers(
        k=k, connected=connected, min_nodes=min_nodes, max_nodes=max_nodes
    )


def available_subtractions(
    quiver: Quiver | str,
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
) -> SubtractionMatchList:
    """Return all valid Kraft--Procesi, decorated, or Higgs subtractions.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        rank_limit (int | None, optional): Maximum Cartan rank of templates to
            consider. If `None`, scales to `max(10, quiver.n)`. Defaults to
            `None`.
        algebra (str | list[str] | None, optional): Optional algebra family or
            slice filter (e.g. `"E"`, `"D6^(1)"`, `"2a2"`). Defaults to `None`.
        keep_connected (bool, optional): If `True`, retain only subtractions
            that keep the remaining graph connected. Defaults to `False`.
        templates (Any, optional): Optional custom template `Quiver` or list of
            `(name, Quiver)` pairs. Defaults to `None`.
        include_kleinian (bool, optional): If `True`, include two-node
            multi-edge Kleinian surface singularity slices `A_{k-1}`. Defaults
            to `False`.
        include_submultiplicity (bool | None, optional): Enable loop-tolerant
            `U(1)` and NSL multi-edge matching. Defaults to `None` (`True` in
            decorated mode, `False` otherwise).
        include_exotic_slices (bool | None, optional): Include twisted affine
            and ICSS elementary slices. Defaults to `None` (`True` in
            decorated mode, `False` otherwise).
        allow_bad_quivers (bool, optional): If `False`, exclude subtractions
            when the parent or resulting child quiver is classified as `"Bad"`.
            Defaults to `False`.
        decorated (bool, optional): If `True` (or if `quiver.decorations` is
            non-empty on the Coulomb branch), dispatch to
            `available_decorated_subtractions`. Defaults to `False`.
        branch (str, optional): Target moduli branch (`"coulomb"` or
            `"higgs"`). Defaults to `"coulomb"`.
        keep_free_loops (bool, optional): Forwarded when `branch == "higgs"`.
            Defaults to `False`.
        reframe (bool | None, optional): Forwarded when `branch == "higgs"`.
            Defaults to `None`.
        include_node_merging (bool, optional): Forwarded to decorated
            subtraction to include Rule 3 decorated node merges. Defaults to
            `True`.
        rebalancing_mode (str, optional): Rebalancing convention (`"unitary"`,
            `"orthosymplectic"`, or `"flavor"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices. Defaults to `True`.

    Returns:
        SubtractionMatchList: List of valid `SubtractionMatch` transitions.
    """
    q = _coerce_quiver(quiver)
    return q.available_subtractions(
        rank_limit=rank_limit,
        algebra=algebra,
        keep_connected=keep_connected,
        templates=templates,
        include_kleinian=include_kleinian,
        include_submultiplicity=include_submultiplicity,
        include_exotic_slices=include_exotic_slices,
        allow_bad_quivers=allow_bad_quivers,
        decorated=decorated,
        branch=branch,
        keep_free_loops=keep_free_loops,
        reframe=reframe,
        include_node_merging=include_node_merging,
        rebalancing_mode=rebalancing_mode,
        warn=warn,
    )


def subtract_quiver(
    quiver: Quiver | str,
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
) -> Quiver | list[tuple[str, Quiver]]:
    """Apply an affine, decorated, or Higgs-branch quiver subtraction.

    Unitary quivers are rebalanced with a `U(1)` gauge node, whereas
    orthosymplectic quivers are rebalanced with a `C_1 ~= USp(2)` gauge node.
    Dispatches automatically to `higgs_subtract` when `branch == "higgs"` and
    to `decorated_subtract` when `decorated=True` or `quiver.decorations` is
    non-empty.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        target (str | int | Quiver | SubtractionMatch | dict | None): Target
            slice name (e.g. `"e8"`, `"D6^(1)"`, `"2a2"`), match index,
            template `Quiver`, mapping `dict`, or `SubtractionMatch`. If
            `None`, returns all `(slice_name, child_quiver)` pairs.
        rank_limit (int | None, optional): Maximum rank of templates. If
            `None`, scales to `max(10, quiver.n)`. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional algebra filter
            when `target` is `None`. Defaults to `None`.
        keep_connected (bool, optional): If `True`, retain only connected
            results. Defaults to `False`.
        template (Quiver | None, optional): Explicit template quiver when
            `target` is a mapping `dict` or `SubQuiver`. Defaults to `None`.
        mapping (dict[int, int] | None, optional): Explicit node mapping
            `{q_idx: t_idx}` when `target` is a template `Quiver`. Defaults to
            `None`.
        templates (Any, optional): Optional custom template catalog when
            `target` is `None`. Defaults to `None`.
        include_kleinian (bool, optional): If `True`, include two-node
            multi-edge Kleinian surface singularity slices `A_{k-1}`. Defaults
            to `False`.
        include_submultiplicity (bool | None, optional): Enable loop-tolerant
            `U(1)` and NSL multi-edge matching. Defaults to `None` (`True` in
            decorated mode, `False` otherwise).
        include_exotic_slices (bool | None, optional): Include twisted affine
            and ICSS elementary slices. Defaults to `None` (`True` in
            decorated mode, `False` otherwise).
        allow_bad_quivers (bool, optional): If `False`, reject subtractions
            when the parent or resulting child quiver is classified as `"Bad"`.
            Defaults to `False`.
        decorated (bool, optional): If `True` (or if `quiver.decorations` is
            non-empty on the Coulomb branch), dispatch to `decorated_subtract`.
            Defaults to `False`.
        branch (str, optional): Target moduli branch (`"coulomb"` or
            `"higgs"`). Defaults to `"coulomb"`.
        keep_free_loops (bool, optional): Forwarded when `branch == "higgs"`.
            Defaults to `False`.
        reframe (bool | None, optional): Forwarded when `branch == "higgs"`.
            Defaults to `None`.
        include_node_merging (bool, optional): Forwarded to decorated
            subtraction to include Rule 3 decorated node merges. Defaults to
            `True`.
        rebalancing_mode (str, optional): Rebalancing convention (`"unitary"`,
            `"orthosymplectic"`, or `"flavor"`). Defaults to `"unitary"`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices during subtraction rebalancing. Defaults
            to `True`.

    Returns:
        Quiver | list[tuple[str, Quiver]]: Residual `Quiver` when `target` is
        provided, or list of `(slice_name, child_quiver)` pairs otherwise.
    """
    q = _coerce_quiver(quiver)
    return q.subtract(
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
        allow_bad_quivers=allow_bad_quivers,
        decorated=decorated,
        branch=branch,
        keep_free_loops=keep_free_loops,
        reframe=reframe,
        include_node_merging=include_node_merging,
        rebalancing_mode=rebalancing_mode,
        warn=warn,
    )


def available_deformations(
    quiver: Quiver | str,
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
) -> SubtractionMatchList:
    """Return all valid Higgs-branch-preserving deformations on `quiver`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        multiplicity (int | None): Optional fixed multiplier `m`. Defaults to
            `None` (sweeps all `m >= 1`).
        rank_limit (int | None): Maximum Cartan rank of Dynkin templates. If
            `None`, scales automatically to `max(10, quiver.n)`. Defaults to
            `None`.
        algebra (str | list[str] | None): Optional algebra or slice filter
            (e.g. `"D5"`, `"A6"`, `"E6^(1)"`). Defaults to `None`.
        keep_connected (bool): If `True`, keep only connected results. Defaults
            to `False`.
        include_affine (bool): Whether to include affine Dynkin templates.
            Defaults to `True`.
        check_hb (bool): Whether to enforce quaternionic Higgs branch dimension
            conservation (`Delta dim_H(M_H) = 0`). Defaults to `True`.
        templates (Any): Optional custom (non-necessarily-good) template
            `Quiver` or list of templates. Defaults to `None`.
        fi_only (bool): If `True`, restrict built-in templates strictly to
            finite (non-good) FI templates. Defaults to `False`.
        freeze_rebalancing (bool): If `True`, freeze prior rebalancing nodes
            (`is_rebalancing=True`) during matching and `U(m)` excess
            restoration. Defaults to `False`.
        allow_bad_quivers (bool): When `check_hb=True`, if `False`, return an
            empty list when `quiver` is `"Bad"`. Defaults to `False`.
        allow_bad_leaves (bool): When `check_hb=True`, if `False`, discard
            candidate results classified as `"Bad"`. Defaults to `False`.
        unit_ranks (bool | str): Controls finite non-A Dynkin template node
            ranks (`False` for dual Kac comarks, `True` for all-unit ranks, or
            `"both"` for their deduplicated union). Defaults to `False`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices. Defaults to `True`.

    Returns:
        SubtractionMatchList: List of valid 5-tuple `SubtractionMatch` items.
    """
    q = _coerce_quiver(quiver)
    return q.available_deformations(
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
        warn=warn,
    )


def deform_quiver(
    quiver: Quiver | str,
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
    fi_nodes: Sequence[int] | Mapping[int, int] | None = None,
    fi_only: bool = False,
    freeze_rebalancing: bool = False,
    allow_bad_quivers: bool = False,
    allow_bad_leaves: bool = False,
    unit_ranks: bool | str = False,
    return_all: bool = False,
    warn: bool = True,
) -> Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]:
    """Apply a scaled quiver deformation or multi-node FI flow to `quiver`.

    Supports finite and affine Dynkin transitions, arbitrary user-supplied
    (non-necessarily-good) template subtractions rebalanced by `U(m)`, and
    multi-node Fayet--Iliopoulos (FI) deformations via `fi_nodes`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        target (str | int | Quiver | SubtractionMatch | dict | None): Target
            slice name (e.g. `"D5"`, `"A6"`), match index, custom template
            `Quiver`, mapping `dict`, or `SubtractionMatch`. Defaults to
            `None`.
        multiplicity (int | None): Optional fixed multiplier `m`. When `None`,
            matches any valid `m >= 1` (or defaults to `1` for raw mappings).
            Defaults to `None`.
        rank_limit (int | None): Maximum Dynkin template rank. If `None`,
            scales automatically to `max(10, quiver.n)`. Defaults to `None`.
        algebra (str | list[str] | None): Optional algebra filter when `target`
            is `None`. Defaults to `None`.
        keep_connected (bool): If `True`, keep only connected results. Defaults
            to `False`.
        include_affine (bool): Whether to include affine templates. Defaults to
            `True`.
        check_hb (bool): Whether to enforce Higgs branch dimension
            conservation. Defaults to `True`.
        template (Quiver | None): Explicit template quiver when `target` is a
            mapping `dict` or `SubQuiver`. Defaults to `None`.
        mapping (dict[int, int] | None): Explicit node mapping `{q_idx: t_idx}`
            when `target` is a template `Quiver`. Defaults to `None`.
        templates (Any): Optional custom template catalog when `target` is
            `None`. Defaults to `None`.
        fi_nodes (Sequence[int] | Mapping[int, int] | None): Sequence of `>= 2`
            active unitary gauge node indices, or `{node_idx: zeta_i}` mapping
            with `sum_i N_i * zeta_i == 0`. Defaults to `None`.
        fi_only (bool): If `True`, restrict built-in searches strictly to
            finite (non-good) FI templates. Defaults to `False`.
        freeze_rebalancing (bool): If `True`, freeze prior rebalancing nodes
            (`is_rebalancing=True`) during matching and `U(m)` excess
            restoration. Defaults to `False`.
        allow_bad_quivers (bool): When `check_hb=True`, if `False`, reject
            `"Bad"` parent quivers. Defaults to `False`.
        allow_bad_leaves (bool): When `check_hb=True`, if `False`, discard
            `"Bad"` candidate results. Defaults to `False`.
        unit_ranks (bool | str): Controls finite non-A Dynkin template node
            ranks (`False` for dual Kac comarks, `True` for all-unit ranks, or
            `"both"` for their deduplicated union). Defaults to `False`.
        return_all (bool): When `fi_nodes` is provided, if `True`, return
            `list[Quiver]` containing all non-isomorphic extremal FI branches.
            Defaults to `False`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices when `U(m)` rebalancing encounters
            non-divisible excess differences or a quotient group token is
            passed to `deform_quiver`. Defaults to `True`.

    Returns:
        Quiver | list[Quiver] | None | list[tuple[str, int, Quiver]]: Deformed
        `Quiver` (or `list[Quiver]` when `return_all=True`) when `target` or
        `fi_nodes` is provided, or list of
        `(algebra_name, multiplicity, deformed_quiver)` triples otherwise.
    """
    q = _coerce_quiver(quiver)
    return q.deform(
        target=target,
        multiplicity=multiplicity,
        rank_limit=rank_limit,
        algebra=algebra,
        keep_connected=keep_connected,
        include_affine=include_affine,
        check_hb=check_hb,
        template=template,
        mapping=mapping,
        templates=templates,
        fi_nodes=fi_nodes,
        fi_only=fi_only,
        freeze_rebalancing=freeze_rebalancing,
        allow_bad_quivers=allow_bad_quivers,
        allow_bad_leaves=allow_bad_leaves,
        unit_ranks=unit_ranks,
        return_all=return_all,
        warn=warn,
    )


def available_quotients(
    quiver: Quiver | str,
    templates: Any = None,
    rank_limit: int = 10,
    keep_connected: bool = False,
    *,
    algebra: str | list[str] | None = None,
    allow_bad_quivers: bool = False,
    framed: bool | None = None,
    warn: bool = True,
) -> SubtractionMatchList:
    """Return all valid hyper-Kahler quotient subtractions on `quiver`.

    Dispatches automatically to `OrthosymplecticQuotientSubtraction` on
    orthosymplectic quivers, and routes `SU(n)`, `U(1)`/`U(n)`,
    `U(n)xU(n')`/`SU(n)xSU(n')`, `USp(2n)`, `USp(2n)+1/2F`, and `SO(m)`
    quotient families on unitary quivers to `UnitaryQuotientSubtraction`,
    `ProductGroupQuotientSubtraction`, and `ClassicalQuotientSubtraction`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        templates (Any, optional): Optional quotient group/slice name, list of
            names, template `Quiver`, or list of `(name, Quiver)` pairs.
            Defaults to `None`.
        rank_limit (int, optional): Maximum template rank when `templates` is
            `None`. Defaults to `10`.
        keep_connected (bool, optional): If `True`, keep only connected
            results. Defaults to `False`.
        algebra (str | list[str] | None, optional): Optional algebra family
            filter (e.g. `"SU"`, `"U"`, `"USp"`, `"USp_half"`, `"SO"`,
            `"UxU"`, `"SUxSU"`). Defaults to `None`.
        allow_bad_quivers (bool, optional): If `False`, discard `"Bad"` branch
            results. Defaults to `False`.
        framed (bool | None, optional): Optional framed-OS template flag
            override. Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices. Defaults to `True`.

    Returns:
        SubtractionMatchList: List of valid `SubtractionMatch` items.
    """
    q = _coerce_quiver(quiver)
    return q.available_quotients(
        templates=templates,
        rank_limit=rank_limit,
        keep_connected=keep_connected,
        algebra=algebra,
        allow_bad_quivers=allow_bad_quivers,
        framed=framed,
        warn=warn,
    )


def quotient_subtract(
    quiver: Quiver | str,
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
    """Apply a hyper-Kahler quotient quiver subtraction to `quiver`.

    Enforces the External Leg, Junction, and Union Rules, returning a
    first-class `QuiverUnion` when a quotient crosses a junction with two or
    more valid cones (`return_union=True`), `list[Quiver]` of individual cones
    when `return_all=True`, or a packed disjoint `Quiver` when
    `return_union=False`.

    Args:
        quiver (Quiver | str): Parent magnetic quiver or linear quiver string.
        templates (Any, optional): Target quotient group name (e.g. `"SU(2)"`,
            `"U(1)"`, `"U(2)"`, `"USp(4)"`, `"USp(2)+1/2F"`, `"SO(2)"`,
            `"U(2)xU(1)"`, `"SU(3)xSU(2)"`), match index, `SubtractionMatch`,
            template `Quiver`, or list of `(name, Quiver)` pairs. Defaults to
            `None`.
        rank_limit (int, optional): Maximum template rank when `templates` is
            `None`. Defaults to `10`.
        keep_connected (bool, optional): If `True`, keep only connected
            results. Defaults to `False`.
        target (str | int | Quiver | SubtractionMatch | None, optional):
            Explicit single-step target selector. Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional algebra family
            filter (e.g. `"USp"`, `"SO"`, `"SU"`, `"U"`). Defaults to `None`.
        mapping (dict[int, int] | None, optional): Explicit node mapping when
            subtracting a standalone template `Quiver`. Defaults to `None`.
        return_all (bool, optional): When a single target is supplied, if
            `True`, return `list[Quiver]` of individual cones. Defaults to
            `False`.
        return_union (bool, optional): When `return_all=False` and two or more
            cones are produced, if `True`, return a `QuiverUnion` container;
            if `False`, pack cones into a disjoint `Quiver`. Defaults to
            `True`.
        framed (bool | None, optional): Optional framed-OS template flag
            override. Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`
            (`UserWarning`) notices during quotient subtraction. Defaults to
            `True`.

    Returns:
        Quiver | QuiverUnion | list[Quiver] | list[tuple[str, Any]]: Quotiented
        `Quiver` or `QuiverUnion` (or `list[Quiver]` when `return_all=True`)
        when a single target is supplied, or list of `(quotient_name, result)`
        pairs otherwise.
    """
    q = _coerce_quiver(quiver)
    return q.quotient(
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


__all__ = [
    "BaseDeformer",
    "BaseQuotientSubtraction",
    "ClassicalQuotientSubtraction",
    "DecayAndFission",
    "DecayTransition",
    "DecoratedQuiverSubtraction",
    "HiggsBranchSubtraction",
    "OrthosymplecticQuotientSubtraction",
    "PolymerizationLeg",
    "ProductGroupQuotientSubtraction",
    "QuiverAddition",
    "QuiverDeformer",
    "QuiverSubtraction",
    "SubQuiver",
    "SubQuiverIterator",
    "SubtractionMatch",
    "SubtractionMatchList",
    "UnitaryQuotientSubtraction",
    "add_slice",
    "affine_grassmannian_quiver",
    "available_additions",
    "available_decays",
    "available_decorated_subtractions",
    "available_deformations",
    "available_fissions",
    "available_higgs_subtractions",
    "available_polymerizations",
    "available_quotients",
    "available_subtractions",
    "brane_lock_cones",
    "chain_polymerize",
    "coulomb_orbifold_quiver",
    "cyclic_polymerize",
    "decay_and_fission",
    "decorated_subtract",
    "deform_quiver",
    "find_maximal_legs",
    "fuse_quivers",
    "growth_and_fusion",
    "higgs_subtract",
    "hk_quotient",
    "is_isolated_singularity",
    "is_quiver_stable",
    "namikawa_weyl_group",
    "polymerize_quivers",
    "quiver_extend",
    "quotient_subtract",
    "subquivers",
    "subtract_quiver",
]
