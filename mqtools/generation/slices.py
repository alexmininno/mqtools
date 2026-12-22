"""Catalogs and identifier for elementary slice magnetic quivers.

Constructs unitary, non-simply-laced, `(p, q)`-charged, and orthosymplectic
quiver realizations of isolated conical symplectic singularities (ICSS) and
non-normal elementary transverse slices, together with fast graph-based slice
identification for quiver subtraction and decay/fission algorithms.
"""

from __future__ import annotations

import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

import networkx as nx

from ..core import QuiverNode
from ..physics import (
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from .dynkin import (
    AffineDynkinQuivers,
    _format_catalog_html,
    _format_catalog_summary,
    _scale_quiver_ranks,
    _validate_catalog_init_args,
    _validate_positive_k,
)


def _require_int_at_least(value: object, name: str, minimum: int) -> int:
    """Validate that `value` is a non-boolean integer `>= minimum`.

    Args:
        value (object): Candidate integer value.
        name (str): Parameter name used in error messages.
        minimum (int): Minimum permitted integer value.

    Returns:
        int: Validated integer value.

    Raises:
        TypeError: If `value` is a boolean or non-integer.
        ValueError: If `value < minimum`.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"{name} must be an integer >= {minimum}, "
            f"got {type(value).__name__}: {value!r}."
        )
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _strip_rebalancing_copy(quiver: Quiver) -> Quiver:
    """Return a shallow structural copy of `quiver` with `is_rebalancing=False`.

    Args:
        quiver (Quiver): Input quiver whose node rebalancing flags may be set.

    Returns:
        Quiver: Structural copy with `is_rebalancing` cleared on all nodes.
    """
    nodes: list[QuiverNode] = []
    id_map: dict[int, int] = {}
    for new_idx, old_idx in enumerate(sorted(quiver.graph.nodes())):
        id_map[old_idx] = new_idx
        nd = quiver.graph.nodes[old_idx]["data"]
        nodes.append(
            QuiverNode(
                rank=nd.rank,
                algebra=nd.algebra,
                is_flavor=nd.is_flavor,
                is_rebalancing=False,
                N=nd.N,
                global_form=nd.global_form,
                discrete_theta=nd.discrete_theta,
            )
        )
    edges: list[tuple[int, int, Any]] = []
    for u, v, data in quiver.graph.edges(data=True):
        edges.append((id_map[u], id_map[v], data.get("weight", 1)))
    raw_hes = quiver.graph.graph.get("hyperedges", [])
    hyperedges: list[dict[str, Any]] = []
    for he in raw_hes:
        he_cp = dict(he)
        he_cp["nodes"] = tuple(id_map[n_id] for n_id in he["nodes"])
        hyperedges.append(he_cp)
    return Quiver(
        nodes,
        edges,
        graph_type=quiver.graph_type,
        hyperedges=hyperedges or None,
        free_hypers=quiver.free_hypers,
        hs_kwargs=dict(quiver.hs_kwargs) if quiver.hs_kwargs else None,
    )


def _normalize_framed_mode(framed: object) -> str:
    """Normalize the `framed` selector on `OrthosymplecticSliceQuivers`.

    Args:
        framed (object): `False` (unframed only), `True` (framed only), or
            `"both"` (both unframed and framed slices).

    Returns:
        str: One of `"unframed"`, `"framed"`, or `"both"`.

    Raises:
        TypeError: If `framed` is neither a `bool` nor a `str`.
        ValueError: If `framed` is an unrecognized string.
    """
    if isinstance(framed, bool):
        return "framed" if framed else "unframed"
    if isinstance(framed, str):
        low = framed.strip().lower()
        if low in ("both", "all"):
            return "both"
        if low in ("unframed", "false"):
            return "unframed"
        if low in ("framed", "true"):
            return "framed"
        raise ValueError(
            "framed must be a bool or one of {'unframed', 'framed', 'both'}, "
            f"got {framed!r}."
        )
    raise TypeError(
        f"framed must be a bool or str, "
        f"got {type(framed).__name__}: {framed!r}."
    )


class ElementarySliceQuivers:
    """Catalog and factory of unitary, NSL, and `(p, q)` elementary slices.

    Covers the theorem-proven classification of stable isolated conical
    symplectic singularity (ICSS) quivers (`2504.05373`, `2608.06451`) together
    with non-normal loop slices (`2010.05889`, `2209.15016`):

    1. Kleinian surface singularities `A_m` (`U(1) =(m+1)= U(1)`, `m >= 1`) and
       `Kleinian_D_m` (`U(2)` with `m - 1` adjoint loops, `m >= 3`).
    2. Non-normal / loop slices `m` (alias `A0`: `U(1)` with 1 adjoint loop)
       and `h_{k,l}` (`U(1) <=l= U(k)@` for `k >= 2`, `U(1) =l=> U(1)@` for
       `k == 1`, `l >= 2`), plus abelian chain `h_chain_{n,l}` and cyclic
       `hbar_{n,l}` families (`2102.06190`, `2504.05373`).
    3. Minimal nilpotent orbit closures `a_n`, `b_n`, `c_n`, `d_n`, `e_6`,
       `e_7`, `e_8`, `f_4`, `g_2` (`AffineDynkinQuivers`).
    4. Twisted affine and quasi-minimal ICSS slices `ag2` (alias `chi`), `cg2`
       (alias `a2+`), `ac_n`, `af4` (`E6^(2)`), `cf4` (`A4^(2)`), `ae6`
       (`D4^(3)`), and general `A_r^(2)`, `D_r^(2)`.
    5. Complete 2025--2026 non-abelian ICSS families `gb_n` (alias
       `gSO(2n+1)`, `n >= 2`), `gc_n` (`n >= 1`, including `(3, 2)`-charged
       `gc_1`), and `gd_n` (alias `gSO(2n)`, `n >= 3`).
    6. Four-dimensional `C^4 / Gamma` slices `Y(d)` (`d >= 4`, alias `tau` at
       `d = 4`) and `J_{k1,k2}` (`k1 + k2 >= 4`).
    """

    def __init__(
        self,
        rank_limit: int | None = None,
        min_hb: int | str | list[str] | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        algebra: str | list[str] | None = None,
        unique: bool = True,
        *,
        rank_algebra: int | None = None,
        k: int = 1,
        include_non_normal: bool = True,
    ) -> None:
        """Initialize the elementary slice quiver catalog.

        Args:
            rank_limit (int | None, optional): Maximum rank / parameter bound
                for infinite slice families. Defaults to `8`.
            min_hb (int | str | list[str] | None, optional): Minimum Higgs
                branch dimension filter (or positional shorthand for
                `algebra`). Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs branch dimension
                filter. Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb branch dimension
                filter. Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb branch dimension
                filter. Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice name or
                family filter. Defaults to `None`.
            unique (bool, optional): If `True`, deduplicates isomorphic quivers
                via Weisfeiler--Lehman graph hashes. Defaults to `True`.
            rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all node ranks. Defaults to `1`.
            include_non_normal (bool, optional): If `True`, includes non-normal
                and adjoint-loop slices (`m` and `h_{k,l}`). Defaults to
                `True`.
        """
        (
            self.rank_limit,
            self.min_hb,
            self.max_hb,
            self.min_cb,
            self.max_cb,
            self.algebra,
            self.k,
        ) = _validate_catalog_init_args(
            rank_limit,
            rank_algebra,
            min_hb,
            max_hb,
            min_cb,
            max_cb,
            algebra,
            default_rank=8,
            k=k,
        )
        self.unique = bool(unique)
        self.include_non_normal = bool(include_non_normal)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property returning `self.rank_limit`.

        Returns:
            int: Configured maximum parameter / rank bound (`rank_limit`).
        """
        return self.rank_limit

    @staticmethod
    def kleinian_a(m: int) -> Quiver:
        """Construct the Kleinian `A_m` (`C^2 / Z_{m+1}`) slice quiver.

        Builds the two-node abelian quiver `U(1) =(m+1)= U(1)` of quaternionic
        Coulomb branch dimension `1`.

        Args:
            m (int): Kleinian index `m >= 1` (`k - 1` for `k = m + 1 >= 2`).

        Returns:
            Quiver: Unframed two-node `U(1) =(m+1)= U(1)` quiver.
        """
        m_val = _require_int_at_least(m, "m", 1)
        return Quiver(
            [QuiverNode(rank=1), QuiverNode(rank=1)],
            [(0, 1, m_val + 1)],
        )

    @staticmethod
    def kleinian_d(m: int) -> Quiver:
        """Construct the non-abelian loop quiver for Kleinian `D_m` (`m >= 3`).

        Builds the single-node `U(2)` quiver with `g = m - 1 >= 2` adjoint
        self-loops (`2504.05373` Table 1), having `dim_cb == 1` and `Good`
        balance.

        Args:
            m (int): Kleinian `D_m` index (`m >= 3`).

        Returns:
            Quiver: Single-node `U(2)` quiver with `m - 1` adjoint self-loops.
        """
        m_val = _require_int_at_least(m, "m", 3)
        return Quiver([QuiverNode(rank=2)], [(0, 0, m_val - 1)])

    @staticmethod
    def m_slice() -> Quiver:
        """Construct the Fu--Juteau--Levy--Sommers non-normal slice `m` (`A0`).

        Builds the single-node Jordan quiver `U(1)` with one adjoint self-loop
        `(1)@`, serving as the one-node loop subtraction/fission template.

        Returns:
            Quiver: Single-node `U(1)` quiver carrying one adjoint self-loop.
        """
        return Quiver([QuiverNode(rank=1)], [(0, 0, 1)])

    @staticmethod
    def h_k_l(k: int, ell: int) -> Quiver:
        """Construct the adjoint-loop non-simply-laced slice `h_{k,l}`.

        For `k >= 2`, builds `U(1) <=l= U(k)@` (`dim_cb == k`, `status ==
        'Good'`). For `k == 1`, builds `U(1) =l=> U(1)@` (`2209.15016` Section
        2.1, `dim_cb == 1`, `status == 'Ugly'`).

        Args:
            k (int): Target quaternionic Coulomb branch dimension (`k >= 1`).
            ell (int): Non-simply-laced bond multiplicity (`ell >= 2`).

        Returns:
            Quiver: Two-node adjoint-loop quiver of `dim_cb == k`.
        """
        k_val = _require_int_at_least(k, "k", 1)
        l_val = _require_int_at_least(ell, "l", 2)
        if k_val == 1:
            return Quiver(
                [QuiverNode(rank=1), QuiverNode(rank=1)],
                [(0, 1, (1, l_val, 1)), (1, 1, 1)],
            )
        return Quiver(
            [QuiverNode(rank=1), QuiverNode(rank=k_val)],
            [(0, 1, (1, 1, l_val)), (1, 1, 1)],
        )

    @staticmethod
    def abelian_h(n: int, ell: int) -> Quiver:
        """Construct the abelian affine-Grassmannian ICSS chain `h_{n,l}`.

        Builds `(1)_0 =l=> (1)_1 - ... - (1)_{n-1} <=l= (1)_n` (`2102.06190`
        Table 1 and `2504.05373` Table 1) with `dim_cb == n` (`C^{2n} / Z_l`).
        Reduces to `A_{l-1}` for `n == 1`, `c_n` for `l == 2`, and `cg2` for
        `(n, l) == (2, 3)`.

        Args:
            n (int): Quaternionic Coulomb branch dimension (`n >= 1`).
            ell (int): Endpoint lacing order (`ell >= 2`).

        Returns:
            Quiver: Unframed `(n + 1)`-node `U(1)` chain quiver.
        """
        n_val = _require_int_at_least(n, "n", 1)
        l_val = _require_int_at_least(ell, "l", 2)
        if n_val == 1:
            return ElementarySliceQuivers.kleinian_a(l_val - 1)
        nodes = [QuiverNode(rank=1) for _ in range(n_val + 1)]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 1, (1, l_val, 1))
        ]
        for idx in range(1, n_val - 1):
            edges.append((idx, idx + 1, 1))
        edges.append((n_val - 1, n_val, (1, 1, l_val)))
        return Quiver(nodes, edges)

    @staticmethod
    def hbar_k_l(n: int, ell: int) -> Quiver:
        """Construct the cyclic abelian ICSS quiver `hbar_{n,l}`.

        Builds the `(n + 1)`-node `U(1)` cycle `(1)_0 =l=> (1)_1 - ... -
        (1)_{n-1} <=l= (1)_n - (1)_0` (`2102.06190` Table 1 and `2504.05373`
        Table 1) with `dim_cb == n`. Reduces to `ac_n` for `l == 2` and `ag2`
        for `(n, l) == (2, 3)`.

        Args:
            n (int): Quaternionic Coulomb branch dimension (`n >= 2`).
            ell (int): Lacing multiplicity from the two long `U(1)` nodes
                (`ell >= 2`).

        Returns:
            Quiver: Unframed `(n + 1)`-node cyclic `U(1)` quiver.
        """
        n_val = _require_int_at_least(n, "n", 2)
        l_val = _require_int_at_least(ell, "l", 2)
        nodes = [QuiverNode(rank=1) for _ in range(n_val + 1)]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 1, (1, l_val, 1))
        ]
        for idx in range(1, n_val - 1):
            edges.append((idx, idx + 1, 1))
        edges.append((n_val - 1, n_val, (1, 1, l_val)))
        edges.append((0, n_val, 1))
        return Quiver(nodes, edges)

    @staticmethod
    def ag2() -> Quiver:
        """Construct the quasi-minimal `ag2` (alias `chi`) ICSS quiver.

        Builds `hbar_{2,3}`: a 3-node `U(1)` triangle with two long nodes and
        one short node (`dim_cb == 2`, global symmetry `su(2) + u(1)`).

        Returns:
            Quiver: Unframed 3-node `ag2` quiver.
        """
        return ElementarySliceQuivers.hbar_k_l(2, 3)

    @staticmethod
    def cg2() -> Quiver:
        """Construct the quasi-minimal `cg2` (alias `a2+`) ICSS quiver.

        Builds `abelian_h(2, 3)` (`C^4 / Z_3`): a 3-node `U(1)` chain `(1) =3=>
        (1) <=3= (1)` (`dim_cb == 2`, global symmetry `su(2) + u(1)`).

        Returns:
            Quiver: Unframed 3-node `cg2` quiver.
        """
        return ElementarySliceQuivers.abelian_h(2, 3)

    @staticmethod
    def ac_n(n: int) -> Quiver:
        """Construct the quasi-minimal `ac_n` (`hbar_{n,2}`) ICSS quiver.

        Args:
            n (int): Quaternionic Coulomb branch dimension (`n >= 1`; `n == 1`
                reduces to `A1`).

        Returns:
            Quiver: Unframed `(n + 1)`-node `U(1)` cycle quiver of `dim_cb ==
            n`.
        """
        n_val = _require_int_at_least(n, "n", 1)
        if n_val == 1:
            return ElementarySliceQuivers.kleinian_a(1)
        return ElementarySliceQuivers.hbar_k_l(n_val, 2)

    @staticmethod
    def af4() -> Quiver:
        """Construct the twisted affine `E6^(2)` (`af4` / `F4^(2)`) quiver.

        Returns:
            Quiver: Balanced 5-node `E6^(2)` quiver (`dim_cb == 11`).
        """
        return AffineDynkinQuivers.get("E6", twist=2)

    @staticmethod
    def cf4() -> Quiver:
        """Construct the twisted affine `A4^(2)` (`cf4`) quiver.

        Returns:
            Quiver: Balanced 3-node `U(2) =2=> U(2) =2=> U(1)` quiver
            (`dim_cb == 4`).
        """
        return AffineDynkinQuivers.get("A4", twist=2)

    @staticmethod
    def ae6() -> Quiver:
        """Construct the triality-folded twisted affine `D4^(3)` (`ae6`) quiver.

        Returns:
            Quiver: Balanced 3-node `U(1) - U(2) <=3= U(3)` quiver
            (`dim_cb == 5`).
        """
        return AffineDynkinQuivers.get("D4", twist=3)

    @staticmethod
    def gb_n(n: int) -> Quiver:
        """Construct the non-abelian ICSS quiver `gb_n` (alias `gSO(2n+1)`).

        Builds `U(2) =3=> U(2) - ... - U(2) =2=> U(1)` (`n` nodes of `U(2)` and
        one node of `U(1)`, `2504.05373` Table 1 and `2608.06451` Eq. (2.2))
        with `dim_cb == 2 * n` and global symmetry `so(2n + 1)`.

        Args:
            n (int): Orthogonal rank parameter (`n >= 2`).

        Returns:
            Quiver: Unframed `(n + 1)`-node `gb_n` quiver.
        """
        n_val = _require_int_at_least(n, "n", 2)
        nodes = [QuiverNode(rank=2) for _ in range(n_val)] + [
            QuiverNode(rank=1)
        ]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 1, (1, 3, 1))
        ]
        for idx in range(1, n_val - 1):
            edges.append((idx, idx + 1, 1))
        edges.append((n_val - 1, n_val, (1, 2, 1)))
        return Quiver(nodes, edges)

    @staticmethod
    def gc_n(n: int) -> Quiver:
        """Construct the non-abelian ICSS quiver `gc_n` (`n >= 1`).

        For `n == 1`, builds the `(3, 2)`-charged hypermultiplet quiver
        `U(2) -(3,2)- U(2)` (`2504.05373` Section 6, `dim_cb == 3`). For
        `n >= 2`, builds `U(2) =3=> U(2) - ... - U(2) <=2= U(2)` (`n + 1` nodes
        of `U(2)`, `2504.05373` Table 1, `dim_cb == 2 * n + 1`).

        Args:
            n (int): Family index (`n >= 1`).

        Returns:
            Quiver: Unframed `(n + 1)`-node `gc_n` quiver.
        """
        n_val = _require_int_at_least(n, "n", 1)
        if n_val == 1:
            return Quiver(
                [QuiverNode(rank=2), QuiverNode(rank=2)],
                [(0, 1, (1, 3, 2))],
            )
        nodes = [QuiverNode(rank=2) for _ in range(n_val + 1)]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
            (0, 1, (1, 3, 1))
        ]
        for idx in range(1, n_val - 1):
            edges.append((idx, idx + 1, 1))
        edges.append((n_val - 1, n_val, (1, 1, 2)))
        return Quiver(nodes, edges)

    @staticmethod
    def gd_n(n: int) -> Quiver:
        """Construct the non-abelian ICSS quiver `gd_n` (alias `gSO(2n)`).

        Builds `U(2) =3=> U(2) - ... - U(2) - [U(1), U(1)]` (`n - 1` nodes of
        `U(2)` and two `U(1)` fork nodes, `2504.05373` Table 1 and `2608.06451`
        Eq. (2.1)) with `dim_cb == 2 * n - 1` and global symmetry `so(2n)`.

        Args:
            n (int): Orthogonal half-dimension (`n >= 3`).

        Returns:
            Quiver: Unframed `(n + 1)`-node `gd_n` quiver.
        """
        n_val = _require_int_at_least(n, "n", 3)
        nodes = [QuiverNode(rank=2) for _ in range(n_val - 1)] + [
            QuiverNode(rank=1),
            QuiverNode(rank=1),
        ]
        edges: list[tuple[int, int, int | tuple[int, int, int]]] = []
        if n_val == 3:
            edges.extend([(0, 1, (1, 3, 1)), (1, 2, 1), (1, 3, 1)])
        else:
            edges.append((0, 1, (1, 3, 1)))
            for idx in range(1, n_val - 2):
                edges.append((idx, idx + 1, 1))
            edges.extend(
                [(n_val - 2, n_val - 1, 1), (n_val - 2, n_val, 1)]
            )
        return Quiver(nodes, edges)

    @staticmethod
    def y_slice(d: int) -> Quiver:
        """Construct the 4d `C^4 / Gamma` ICSS slice `Y(d)` (`d >= 4`).

        Builds `U(1) <=d= U(2)` (`2209.15016` Appendix A and `2504.05373` Table
        1) of `dim_cb == 2`. At `d == 4` (alias `tau`), coincides with twisted
        affine `A2^(2)` (`a_2`).

        Args:
            d (int): Lacing degree `d >= 4`.

        Returns:
            Quiver: Unframed two-node `U(1) <=d= U(2)` quiver.
        """
        d_val = _require_int_at_least(d, "d", 4)
        return Quiver(
            [QuiverNode(rank=1), QuiverNode(rank=2)],
            [(0, 1, (1, 1, d_val))],
        )

    @staticmethod
    def j_slice(k1: int, k2: int) -> Quiver:
        """Construct the 3-node `J_{k1,k2}` slice `U(1) <=k1= U(2) =k2=> U(1)`.

        Follows `2209.15016` Appendix B and `2504.05373` Table 1 (`dim_cb ==
        3`, `status == 'Good'` for `k1 + k2 >= 4`). Canonicalizes the pair so
        `k1 <= k2`.

        Args:
            k1 (int): First outward lacing multiplicity (`k1 >= 1`).
            k2 (int): Second outward lacing multiplicity (`k2 >= 1`, with
                `k1 + k2 >= 4`).

        Returns:
            Quiver: Unframed 3-node `J_{k1,k2}` quiver.

        Raises:
            ValueError: If `k1 + k2 < 4`.
        """
        a = _require_int_at_least(k1, "k1", 1)
        b = _require_int_at_least(k2, "k2", 1)
        if a + b < 4:
            raise ValueError(
                f"J_{{k1,k2}} requires k1 + k2 >= 4 for non-negative excess, "
                f"got ({a}, {b})."
            )
        lo, hi = (a, b) if a <= b else (b, a)
        w_left: int | tuple[int, int, int] = 1 if lo == 1 else (1, 1, lo)
        w_right: int | tuple[int, int, int] = 1 if hi == 1 else (1, hi, 1)
        return Quiver(
            [QuiverNode(rank=1), QuiverNode(rank=2), QuiverNode(rank=1)],
            [(0, 1, w_left), (1, 2, w_right)],
        )

    # Compatibility `get_*` aliases matching AffineDynkinQuivers
    get_kleinian_a = kleinian_a
    get_kleinian_d = kleinian_d
    get_m = m_slice
    get_h_k_l = h_k_l
    get_abelian_h = abelian_h
    get_hbar_k_l = hbar_k_l
    get_ag2 = ag2
    get_cg2 = cg2
    get_ac_n = ac_n
    get_af4 = af4
    get_cf4 = cf4
    get_ae6 = ae6
    get_gb_n = gb_n
    get_gc_n = gc_n
    get_gd_n = gd_n
    get_y_slice = y_slice
    get_j_slice = j_slice

    @classmethod
    def get(
        cls,
        name: str | tuple[Any, ...],
        n: int | None = None,
        m: int | None = None,
        *,
        k: int = 1,
    ) -> Quiver:
        """Construct an elementary slice quiver by canonical name or alias.

        Disambiguates uppercase Kleinian `"A{m}"` (`U(1) =(m+1)= U(1)`) from
        lowercase minimal nilpotent orbit `"a{n}"` (or `"A{n}^(1)"`) while
        remaining case- and underscore-tolerant across all other slice names
        (`"m"`, `"A0"`, `"h_{2,2}"`, `"hbar_{3,3}"`, `"b3"`, `"c2"`, `"d4"`,
        `"e6"`, `"e7"`, `"e8"`, `"f4"`, `"g2"`, `"ag2"`, `"chi"`, `"cg2"`,
        `"a2^+"`, `"ac_3"`, `"af4"`, `"cf4"`, `"ae6"`, `"gb_2"`, `"gSO(5)"`,
        `"gc_1"`, `"gd_3"`, `"gSO(6)"`, `"Y(4)"`, `"tau"`, `"J_{2,3}"`, and
        twisted affine `"A4^(2)"`, `"D4^(2)"`, `"E6^(2)"`, `"D4^(3)"`).

        Args:
            name (str | tuple[Any, ...]): Slice identifier string or tuple
                such as `("h", 2, 2)`, `("J", 2, 3)`, or `("gb", 2)`.
            n (int | None, optional): First integer parameter when `name` is a
                family prefix (`"a"`, `"A"`, `"gb"`, `"gc"`, `"gd"`, `"ac"`,
                `"Y"`, `"h"`, `"J"`). Defaults to `None`.
            m (int | None, optional): Second integer parameter for two-index
                families (`"h"`, `"hbar"`, `"h_chain"`, `"J"`). Defaults to
                `None`.
            k (int, optional): Multiplicative rank scaling factor (`k >= 1`).
                Defaults to `1`.

        Returns:
            Quiver: Constructed elementary slice quiver.

        Raises:
            TypeError: If `name` is not a string or tuple, or `k` is invalid.
            ValueError: If `name` or its parameters do not match a valid
                elementary slice.
        """
        eff_k = _validate_positive_k(k)
        if isinstance(name, tuple):
            if not name:
                raise ValueError(
                    "Empty tuple passed to ElementarySliceQuivers."
                )
            if len(name) == 2 and n is None and m is None:
                return cls.get(str(name[0]), int(name[1]), k=eff_k)
            if len(name) == 3 and n is None and m is None:
                return cls.get(
                    str(name[0]), int(name[1]), int(name[2]), k=eff_k
                )
            raise ValueError(
                f"Invalid tuple slice specification {name!r} "
                f"(n={n!r}, m={m!r})."
            )
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid slice specification: {name!r}.")

        raw = name.strip()
        low = raw.lower().replace(" ", "")

        if n is not None:
            q_param = cls._get_with_explicit_params(raw, n, m)
            return _scale_quiver_ranks(q_param, eff_k)

        if "^(" in raw:
            if low in ("a0^(1)", "a_0^(1)"):
                return _scale_quiver_ranks(cls.m_slice(), eff_k)
            return AffineDynkinQuivers.get(raw, k=eff_k)

        # 1. Exact case-sensitive check for Kleinian A_m vs minimal orbit a_n
        m_klein_a = re.match(r"^A_?\{?(\d+)\}?$", raw)
        if m_klein_a:
            idx_a = int(m_klein_a.group(1))
            if idx_a == 0:
                return _scale_quiver_ranks(cls.m_slice(), eff_k)
            return _scale_quiver_ranks(cls.kleinian_a(idx_a), eff_k)

        m_min_a = re.match(r"^a_?\{?(\d+)\}?$", raw)
        if m_min_a:
            idx_an = int(m_min_a.group(1))
            if idx_an == 0:
                return _scale_quiver_ranks(cls.m_slice(), eff_k)
            return AffineDynkinQuivers.get("A", idx_an, k=eff_k)

        m_klein_d = re.match(
            r"^(?:kleinian_?d|d_?loop)_?\{?(\d+)\}?$|^d_?\{?(\d+)\}?_?loop$",
            low,
        )
        if m_klein_d:
            d_idx = int(m_klein_d.group(1) or m_klein_d.group(2))
            return _scale_quiver_ranks(cls.kleinian_d(d_idx), eff_k)

        # 2. Fixed aliases
        if low in ("m", "a0", "a_0"):
            return _scale_quiver_ranks(cls.m_slice(), eff_k)
        if low in ("ag2", "ag_2", "chi"):
            return _scale_quiver_ranks(cls.ag2(), eff_k)
        if low in ("cg2", "cg_2", "a2+", "a2^+", "a_2+", "a_2^+"):
            return _scale_quiver_ranks(cls.cg2(), eff_k)
        if low in ("af4", "af_4"):
            return _scale_quiver_ranks(cls.af4(), eff_k)
        if low in ("cf4", "cf_4"):
            return _scale_quiver_ranks(cls.cf4(), eff_k)
        if low in ("ae6", "ae_6"):
            return _scale_quiver_ranks(cls.ae6(), eff_k)
        if low == "tau":
            return _scale_quiver_ranks(cls.y_slice(4), eff_k)

        # 3. Parametric families: h_{k,l}, hbar_{n,l}, h_chain_{n,l}, J_{k1,k2}
        m_h = re.match(
            r"^h(?:_?\{?\s*(\d+)\s*[,_]\s*(\d+)\s*\}?"
            r"|\(\s*(\d+)\s*,\s*(\d+)\s*\))$",
            low,
        )
        if m_h:
            p1 = int(m_h.group(1) or m_h.group(3))
            p2 = int(m_h.group(2) or m_h.group(4))
            return _scale_quiver_ranks(cls.h_k_l(p1, p2), eff_k)

        m_hbar = re.match(
            r"^hbar(?:_?\{?\s*(\d+)\s*[,_]\s*(\d+)\s*\}?"
            r"|\(\s*(\d+)\s*,\s*(\d+)\s*\))$",
            low,
        )
        if m_hbar:
            p1 = int(m_hbar.group(1) or m_hbar.group(3))
            p2 = int(m_hbar.group(2) or m_hbar.group(4))
            return _scale_quiver_ranks(cls.hbar_k_l(p1, p2), eff_k)

        m_hch = re.match(
            r"^(?:h_?chain|abelian_?h)"
            r"(?:_?\{?\s*(\d+)\s*[,_]\s*(\d+)\s*\}?"
            r"|\(\s*(\d+)\s*,\s*(\d+)\s*\))$",
            low,
        )
        if m_hch:
            p1 = int(m_hch.group(1) or m_hch.group(3))
            p2 = int(m_hch.group(2) or m_hch.group(4))
            return _scale_quiver_ranks(cls.abelian_h(p1, p2), eff_k)

        m_j = re.match(
            r"^j(?:_?\{?\s*(\d+)\s*[,_]\s*(\d+)\s*\}?"
            r"|\(\s*(\d+)\s*,\s*(\d+)\s*\))$",
            low,
        )
        if m_j:
            p1 = int(m_j.group(1) or m_j.group(3))
            p2 = int(m_j.group(2) or m_j.group(4))
            return _scale_quiver_ranks(cls.j_slice(p1, p2), eff_k)

        # 4. Single-index families: Y(d), ac_n, gb_n, gc_n, gd_n, gSO(N)
        m_y = re.match(r"^y(?:\(\s*(\d+)\s*\)|_?\{?(\d+)\}?)$", low)
        if m_y:
            d_val = int(m_y.group(1) or m_y.group(2))
            return _scale_quiver_ranks(cls.y_slice(d_val), eff_k)

        m_ac = re.match(r"^ac_?\{?(\d+)\}?$", low)
        if m_ac:
            return _scale_quiver_ranks(cls.ac_n(int(m_ac.group(1))), eff_k)

        m_gb = re.match(r"^gb_?\{?(\d+)\}?$", low)
        if m_gb:
            return _scale_quiver_ranks(cls.gb_n(int(m_gb.group(1))), eff_k)

        m_gc = re.match(r"^gc_?\{?(\d+)\}?$", low)
        if m_gc:
            return _scale_quiver_ranks(cls.gc_n(int(m_gc.group(1))), eff_k)

        m_gd = re.match(r"^gd_?\{?(\d+)\}?$", low)
        if m_gd:
            return _scale_quiver_ranks(cls.gd_n(int(m_gd.group(1))), eff_k)

        m_gso = re.match(r"^gso\(\s*(\d+)\s*\)$|^g_?so_?(\d+)$", low)
        if m_gso:
            n_so = int(m_gso.group(1) or m_gso.group(2))
            if n_so < 5:
                raise ValueError(
                    f"gSO(N) requires N >= 5, got N={n_so} in {name!r}."
                )
            if n_so % 2 == 1:
                return _scale_quiver_ranks(cls.gb_n((n_so - 1) // 2), eff_k)
            return _scale_quiver_ranks(cls.gd_n(n_so // 2), eff_k)

        # 5. Minimal nilpotent orbits b_n, c_n, d_n, e_{6,7,8}, f_4, g_2
        m_cls = re.match(r"^([bcdefg])_?\{?(\d+)\}?$", low)
        if m_cls:
            fam_u = m_cls.group(1).upper()
            rk_v = int(m_cls.group(2))
            return AffineDynkinQuivers.get(fam_u, rk_v, k=eff_k)

        return AffineDynkinQuivers.get(raw, k=eff_k)

    @classmethod
    def _get_with_explicit_params(
        cls, prefix: str, n: int, m: int | None
    ) -> Quiver:
        """Dispatch `ElementarySliceQuivers.get` when `n` (and `m`) are given.

        Args:
            prefix (str): Family prefix string.
            n (int): First integer parameter.
            m (int | None): Optional second integer parameter.

        Returns:
            Quiver: Unscaled elementary slice quiver.

        Raises:
            ValueError: If `prefix` does not accept `(n, m)`.
        """
        stripped = prefix.strip().rstrip("_")
        low = stripped.lower()
        if m is not None:
            if low == "h":
                return cls.h_k_l(n, m)
            if low == "hbar":
                return cls.hbar_k_l(n, m)
            if low in ("h_chain", "hchain", "abelian_h"):
                return cls.abelian_h(n, m)
            if low == "j":
                return cls.j_slice(n, m)
            raise ValueError(
                f"Two-parameter slice family {prefix!r} is not recognized."
            )
        if stripped == "A":
            return cls.m_slice() if n == 0 else cls.kleinian_a(n)
        if stripped == "a":
            return (
                cls.m_slice() if n == 0 else AffineDynkinQuivers.get("A", n)
            )
        if low in ("kleinian_d", "d_loop"):
            return cls.kleinian_d(n)
        if low == "ac":
            return cls.ac_n(n)
        if low == "gb":
            return cls.gb_n(n)
        if low == "gc":
            return cls.gc_n(n)
        if low == "gd":
            return cls.gd_n(n)
        if low == "gso":
            if n < 5:
                raise ValueError(f"gSO(N) requires N >= 5, got N={n}.")
            return cls.gb_n((n - 1) // 2) if n % 2 == 1 else cls.gd_n(n // 2)
        if low == "y":
            return cls.y_slice(n)
        return AffineDynkinQuivers.get(stripped, n)

    @staticmethod
    def _matches_filter(
        cand_name: str, algebra: str | list[str] | None
    ) -> bool:
        """Check whether `cand_name` matches an optional slice/family filter.

        Args:
            cand_name (str): Canonical slice name emitted by `get_templates`.
            algebra (str | list[str] | None): User filter string or sequence.

        Returns:
            bool: `True` if `cand_name` matches `algebra`.
        """
        if algebra is None:
            return True
        tokens = [algebra] if isinstance(algebra, str) else list(algebra)
        cand_norm = cand_name.replace("_", "").replace("{", "").replace("}", "")
        cand_low = cand_norm.lower()
        for tok in tokens:
            t_raw = tok.strip()
            t_norm = t_raw.replace("_", "").replace("{", "").replace("}", "")
            t_low = t_norm.lower()
            if t_raw == "A":
                if re.match(r"^A\d+$", cand_norm):
                    return True
                continue
            if t_raw == "a":
                if re.match(r"^a\d+$", cand_norm):
                    return True
                continue
            if t_norm == cand_norm or t_low == cand_low:
                return True
            if t_low in ("kleinian", "klein") and re.match(
                r"^A\d+$", cand_norm
            ):
                return True
            if (
                t_low in ("h", "hbar", "gb", "gc", "gd", "ac", "y", "j")
                and cand_low.startswith(t_low)
                and (
                    len(cand_low) == len(t_low)
                    or not cand_low[len(t_low)].isalpha()
                )
            ):
                return True
            if t_low == "gso" and (
                cand_low.startswith("gb") or cand_low.startswith("gd")
            ):
                return True
            if (
                len(t_low) == 1
                and t_low in "bcdefg"
                and re.match(rf"^{t_low}\d+$", cand_low)
            ):
                return True
            if t_low == "chi" and cand_low == "ag2":
                return True
            if t_low in ("a2+", "a2^+") and cand_low == "cg2":
                return True
            if t_low == "tau" and cand_low == "y(4)":
                return True
            if t_low == "a0" and cand_low == "m":
                return True
            if t_low == "e6^(2)" and cand_low == "af4":
                return True
            if t_low == "a4^(2)" and cand_low == "cf4":
                return True
            if t_low == "d4^(3)" and cand_low == "ae6":
                return True
        return False

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 8,
        algebra: str | list[str] | None = None,
        *,
        k: int = 1,
        include_non_normal: bool = True,
    ) -> Generator[tuple[str, Quiver]]:
        """Yield `(canonical_name, quiver)` pairs for elementary slices.

        Args:
            rank_limit (int, optional): Maximum parameter / Cartan rank bound.
                Defaults to `8`.
            algebra (str | list[str] | None, optional): Optional slice or
                family filter. Defaults to `None`.
            k (int, optional): Positive integer node-rank scaling multiplier.
                Defaults to `1`.
            include_non_normal (bool, optional): If `True`, includes `"m"` and
                `"h_{k,l}"` (`2 <= k <= rank_limit`, `2 <= l <= min(4,
                max(2, rank_limit))`). Defaults to `True`.

        Yields:
            tuple[str, Quiver]: Canonical slice label and constructed `Quiver`.
        """
        eff_k = _validate_positive_k(k)
        rk_lim = _require_int_at_least(rank_limit, "rank_limit", 1)

        def _emit(lbl: str, q_raw: Quiver) -> tuple[str, Quiver] | None:
            """Filter and scale a candidate `(lbl, q_raw)` pair.

            Args:
                lbl (str): Canonical slice name.
                q_raw (Quiver): Unscaled slice quiver.

            Returns:
                tuple[str, Quiver] | None: Scaled pair if `lbl` matches
                `algebra`, else `None`.
            """
            if not cls._matches_filter(lbl, algebra):
                return None
            return lbl, _scale_quiver_ranks(q_raw, eff_k)

        # 1. Kleinian A_1 .. A_{rank_limit}
        for m_idx in range(1, rk_lim + 1):
            pair = _emit(f"A{m_idx}", cls.kleinian_a(m_idx))
            if pair is not None:
                yield pair

        # 2. Minimal nilpotent orbits a_2..a_n, d_4..d_n, e_{6,7,8}, c_2..c_n,
        #    b_3..b_n, f_4, g_2
        for r in range(2, rk_lim + 1):
            pair = _emit(f"a{r}", AffineDynkinQuivers.get_an(r))
            if pair is not None:
                yield pair
        for r in range(4, rk_lim + 1):
            q_d = AffineDynkinQuivers.get_dn(r)
            if q_d is not None:
                pair = _emit(f"d{r}", q_d)
                if pair is not None:
                    yield pair
        if rk_lim >= 6:
            pair = _emit("e6", AffineDynkinQuivers.get_e6())
            if pair is not None:
                yield pair
        if rk_lim >= 7:
            pair = _emit("e7", AffineDynkinQuivers.get_e7())
            if pair is not None:
                yield pair
        if rk_lim >= 8:
            pair = _emit("e8", AffineDynkinQuivers.get_e8())
            if pair is not None:
                yield pair
        for r in range(2, rk_lim + 1):
            q_c = AffineDynkinQuivers.get_cn(r)
            if q_c is not None:
                pair = _emit(f"c{r}", q_c)
                if pair is not None:
                    yield pair
        for r in range(3, rk_lim + 1):
            q_b = AffineDynkinQuivers.get_bn(r)
            if q_b is not None:
                pair = _emit(f"b{r}", q_b)
                if pair is not None:
                    yield pair
        if rk_lim >= 4:
            pair = _emit("f4", AffineDynkinQuivers.get_f4())
            if pair is not None:
                yield pair
        if rk_lim >= 2:
            pair = _emit("g2", AffineDynkinQuivers.get_g2())
            if pair is not None:
                yield pair

        # 3. Quasi-minimal & twisted affine ICSS slices
        if rk_lim >= 2:
            for lbl_qm, q_qm in (("ag2", cls.ag2()), ("cg2", cls.cg2())):
                pair = _emit(lbl_qm, q_qm)
                if pair is not None:
                    yield pair
        for r in range(2, rk_lim + 1):
            pair = _emit(f"ac_{r}", cls.ac_n(r))
            if pair is not None:
                yield pair
        if rk_lim >= 4:
            for lbl_tw, q_tw in (("cf4", cls.cf4()), ("ae6", cls.ae6())):
                pair = _emit(lbl_tw, q_tw)
                if pair is not None:
                    yield pair
        if rk_lim >= 6:
            pair = _emit("af4", cls.af4())
            if pair is not None:
                yield pair

        # 4. 2025--2026 complete non-abelian ICSS families: gc_n, gb_n, gd_n
        for r in range(1, rk_lim + 1):
            pair = _emit(f"gc_{r}", cls.gc_n(r))
            if pair is not None:
                yield pair
        for r in range(2, rk_lim + 1):
            pair = _emit(f"gb_{r}", cls.gb_n(r))
            if pair is not None:
                yield pair
        for r in range(3, rk_lim + 1):
            pair = _emit(f"gd_{r}", cls.gd_n(r))
            if pair is not None:
                yield pair

        # 5. 4d C^4/Gamma & J_{k1,k2} ICSS slices
        for d_val in range(4, max(4, rk_lim) + 1):
            if rk_lim >= 2:
                pair = _emit(f"Y({d_val})", cls.y_slice(d_val))
                if pair is not None:
                    yield pair
        if rk_lim >= 3:
            for k1, k2 in ((2, 3), (2, 4), (3, 3)):
                if max(k1, k2) <= max(4, rk_lim):
                    pair = _emit(f"J_{{{k1},{k2}}}", cls.j_slice(k1, k2))
                    if pair is not None:
                        yield pair

        # 6. Non-normal / loop slices
        if include_non_normal:
            pair = _emit("m", cls.m_slice())
            if pair is not None:
                yield pair
            l_cap = min(4, max(2, rk_lim))
            for k_idx in range(2, rk_lim + 1):
                for l_idx in range(2, l_cap + 1):
                    pair = _emit(
                        f"h_{{{k_idx},{l_idx}}}", cls.h_k_l(k_idx, l_idx)
                    )
                    if pair is not None:
                        yield pair

    def _iter_named(self) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs matching all configured filters.

        Yields:
            tuple[str, Quiver]: Canonical slice label and `Quiver`.
        """
        seen_hashes: set[str] | None = set() if self.unique else None
        need_hb = self.min_hb is not None or self.max_hb is not None
        need_cb = self.min_cb is not None or self.max_cb is not None
        for name, q in self.get_templates(
            rank_limit=self.rank_limit,
            algebra=self.algebra,
            k=self.k,
            include_non_normal=self.include_non_normal,
        ):
            if need_hb:
                hb = _dim_hb(q, warn=False)
                if hb is None:
                    continue
                if self.min_hb is not None and hb < self.min_hb:
                    continue
                if self.max_hb is not None and hb > self.max_hb:
                    continue
            if need_cb:
                cb = int(q.dim_cb)
                if self.min_cb is not None and cb < self.min_cb:
                    continue
                if self.max_cb is not None and cb > self.max_cb:
                    continue
            if seen_hashes is not None:
                h = q.get_wl_hash(include_rebalancing=True)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
            yield name, q

    def __iter__(self) -> Generator[Quiver]:
        """Yield elementary slice quivers matching all configured filters.

        Yields:
            Quiver: Elementary slice `Quiver`.
        """
        for _, q in self._iter_named():
            yield q

    def items(self) -> list[tuple[str, Quiver]]:
        """Materialize `(name, quiver)` pairs matching all configured filters.

        Returns:
            list[tuple[str, Quiver]]: Ordered list of `(slice_name, quiver)`
            pairs.
        """
        return list(self._iter_named())

    @property
    def names(self) -> list[str]:
        """Return canonical slice labels of all matching entries.

        Returns:
            list[str]: Ordered list of canonical slice labels.
        """
        return [name for name, _ in self._iter_named()]

    def count(self) -> int:
        """Count the total number of matching elementary slice quivers.

        Returns:
            int: Number of matching quivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[Quiver]:
        """Materialize matching elementary slice quivers into a list.

        Returns:
            list[Quiver]: List of matching `Quiver` instances.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the number of matching elementary slice quivers.

        Returns:
            int: Number of matching quivers.
        """
        return self.count()

    def __getitem__(self, index: int | slice | str) -> Quiver | list[Quiver]:
        """Index, slice, or look up by slice name or alias in the catalog.

        Args:
            index (int | slice | str): Integer position, slice object, or
                elementary slice name / alias (e.g. `"A3"`, `"a2"`, `"gb_2"`,
                `"chi"`, `"gSO(5)"`).

        Returns:
            Quiver | list[Quiver]: Matched `Quiver` or list of `Quiver`s.

        Raises:
            KeyError: If a string key does not match any quiver in the catalog.
        """
        if isinstance(index, str):
            entries = self.items()
            by_name = dict(entries)
            key = index.strip()
            if key in by_name:
                return by_name[key]
            try:
                target_h: str | None = self.get(key, k=self.k).get_wl_hash(
                    include_rebalancing=True
                )
            except ValueError:
                # Unknown alias string falls through to KeyError below.
                target_h = None
            if target_h is not None:
                for _, q in entries:
                    if q.get_wl_hash(include_rebalancing=True) == target_h:
                        return q
            raise KeyError(
                f"Slice {index!r} not found in filtered "
                "ElementarySliceQuivers catalog."
            )
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching slice quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of catalog entries.
        """
        return _format_catalog_summary(repr(self), self.items(), max_rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save the materialized slice catalog to disk as a `QuiverDatabase`.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                `.csv`, or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import QuiverDatabase, QuiverRecord
        from ..io import save as _save_mqtools

        records = [
            QuiverRecord(id=nm, label=nm, quiver=q, category="elementary_slice")
            for nm, q in self.items()
        ]
        db = QuiverDatabase(
            records,
            metadata={
                "catalog_type": "ElementarySliceQuivers",
                "rank_limit": self.rank_limit,
                "algebra": self.algebra,
                "unique": self.unique,
                "k": self.k,
                "include_non_normal": self.include_non_normal,
            },
        )
        return _save_mqtools(db, path, format=format, **kwargs)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table string.
        """
        return _format_catalog_html(repr(self), self.items())

    def __repr__(self) -> str:
        """Return a concise summary string of the catalog configuration.

        Returns:
            str: String representation of `ElementarySliceQuivers`.
        """
        nn_str = (
            ""
            if self.include_non_normal
            else ", include_non_normal=False"
        )
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"ElementarySliceQuivers(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, unique={self.unique}"
            f"{nn_str}{k_str})"
        )


class OrthosymplecticSliceQuivers:
    """Catalog and factory of unframed and framed orthosymplectic slices.

    Provides verified `graph_type="OS"` magnetic quivers (`2107.00754`,
    `1711.02378`, `2412.15202`) whose Coulomb branches realize Kleinian
    singularities (`A_{2m-1}`, `D_m`) and minimal nilpotent orbit closures
    (`a_n`, `b_n`, `c_n`, `d_n`, `e_6`, `e_7`, `e_8`), alongside pure-OS
    unframed Kraft--Procesi gauge-difference subtraction chains and electric
    Higgs-branch realizations (`SO(2)-[USp(2n)]`, `USp(2)-[SO(2n)]`,
    `USp(2)-[SO(2n+1)]`, `O+(1)-[USp(2n)]`).
    """

    def __init__(
        self,
        rank_limit: int | None = None,
        min_hb: int | str | list[str] | None = None,
        max_hb: int | None = None,
        min_cb: int | None = None,
        max_cb: int | None = None,
        algebra: str | list[str] | None = None,
        unique: bool = True,
        *,
        rank_algebra: int | None = None,
        k: int = 1,
        framed: bool | str = "both",
        subtraction_chains: bool = False,
    ) -> None:
        """Initialize the orthosymplectic elementary slice catalog.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank bound.
                Defaults to `8`.
            min_hb (int | str | list[str] | None, optional): Minimum Higgs
                branch dimension filter (or positional shorthand for
                `algebra`). Defaults to `None`.
            max_hb (int | None, optional): Maximum Higgs branch dimension
                filter. Defaults to `None`.
            min_cb (int | None, optional): Minimum Coulomb branch dimension
                filter. Defaults to `None`.
            max_cb (int | None, optional): Maximum Coulomb branch dimension
                filter. Defaults to `None`.
            algebra (str | list[str] | None, optional): Optional slice or
                family filter. Defaults to `None`.
            unique (bool, optional): If `True`, deduplicates isomorphic quivers
                via Weisfeiler--Lehman hashes. Defaults to `True`.
            rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
            k (int, optional): Positive integer rank scaling multiplier applied
                to all node ranks. Defaults to `1`.
            framed (bool | str, optional): `False` (`"unframed"`) for unframed
                OS slices only, `True` (`"framed"`) for framed OS slices only,
                or `"both"` for both unframed and framed slices. Defaults to
                `"both"`.
            subtraction_chains (bool, optional): If `True`, also emits pure
                `SO`/`USp` unframed gauge-difference chains (`d_n`, `b_n`,
                `c_n`) for linear orthosymplectic `QuiverSubtraction`. Defaults
                to `False`.
        """
        (
            self.rank_limit,
            self.min_hb,
            self.max_hb,
            self.min_cb,
            self.max_cb,
            self.algebra,
            self.k,
        ) = _validate_catalog_init_args(
            rank_limit,
            rank_algebra,
            min_hb,
            max_hb,
            min_cb,
            max_cb,
            algebra,
            default_rank=8,
            k=k,
        )
        self.unique = bool(unique)
        self.framed_mode = _normalize_framed_mode(framed)
        self.subtraction_chains = bool(subtraction_chains)

    @property
    def rank_algebra(self) -> int:
        """Compatibility property returning `self.rank_limit`.

        Returns:
            int: Configured maximum Cartan rank (`rank_limit`).
        """
        return self.rank_limit

    @property
    def framed(self) -> bool | str:
        """Return the configured `framed` selector (`bool` or `'both'`).

        Returns:
            bool | str: `True`, `False`, or `"both"`.
        """
        if self.framed_mode == "framed":
            return True
        if self.framed_mode == "unframed":
            return False
        return "both"

    @staticmethod
    def kleinian_a(m: int, *, framed: bool = False) -> Quiver:
        """Construct an orthosymplectic Kleinian `A_m` (`C^2 / Z_{m+1}`) slice.

        For `framed=True`, builds `SO(2) -1- [USp(2*(m + 1))]` (`1711.02378`
        Table 3, `dim_cb == 1`, `status == 'Good'`). For `framed=False`,
        requires odd `m = 2k - 1` (`k >= 1`) and builds the unframed single-node
        `SO(2)` quiver with `k` charge-2 hypermultiplets (`dim_cb == 1`,
        `status == 'Good'`).

        Args:
            m (int): Kleinian `A_m` index (`m >= 1`; must be odd when
                `framed=False`).
            framed (bool, optional): Whether to construct the framed
                `SO(2)-[USp(2m+2)]` realization. Defaults to `False`.

        Returns:
            Quiver: Orthosymplectic `Quiver` with `graph_type="OS"`.

        Raises:
            ValueError: If `framed=False` and `m` is even.
        """
        m_val = _require_int_at_least(m, "m", 1)
        if framed:
            return Quiver(
                [
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(
                        N=2 * (m_val + 1), algebra="USp", is_flavor=True
                    ),
                ],
                [(0, 1, 1)],
                graph_type="OS",
            )
        if m_val % 2 == 0:
            raise ValueError(
                f"Unframed orthosymplectic Kleinian A_m requires odd m = 2k-1, "
                f"got m={m_val}; pass framed=True for even m."
            )
        k_loops = (m_val + 1) // 2
        return Quiver(
            [QuiverNode(N=2, algebra="SO")],
            [(0, 0, (k_loops, 2, "fundamental", False))],
            graph_type="OS",
        )

    @staticmethod
    def kleinian_d(m: int, *, framed: bool = False) -> Quiver:
        """Construct an orthosymplectic Kleinian `D_m` (`m >= 3`) slice.

        For `framed=False`, builds the unframed single-node `USp(2)` quiver with
        `m - 1` adjoint loops (`dim_cb == 1`, `status == 'Good'`). For
        `framed=True`, builds `USp(2) -1- [SO(8)]` when `m == 3` (`D_3 ~= A_3`)
        and `O+(2) -1- [USp(2*(m - 2))]` (`1711.02378` Table 3) when `m >= 4`.

        Args:
            m (int): Kleinian `D_m` index (`m >= 3`).
            framed (bool, optional): Whether to construct the framed
                realization. Defaults to `False`.

        Returns:
            Quiver: Orthosymplectic `Quiver` with `graph_type="OS"`.
        """
        m_val = _require_int_at_least(m, "m", 3)
        if not framed:
            return Quiver(
                [QuiverNode(N=2, algebra="USp")],
                [(0, 0, (m_val - 1, 1, "adjoint", False))],
                graph_type="OS",
            )
        if m_val == 3:
            return Quiver(
                [
                    QuiverNode(N=2, algebra="USp"),
                    QuiverNode(N=8, algebra="SO", is_flavor=True),
                ],
                [(0, 1, 1)],
                graph_type="OS",
            )
        return Quiver(
            [
                QuiverNode(N=2, algebra="O+"),
                QuiverNode(N=2 * (m_val - 2), algebra="USp", is_flavor=True),
            ],
            [(0, 1, 1)],
            graph_type="OS",
        )

    @staticmethod
    def get_dn(n: int, *, framed: bool = False) -> Quiver:
        """Construct an orthosymplectic minimal nilpotent orbit `d_n` quiver.

        All edges carry unit half-hypermultiplet weight `1` (`dim_cb == 2n - 3`,
        `status == 'Good'`, `t^1` current dimension `n * (2n - 1)`). For
        `n == 4` and `framed=False`, returns the 5-node pure-even star `USp(2)`
        coupled to four `SO(2)` nodes. Otherwise builds the `(2n - 3)`-node
        `SO(2)-USp(2)-SO(3)-...-USp(2)-SO(2)` chain (`1711.02378` Table 4 and
        `2107.00754` Table 1) with endpoint `[SO(1)]` flavor nodes when
        `framed=True` or unframed `SO(1)` gauge nodes when `framed=False`.

        Args:
            n (int): Cartan rank of `D_n` (`n >= 3`).
            framed (bool, optional): Whether to attach `[SO(1)]` as flavor
                nodes instead of unframed gauge nodes. Defaults to `False`.

        Returns:
            Quiver: Orthosymplectic `d_n` quiver (`graph_type="OS"`).
        """
        n_val = _require_int_at_least(n, "n", 3)
        if n_val == 4 and not framed:
            nodes_star = [QuiverNode(N=2, algebra="USp")] + [
                QuiverNode(N=2, algebra="SO") for _ in range(4)
            ]
            edges_star = [(0, j, 1) for j in range(1, 5)]
            return Quiver(nodes_star, edges_star, graph_type="OS")

        nodes: list[QuiverNode] = [QuiverNode(N=2, algebra="SO")]
        for idx in range(n_val - 2):
            nodes.append(QuiverNode(N=2, algebra="USp"))
            if idx < n_val - 3:
                nodes.append(QuiverNode(N=3, algebra="SO"))
        nodes.append(QuiverNode(N=2, algebra="SO"))
        chain_len = len(nodes)
        edges: list[tuple[int, int, int]] = [
            (i, i + 1, 1) for i in range(chain_len - 1)
        ]
        if n_val == 3:
            nodes.append(QuiverNode(N=2, algebra="SO", is_flavor=framed))
            edges.append((1, chain_len, 1))
        else:
            nodes.append(QuiverNode(N=1, algebra="SO", is_flavor=framed))
            nodes.append(QuiverNode(N=1, algebra="SO", is_flavor=framed))
            edges.extend([(1, chain_len, 1), (chain_len - 2, chain_len + 1, 1)])
        return Quiver(nodes, edges, graph_type="OS")

    @staticmethod
    def get_an(n: int, *, framed: bool = False) -> Quiver:
        """Construct an orthosymplectic minimal nilpotent orbit `a_n` quiver.

        Follows `2107.00754` Tables 1 and 2 (`dim_cb == n`, `status == 'Good'`,
        `t^1` current dimension `(n + 1)^2 - 1`):
        - `n == 1`: `kleinian_a(1, framed=framed)` (`a_1 ~= A_1`).
        - `n == 2`: 2-node folded `SO(2) <=4= USp(2)` (unframed) or framed
          `SO(2) <=4= USp(2)` (no extra flavor needed; when `framed=True`,
          returns `[USp(4)] - SO(2)` for `n == 1`).
        - Odd `n = 2m - 1 >= 3`: folded `2107.00754` Table 1 chain
          `SO(3) =2=> USp(2) - SO(3) - ... - USp(2)(SO(1)) - SO(2)`.
        - `n == 4`: `2107.00754` Table 2 quiver `SO(2) - USp(2)[U(1)@(q=2)] -
          SO(2)` with `half_integer=True`.

        Args:
            n (int): Cartan rank of `A_n` (`n >= 1`, odd `n` or `n in {2, 4}`).
            framed (bool, optional): Whether to use `[SO(1)]` flavor framing on
                odd-rank `a_{2m-1}` (`m >= 2`) or `a_1`. Defaults to `False`.

        Returns:
            Quiver: Orthosymplectic `a_n` quiver (`graph_type="OS"`).

        Raises:
            ValueError: If `n >= 6` is even (no pure-OS Coulomb realization
                without even-flux lattice projection).
        """
        n_val = _require_int_at_least(n, "n", 1)
        if n_val == 1:
            return OrthosymplecticSliceQuivers.kleinian_a(1, framed=framed)
        if n_val == 2:
            return Quiver(
                [QuiverNode(N=2, algebra="SO"), QuiverNode(N=2, algebra="USp")],
                [(0, 1, (1, 1, 4))],
                graph_type="OS",
            )
        if n_val == 4:
            return Quiver(
                [
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(N=2, algebra="USp"),
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(N=1, algebra="U"),
                ],
                [
                    (0, 1, 1),
                    (1, 2, 1),
                    (1, 3, 1),
                    (3, 3, (1, 2, "fundamental", False)),
                ],
                graph_type="OS",
                hs_kwargs={"half_integer": True},
            )
        if n_val % 2 == 1:
            m_half = (n_val + 1) // 2
            nodes: list[QuiverNode] = []
            for _idx in range(m_half - 1):
                nodes.append(QuiverNode(N=3, algebra="SO"))
                nodes.append(QuiverNode(N=2, algebra="USp"))
            nodes.append(QuiverNode(N=2, algebra="SO"))
            chain_len = len(nodes)
            nodes.append(QuiverNode(N=1, algebra="SO", is_flavor=framed))
            edges: list[tuple[int, int, int | tuple[int, int, int]]] = [
                (0, 1, (1, 2, 1))
            ]
            for idx in range(1, chain_len - 1):
                edges.append((idx, idx + 1, 1))
            edges.append((chain_len - 2, chain_len, 1))
            return Quiver(nodes, edges, graph_type="OS")
        raise ValueError(
            f"Even-rank orthosymplectic Coulomb-branch a_n is only available "
            f"for n in (2, 4), got n={n_val}."
        )

    @staticmethod
    def get_cn(
        n: int,
        *,
        framed: bool = False,
        subtraction_chain: bool = False,
    ) -> Quiver:
        """Construct an orthosymplectic `c_n` slice or subtraction template.

        - When `subtraction_chain=True`: builds the `(2n - 1)`-node unframed
          pure-OS gauge-difference chain `USp(2) - SO(1) - ... - USp(2)`
          (`dim_cb == n`) for `QuiverSubtraction`.
        - When `framed=True`: builds the electric `1711.02378` / `2412.15202`
          framed slice `SO(2) -1- [USp(2n)]` (for `n == 1`, `SO(2)-[USp(4)]` so
          `dim_cb == 1` and `coulomb_hs == HS(c_1)`).
        - When `framed=False` and `subtraction_chain=False`: builds exact
          unframed `Good` Coulomb-branch OS quivers for `n == 1` (`c_1 = A_1`),
          `n == 2` (`SO(2) -(2,3)- USp(2)`, `coulomb_hs == 1 + 10*t + 35*t^2`),
          and `n == 3` (`SO(2) =2=> USp(2) =2=> SO(2)`, `coulomb_hs == 1 +
          21*t + 126*t^2`), falling back to the unframed `(2n - 1)`-node pure-OS
          chain for `n >= 4`.

        Args:
            n (int): Cartan rank of `C_n` (`n >= 1`).
            framed (bool, optional): Whether to return the framed
                `SO(2)-[USp(2n)]` slice. Defaults to `False`.
            subtraction_chain (bool, optional): If `True`, always return the
                simply-laced unframed `(2n - 1)`-node pure-OS subtraction chain.
                Defaults to `False`.

        Returns:
            Quiver: Orthosymplectic `c_n` quiver (`graph_type="OS"`).
        """
        n_val = _require_int_at_least(n, "n", 1)
        if subtraction_chain:
            nodes_sub: list[QuiverNode] = []
            for idx in range(n_val):
                nodes_sub.append(QuiverNode(N=2, algebra="USp"))
                if idx < n_val - 1:
                    nodes_sub.append(QuiverNode(N=1, algebra="SO"))
            edges_sub = [(i, i + 1, 1) for i in range(len(nodes_sub) - 1)]
            return Quiver(nodes_sub, edges_sub, graph_type="OS")
        if framed:
            usp_n = 4 if n_val == 1 else 2 * n_val
            return Quiver(
                [
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(N=usp_n, algebra="USp", is_flavor=True),
                ],
                [(0, 1, 1)],
                graph_type="OS",
            )
        if n_val == 1:
            return OrthosymplecticSliceQuivers.kleinian_a(1, framed=False)
        if n_val == 2:
            return Quiver(
                [QuiverNode(N=2, algebra="SO"), QuiverNode(N=2, algebra="USp")],
                [(0, 1, (1, 2, 3))],
                graph_type="OS",
            )
        if n_val == 3:
            return Quiver(
                [
                    QuiverNode(N=2, algebra="SO"),
                    QuiverNode(N=2, algebra="USp"),
                    QuiverNode(N=2, algebra="SO"),
                ],
                [(0, 1, (1, 2, 1)), (1, 2, (1, 2, 1))],
                graph_type="OS",
            )
        return OrthosymplecticSliceQuivers.get_cn(
            n_val, subtraction_chain=True
        )

    @staticmethod
    def get_bn(
        n: int,
        *,
        framed: bool = False,
        subtraction_chain: bool = False,
    ) -> Quiver:
        """Construct an orthosymplectic `b_n` slice or subtraction template.

        - For `n == 2` (`b_2 ~= c_2`) and `not framed` and `not
          subtraction_chain`: returns the exact `Good` unframed 2-node
          `SO(2) -(2,3)- USp(2)` quiver (`dim_cb == 2`, `1 + 10*t + 35*t^2`).
        - When `framed=True`: returns the framed `USp(2) -1- [SO(2n + 1)]`
          slice (`dim_hb == 2n - 2`, `higgs_hs == 1 + n*(2n + 1)*t`, `status ==
          'Good'`).
        - For `n >= 3` with `framed=False` (or `subtraction_chain=True`):
          returns the `(2n - 2)`-node unframed pure-OS gauge-difference chain
          `SO(2) - USp(2) - ... - SO(2) - USp(2)` (`dim_cb == 2n - 2`), which
          matches `T[USp(2m)]` chains directly in `QuiverSubtraction`.

        Args:
            n (int): Cartan rank of `B_n` (`n >= 2`).
            framed (bool, optional): Whether to return the framed
                `USp(2)-[SO(2n+1)]` slice. Defaults to `False`.
            subtraction_chain (bool, optional): If `True`, always return the
                `(2n - 2)`-node unframed pure-OS subtraction chain. Defaults to
                `False`.

        Returns:
            Quiver: Orthosymplectic `b_n` quiver (`graph_type="OS"`).
        """
        n_val = _require_int_at_least(n, "n", 2)
        if framed:
            return Quiver(
                [
                    QuiverNode(N=2, algebra="USp"),
                    QuiverNode(N=2 * n_val + 1, algebra="SO", is_flavor=True),
                ],
                [(0, 1, 1)],
                graph_type="OS",
            )
        if n_val == 2 and not subtraction_chain:
            return OrthosymplecticSliceQuivers.get_cn(2, framed=False)
        nodes: list[QuiverNode] = []
        for _ in range(n_val - 1):
            nodes.append(QuiverNode(N=2, algebra="SO"))
            nodes.append(QuiverNode(N=2, algebra="USp"))
        edges = [(i, i + 1, 1) for i in range(len(nodes) - 1)]
        return Quiver(nodes, edges, graph_type="OS")

    @staticmethod
    def get_dn_subtraction(n: int) -> Quiver:
        """Construct the `(2n - 3)`-node pure-OS subtraction chain for `d_n`.

        Builds `SO(2) - USp(2) - ... - USp(2) - SO(2)` (`n - 1` nodes of
        `SO(2)` alternating with `n - 2` nodes of `USp(2)`, `dim_cb == 2n - 3`)
        for direct Kraft--Procesi `QuiverSubtraction` on `T[SO(2m)]` chains.

        Args:
            n (int): Cartan rank of `D_n` (`n >= 4`).

        Returns:
            Quiver: Unframed pure-OS `(2n - 3)`-node chain (`graph_type="OS"`).
        """
        n_val = _require_int_at_least(n, "n", 4)
        nodes: list[QuiverNode] = []
        for idx in range(n_val - 1):
            nodes.append(QuiverNode(N=2, algebra="SO"))
            if idx < n_val - 2:
                nodes.append(QuiverNode(N=2, algebra="USp"))
        edges = [(i, i + 1, 1) for i in range(len(nodes) - 1)]
        return Quiver(nodes, edges, graph_type="OS")

    @staticmethod
    def get_e6() -> Quiver:
        """Construct the unframed orthosymplectic `e_6` quiver (`2107.00754`).

        Builds `SO(2)-USp(2)-SO(4)-USp(4)[U(1)]-SO(4)-USp(2)-SO(2)` with
        `half_integer=True` (`dim_cb == 11`, `status == 'Good'`, `t^1 == 78`).

        Returns:
            Quiver: Unframed orthosymplectic `e_6` quiver.
        """
        nodes = [
            QuiverNode(N=2, algebra="SO"),
            QuiverNode(N=2, algebra="USp"),
            QuiverNode(N=4, algebra="SO"),
            QuiverNode(N=4, algebra="USp"),
            QuiverNode(N=4, algebra="SO"),
            QuiverNode(N=2, algebra="USp"),
            QuiverNode(N=2, algebra="SO"),
            QuiverNode(N=1, algebra="U"),
        ]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (3, 7, 1),
        ]
        return Quiver(
            nodes,
            edges,
            graph_type="OS",
            hs_kwargs={"half_integer": True},
        )

    @staticmethod
    def get_e7(*, folded: bool = True) -> Quiver:
        """Construct the unframed orthosymplectic `e_7` quiver (`2107.00754`).

        When `folded=True` (default), builds the 8-node pure `SO`/`USp` folded
        quiver `USp(2) - SO(8) =2=> USp(6) - SO(6) - USp(4) - SO(4) - USp(2) -
        SO(2)` (`2107.00754` Table 2). When `folded=False`, builds the 11-node
        simply-laced `SO`/`USp` + `U(1)` star. Both have `dim_cb == 17`,
        `status == 'Good'`, and `t^1 == 133`.

        Args:
            folded (bool, optional): If `True`, return the pure-OS folded
                8-node realization. Defaults to `True`.

        Returns:
            Quiver: Unframed orthosymplectic `e_7` quiver.
        """
        if folded:
            nodes_f = [
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=8, algebra="SO"),
                QuiverNode(N=6, algebra="USp"),
                QuiverNode(N=6, algebra="SO"),
                QuiverNode(N=4, algebra="USp"),
                QuiverNode(N=4, algebra="SO"),
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=2, algebra="SO"),
            ]
            edges_f: list[tuple[int, int, int | tuple[int, int, int]]] = [
                (0, 1, 1),
                (1, 2, (1, 2, 1)),
                (2, 3, 1),
                (3, 4, 1),
                (4, 5, 1),
                (5, 6, 1),
                (6, 7, 1),
            ]
            return Quiver(
                nodes_f,
                edges_f,
                graph_type="OS",
                hs_kwargs={"half_integer": True},
            )
        nodes_sl = [
            QuiverNode(N=2, algebra="SO"),
            QuiverNode(N=2, algebra="USp"),
            QuiverNode(N=4, algebra="SO"),
            QuiverNode(N=4, algebra="USp"),
            QuiverNode(N=6, algebra="SO"),
            QuiverNode(N=4, algebra="USp"),
            QuiverNode(N=4, algebra="SO"),
            QuiverNode(N=2, algebra="USp"),
            QuiverNode(N=2, algebra="SO"),
            QuiverNode(N=2, algebra="USp"),
            QuiverNode(N=1, algebra="U"),
        ]
        edges_sl = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (7, 8, 1),
            (4, 9, 1),
            (9, 10, 1),
        ]
        return Quiver(
            nodes_sl,
            edges_sl,
            graph_type="OS",
            hs_kwargs={"half_integer": True},
        )

    @staticmethod
    def get_e8() -> Quiver:
        """Construct the unframed pure-OS `e_8` quiver (`2107.00754` Table 2).

        Builds the 14-node balanced `SO(even)`/`USp(even)` star around central
        `SO(8)` with `half_integer=True` (`dim_cb == 29`, `status == 'Good'`,
        `t^1 == 248`).

        Returns:
            Quiver: Unframed pure-OS `e_8` quiver.
        """
        specs = [
            ("SO", 2),
            ("USp", 2),
            ("SO", 4),
            ("USp", 4),
            ("SO", 6),
            ("USp", 6),
            ("SO", 8),
            ("USp", 6),
            ("SO", 6),
            ("USp", 4),
            ("SO", 4),
            ("USp", 2),
            ("SO", 2),
            ("USp", 2),
        ]
        nodes = [QuiverNode(N=n_v, algebra=alg) for alg, n_v in specs]
        edges = [(i, i + 1, 1) for i in range(12)] + [(6, 13, 1)]
        return Quiver(
            nodes,
            edges,
            graph_type="OS",
            hs_kwargs={"half_integer": True},
        )

    @staticmethod
    def get_electric_dn(n: int) -> Quiver:
        """Construct the framed electric `USp(2) -1- [SO(2n)]` quiver.

        Has Higgs branch `d_n` (`dim_hb == 2n - 3`, `higgs_hs` `t^1 ==
        n * (2n - 1)`) and Coulomb branch `D_{n-1}` (`dim_cb == 1`, `status ==
        'Good'`).

        Args:
            n (int): Orthogonal half-dimension (`n >= 3`).

        Returns:
            Quiver: Framed two-node `USp(2)-[SO(2n)]` quiver.
        """
        n_val = _require_int_at_least(n, "n", 3)
        return Quiver(
            [
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=2 * n_val, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1)],
            graph_type="OS",
        )

    @staticmethod
    def get_electric_cn(n: int, *, o1_gauge: bool = False) -> Quiver:
        """Construct the framed electric `SO(2)-[USp(2n)]` or `O+(1)-[USp(2n)]`.

        When `o1_gauge=True`, builds `O+(1) -1- [USp(2n)]` (`1711.02378` Table
        4, Higgs branch `c_n` of `dim_hb == n`). When `o1_gauge=False`, builds
        `SO(2) -1- [USp(2n)]` (`dim_cb == 1`, `status == 'Good'` for `n >= 1`).

        Args:
            n (int): Symplectic rank (`n >= 1`).
            o1_gauge (bool, optional): Use discrete `O+(1)` gauge node instead
                of `SO(2)`. Defaults to `False`.

        Returns:
            Quiver: Framed two-node orthosymplectic quiver.
        """
        n_val = _require_int_at_least(n, "n", 1)
        g_node = (
            QuiverNode(N=1, algebra="O+")
            if o1_gauge
            else QuiverNode(N=2, algebra="SO")
        )
        return Quiver(
            [g_node, QuiverNode(N=2 * n_val, algebra="USp", is_flavor=True)],
            [(0, 1, 1)],
            graph_type="OS",
        )

    @staticmethod
    def get_electric_bn(n: int) -> Quiver:
        """Construct the framed electric `USp(2) -1- [SO(2n + 1)]` quiver.

        Has Higgs branch `b_n` (`dim_hb == 2n - 2`, `higgs_hs` `t^1 ==
        n * (2n + 1)`) and `dim_cb == 1` (`status == 'Good'` for `n >= 3`).

        Args:
            n (int): Orthogonal rank (`n >= 2`).

        Returns:
            Quiver: Framed two-node `USp(2)-[SO(2n+1)]` quiver.
        """
        n_val = _require_int_at_least(n, "n", 2)
        return Quiver(
            [
                QuiverNode(N=2, algebra="USp"),
                QuiverNode(N=2 * n_val + 1, algebra="SO", is_flavor=True),
            ],
            [(0, 1, 1)],
            graph_type="OS",
        )

    @classmethod
    def get(
        cls,
        name: str | tuple[str, int],
        n: int | None = None,
        *,
        framed: bool = False,
        subtraction_chain: bool = False,
        k: int = 1,
    ) -> Quiver:
        """Construct an orthosymplectic slice quiver by name.

        Disambiguates uppercase Kleinian `"A{m}"` and `"D{m}"` (`dim_cb == 1`)
        from lowercase minimal nilpotent orbits `"a{n}"`, `"b{n}"`, `"c{n}"`,
        `"d{n}"`, `"e6"`, `"e7"`, `"e8"` (or `"D4^(1)"`, `"d4_framed"`,
        `"d4_electric"`, `"c2_electric"`, `"b3_electric"`, `"O1_c2"`).

        Args:
            name (str | tuple[str, int]): Slice identifier or `(family, rank)`
                tuple.
            n (int | None, optional): Rank parameter when `name` is a family
                prefix (`"A"`, `"D"`, `"a"`, `"b"`, `"c"`, `"d"`). Defaults to
                `None`.
            framed (bool, optional): Whether to build the framed realization.
                Defaults to `False`.
            subtraction_chain (bool, optional): If `True`, build pure-OS
                unframed linear subtraction chains for `b_n`, `c_n`, `d_n`.
                Defaults to `False`.
            k (int, optional): Positive integer node-rank multiplier (`k >= 1`).
                Defaults to `1`.

        Returns:
            Quiver: Orthosymplectic slice `Quiver` (`graph_type="OS"`).

        Raises:
            ValueError: If `name` or `n` is unrecognized or invalid.
        """
        eff_k = _validate_positive_k(k)
        if isinstance(name, tuple):
            if n is not None or len(name) != 2:
                raise ValueError(
                    f"Invalid OS slice tuple specification {name!r} (n={n!r})."
                )
            name, n = name[0], name[1]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid OS slice name: {name!r}.")

        raw = name.strip()
        eff_framed = bool(framed)
        eff_sub = bool(subtraction_chain)

        for suf in ("_OS", "_os"):
            if raw.endswith(suf):
                raw = raw[: -len(suf)].strip()
        if raw.lower().endswith("_framed"):
            raw = raw[:-7].strip()
            eff_framed = True
        elif raw.lower().endswith("_unframed"):
            raw = raw[:-9].strip()
            eff_framed = False
        elif raw.lower().endswith("_sub") or raw.lower().endswith("_chain"):
            raw = re.sub(r"_(?:sub|chain)$", "", raw, flags=re.IGNORECASE)
            eff_sub = True

        low = raw.lower().replace(" ", "")

        if n is not None:
            q_p = cls._get_parametric(
                raw, n, framed=eff_framed, subtraction_chain=eff_sub
            )
            return _scale_quiver_ranks(q_p, eff_k)

        # Electric / Higgs-branch framed shortcuts
        m_el = re.match(r"^([bcd])_?(\d+)_?(?:electric|higgs)$", low)
        if m_el:
            fam_e, rk_e = m_el.group(1), int(m_el.group(2))
            if fam_e == "c":
                return _scale_quiver_ranks(cls.get_electric_cn(rk_e), eff_k)
            if fam_e == "d":
                return _scale_quiver_ranks(cls.get_electric_dn(rk_e), eff_k)
            return _scale_quiver_ranks(cls.get_electric_bn(rk_e), eff_k)

        m_o1 = re.match(r"^o\+?1_?c_?(\d+)$", low)
        if m_o1:
            return _scale_quiver_ranks(
                cls.get_electric_cn(int(m_o1.group(1)), o1_gauge=True), eff_k
            )

        # Case-sensitive Kleinian A_m and D_m (no ^(1) suffix)
        if not raw.endswith("^(1)"):
            m_ka = re.match(r"^A_?\{?(\d+)\}?$", raw)
            if m_ka:
                return _scale_quiver_ranks(
                    cls.kleinian_a(int(m_ka.group(1)), framed=eff_framed),
                    eff_k,
                )
            m_kd = re.match(r"^D_?\{?(\d+)\}?$", raw)
            if m_kd:
                return _scale_quiver_ranks(
                    cls.kleinian_d(int(m_kd.group(1)), framed=eff_framed),
                    eff_k,
                )

        clean_low = low.replace("^(1)", "")
        if clean_low in ("e6", "e_6"):
            return _scale_quiver_ranks(cls.get_e6(), eff_k)
        if clean_low in ("e7", "e_7"):
            return _scale_quiver_ranks(cls.get_e7(folded=True), eff_k)
        if clean_low in ("e7_sl", "e_7_sl", "e7_star"):
            return _scale_quiver_ranks(cls.get_e7(folded=False), eff_k)
        if clean_low in ("e8", "e_8"):
            return _scale_quiver_ranks(cls.get_e8(), eff_k)

        m_orb = re.match(r"^([abcd])_?\{?(\d+)\}?$", clean_low)
        if m_orb:
            fam_o, rk_o = m_orb.group(1), int(m_orb.group(2))
            q_o = cls._get_parametric(
                fam_o, rk_o, framed=eff_framed, subtraction_chain=eff_sub
            )
            return _scale_quiver_ranks(q_o, eff_k)

        raise ValueError(
            f"Unsupported orthosymplectic slice specification: {name!r}."
        )

    @classmethod
    def _get_parametric(
        cls,
        fam: str,
        n: int,
        *,
        framed: bool,
        subtraction_chain: bool,
    ) -> Quiver:
        """Dispatch `OrthosymplecticSliceQuivers.get` on `(fam, n)`.

        Args:
            fam (str): Family letter (`"A"`, `"D"`, `"a"`, `"b"`, `"c"`, `"d"`).
            n (int): Rank parameter.
            framed (bool): Framed flag.
            subtraction_chain (bool): Pure-OS linear subtraction chain flag.

        Returns:
            Quiver: Unscaled orthosymplectic slice quiver.

        Raises:
            ValueError: If `fam` is unrecognized.
        """
        s = fam.strip().rstrip("_")
        if s == "A":
            return cls.kleinian_a(n, framed=framed)
        if s == "D":
            return cls.kleinian_d(n, framed=framed)
        low = s.lower()
        if low == "a":
            return cls.get_an(n, framed=framed)
        if low == "b":
            if n == 1:
                return cls.kleinian_a(1, framed=framed)
            return cls.get_bn(
                n, framed=framed, subtraction_chain=subtraction_chain
            )
        if low == "c":
            return cls.get_cn(
                n, framed=framed, subtraction_chain=subtraction_chain
            )
        if low == "d":
            if subtraction_chain:
                return cls.get_dn_subtraction(n)
            return cls.get_dn(n, framed=framed)
        raise ValueError(
            f"Unrecognized orthosymplectic slice family {fam!r} (n={n})."
        )

    @staticmethod
    def _matches_filter(
        cand_name: str, algebra: str | list[str] | None
    ) -> bool:
        """Check whether an OS template label matches an `algebra` filter.

        Args:
            cand_name (str): Candidate OS template label.
            algebra (str | list[str] | None): Optional filter specification.

        Returns:
            bool: `True` if `cand_name` matches `algebra`.
        """
        if algebra is None:
            return True
        tokens = [algebra] if isinstance(algebra, str) else list(algebra)
        base_cand = re.sub(
            r"_(?:framed|unframed|sub|electric)$", "", cand_name
        )
        base_norm = base_cand.replace("_", "")
        for tok in tokens:
            t_s = tok.strip()
            for suf in ("_OS", "_os"):
                if t_s.endswith(suf):
                    t_s = t_s[: -len(suf)].strip()
            if t_s == cand_name or t_s.lower() == cand_name.lower():
                return True
            t_norm = t_s.replace("_", "").replace("^(1)", "")
            if t_s in ("A", "D"):
                if re.match(rf"^{t_s}\d+$", base_norm):
                    return True
                continue
            if t_s in ("a", "b", "c", "d", "e"):
                if re.match(rf"^{t_s}\d+$", base_norm):
                    return True
                continue
            if t_norm == base_norm or t_norm.lower() == base_norm.lower():
                return True
        return False

    @classmethod
    def get_templates(
        cls,
        rank_limit: int = 8,
        algebra: str | list[str] | None = None,
        *,
        k: int = 1,
        framed: bool | str = "both",
        subtraction_chains: bool = False,
    ) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs for orthosymplectic elementary slices.

        Args:
            rank_limit (int, optional): Maximum Cartan rank bound. Defaults to
                `8`.
            algebra (str | list[str] | None, optional): Optional slice or
                family filter. Defaults to `None`.
            k (int, optional): Positive integer node-rank scaling multiplier.
                Defaults to `1`.
            framed (bool | str, optional): `False` (`"unframed"`), `True`
                (`"framed"`), or `"both"`. Defaults to `"both"`.
            subtraction_chains (bool, optional): If `True`, appends pure-OS
                unframed linear gauge-difference chains (`d_n_sub`, `b_n_sub`,
                `c_n_sub`) for `QuiverSubtraction`. Defaults to `False`.

        Yields:
            tuple[str, Quiver]: Canonical OS slice label and `Quiver`.
        """
        eff_k = _validate_positive_k(k)
        rk_lim = _require_int_at_least(rank_limit, "rank_limit", 1)
        f_mode = _normalize_framed_mode(framed)
        inc_unf = f_mode in ("unframed", "both")
        inc_fr = f_mode in ("framed", "both")

        def _emit(lbl: str, q_raw: Quiver) -> tuple[str, Quiver] | None:
            """Filter and scale a candidate OS `(lbl, q_raw)` pair.

            Args:
                lbl (str): Template name.
                q_raw (Quiver): Unscaled OS slice quiver.

            Returns:
                tuple[str, Quiver] | None: Scaled pair if permitted, else
                `None`.
            """
            if not cls._matches_filter(lbl, algebra):
                return None
            return lbl, _scale_quiver_ranks(q_raw, eff_k)

        if inc_unf:
            # 1. Unframed Kleinian A_{2m-1} and D_m
            for m_odd in range(1, rk_lim + 1, 2):
                pair = _emit(
                    f"A{m_odd}", cls.kleinian_a(m_odd, framed=False)
                )
                if pair is not None:
                    yield pair
            for m_d in range(3, rk_lim + 1):
                pair = _emit(f"D{m_d}", cls.kleinian_d(m_d, framed=False))
                if pair is not None:
                    yield pair

            # 2. Unframed minimal nilpotent orbits (all status == 'Good')
            for r in range(2, rk_lim + 1):
                if r % 2 == 1 or r in (2, 4):
                    pair = _emit(f"a{r}", cls.get_an(r, framed=False))
                    if pair is not None:
                        yield pair
            for r in range(4, rk_lim + 1):
                pair = _emit(f"d{r}", cls.get_dn(r, framed=False))
                if pair is not None:
                    yield pair
            for r in (2, 3):
                if r <= rk_lim:
                    pair = _emit(f"c{r}", cls.get_cn(r, framed=False))
                    if pair is not None:
                        yield pair
            if rk_lim >= 2:
                pair = _emit("b2", cls.get_bn(2, framed=False))
                if pair is not None:
                    yield pair
            if rk_lim >= 6:
                pair = _emit("e6", cls.get_e6())
                if pair is not None:
                    yield pair
            if rk_lim >= 7:
                pair = _emit("e7", cls.get_e7(folded=True))
                if pair is not None:
                    yield pair
            if rk_lim >= 8:
                pair = _emit("e8", cls.get_e8())
                if pair is not None:
                    yield pair

        if inc_fr:
            suf = "_framed" if inc_unf else ""
            # 1. Framed Kleinian A_1..A_n and D_3..D_n
            for m_a in range(1, rk_lim + 1):
                pair = _emit(
                    f"A{m_a}{suf}", cls.kleinian_a(m_a, framed=True)
                )
                if pair is not None:
                    yield pair
            for m_d in range(3, rk_lim + 1):
                pair = _emit(
                    f"D{m_d}{suf}", cls.kleinian_d(m_d, framed=True)
                )
                if pair is not None:
                    yield pair

            # 2. Framed Coulomb-branch d_n (n >= 4) and odd a_{2m-1} (n >= 3)
            for r in range(3, rk_lim + 1, 2):
                pair = _emit(f"a{r}{suf}", cls.get_an(r, framed=True))
                if pair is not None:
                    yield pair
            for r in range(4, rk_lim + 1):
                pair = _emit(f"d{r}{suf}", cls.get_dn(r, framed=True))
                if pair is not None:
                    yield pair

            # 3. Framed electric / Higgs-branch OS slices
            for r in range(1, rk_lim + 1):
                pair = _emit(f"c{r}_electric", cls.get_electric_cn(r))
                if pair is not None:
                    yield pair
            for r in range(2, rk_lim + 1):
                pair = _emit(f"b{r}_electric", cls.get_electric_bn(r))
                if pair is not None:
                    yield pair
            for r in range(3, rk_lim + 1):
                pair = _emit(f"d{r}_electric", cls.get_electric_dn(r))
                if pair is not None:
                    yield pair

        if subtraction_chains:
            for r in range(4, rk_lim + 1):
                pair = _emit(f"d{r}_sub", cls.get_dn_subtraction(r))
                if pair is not None:
                    yield pair
            for r in range(2, rk_lim + 1):
                pair = _emit(
                    f"b{r}_sub",
                    cls.get_bn(r, framed=False, subtraction_chain=True),
                )
                if pair is not None:
                    yield pair
            for r in range(1, rk_lim + 1):
                pair = _emit(
                    f"c{r}_sub",
                    cls.get_cn(r, framed=False, subtraction_chain=True),
                )
                if pair is not None:
                    yield pair

    def _iter_named(self) -> Generator[tuple[str, Quiver]]:
        """Yield `(name, quiver)` pairs matching all configured filters.

        Yields:
            tuple[str, Quiver]: Canonical OS slice label and `Quiver`.
        """
        seen_hashes: set[str] | None = set() if self.unique else None
        need_hb = self.min_hb is not None or self.max_hb is not None
        need_cb = self.min_cb is not None or self.max_cb is not None
        for name, q in self.get_templates(
            rank_limit=self.rank_limit,
            algebra=self.algebra,
            k=self.k,
            framed=self.framed_mode,
            subtraction_chains=self.subtraction_chains,
        ):
            if need_hb:
                hb = _dim_hb(q, warn=False)
                if hb is None:
                    continue
                if self.min_hb is not None and hb < self.min_hb:
                    continue
                if self.max_hb is not None and hb > self.max_hb:
                    continue
            if need_cb:
                cb = int(q.dim_cb)
                if self.min_cb is not None and cb < self.min_cb:
                    continue
                if self.max_cb is not None and cb > self.max_cb:
                    continue
            if seen_hashes is not None:
                h = q.get_wl_hash(include_rebalancing=True)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
            yield name, q

    def __iter__(self) -> Generator[Quiver]:
        """Yield orthosymplectic slice quivers matching all configured filters.

        Yields:
            Quiver: Orthosymplectic slice `Quiver`.
        """
        for _, q in self._iter_named():
            yield q

    def items(self) -> list[tuple[str, Quiver]]:
        """Materialize `(name, quiver)` pairs matching all configured filters.

        Returns:
            list[tuple[str, Quiver]]: Ordered list of `(slice_name, quiver)`
            pairs.
        """
        return list(self._iter_named())

    @property
    def names(self) -> list[str]:
        """Return template names of all matching orthosymplectic slices.

        Returns:
            list[str]: Ordered list of OS slice names.
        """
        return [name for name, _ in self._iter_named()]

    def count(self) -> int:
        """Count the total number of matching orthosymplectic slice quivers.

        Returns:
            int: Number of matching OS slice quivers.
        """
        return sum(1 for _ in self)

    def to_list(self) -> list[Quiver]:
        """Materialize matching orthosymplectic slice quivers into a list.

        Returns:
            list[Quiver]: List of matching `Quiver` instances.
        """
        return list(self)

    def __len__(self) -> int:
        """Return the number of matching orthosymplectic slice quivers.

        Returns:
            int: Number of matching OS slice quivers.
        """
        return self.count()

    def __getitem__(self, index: int | slice | str) -> Quiver | list[Quiver]:
        """Index, slice, or look up by slice name in the OS slice catalog.

        Args:
            index (int | slice | str): Integer position, slice object, or OS
                slice identifier (e.g. `"d4"`, `"e8"`, `"A3"`, `"D4_framed"`).

        Returns:
            Quiver | list[Quiver]: Matched `Quiver` or list of `Quiver`s.

        Raises:
            KeyError: If a string key does not match any quiver in the catalog.
        """
        if isinstance(index, str):
            entries = self.items()
            by_name = dict(entries)
            key = index.strip()
            if key in by_name:
                return by_name[key]
            for f_flag in (
                (False, True)
                if self.framed_mode == "both"
                else (self.framed_mode == "framed",)
            ):
                try:
                    target_h_os: str | None = self.get(
                        key, framed=f_flag, k=self.k
                    ).get_wl_hash(include_rebalancing=True)
                except ValueError:
                    # Some slices (e.g. even A_{2k}) exist only for one
                    # framing mode; skip unsupported framing combinations.
                    target_h_os = None
                if target_h_os is not None:
                    for _, q in entries:
                        if (
                            q.get_wl_hash(include_rebalancing=True)
                            == target_h_os
                        ):
                            return q
            raise KeyError(
                f"Slice {index!r} not found in filtered "
                "OrthosymplecticSliceQuivers catalog."
            )
        return self.to_list()[index]

    def summary(self, max_rows: int | None = None) -> str:
        """Return a tabular plain-text summary of matching OS slice quivers.

        Args:
            max_rows (int | None, optional): Maximum rows displayed before
                truncation (`None` displays all rows). Defaults to `None`.

        Returns:
            str: Formatted ASCII table of catalog entries.
        """
        return _format_catalog_summary(repr(self), self.items(), max_rows)

    def save(
        self, path: str | Path, format: str | None = None, **kwargs: Any
    ) -> Path:
        """Save the materialized OS slice catalog to disk as a `QuiverDatabase`.

        Args:
            path (str | Path): Destination filesystem path (`.mqdb`, `.json`,
                `.csv`, or `.pkl`).
            format (str | None, optional): Explicit serialization format
                override. Defaults to `None`.
            **kwargs (Any): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from ..io import QuiverDatabase, QuiverRecord
        from ..io import save as _save_mqtools

        records = [
            QuiverRecord(id=nm, label=nm, quiver=q, category="os_slice")
            for nm, q in self.items()
        ]
        db = QuiverDatabase(
            records,
            metadata={
                "catalog_type": "OrthosymplecticSliceQuivers",
                "rank_limit": self.rank_limit,
                "algebra": self.algebra,
                "unique": self.unique,
                "k": self.k,
                "framed": self.framed,
                "subtraction_chains": self.subtraction_chains,
            },
        )
        return _save_mqtools(db, path, format=format, **kwargs)

    def _repr_html_(self) -> str:
        """Return an HTML table summary for Jupyter notebook display.

        Returns:
            str: HTML table string.
        """
        return _format_catalog_html(repr(self), self.items())

    def __repr__(self) -> str:
        """Return a concise summary string of the catalog configuration.

        Returns:
            str: String representation of `OrthosymplecticSliceQuivers`.
        """
        fr_str = (
            ""
            if self.framed_mode == "both"
            else f", framed={self.framed!r}"
        )
        sub_str = (
            ", subtraction_chains=True" if self.subtraction_chains else ""
        )
        k_str = f", k={self.k}" if self.k != 1 else ""
        return (
            f"OrthosymplecticSliceQuivers(rank_limit={self.rank_limit}, "
            f"algebra={self.algebra!r}, unique={self.unique}"
            f"{fr_str}{sub_str}{k_str})"
        )


_FIXED_SLICE_HASH_CACHE: dict[str, str] | None = None


def _get_fixed_slice_hash_map() -> dict[str, str]:
    """Build and cache `{wl_hash: canonical_name}` for fixed low-rank slices.

    Returns:
        dict[str, str]: Mapping from rebalancing-stripped WL hash to canonical
        elementary slice label.
    """
    global _FIXED_SLICE_HASH_CACHE
    if _FIXED_SLICE_HASH_CACHE is not None:
        return _FIXED_SLICE_HASH_CACHE

    cache: dict[str, str] = {}

    def _reg(lbl: str, q_obj: Quiver) -> None:
        """Insert `q_obj`'s rebalancing-stripped WL hash if not yet bound.

        Args:
            lbl (str): Canonical slice name.
            q_obj (Quiver): Template quiver.
        """
        h_val = _strip_rebalancing_copy(q_obj).get_wl_hash(
            include_rebalancing=False
        )
        if h_val not in cache:
            cache[h_val] = lbl

    # Exceptional & low-rank unitary / twisted affine slices
    _reg("e6", AffineDynkinQuivers.get_e6())
    _reg("e7", AffineDynkinQuivers.get_e7())
    _reg("e8", AffineDynkinQuivers.get_e8())
    _reg("f4", AffineDynkinQuivers.get_f4())
    _reg("g2", AffineDynkinQuivers.get_g2())
    _reg("ag2", ElementarySliceQuivers.ag2())
    _reg("cg2", ElementarySliceQuivers.cg2())
    _reg("af4", ElementarySliceQuivers.af4())
    _reg("cf4", ElementarySliceQuivers.cf4())
    _reg("ae6", ElementarySliceQuivers.ae6())
    _reg("gc_1", ElementarySliceQuivers.gc_n(1))

    # Exceptional & fixed orthosymplectic slices
    _reg("e8", OrthosymplecticSliceQuivers.get_e8())
    _reg("e7", OrthosymplecticSliceQuivers.get_e7(folded=True))
    _reg("e7", OrthosymplecticSliceQuivers.get_e7(folded=False))
    _reg("e6", OrthosymplecticSliceQuivers.get_e6())
    _reg("a2", OrthosymplecticSliceQuivers.get_an(2, framed=False))
    _reg("a4", OrthosymplecticSliceQuivers.get_an(4, framed=False))
    _reg("c2", OrthosymplecticSliceQuivers.get_cn(2, framed=False))
    _reg("c3", OrthosymplecticSliceQuivers.get_cn(3, framed=False))
    _reg("d4", OrthosymplecticSliceQuivers.get_dn(4, framed=False))

    _FIXED_SLICE_HASH_CACHE = cache
    return cache


def _edge_single_pq(
    quiver: Quiver, u: int, v: int
) -> tuple[int, int] | None:
    """Extract `(p_u, q_v)` when edge `(u, v)` is a single bifundamental bond.

    Returns `(p_u, q_v)` when `mult == 1`, or `None` when the edge carries
    multiple channels or `mult != 1`.

    Args:
        quiver (Quiver): Quiver containing edge `(u, v)`.
        u (int): First endpoint node index.
        v (int): Second endpoint node index.

    Returns:
        tuple[int, int] | None: Positive charges `(q_u, q_v)` when `mult == 1`,
        or `None` when `mult != 1` or multi-channel.
    """
    nd_u = quiver.graph.nodes[u]["data"]
    nd_v = quiver.graph.nodes[v]["data"]
    w = quiver.graph.edges[u, v].get("weight", 1)
    chans = _unpack_edge_channels(w, u, v, nd_u.is_flavor, nd_v.is_flavor)
    if len(chans) != 1:
        return None
    mult, q_u, q_v = chans[0]
    if mult != 1 or q_u <= 0 or q_v <= 0:
        return None
    return abs(int(q_u)), abs(int(q_v))


def _edge_unit_multiplicity(quiver: Quiver, u: int, v: int) -> int | None:
    """Return multiplicity `m >= 1` if `(u, v)` is `m` unit-charge bonds.

    Args:
        quiver (Quiver): Quiver containing edge `(u, v)`.
        u (int): First endpoint node index.
        v (int): Second endpoint node index.

    Returns:
        int | None: Integer multiplicity `m >= 1` when `|q_u| == |q_v| == 1`,
        else `None`.
    """
    nd_u = quiver.graph.nodes[u]["data"]
    nd_v = quiver.graph.nodes[v]["data"]
    w = quiver.graph.edges[u, v].get("weight", 1)
    chans = _unpack_edge_channels(w, u, v, nd_u.is_flavor, nd_v.is_flavor)
    if len(chans) != 1:
        return None
    mult, q_u, q_v = chans[0]
    if mult >= 1 and abs(int(q_u)) == 1 and abs(int(q_v)) == 1:
        return int(mult)
    return None


def _identify_connected_unitary_slice(quiver: Quiver) -> str | None:
    """Identify a connected unitary, NSL, or `(p, q)` elementary slice.

    Args:
        quiver (Quiver): Single connected component with `U(N)` nodes only and
            no active multi-node hyperedges.

    Returns:
        str | None: Canonical slice name or `None`.
    """
    g = quiver.graph
    v_ids = sorted(g.nodes())
    n_tot = len(v_ids)
    flav_ids = [u for u in v_ids if g.nodes[u]["data"].is_flavor]
    gauge_ids = [u for u in v_ids if not g.nodes[u]["data"].is_flavor]
    if not gauge_ids:
        return None

    self_loops = [u for u in v_ids if g.has_edge(u, u)]

    # Framed unitary elementary realizations: [k] - U(1) and [1] - U(1)@
    if flav_ids:
        if len(gauge_ids) == 1:
            g0 = gauge_ids[0]
            if g.nodes[g0]["data"].rank != 1:
                return None
            total_f = 0
            for f_u in flav_ids:
                if g.has_edge(f_u, f_u) or g.degree(f_u) != 1:
                    return None
                m_f = _edge_unit_multiplicity(quiver, g0, f_u)
                if m_f is None:
                    return None
                total_f += m_f * g.nodes[f_u]["data"].N
            if self_loops == [g0]:
                w_s = g.edges[g0, g0].get("weight", 1)
                ch_s = _unpack_self_loop_channels(w_s, "U")
                if (
                    len(ch_s) == 1
                    and ch_s[0][0] == 1
                    and ch_s[0][1] == 1
                    and ch_s[0][2] in (None, "adjoint")
                    and total_f == 1
                ):
                    return "m"
                return None
            if not self_loops and total_f >= 2:
                return f"A{total_f - 1}"
        return None

    # Unframed quivers with self-loops: m, Kleinian D_{g+1}, h_{k,l}
    if self_loops:
        if len(self_loops) != 1:
            return None
        u_loop = self_loops[0]
        w_loop = g.edges[u_loop, u_loop].get("weight", 1)
        ch_loop = _unpack_self_loop_channels(w_loop, "U")
        if (
            len(ch_loop) != 1
            or abs(int(ch_loop[0][1])) != 1
            or ch_loop[0][2] not in (None, "adjoint")
            or ch_loop[0][3]
        ):
            return None
        g_mult = int(ch_loop[0][0])
        rk_loop = g.nodes[u_loop]["data"].rank
        if n_tot == 1:
            if rk_loop == 1 and g_mult == 1:
                return "m"
            if rk_loop == 2 and g_mult >= 1:
                return "A1" if g_mult == 1 else f"D{g_mult + 1}"
            return None
        if n_tot == 2 and g_mult == 1:
            u_other = v_ids[0] if v_ids[1] == u_loop else v_ids[1]
            if g.nodes[u_other]["data"].rank != 1:
                return None
            pq = _edge_single_pq(quiver, u_other, u_loop)
            if pq is None:
                return None
            q_other, q_loop = pq
            if rk_loop == 1 and q_other == 1 and q_loop == 1:
                return "m"
            if rk_loop == 1 and q_other >= 2 and q_loop == 1:
                return f"h_{{1,{q_other}}}"
            if rk_loop >= 2 and q_other == 1 and q_loop >= 2:
                return f"h_{{{rk_loop},{q_loop}}}"
        return None

    # Unframed loop-free 2-node quivers: A_{k-1}, Y(d), gc_1
    if n_tot == 2:
        u0, u1 = v_ids[0], v_ids[1]
        r0, r1 = g.nodes[u0]["data"].rank, g.nodes[u1]["data"].rank
        if r0 == 1 and r1 == 1:
            m_uv = _edge_unit_multiplicity(quiver, u0, u1)
            if m_uv is not None and m_uv >= 2:
                return f"A{m_uv - 1}"
            return None
        pq = _edge_single_pq(quiver, u0, u1)
        if pq is None:
            return None
        q0, q1 = pq
        if (r0, r1) == (1, 2) and q0 == 1 and q1 >= 4:
            return f"Y({q1})"
        if (r0, r1) == (2, 1) and q1 == 1 and q0 >= 4:
            return f"Y({q0})"
        if (r0, r1) == (2, 2) and sorted((q0, q1)) == [2, 3]:
            return "gc_1"
        return None

    n_edges = g.number_of_edges()

    # Unframed loop-free cycles (n_edges == n_tot >= 3): a_n, ac_n, ag2, hbar
    if n_edges == n_tot and all(g.degree(u) == 2 for u in v_ids):
        if not all(g.nodes[u]["data"].rank == 1 for u in v_ids):
            return None
        n_dim = n_tot - 1
        nsl_edges: list[tuple[int, int, int, int]] = []
        for u, v in g.edges():
            pq = _edge_single_pq(quiver, u, v)
            if pq is None:
                return None
            if pq != (1, 1):
                nsl_edges.append((u, v, pq[0], pq[1]))
        if not nsl_edges:
            return f"a{n_dim}"
        if len(nsl_edges) == 2:
            (u1, v1, p1, q1), (u2, v2, p2, q2) = nsl_edges
            long1, short1, l1 = (
                (u1, v1, p1) if q1 == 1 and p1 >= 2 else (v1, u1, q1)
            )
            long2, short2, l2 = (
                (u2, v2, p2) if q2 == 1 and p2 >= 2 else (v2, u2, q2)
            )
            if (
                min(p1, q1) == 1
                and min(p2, q2) == 1
                and l1 == l2 >= 2
                and long1 != long2
                and g.has_edge(long1, long2)
                and _edge_single_pq(quiver, long1, long2) == (1, 1)
                and (n_tot == 3 or short1 != short2)
            ):
                if l1 == 2:
                    return f"ac_{n_dim}"
                if n_dim == 2 and l1 == 3:
                    return "ag2"
                return f"hbar_{{{n_dim},{l1}}}"
        return None

    # Remaining connected unitary elementary slices are trees (n_edges == n-1)
    if n_edges != n_tot - 1:
        return None

    # Check fixed-hash exceptional & low-rank templates first
    fixed_map = _get_fixed_slice_hash_map()
    q_clean = _strip_rebalancing_copy(quiver)
    h_clean = q_clean.get_wl_hash(include_rebalancing=False)
    if h_clean in fixed_map:
        return fixed_map[h_clean]

    degs = {u: g.degree(u) for u in v_ids}
    max_deg = max(degs.values())

    # Linear trees (max_deg == 2)
    if max_deg == 2:
        leaves = [u for u in v_ids if degs[u] == 1]
        path = list(nx.shortest_path(g, leaves[0], leaves[1]))
        ranks = [g.nodes[u]["data"].rank for u in path]
        pqs: list[tuple[int, int]] = []
        for idx in range(len(path) - 1):
            pq = _edge_single_pq(quiver, path[idx], path[idx + 1])
            if pq is None:
                return None
            pqs.append(pq)
        return _identify_linear_unitary_tree(ranks, pqs)

    # Forked trees (max_deg in {3, 4})
    if max_deg in (3, 4):
        return _identify_forked_unitary_tree(quiver, v_ids, degs)

    return None


def _identify_linear_unitary_tree(
    ranks: list[int], pqs: list[tuple[int, int]]
) -> str | None:
    """Identify a linear unitary tree from node ranks and `(p, q)` bonds.

    Args:
        ranks (list[int]): Node ranks along the path from one leaf to the
            other.
        pqs (list[tuple[int, int]]): Directed charge pairs `(q_i, q_{i+1})`
            along consecutive edges `(path[i], path[i+1])`.

    Returns:
        str | None: Canonical slice name or `None`.
    """
    n_nodes = len(ranks)
    for rev in (False, True):
        r_seq = list(reversed(ranks)) if rev else ranks
        e_seq = (
            [(q_v, p_u) for p_u, q_v in reversed(pqs)] if rev else list(pqs)
        )

        # 3-node chains: J_{k1,k2}, g2, A3^(2)/D3^(2), cf4, ae6
        if n_nodes == 3:
            if r_seq == [1, 2, 1]:
                (p0, q0), (p1, q1) = e_seq
                if p0 == 1 and q1 == 1 and q0 + p1 >= 4:
                    lo, hi = sorted((q0, p1))
                    if (lo, hi) == (1, 3):
                        return "g2"
                    if (lo, hi) == (2, 2):
                        return "D3^(2)"
                    return f"J_{{{lo},{hi}}}"
            if r_seq == [2, 2, 1] and e_seq == [(2, 1), (2, 1)]:
                return "cf4"
            if r_seq == [1, 2, 3] and e_seq == [(1, 1), (1, 3)]:
                return "ae6"

        # All-U(1) chain: c_n (l == 2), cg2 (n == 2, l == 3), h_chain_{n,l}
        if all(r == 1 for r in r_seq):
            l_left, r_left = e_seq[0]
            l_right, r_right = e_seq[-1]
            if (
                r_left == 1
                and l_right == 1
                and l_left == r_right >= 2
                and all(ep == (1, 1) for ep in e_seq[1:-1])
            ):
                n_dim = n_nodes - 1
                if l_left == 2:
                    return f"c{n_dim}"
                if n_dim == 2 and l_left == 3:
                    return "cg2"
                return f"h_chain_{{{n_dim},{l_left}}}"

        # gb_n (n >= 2): [2, ..., 2, 1] with (3, 1), (1, 1)..., (2, 1)
        if (
            n_nodes >= 3
            and r_seq[-1] == 1
            and all(r == 2 for r in r_seq[:-1])
            and e_seq[0] == (3, 1)
            and e_seq[-1] == (2, 1)
            and all(ep == (1, 1) for ep in e_seq[1:-1])
        ):
            return f"gb_{n_nodes - 1}"

        # gc_n (n >= 2): [2, ..., 2] with (3, 1), (1, 1)..., (1, 2)
        if (
            n_nodes >= 3
            and all(r == 2 for r in r_seq)
            and e_seq[0] == (3, 1)
            and e_seq[-1] == (1, 2)
            and all(ep == (1, 1) for ep in e_seq[1:-1])
        ):
            return f"gc_{n_nodes - 1}"

        # A_{2n}^(2) (n >= 3): [2, ..., 2, 1] with (2, 1), (1, 1)..., (2, 1)
        if (
            n_nodes >= 4
            and r_seq[-1] == 1
            and all(r == 2 for r in r_seq[:-1])
            and e_seq[0] == (2, 1)
            and e_seq[-1] == (2, 1)
            and all(ep == (1, 1) for ep in e_seq[1:-1])
        ):
            return f"A{2 * (n_nodes - 1)}^(2)"

        # D_{n+1}^(2) (n >= 3, e.g. D4^(2)): [1, 2, ..., 2, 1] with (1, 2),
        # (1, 1)..., (2, 1)
        if (
            n_nodes >= 4
            and r_seq[0] == 1
            and r_seq[-1] == 1
            and all(r == 2 for r in r_seq[1:-1])
            and e_seq[0] == (1, 2)
            and e_seq[-1] == (2, 1)
            and all(ep == (1, 1) for ep in e_seq[1:-1])
        ):
            return f"D{n_nodes}^(2)"

    return None


def _identify_forked_unitary_tree(
    quiver: Quiver, v_ids: list[int], degs: dict[int, int]
) -> str | None:
    """Identify a forked unitary tree (`d_n`, `b_n`, `gd_n`, `A_{2n-1}^(2)`).

    Args:
        quiver (Quiver): Connected loop-free unitary tree quiver.
        v_ids (list[int]): Sorted vertex indices.
        degs (dict[int, int]): Vertex degree map.

    Returns:
        str | None: Canonical slice name or `None`.
    """
    g = quiver.graph
    n_nodes = len(v_ids)

    # 5-node star d_4: central U(2) with four U(1) leaves via unit edges
    if n_nodes == 5:
        hubs4 = [u for u in v_ids if degs[u] == 4]
        if len(hubs4) == 1:
            hub = hubs4[0]
            if g.nodes[hub]["data"].rank == 2 and all(
                g.nodes[u]["data"].rank == 1
                and _edge_single_pq(quiver, hub, u) == (1, 1)
                for u in v_ids
                if u != hub
            ):
                return "d4"
            return None

    branch_nodes = [u for u in v_ids if degs[u] > 2]
    # Two degree-3 fork hubs: d_n (n >= 5)
    if len(branch_nodes) == 2 and all(degs[u] == 3 for u in branch_nodes):
        if not all(
            _edge_single_pq(quiver, u, v) == (1, 1) for u, v in g.edges()
        ):
            return None
        b0, b1 = branch_nodes
        l0 = [nb for nb in g.neighbors(b0) if degs[nb] == 1]
        l1 = [nb for nb in g.neighbors(b1) if degs[nb] == 1]
        if len(l0) == 2 and len(l1) == 2:
            fork_leaves = set(l0 + l1)
            if all(
                (g.nodes[u]["data"].rank == 1)
                if u in fork_leaves
                else (g.nodes[u]["data"].rank == 2)
                for u in v_ids
            ):
                return f"d{n_nodes - 1}"
        return None

    # Single degree-3 fork hub with two U(1) leaves: b_n, gd_n, A_{2n-1}^(2)
    if len(branch_nodes) == 1 and degs[branch_nodes[0]] == 3:
        hub = branch_nodes[0]
        hub_u1_leaves = [
            nb
            for nb in g.neighbors(hub)
            if degs[nb] == 1
            and g.nodes[nb]["data"].rank == 1
            and _edge_single_pq(quiver, hub, nb) == (1, 1)
        ]
        if len(hub_u1_leaves) != 2:
            return None
        other_leaves = [
            u for u in v_ids if degs[u] == 1 and u not in hub_u1_leaves
        ]
        if len(other_leaves) != 1:
            return None
        stem = list(nx.shortest_path(g, hub, other_leaves[0]))
        if len(stem) + 2 != n_nodes:
            return None
        s_ranks = [g.nodes[u]["data"].rank for u in stem]
        s_pqs: list[tuple[int, int]] = []
        for idx in range(len(stem) - 1):
            pq = _edge_single_pq(quiver, stem[idx], stem[idx + 1])
            if pq is None:
                return None
            s_pqs.append(pq)
        # b_n (n >= 3): stem ranks [2, ..., 2, 1], edges (1,1)..., (2, 1)
        if (
            n_nodes >= 4
            and s_ranks[-1] == 1
            and all(r == 2 for r in s_ranks[:-1])
            and s_pqs[-1] == (2, 1)
            and all(ep == (1, 1) for ep in s_pqs[:-1])
        ):
            return f"b{n_nodes - 1}"
        # gd_n (n >= 3): stem ranks [2, ..., 2], edges (1,1)..., (1, 3)
        if (
            n_nodes >= 4
            and all(r == 2 for r in s_ranks)
            and s_pqs[-1] == (1, 3)
            and all(ep == (1, 1) for ep in s_pqs[:-1])
        ):
            return f"gd_{n_nodes - 1}"
        # A_{2n-1}^(2) (n >= 3): stem ranks [2, ..., 2], edges (1,1)..., (1, 2)
        if (
            n_nodes >= 4
            and all(r == 2 for r in s_ranks)
            and s_pqs[-1] == (1, 2)
            and all(ep == (1, 1) for ep in s_pqs[:-1])
        ):
            return f"A{2 * (n_nodes - 1) - 1}^(2)"
    return None


def _identify_connected_os_slice(quiver: Quiver) -> str | None:
    """Identify a connected orthosymplectic quiver as an elementary slice.

    Args:
        quiver (Quiver): Single connected component containing `SO`/`O`/`USp`
            nodes.

    Returns:
        str | None: Canonical slice name (`"A1"`, `"D4"`, `"a3"`, `"b3"`,
        `"c2"`, `"d4"`, `"e6"`, `"e7"`, `"e8"`, etc.) or `None`.
    """
    fixed_map = _get_fixed_slice_hash_map()
    q_clean = _strip_rebalancing_copy(quiver)
    h_clean = q_clean.get_wl_hash(include_rebalancing=False)
    if h_clean in fixed_map:
        return fixed_map[h_clean]

    g = quiver.graph
    v_ids = sorted(g.nodes())
    n_tot = len(v_ids)
    flav_ids = [u for u in v_ids if g.nodes[u]["data"].is_flavor]
    gauge_ids = [u for u in v_ids if not g.nodes[u]["data"].is_flavor]
    if not gauge_ids:
        return None

    # 1-node unframed Kleinian OS slices: (SO(2))@k(q=2) -> A_{2k-1},
    # (USp(2))@g(adj) -> D_{g+1}
    if n_tot == 1 and g.has_edge(v_ids[0], v_ids[0]):
        u0 = v_ids[0]
        nd0 = g.nodes[u0]["data"]
        ch0 = _unpack_self_loop_channels(
            g.edges[u0, u0].get("weight", 1), nd0.algebra
        )
        if len(ch0) != 1:
            return None
        mult0, q0, rep0, tr0 = ch0[0]
        if tr0 or mult0 < 1:
            return None
        if (
            nd0.algebra == "SO"
            and nd0.N == 2
            and nd0.global_form is None
            and abs(int(q0)) == 2
        ):
            return f"A{2 * mult0 - 1}"
        if (
            nd0.algebra == "USp"
            and nd0.N == 2
            and abs(int(q0)) == 1
            and rep0 == "adjoint"
            and mult0 >= 2
        ):
            return f"D{mult0 + 1}"
        return None

    if any(g.has_edge(u, u) for u in v_ids):
        return None

    # 2-node framed Kleinian OS slices: SO(2)-[USp(2m+2)] -> A_m,
    # O+(2)-[USp(2m-4)] -> D_m, USp(2)-[SO(8)] -> D3
    if len(gauge_ids) == 1 and len(flav_ids) == 1:
        ug, uf = gauge_ids[0], flav_ids[0]
        nd_g, nd_f = g.nodes[ug]["data"], g.nodes[uf]["data"]
        m_gf = _edge_unit_multiplicity(quiver, ug, uf)
        if m_gf is None:
            return None
        eff_nf = m_gf * nd_f.N
        if (
            nd_g.algebra == "SO"
            and nd_g.N == 2
            and nd_g.global_form is None
            and nd_f.algebra == "USp"
            and eff_nf >= 4
            and eff_nf % 2 == 0
        ):
            return f"A{eff_nf // 2 - 1}"
        if (
            nd_g.algebra == "SO"
            and nd_g.N == 2
            and nd_g.global_form == "O+"
            and nd_f.algebra == "USp"
            and eff_nf >= 4
            and eff_nf % 2 == 0
        ):
            return f"D{eff_nf // 2 + 2}"
        if (
            nd_g.algebra == "USp"
            and nd_g.N == 2
            and nd_f.algebra == "SO"
            and eff_nf == 8
        ):
            return "D3"
        return None

    # General d_n (n >= 3) & odd a_{2m-1} (m >= 2) OS trees
    if g.number_of_edges() != n_tot - 1:
        return None

    so1_nodes = [
        u
        for u in v_ids
        if g.nodes[u]["data"].algebra == "SO"
        and g.nodes[u]["data"].N == 1
        and g.degree(u) == 1
    ]
    core_ids = [u for u in v_ids if u not in so1_nodes and u not in flav_ids]
    if not core_ids:
        return None
    core_sub = g.subgraph(core_ids)
    if not nx.is_connected(core_sub):
        return None
    core_degs = dict(core_sub.degree())
    if max(core_degs.values(), default=0) > 2 or len(core_ids) < 3:
        return None
    c_leaves = [u for u in core_ids if core_degs[u] == 1]
    if len(c_leaves) != 2:
        return None
    path = list(nx.shortest_path(core_sub, c_leaves[0], c_leaves[1]))
    c_len = len(path)

    # Pure-OS subtraction chains (no SO(1) or flavor attachments)
    if (
        not so1_nodes
        and not flav_ids
        and all(
            _edge_single_pq(quiver, path[i], path[i + 1]) == (1, 1)
            for i in range(c_len - 1)
        )
        and all(g.nodes[u]["data"].N == 2 for u in path)
    ):
        algs = [g.nodes[u]["data"].algebra for u in path]
        if (
            c_len >= 5
            and c_len % 2 == 1
            and algs[0] == "SO"
            and all(algs[i] != algs[i + 1] for i in range(c_len - 1))
        ):
            return f"d{(c_len + 3) // 2}"
        if (
            c_len >= 4
            and c_len % 2 == 0
            and all(algs[i] != algs[i + 1] for i in range(c_len - 1))
        ):
            return f"b{c_len // 2 + 1}"

    # d_n (n >= 4): core SO(2)-USp(2)-SO(3)-...-USp(2)-SO(2) + two SO(1) on
    # path[1] and path[-2]
    if (
        c_len >= 5
        and c_len % 2 == 1
        and len(so1_nodes) == 2
        and not [f for f in flav_ids if f not in so1_nodes]
        and all(
            _edge_single_pq(quiver, path[i], path[i + 1]) == (1, 1)
            for i in range(c_len - 1)
        )
    ):
        n_d = (c_len + 3) // 2
        ends_ok = (
            g.nodes[path[0]]["data"].algebra == "SO"
            and g.nodes[path[0]]["data"].N == 2
            and g.nodes[path[-1]]["data"].algebra == "SO"
            and g.nodes[path[-1]]["data"].N == 2
        )
        mid_ok = all(
            (
                g.nodes[path[i]]["data"].algebra == "USp"
                and g.nodes[path[i]]["data"].N == 2
            )
            if i % 2 == 1
            else (
                g.nodes[path[i]]["data"].algebra == "SO"
                and g.nodes[path[i]]["data"].N == 3
            )
            for i in range(1, c_len - 1)
        )
        s_nbs = sorted(
            next(iter(g.neighbors(s_u))) for s_u in so1_nodes
        )
        if ends_ok and mid_ok and s_nbs == sorted([path[1], path[-2]]):
            return f"d{n_d}"

    # Odd a_{2m-1} (m >= 2): core length 2m - 1, one end SO(3)=2=>USp(2),
    # other end USp(2)(SO(1))-SO(2)
    if (
        c_len >= 3
        and c_len % 2 == 1
        and len(so1_nodes) == 1
        and not [f for f in flav_ids if f not in so1_nodes]
    ):
        s_nb = next(iter(g.neighbors(so1_nodes[0])))
        for seq in (path, list(reversed(path))):
            if (
                g.nodes[seq[0]]["data"].algebra == "SO"
                and g.nodes[seq[0]]["data"].N == 3
                and g.nodes[seq[-1]]["data"].algebra == "SO"
                and g.nodes[seq[-1]]["data"].N == 2
                and _edge_single_pq(quiver, seq[0], seq[1]) == (2, 1)
                and s_nb == seq[-2]
                and _edge_single_pq(quiver, so1_nodes[0], s_nb) == (1, 1)
                and all(
                    _edge_single_pq(quiver, seq[i], seq[i + 1]) == (1, 1)
                    for i in range(1, c_len - 1)
                )
                and all(
                    (
                        g.nodes[seq[i]]["data"].algebra == "USp"
                        and g.nodes[seq[i]]["data"].N == 2
                    )
                    if i % 2 == 1
                    else (
                        g.nodes[seq[i]]["data"].algebra == "SO"
                        and g.nodes[seq[i]]["data"].N == 3
                    )
                    for i in range(1, c_len - 1)
                )
            ):
                return f"a{c_len}"

    return None


def identify_elementary_slice(quiver: Quiver) -> str | None:
    """Identify `quiver` as a canonical elementary slice or `(k+1)S` union.

    Performs `O(V + E)` structural and Weisfeiler--Lehman hash matching across
    all stable unitary, non-simply-laced, `(p, q)`-charged, loop, and
    orthosymplectic elementary slices (`A_m`, `D_m`, `m`, `h_{k,l}`, `a_n`,
    `b_n`, `c_n`, `d_n`, `e_6`, `e_7`, `e_8`, `f_4`, `g_2`, `ag2`, `cg2`,
    `ac_n`, `hbar_{n,l}`, `af4`, `cf4`, `ae6`, `gb_n`, `gc_n`, `gd_n`, `Y(d)`,
    `J_{k1,k2}`), ignoring node `is_rebalancing` markers and returning
    `"{m}{S}"` when `quiver` consists of `m >= 2` disjoint copies of the same
    elementary slice `S`.

    Args:
        quiver (Quiver): Candidate elementary slice quiver.

    Returns:
        str | None: Canonical elementary slice label (e.g. `"A1"`, `"A3"`,
        `"a2"`, `"e6"`, `"g2"`, `"h_{2,2}"`, `"gb_2"`, `"gc_1"`, `"gd_3"`,
        `"2a2"`), or `None` if `quiver` is not an elementary slice.

    Raises:
        TypeError: If `quiver` is not a `Quiver` instance.
    """
    if not isinstance(quiver, Quiver):
        raise TypeError(
            f"quiver must be a Quiver instance, got {type(quiver).__name__}."
        )
    if quiver.n == 0 or quiver.free_hypers > 0:
        return None
    raw_hes = [
        he
        for he in quiver.graph.graph.get("hyperedges", [])
        if int(he.get("multiplicity", 1)) > 0
    ]
    if raw_hes:
        return None

    comps = quiver.connected_components()
    if len(comps) > 1:
        comp_names: list[str] = []
        for comp_q in comps:
            lbl = identify_elementary_slice(comp_q)
            if lbl is None:
                return None
            comp_names.append(lbl)
        if len(set(comp_names)) == 1:
            return f"{len(comps)}{comp_names[0]}"
        return None

    algs = {nd.algebra for nd in quiver.nodes}
    if algs == {"U"}:
        return _identify_connected_unitary_slice(quiver)

    if algs <= {"SO", "USp", "U"}:
        return _identify_connected_os_slice(quiver)

    return None


def elementary_slice_quiver(
    name: str | tuple[Any, ...],
    n: int | None = None,
    m: int | None = None,
    *,
    k: int = 1,
) -> Quiver:
    """Construct a unitary, NSL, or `(p, q)` elementary slice quiver by name.

    Convenience wrapper around `ElementarySliceQuivers.get`.

    Args:
        name (str | tuple[Any, ...]): Elementary slice identifier or tuple
            specification (e.g. `"A3"`, `"a2"`, `"m"`, `"h_{2,2}"`, `"ag2"`,
            `"cg2"`, `"ac_3"`, `"af4"`, `"gb_2"`, `"gc_1"`, `"gd_3"`, `"Y(5)"`,
            `"J_{2,3}"`).
        n (int | None, optional): First integer parameter when `name` is a
            family prefix. Defaults to `None`.
        m (int | None, optional): Second integer parameter for two-index
            families (`"h"`, `"hbar"`, `"J"`). Defaults to `None`.
        k (int, optional): Multiplicative node-rank scaling factor (`k >= 1`).
            Defaults to `1`.

    Returns:
        Quiver: Constructed elementary slice quiver.
    """
    return ElementarySliceQuivers.get(name, n=n, m=m, k=k)


def elementary_slice_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    include_non_normal: bool = True,
) -> ElementarySliceQuivers:
    """Create a filterable, sliceable catalog of elementary slice quivers.

    Args:
        rank_limit (int | None, optional): Maximum parameter / Cartan rank
            bound. Defaults to `8`.
        min_hb (int | str | list[str] | None, optional): Minimum Higgs branch
            dimension filter (or positional shorthand for `algebra`). Defaults
            to `None`.
        max_hb (int | None, optional): Maximum Higgs branch dimension filter.
            Defaults to `None`.
        min_cb (int | None, optional): Minimum Coulomb branch dimension filter.
            Defaults to `None`.
        max_cb (int | None, optional): Maximum Coulomb branch dimension filter.
            Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional slice or family
            filter. Defaults to `None`.
        unique (bool, optional): If `True`, deduplicates isomorphic quivers.
            Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        k (int, optional): Positive integer node-rank scaling multiplier.
            Defaults to `1`.
        include_non_normal (bool, optional): If `True`, includes `"m"` and
            `"h_{k,l}"`. Defaults to `True`.

    Returns:
        ElementarySliceQuivers: Iterable and sliceable catalog of elementary
        slices.
    """
    return ElementarySliceQuivers(
        rank_limit=rank_limit,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        algebra=algebra,
        unique=unique,
        rank_algebra=rank_algebra,
        k=k,
        include_non_normal=include_non_normal,
    )


def os_slice_quiver(
    name: str | tuple[str, int],
    n: int | None = None,
    *,
    framed: bool = False,
    subtraction_chain: bool = False,
    k: int = 1,
) -> Quiver:
    """Construct an orthosymplectic elementary slice quiver by name.

    Convenience wrapper around `OrthosymplecticSliceQuivers.get`.

    Args:
        name (str | tuple[str, int]): Orthosymplectic slice identifier or
            `(family, rank)` tuple (e.g. `"d4"`, `"e8"`, `"A3"`, `"D4"`,
            `"c2_electric"`).
        n (int | None, optional): Rank parameter when `name` is a family
            prefix. Defaults to `None`.
        framed (bool, optional): Whether to construct the framed realization.
            Defaults to `False`.
        subtraction_chain (bool, optional): If `True`, construct the pure-OS
            unframed linear subtraction chain for `b_n`, `c_n`, or `d_n`.
            Defaults to `False`.
        k (int, optional): Positive integer node-rank scaling multiplier.
            Defaults to `1`.

    Returns:
        Quiver: Orthosymplectic slice `Quiver` (`graph_type="OS"`).
    """
    return OrthosymplecticSliceQuivers.get(
        name,
        n=n,
        framed=framed,
        subtraction_chain=subtraction_chain,
        k=k,
    )


def os_slice_quivers(
    rank_limit: int | None = None,
    min_hb: int | str | list[str] | None = None,
    max_hb: int | None = None,
    min_cb: int | None = None,
    max_cb: int | None = None,
    algebra: str | list[str] | None = None,
    unique: bool = True,
    *,
    rank_algebra: int | None = None,
    k: int = 1,
    framed: bool | str = "both",
    subtraction_chains: bool = False,
) -> OrthosymplecticSliceQuivers:
    """Create a filterable catalog of orthosymplectic elementary slices.

    Args:
        rank_limit (int | None, optional): Maximum Cartan rank bound. Defaults
            to `8`.
        min_hb (int | str | list[str] | None, optional): Minimum Higgs branch
            dimension filter (or positional shorthand for `algebra`). Defaults
            to `None`.
        max_hb (int | None, optional): Maximum Higgs branch dimension filter.
            Defaults to `None`.
        min_cb (int | None, optional): Minimum Coulomb branch dimension filter.
            Defaults to `None`.
        max_cb (int | None, optional): Maximum Coulomb branch dimension filter.
            Defaults to `None`.
        algebra (str | list[str] | None, optional): Optional slice or family
            filter. Defaults to `None`.
        unique (bool, optional): If `True`, deduplicates isomorphic quivers.
            Defaults to `True`.
        rank_algebra (int | None, optional): Legacy alias for `rank_limit`.
        k (int, optional): Positive integer node-rank scaling multiplier.
            Defaults to `1`.
        framed (bool | str, optional): `False` (`"unframed"`), `True`
            (`"framed"`), or `"both"`. Defaults to `"both"`.
        subtraction_chains (bool, optional): If `True`, appends pure-OS
            unframed linear subtraction chains. Defaults to `False`.

    Returns:
        OrthosymplecticSliceQuivers: Iterable and sliceable catalog of OS
        slices.
    """
    return OrthosymplecticSliceQuivers(
        rank_limit=rank_limit,
        min_hb=min_hb,
        max_hb=max_hb,
        min_cb=min_cb,
        max_cb=max_cb,
        algebra=algebra,
        unique=unique,
        rank_algebra=rank_algebra,
        k=k,
        framed=framed,
        subtraction_chains=subtraction_chains,
    )


__all__ = [
    "ElementarySliceQuivers",
    "OrthosymplecticSliceQuivers",
    "elementary_slice_quiver",
    "elementary_slice_quivers",
    "identify_elementary_slice",
    "os_slice_quiver",
    "os_slice_quivers",
]
