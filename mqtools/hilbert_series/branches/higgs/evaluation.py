"""Contour residue evaluation and character integration for Higgs branches.

Evaluates the Molien--Weyl formula by computing matrix integrals over the
compact gauge group using Haar measures and plethystic exponentials.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Any

import psutil
import sympy as sp

from mqtools.hilbert_series.result import SeriesResult
from mqtools.hilbert_series.utils.plethystics import PolySeries
from mqtools.hilbert_series.utils.utils import (
    _integer_smith_normal_form,
    free_hypers_hilbert_series,
)
from mqtools.liealgebras import dynkin_bourbaki_to_slansky
from mqtools.liealgebras.characters import (
    adjoint_character,
    haar_measure,
    irrep_character,
)
from mqtools.physics import (
    _unpack_edge_channels,
    _unpack_self_loop_channels,
)
from mqtools.utils import _emit_user_warning

from .utils import (
    _INT_ROUND_TOL,
    _NEG_SYZYGY_TOL,
    _ZERO_PRUNE_TOL,
    ResPoly,
    get_dynkin,
)


_DISCONNECTED_ORTHO_FORMS = frozenset({"O", "O+", "O-", "Pin+", "Pin-"})
_EXCEPTIONAL_ALGEBRAS = frozenset({"G2", "F4", "E6", "E7", "E8"})
_ORTHOSYMP_SELF_DUAL_ALGS = frozenset({"SO", "USp", "G2", "F4", "E7", "E8"})
_W_ORTHO_SIGN = sp.Symbol("_w_ortho_sign")


def _convolve_free_hypers(
    res_orders: list[ResPoly | None],
    k_free: int,
    fugacities: Sequence[Any],
    quotient: Any = None,
) -> list[ResPoly | None]:
    """Convolve half-integer graded `res_orders` with `k_free` free hypers.

    Multiplies the series by the Hilbert series of `k_free` decoupled free
    hypermultiplets (or their abelian symplectic quotient specified by
    `quotient`).

    Args:
        res_orders (list[ResPoly | None]): Half-integer R-charge coefficients
            `[c_0, c_1, ..., c_{2*order}]`.
        k_free (int): Number of decoupled free hypermultiplets (`>= 0`).
        fugacities (Sequence[Any]): Active flavor fugacities carried by
            `ResPoly` entries.
        quotient (Any, optional): Optional finite abelian symplectic quotient
            acting on the `k_free` hypermultiplets. Defaults to `None`.

    Returns:
        list[ResPoly | None]: Convolved half-integer R-charge coefficients.
    """
    if k_free <= 0:
        return res_orders
    n_steps = len(res_orders)
    if quotient is None:
        f_coeffs = [math.comb(2 * k_free + m - 1, m) for m in range(n_steps)]
    else:
        hs_free = free_hypers_hilbert_series(
            k_free,
            order=sp.Rational(max(0, n_steps - 1), 2),
            quotient=quotient,
            double_charge=False,
            refined=False,
        )
        f_coeffs = [int(hs_free[sp.Rational(m, 2)]) for m in range(n_steps)]
    convolved: list[ResPoly | None] = []
    for s in range(n_steps):
        acc: dict[tuple[int, ...], Any] = {}
        for i in range(s + 1):
            p_i = res_orders[i]
            if not p_i:
                continue
            fm = f_coeffs[s - i]
            if fm == 0:
                continue
            for exp_tup, val in p_i.data_dict.items():
                acc[exp_tup] = acc.get(exp_tup, 0) + val * fm
        convolved.append(ResPoly(acc, fugacities) if acc else None)
    return convolved


def _get_cartan_fam(algebra: str, epsilon: int) -> str:
    """Map node algebra and orthogonal parity to Cartan family label.

    Args:
        algebra (str): Node Lie algebra label.
        epsilon (int): Orthogonal parity indicator (`0` or `1`).

    Returns:
        str: Cartan family label (`"A"`, `"B"`, `"C"`, `"D"`, `"E"`,
        `"F"`, or `"G"`).
    """
    if algebra in ("U", "SU"):
        return "A"
    if algebra == "USp":
        return "C"
    if algebra == "SO":
        return "B" if epsilon == 1 else "D"
    if algebra in _EXCEPTIONAL_ALGEBRAS:
        return algebra[0]
    return "A"


def _self_dual_endpoint_fs(
    node_data: Any, is_o_minus: bool = False
) -> tuple[int, bool]:
    """Return `(fs_indicator, is_reducible_pair)` for a 2-node edge endpoint.

    Args:
        node_data (Any): `QuiverNode` metadata object.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.

    Returns:
        tuple[int, bool]: Pair `(fs_indicator, is_reducible_pair)` where
        `fs_indicator` is `+1` (real), `-1` (pseudoreal), or `0` (complex),
        and `is_reducible_pair` is `True` when `node_data.N <= 0` or the node
        is connected `SO(2)` / `Spin(2)`.
    """
    n_val = int(getattr(node_data, "N", 0))
    if n_val <= 0:
        return 1, True
    alg = getattr(node_data, "algebra", "U")
    if alg in ("SO", "O"):
        gf = getattr(node_data, "global_form", None)
        if (
            n_val == 2
            and gf not in _DISCONNECTED_ORTHO_FORMS
            and not is_o_minus
        ):
            return 1, True
        return 1, False
    if alg in ("G2", "F4", "E8"):
        return 1, False
    if alg in ("USp", "E7"):
        return -1, False
    return 0, False


def _hyperedge_leg_fs_indicator(
    node_data: Any, rep_kind: str | None, q_leg: int
) -> int:
    """Return the Frobenius--Schur indicator (`-1`, `0`, `+1`) of a leg.

    Args:
        node_data (Any): `QuiverNode` metadata object.
        rep_kind (str | None): Hyperedge leg representation label.
        q_leg (int): Integer charge multiplier on the leg.

    Returns:
        int: `+1` (real), `-1` (pseudoreal), or `0` (complex).
    """
    from mqtools.core import _leg_frobenius_schur

    return _leg_frobenius_schur(node_data, rep_kind, q_leg)


def _pe_with_ortho_sign(
    expr: sp.Expr,
    actual_vars: list[sp.Symbol],
    t_power: int,
    num_vars: int,
    order_2x: int,
    max_terms: int,
    poly_max_mem_gb: float = 0.0,
    baseline_rss: int = 0,
) -> PolySeries:
    """Evaluate `PE[expr * t^t_power]` with `_W_ORTHO_SIGN = -1`.

    Decomposes `expr = expr_plus + _W_ORTHO_SIGN * expr_minus` into
    `+1`-eigenvalue and `-1`-eigenvalue pieces, evaluating
    `PE[expr_plus * t^t_power] * PEF[-expr_minus * t^t_power]`.

    Args:
        expr (sp.Expr): SymPy character polynomial over `actual_vars` and
            optional `_W_ORTHO_SIGN`.
        actual_vars (list[sp.Symbol]): Active continuous fugacity symbols.
        t_power (int): Grading degree `d` of `t^d`.
        num_vars (int): Length of `actual_vars`.
        order_2x (int): Truncation degree in `t^(1/2)`.
        max_terms (int): Maximum polynomial terms to retain.
        poly_max_mem_gb (float, optional): Maximum delta/series memory cap in
            GB (`0.0` disables the cap). Defaults to `0.0`.
        baseline_rss (int, optional): Baseline process RSS in bytes recorded at
            the start of the Higgs evaluation. Defaults to `0`.

    Returns:
        PolySeries: Expanded Plethystic exponential factor.
    """
    if (
        not hasattr(expr, "free_symbols")
        or _W_ORTHO_SIGN not in expr.free_symbols
    ):
        f_s = PolySeries.from_sympy(
            expr,
            actual_vars,
            t_power=t_power,
            num_vars=num_vars,
            order=order_2x,
            max_terms=max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            f_s._baseline_rss = baseline_rss
        pe_s = PolySeries._plethystic_exp(f_s, order_2x, num_vars)
        f_s._copy_limits_to(pe_s)
        pe_s.check_memory()
        return pe_s

    e_pos = expr.subs(_W_ORTHO_SIGN, 1)
    e_neg = expr.subs(_W_ORTHO_SIGN, -1)
    expr_plus = sp.expand((e_pos + e_neg) / 2)
    expr_minus = sp.expand((e_pos - e_neg) / 2)

    out = PolySeries.from_scalar(
        1,
        num_vars,
        order=order_2x,
        max_terms=max_terms,
        max_mem_gb=poly_max_mem_gb,
    )
    if baseline_rss > 0:
        out._baseline_rss = baseline_rss
    out.check_memory()

    if expr_plus != 0:
        f_p = PolySeries.from_sympy(
            expr_plus,
            actual_vars,
            t_power=t_power,
            num_vars=num_vars,
            order=order_2x,
            max_terms=max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            f_p._baseline_rss = baseline_rss
        pe_p = PolySeries._plethystic_exp(f_p, order_2x, num_vars)
        f_p._copy_limits_to(pe_p)
        pe_p.check_memory()
        out = out * pe_p

    if expr_minus != 0:
        f_m = PolySeries.from_sympy(
            -expr_minus,
            actual_vars,
            t_power=t_power,
            num_vars=num_vars,
            order=order_2x,
            max_terms=max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            f_m._baseline_rss = baseline_rss
        pe_m = PolySeries._fermionic_exp(f_m, order_2x, num_vars)
        f_m._copy_limits_to(pe_m)
        pe_m.check_memory()
        out = out * pe_m

    return out


def _node_fund_character(
    _alg: str,
    fam: str,
    rk: int,
    eps: int,
    na_vars: Sequence[sp.Expr],
    rep_kind: str,
    slansky: bool,
    is_o_minus: bool = False,
    q_leg: int = 1,
) -> sp.Expr:
    """Return fundamental or antifundamental character for a quiver node.

    Args:
        _alg (str): Node Lie algebra family.
        fam (str): Cartan family letter.
        rk (int): Semi-simple Cartan rank.
        eps (int): Orthogonal parity indicator (`0` or `1`).
        na_vars (Sequence[sp.Expr]): Non-abelian fugacity symbols.
        rep_kind (str): `"fundamental"` or `"antifundamental"`.
        slansky (bool): Whether to use Slansky Dynkin label ordering.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.
        q_leg (int, optional): Integer charge weight on the leg (used for
            rank-1 abelian orthogonal `D_1` / `SO(2)` nodes, scaling the 2D
            vector character to `z**|q_leg| + z**(-|q_leg|)`). Defaults to `1`.

    Returns:
        sp.Expr: Symbolic character polynomial.
    """
    if is_o_minus:
        if eps == 1:
            if rk <= 0:
                return _W_ORTHO_SIGN
            return (
                _W_ORTHO_SIGN
                * irrep_character(
                    f"B{rk}",
                    get_dynkin("B", rk, "fundamental", slansky=slansky),
                    na_vars,
                    slansky=slansky,
                ).expr
            )
        if rk <= 1:
            return 1 + _W_ORTHO_SIGN
        return (
            irrep_character(
                f"C{rk - 1}",
                get_dynkin("C", rk - 1, "fundamental", slansky=slansky),
                na_vars,
                slansky=slansky,
            ).expr
            + 1
            + _W_ORTHO_SIGN
        )
    if rk <= 0:
        return sp.Integer(1)
    if fam == "D" and rk == 1:
        q_d1 = abs(int(q_leg)) if int(q_leg) != 0 else 1
        return irrep_character(
            "D1",
            [q_d1],
            na_vars,
            slansky=slansky,
        ).expr
    return irrep_character(
        f"{fam}{rk}",
        get_dynkin(fam, rk, rep_kind, slansky=slansky),
        na_vars,
        slansky=slansky,
    ).expr


def _node_adj_character(
    alg: str,
    fam: str,
    rk: int,
    eps: int,
    na_vars: Sequence[sp.Expr],
    include_u1: bool,
    slansky: bool,
    is_o_minus: bool = False,
) -> sp.Expr:
    """Return adjoint representation character for a quiver node.

    Args:
        alg (str): Node Lie algebra family.
        fam (str): Cartan family letter.
        rk (int): Semi-simple Cartan rank.
        eps (int): Orthogonal parity indicator (`0` or `1`).
        na_vars (Sequence[sp.Expr]): Non-abelian fugacity symbols.
        include_u1 (bool): Whether to include the overall `u(1)` singlet on
            unitary nodes.
        slansky (bool): Whether to use Slansky Dynkin label ordering.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.

    Returns:
        sp.Expr: Symbolic adjoint character polynomial.
    """
    if is_o_minus:
        if eps == 1:
            if rk <= 0:
                return sp.Integer(0)
            return adjoint_character(f"B{rk}", na_vars, slansky=slansky).expr
        if rk <= 1:
            return _W_ORTHO_SIGN
        c_rk = rk - 1
        chi_f = irrep_character(
            f"C{c_rk}",
            get_dynkin("C", c_rk, "fundamental", slansky=slansky),
            na_vars,
            slansky=slansky,
        ).expr
        if c_rk == 1:
            lam2_v = sp.Integer(1)
        else:
            dyn_asym = [0, 1] + [0] * (c_rk - 2)
            if slansky:
                dyn_asym = list(
                    dynkin_bourbaki_to_slansky(f"C{c_rk}", tuple(dyn_asym))
                )
            lam2_v = (
                irrep_character(
                    f"C{c_rk}", dyn_asym, na_vars, slansky=slansky
                ).expr
                + 1
            )
        return lam2_v + (1 + _W_ORTHO_SIGN) * chi_f + _W_ORTHO_SIGN

    adj_u = sp.Integer(0)
    if alg in ("U", "SU"):
        if rk > 0:
            adj_u += adjoint_character(f"A{rk}", na_vars, slansky=slansky).expr
        if alg == "U" and include_u1:
            adj_u += 1
    elif alg == "USp" and rk > 0:
        adj_u += adjoint_character(f"C{rk}", na_vars, slansky=slansky).expr
    elif (alg == "SO" or alg in _EXCEPTIONAL_ALGEBRAS) and rk > 0:
        adj_u += adjoint_character(f"{fam}{rk}", na_vars, slansky=slansky).expr
    return adj_u


def _node_sym_character(
    fam: str,
    rk: int,
    eps: int,
    dim_n: int,
    na_vars: Sequence[sp.Expr],
    tr_s: bool,
    slansky: bool,
    is_o_minus: bool = False,
) -> sp.Expr:
    """Return rank-2 symmetric character on an orthogonal node.

    Args:
        fam (str): Cartan family letter (`"B"` or `"D"`).
        rk (int): Orthogonal rank `floor(N / 2)`.
        eps (int): Orthogonal parity `N mod 2`.
        dim_n (int): Defining vector dimension `N`.
        na_vars (Sequence[sp.Expr]): Non-abelian fugacity symbols.
        tr_s (bool): Whether the singlet trace is removed.
        slansky (bool): Whether to use Slansky Dynkin label ordering.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.

    Returns:
        sp.Expr: Symbolic symmetric tensor character polynomial.
    """
    if is_o_minus and eps == 0:
        if rk <= 1:
            return (1 if tr_s else 2) + _W_ORTHO_SIGN
        c_rk = rk - 1
        chi_f = irrep_character(
            f"C{c_rk}",
            get_dynkin("C", c_rk, "fundamental", slansky=slansky),
            na_vars,
            slansky=slansky,
        ).expr
        sym2_v = adjoint_character(f"C{c_rk}", na_vars, slansky=slansky).expr
        return (
            sym2_v
            + (1 + _W_ORTHO_SIGN) * chi_f
            + (1 if tr_s else 2)
            + _W_ORTHO_SIGN
        )

    sym_u = sp.Integer(0)
    if dim_n == 2 and rk >= 1:
        sym_u += na_vars[0] ** 2 + na_vars[0] ** (-2)
    elif dim_n >= 3 and rk >= 1:
        dyn_fund = get_dynkin(fam, rk, "fundamental", slansky=slansky)
        dyn_sym = [2 * d for d in dyn_fund]
        sym_u += irrep_character(
            f"{fam}{rk}",
            dyn_sym,
            na_vars,
            slansky=slansky,
        ).expr
    if not tr_s and dim_n >= 1:
        sym_u += 1
    return sym_u


def _exceptional_rank2_character(
    alg: str,
    fam: str,
    rk: int,
    na_vars: Sequence[sp.Expr],
    rep_norm: str,
    traceless: bool,
    slansky: bool,
    conjugate: bool = False,
) -> sp.Expr:
    """Return exterior- or symmetric-square character on an exceptional node.

    Evaluates Adams operations on the minimal representation character `chi_V`:
    `chi_{Sym^2 V}(y) = (chi_V(y)^2 + chi_V(y^2)) / 2` and
    `chi_{Lambda^2 V}(y) = (chi_V(y)^2 - chi_V(y^2)) / 2`, subtracting `1`
    when `traceless=True` and an invariant bilinear singlet is present.

    Args:
        alg (str): Exceptional Lie algebra label (`"G2"`, `"F4"`, `"E6"`,
            `"E7"`, or `"E8"`).
        fam (str): Cartan family letter.
        rk (int): Lie algebra rank.
        na_vars (Sequence[sp.Expr]): Non-abelian Cartan fugacity symbols.
        rep_norm (str): Canonicalized rank-2 label (`"symmetric"` or
            `"antisymmetric"`).
        traceless (bool): Whether to subtract the invariant singlet when
            present (`symmetric` on `G2, F4, E8`; `antisymmetric` on `E7`).
        slansky (bool): Whether Slansky Dynkin ordering is active.
        conjugate (bool, optional): If `True`, use the conjugate `27_bar`
            representation on `E6`. Defaults to `False`.

    Returns:
        sp.Expr: Expanded character polynomial over `na_vars`.
    """
    r_fund = "antifundamental" if (alg == "E6" and conjugate) else "fundamental"
    chi_v = _node_fund_character(
        alg, fam, rk, 0, na_vars, r_fund, slansky, False
    )
    na_syms = [s for s in na_vars if isinstance(s, sp.Symbol)]
    chi_v2 = _scale_char(chi_v, na_syms, 2)
    if rep_norm == "symmetric":
        out = sp.expand((chi_v**2 + chi_v2) / 2)
        if traceless and alg in ("G2", "F4", "E8"):
            out -= 1
        return out
    out = sp.expand((chi_v**2 - chi_v2) / 2)
    if traceless and alg == "E7":
        out -= 1
    return out


def _cc_unitary_leg_t2_char(
    alg_a: str,
    dim_a: int,
    na_a: Sequence[sp.Expr],
    rep_a: str | None,
    qa_abs: int,
    scale_pow: int = 1,
) -> sp.Expr:
    """Return paired `t^2` character factor for a `cc`-twisted unitary leg.

    Args:
        alg_a (str): Unitary algebra (`"U"` or `"SU"`).
        dim_a (int): Defining representation dimension `N`.
        na_a (Sequence[sp.Expr]): Fixed-subtorus fugacities.
        rep_a (str | None): Hyperedge leg representation label.
        qa_abs (int): Positive integer charge magnitude on the leg.
        scale_pow (int, optional): Orbit power multiplier. Defaults to `1`.

    Returns:
        sp.Expr: Symbolic `t^2`-graded leg trace over `na_a`.
    """
    from mqtools.core import _canonicalize_hyperedge_rep

    r_norm = _canonicalize_hyperedge_rep(rep_a)
    e_a = _unitary_cc_eigs(dim_a, na_a)
    if r_norm == "determinant":
        return sp.Integer(1)
    if r_norm == "antisymmetric":
        if dim_a < 2:
            return sp.Integer(0)
        return sum(
            sp.simplify((e_a[i] * e_a[j]) ** (2 * scale_pow))
            for i in range(dim_a)
            for j in range(i + 1, dim_a)
        )
    if r_norm == "symmetric":
        return sum(
            sp.simplify((e_a[i] * e_a[j]) ** (2 * scale_pow))
            for i in range(dim_a)
            for j in range(i, dim_a)
        )
    if r_norm == "adjoint":
        return sum(
            sp.simplify((e_a[i] / e_a[j]) ** (2 * scale_pow))
            for i in range(dim_a)
            for j in range(dim_a)
        ) - (1 if alg_a == "SU" else 0)
    return sum(e ** (2 * scale_pow * qa_abs) for e in e_a)


def _folded_so_leg_char(
    alg_a: str,
    dim_a: int,
    na_a: Sequence[sp.Expr],
    rep_a: str | None,
    qa_abs: int,
    slansky: bool,
) -> sp.Expr:
    """Return `SO(N_f)` character for a folded unitary flavor hyperedge leg.

    Args:
        alg_a (str): Flavor node algebra (`"U"` or `"SU"`).
        dim_a (int): Flavor dimension `N_f`.
        na_a (Sequence[sp.Expr]): Folded `SO(N_f)` flavor fugacities.
        rep_a (str | None): Hyperedge leg representation label.
        qa_abs (int): Positive integer charge magnitude on the leg.
        slansky (bool): Whether Slansky Dynkin ordering is active.

    Returns:
        sp.Expr: Folded `SO(N_f)` character expression over `na_a`.
    """
    from mqtools.core import _canonicalize_hyperedge_rep

    r_norm = _canonicalize_hyperedge_rep(rep_a)
    if r_norm == "determinant":
        return sp.Integer(1)
    c_fund = _folded_so_fund_character(dim_a, na_a, slansky)
    na_syms = [s for s in na_a if isinstance(s, sp.Symbol)]
    if r_norm == "antisymmetric":
        if dim_a < 2:
            return sp.Integer(0)
        return sp.expand((c_fund**2 - _scale_char(c_fund, na_syms, 2)) / 2)
    if r_norm == "symmetric":
        return sp.expand((c_fund**2 + _scale_char(c_fund, na_syms, 2)) / 2)
    if r_norm == "adjoint":
        return sp.expand(c_fund**2) - (1 if alg_a == "SU" else 0)
    return _scale_char(c_fund, na_syms, qa_abs)


def _build_higgs_abelian_charge_rows(
    quiver: Any,
) -> tuple[dict[int, list[int]], list[set[int]], int]:
    """Assemble exact integer `U(1)` charge rows across complex matter channels.

    Records, for every `"U"` and `"SU"` vertex (`N > 0`), the signed exponent
    multiplied onto `u1_var` across all complex 2-node edge channels, charged
    self-loop channels, and multi-node `matter="full"` hyperedges. Real or
    pseudoreal channels (`@adj` self-loops, orthosymplectic half-hyper edges,
    and `matter="half"` hyperedges) carry zero net `U(1)` charge.

    Args:
        quiver (Any): `Quiver` instance.

    Returns:
        tuple[dict[int, list[int]], list[set[int]], int]: Tuple
        `(row_map, channel_touch_nodes, n_cols)` mapping each `"U"`/`"SU"`
        vertex ID to its integer charge row of length `n_cols`, alongside the
        endpoint vertex set of each column.
    """
    from mqtools.core import _canonicalize_hyperedge_rep
    from mqtools.physics import (
        _get_quiver_hyperedges,
        _node_rep_dim_and_index,
    )

    sorted_nodes = sorted(quiver.graph.nodes())
    u_su_nodes = [
        idx
        for idx in sorted_nodes
        if quiver.graph.nodes[idx]["data"].algebra in ("U", "SU")
        and int(quiver.graph.nodes[idx]["data"].N) > 0
    ]
    u_su_set = set(u_su_nodes)
    row_map: dict[int, list[int]] = {idx: [] for idx in u_su_nodes}
    channel_touch_nodes: list[set[int]] = []
    if not u_su_nodes:
        return row_map, channel_touch_nodes, 0

    two_edges = sorted(
        (
            (u, v, edata) if u < v else (v, u, edata)
            for u, v, edata in quiver.graph.edges(data=True)
            if u != v
        ),
        key=lambda item: (item[0], item[1]),
    )
    for u, v, edata in two_edges:
        du = quiver.graph.nodes[u]["data"]
        dv = quiver.graph.nodes[v]["data"]
        if int(du.N) <= 0 or int(dv.N) <= 0:
            continue
        if (
            du.algebra in _ORTHOSYMP_SELF_DUAL_ALGS
            and dv.algebra in _ORTHOSYMP_SELF_DUAL_ALGS
        ):
            continue
        for mult_e, q_u, q_v in _unpack_edge_channels(
            edata.get("weight", 1), u, v, du.is_flavor, dv.is_flavor
        ):
            if mult_e <= 0:
                continue
            qa = abs(int(q_u))
            qb = abs(int(q_v))
            same_sign = (q_u * q_v) >= 0
            exp_u = -qa if u in u_su_set else 0
            exp_v = (qb if same_sign else -qb) if v in u_su_set else 0
            if exp_u == 0 and exp_v == 0:
                continue
            for idx in u_su_nodes:
                if idx == u:
                    row_map[idx].append(exp_u)
                elif idx == v:
                    row_map[idx].append(exp_v)
                else:
                    row_map[idx].append(0)
            channel_touch_nodes.append({u, v})

    for u in u_su_nodes:
        if not quiver.graph.has_edge(u, u):
            continue
        du = quiver.graph.nodes[u]["data"]
        alg_u = du.algebra
        dim_u = int(du.N)
        raw_w = quiver.graph.edges[u, u].get("weight", 1)
        for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
            raw_w, alg_u
        ):
            if mult_s <= 0:
                continue
            q_eff = abs(int(q_s))
            q_mul = q_eff if q_eff > 0 else 1
            if rep_s == "determinant":
                exp_s = -q_mul * dim_u
            elif (rep_s is None and q_eff > 1) or rep_s in (
                "fundamental",
                "antifundamental",
            ):
                exp_s = -q_mul
            elif rep_s == "antisymmetric":
                exp_s = (
                    0
                    if (dim_u < 2 or (alg_u == "SU" and dim_u == 2 and tr_s))
                    else -2 * q_mul
                )
            elif rep_s == "symmetric":
                exp_s = -2 * q_mul
            else:
                exp_s = 0
            if exp_s == 0:
                continue
            for idx in u_su_nodes:
                row_map[idx].append(exp_s if idx == u else 0)
            channel_touch_nodes.append({u})

    for he in _get_quiver_hyperedges(quiver):
        if int(he.get("multiplicity", 1)) <= 0:
            continue
        if str(he.get("matter", "full")) == "half":
            continue
        nodes_he = he.get("nodes", ())
        charges_he = he.get("charges", (1,) * len(nodes_he))
        reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
        if not nodes_he or any(
            int(quiver.graph.nodes[u_a]["data"].N) <= 0
            or _node_rep_dim_and_index(
                quiver.graph.nodes[u_a]["data"], rep_a, int(q_a)
            )[0]
            <= 0
            for u_a, q_a, rep_a in zip(
                nodes_he, charges_he, reps_he, strict=False
            )
        ):
            continue
        he_exps: dict[int, int] = {}
        for u_a, q_a, rep_a in zip(nodes_he, charges_he, reps_he, strict=False):
            if u_a not in u_su_set:
                continue
            dim_a = int(quiver.graph.nodes[u_a]["data"].N)
            r_norm = _canonicalize_hyperedge_rep(rep_a)
            if r_norm in ("fundamental", "antifundamental"):
                q_eff = (
                    (int(q_a) if int(q_a) != 0 else 1)
                    if r_norm == "fundamental"
                    else (-abs(int(q_a)) if int(q_a) != 0 else -1)
                )
                e_leg = -q_eff
            elif r_norm == "determinant":
                q_eff = int(q_a) if int(q_a) != 0 else 1
                e_leg = -q_eff * dim_a
            elif r_norm in ("antisymmetric", "symmetric"):
                q_eff = int(q_a) if int(q_a) != 0 else 1
                e_leg = (
                    0
                    if (r_norm == "antisymmetric" and dim_a < 2)
                    else -2 * q_eff
                )
            else:
                e_leg = 0
            if e_leg != 0:
                he_exps[u_a] = he_exps.get(u_a, 0) + e_leg
        if not any(v != 0 for v in he_exps.values()):
            continue
        for idx in u_su_nodes:
            row_map[idx].append(he_exps.get(idx, 0))
        channel_touch_nodes.append(set(nodes_he))

    return row_map, channel_touch_nodes, len(channel_touch_nodes)


def _select_rref_baryonic_orbits(
    quiver: Any,
    su_orbits: Sequence[tuple[int, ...]],
    active_u_gauge_nodes: Sequence[int],
    constraint_exp_rows: Sequence[Sequence[int]] | None = None,
    folded_flavor_nodes: set[int] | None = None,
    all_cc_u: set[int] | None = None,
) -> list[tuple[int, ...]]:
    """Select linearly independent `"SU"` baryonic orbits over `Q` via RREF.

    Forms the covered `U(1)` row-space `W_covered` over `Q` spanned by
    continuous gauged `"U"` gauge directions and unfolded `"[U(M)]"` flavor
    nodes, then greedily adjoins `"SU"` gauge node (or permutation-orbit)
    charge rows in ascending representative order whenever `sp.Matrix.rank()`
    strictly increases.

    Args:
        quiver (Any): `Quiver` instance.
        su_orbits (Sequence[tuple[int, ...]]): Candidate `"SU"` gauge node
            orbits ordered by ascending representative index `orb[0]`.
        active_u_gauge_nodes (Sequence[int]): Non-decoupled `"U"` gauge node
            indices prior to `lattice_constraints`.
        constraint_exp_rows (Sequence[Sequence[int]] | None, optional):
            Integer determinant constraint rows aligned with
            `active_u_gauge_nodes`. Defaults to `None`.
        folded_flavor_nodes (set[int] | None, optional): Unitary flavor nodes
            folded to `SO(N_f)` by charge conjugation. Defaults to `None`.
        all_cc_u (set[int] | None, optional): Unitary/special-unitary gauge
            nodes subject to discrete `Z_2` charge conjugation. Defaults to
            `None`.

    Returns:
        list[tuple[int, ...]]: Selected `"SU"` orbits carrying independent
        baryonic `U(1)_B` fugacities `b{rep}`.
    """
    if not su_orbits:
        return []
    row_map, channel_touch_nodes, n_cols = _build_higgs_abelian_charge_rows(
        quiver
    )
    if n_cols == 0:
        return []

    folded_f = folded_flavor_nodes or set()
    cc_nodes = all_cc_u or set()
    covered_rows: list[list[int]] = []

    if cc_nodes:
        for c_idx, touched in enumerate(channel_touch_nodes):
            if touched & cc_nodes:
                unit_r = [0] * n_cols
                unit_r[c_idx] = 1
                covered_rows.append(unit_r)

    u_rows = [
        row_map[u_g]
        for u_g in active_u_gauge_nodes
        if u_g in row_map
    ]
    if constraint_exp_rows and u_rows and len(u_rows) == len(
        active_u_gauge_nodes
    ):
        null_vecs = sp.Matrix(constraint_exp_rows).nullspace()
        for nv in null_vecs:
            lcm_den = 1
            for entry in nv:
                rat_e = sp.Rational(entry)
                lcm_den = math.lcm(lcm_den, int(rat_e.q))
            coeffs_z = [int(sp.Rational(entry) * lcm_den) for entry in nv]
            comb = [
                sum(
                    coeffs_z[j_i] * u_rows[j_i][c_i]
                    for j_i in range(len(u_rows))
                )
                for c_i in range(n_cols)
            ]
            if any(v != 0 for v in comb):
                covered_rows.append(comb)
    else:
        for r_u in u_rows:
            if any(v != 0 for v in r_u):
                covered_rows.append(list(r_u))

    for idx in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[idx]["data"]
        if (
            nd.is_flavor
            and nd.algebra == "U"
            and int(nd.N) > 0
            and idx not in folded_f
            and idx in row_map
        ):
            r_f = row_map[idx]
            if any(v != 0 for v in r_f):
                covered_rows.append(list(r_f))

    cur_rank = int(sp.Matrix(covered_rows).rank()) if covered_rows else 0
    selected: list[tuple[int, ...]] = []
    for orb in su_orbits:
        if any(u_o in cc_nodes for u_o in orb):
            continue
        q_orb = [
            sum(row_map.get(u_o, [0] * n_cols)[c_i] for u_o in orb)
            for c_i in range(n_cols)
        ]
        if not any(v != 0 for v in q_orb):
            continue
        nxt_rank = int(sp.Matrix([*covered_rows, q_orb]).rank())
        if nxt_rank > cur_rank:
            selected.append(orb)
            covered_rows.append(q_orb)
            cur_rank = nxt_rank
    return selected


def _primitive_constraint_rows(
    norm_constraints: Sequence[dict[int, int]],
) -> list[dict[int, int]]:
    """Divide each normalized constraint weight map by its integer GCD.

    Args:
        norm_constraints (Sequence[dict[int, int]]): Linearly independent
            constraint maps `{node_idx: coeff}`.

    Returns:
        list[dict[int, int]]: Primitive integer constraint maps matching
        Coulomb's rational hyperplane `sum_u c_u tr(m_u) = 0`.
    """
    out: list[dict[int, int]] = []
    for w_map in norm_constraints:
        vals = [abs(int(v)) for v in w_map.values() if int(v) != 0]
        if not vals:
            continue
        g_val = vals[0]
        for v in vals[1:]:
            g_val = math.gcd(g_val, v)
        out.append({u: int(c) // g_val for u, c in w_map.items() if c != 0})
    return out


def _project_wreathed_cycle_constraints(
    quiver: Any,
    norm_constraints: Sequence[dict[int, int]],
    active_u_cycles: Sequence[tuple[int, ...]],
    cyc_diag_sign: dict[tuple[int, ...], dict[int, int]],
    u_all_nodes: Sequence[int],
) -> list[list[int]]:
    """Project node determinant constraints onto wreathed cycle monodromies.

    For each active `U(N)` gauge cycle `C` with monodromy variable
    `x_C = prod_{u in C} z_u^{s_{C, u}}`, computes an integer generator matrix
    for the annihilator lattice `{k in Z^m : Pi^T k in rowspace_Z(M)}` of the
    monodromy image subgroup `Pi(T_constr)` via unimodular Smith Normal Form.
    On individually `Gamma`-invariant constraint rows, this divides each cycle
    sum `sum_{u in C} s_{C, u} w_u N_u` by `len(C)`.

    Args:
        quiver (Any): `Quiver` instance.
        norm_constraints (Sequence[dict[int, int]]): Primitive node constraint
            weight maps `{node_idx: coeff}`.
        active_u_cycles (Sequence[tuple[int, ...]]): Active `U(N)` gauge cycles
            carrying free `U(1)` monodromy symbols.
        cyc_diag_sign (dict[tuple[int, ...], dict[int, int]]): Per-node
            monodromy signs `s_{C, u} in {-1, +1}` along each cycle.
        u_all_nodes (Sequence[int]): Non-decoupled `U(N)` gauge nodes.

    Returns:
        list[list[int]]: Integer constraint rows over `active_u_cycles`.
    """
    m_cyc = len(active_u_cycles)
    r_rows = len(norm_constraints)
    n_u = len(u_all_nodes)
    if m_cyc == 0 or r_rows == 0 or n_u == 0:
        return []
    u_pos = {u_g: idx for idx, u_g in enumerate(u_all_nodes)}
    pi_cols = [[0] * m_cyc for _ in range(n_u)]
    for j_idx, cyc_c in enumerate(active_u_cycles):
        s_map = cyc_diag_sign[cyc_c]
        for u_c in cyc_c:
            if u_c in u_pos:
                pi_cols[u_pos[u_c]][j_idx] = int(s_map[u_c])
    m_cols = [
        [
            -int(w_map.get(u_g, 0))
            * int(quiver.graph.nodes[u_g]["data"].N)
            for w_map in norm_constraints
        ]
        for u_g in u_all_nodes
    ]
    a_mat = [pi_cols[u_i] + m_cols[u_i] for u_i in range(n_u)]
    diag_d, w_mat = _integer_smith_normal_form(a_mat)
    rows = [
        [w_mat[j_idx][c_idx] for j_idx in range(m_cyc)]
        for c_idx in range(len(diag_d), m_cyc + r_rows)
    ]
    return [row for row in rows if any(val != 0 for val in row)]


def _solve_torus_lattice_constraints(
    exp_rows: list[list[int]],
    u1_syms: list[sp.Symbol],
    prefix: str = "_xt",
) -> tuple[
    dict[sp.Symbol, sp.Expr], list[sp.Symbol], dict[sp.Symbol, int], int
]:
    """Parametrize constrained `U(1)^m` torus via unimodular Smith Normal Form.

    Args:
        exp_rows (list[list[int]]): Integer exponent matrix `M` (`k x m`) for
            `prod_j u1_syms[j]^(M[i][j]) = 1`.
        u1_syms (list[sp.Symbol]): Active `U(1)` gauge fugacity symbols.
        prefix (str, optional): Symbol prefix for SNF torus coordinates.
            Defaults to `"_xt"`.

    Returns:
        tuple: `(subs_map, kept_syms, sym_moduli, rank_m)` where `subs_map`
        expresses each `u1_syms[j]` in `kept_syms`, `sym_moduli` records
        cyclic root-of-unity orders `d_a > 1` for discrete torsion factors,
        and `rank_m` is the number of continuous `U(1)` directions eliminated.
    """
    if not exp_rows or not u1_syms:
        return {}, list(u1_syms), {}, 0
    diag_d, w_mat = _integer_smith_normal_form(exp_rows)
    rank_m = len(diag_d)
    if rank_m == 0:
        return {}, list(u1_syms), {}, 0
    m_cols = len(u1_syms)
    tilde_exprs: list[sp.Expr] = []
    kept_syms: list[sp.Symbol] = []
    sym_moduli: dict[sp.Symbol, int] = {}
    for a_idx in range(m_cols):
        if a_idx < rank_m:
            d_val = diag_d[a_idx]
            if d_val == 1:
                tilde_exprs.append(sp.Integer(1))
            else:
                s_a = sp.Symbol(f"{prefix}{a_idx}")
                tilde_exprs.append(s_a)
                kept_syms.append(s_a)
                sym_moduli[s_a] = d_val
        else:
            s_a = sp.Symbol(f"{prefix}{a_idx}")
            tilde_exprs.append(s_a)
            kept_syms.append(s_a)

    subs_map: dict[sp.Symbol, sp.Expr] = {}
    for j_idx, orig_sym in enumerate(u1_syms):
        expr_j = sp.Integer(1)
        for a_idx in range(m_cols):
            p_ja = w_mat[j_idx][a_idx]
            if p_ja != 0 and tilde_exprs[a_idx] != 1:
                expr_j *= tilde_exprs[a_idx] ** p_ja
        subs_map[orig_sym] = expr_j
    return subs_map, kept_syms, sym_moduli, rank_m


def _divide_poly_series_exact(ps: PolySeries, denom: int) -> PolySeries:
    """Divide a `PolySeries` by positive integer `denom` preserving exact types.

    Args:
        ps (PolySeries): Input polynomial series accumulator.
        denom (int): Positive integer sector count divisor.

    Returns:
        PolySeries: Divided polynomial series with exact `int` or `Fraction`
        entries whenever inputs are exact integers or rationals.
    """
    from fractions import Fraction

    if denom == 1:
        return ps
    new_coeffs: list[dict[tuple[int, ...], Any]] = []
    for c_dict in ps.coeffs:
        if not c_dict:
            new_coeffs.append({})
            continue
        d_out: dict[tuple[int, ...], Any] = {}
        for k, v in c_dict.items():
            if isinstance(v, int):
                if v != 0:
                    d_out[k] = (
                        v // denom if v % denom == 0 else Fraction(v, denom)
                    )
            elif isinstance(v, Fraction):
                if v != 0:
                    nv = v / denom
                    d_out[k] = int(nv.numerator) if nv.denominator == 1 else nv
            else:
                nv_f = v / denom
                if abs(nv_f) > _ZERO_PRUNE_TOL:
                    d_out[k] = nv_f
        new_coeffs.append(d_out)
    out_ps = PolySeries(
        new_coeffs,
        ps.order,
        ps.min_free_gb,
        ps.max_terms,
        fugacities=ps.fugacities,
        max_mem_gb=ps.max_mem_gb,
    )
    return ps._copy_limits_to(out_ps)


def _validate_higgs_res_orders(
    res_orders: Sequence[ResPoly | None],
    *,
    any_refined: bool,
    fugacities: Any,
    hb_val_bare: int | None,
    order: int,
    double_charge: bool,
    prefix: str,
    warn: bool,
) -> bool:
    """Validate evaluated Higgs `ResPoly` coefficients for incomplete Higgsing.

    Args:
        res_orders (Sequence[ResPoly | None]): Half-integer R-charge `ResPoly`
            coefficients prior to `free_hypers` convolution.
        any_refined (bool): Whether flavor fugacities remain refined.
        fugacities (Any): User-supplied custom fugacity mapping or `None`.
        hb_val_bare (int | None): Naive quaternionic Higgs dimension
            `n_H - n_V` excluding decoupled `free_hypers`, or `None`.
        order (int): Requested expansion order in `t`.
        double_charge (bool): Whether `double_charge` grading is active.
        prefix (str): Diagnostic prefix (`"Higgs branch Hilbert series"` or
            `"Wreathed Higgs branch Hilbert series"`).
        warn (bool): Whether to emit `MqtoolsWarning` on failure.

    Returns:
        bool: `True` when all physical positivity and dimension checks pass;
        `False` when incomplete Higgsing is detected.
    """
    real_unrefs: list[tuple[int, float]] = []
    for i, p in enumerate(res_orders):
        if not p:
            continue
        unref_val = (
            p.get_constant_term()
            if not any_refined
            else sum(p.data_dict.values())
        )
        if isinstance(unref_val, (int, float, complex, sp.Number)) or hasattr(
            unref_val, "numerator"
        ):
            real_v = (
                complex(unref_val).real
                if isinstance(unref_val, complex)
                else float(unref_val)
            )
            if real_v < _NEG_SYZYGY_TOL:
                t_deg = sp.Integer(i) if double_charge else sp.Rational(i, 2)
                _emit_user_warning(
                    f"{prefix} contains a negative "
                    f"unrefined coefficient ({round(real_v)}) at t^({t_deg}): "
                    "F-term syzygy over-subtraction indicates incomplete "
                    "Higgsing on a subquiver, so the Molien--Weyl integral is "
                    "not physically valid.",
                    warn=warn,
                    stacklevel=4,
                )
                return False
            real_unrefs.append((i, real_v))

        if any_refined and fugacities is None:
            for exp_tup, c_val in p.data_dict.items():
                if isinstance(
                    c_val, (int, float, complex, sp.Number)
                ) or hasattr(c_val, "numerator"):
                    c_real = (
                        complex(c_val).real
                        if isinstance(c_val, complex)
                        else float(c_val)
                    )
                    if c_real < _NEG_SYZYGY_TOL:
                        t_deg = (
                            sp.Integer(i)
                            if double_charge
                            else sp.Rational(i, 2)
                        )
                        c_disp = (
                            round(c_real)
                            if abs(c_real - round(c_real)) < 1e-6
                            else round(c_real, 6)
                        )
                        _emit_user_warning(
                            f"{prefix} contains a negative refined Laurent "
                            f"coefficient ({c_disp}) at weight {exp_tup} and "
                            f"t^({t_deg}): F-term syzygy over-subtraction "
                            "indicates incomplete Higgsing, so the "
                            "Molien--Weyl integral is not physically valid.",
                            warn=warn,
                            stacklevel=4,
                        )
                        return False

    if hb_val_bare == 0 and order >= 1:
        for i, real_v in real_unrefs:
            if i >= 1 and real_v > -_NEG_SYZYGY_TOL:
                t_deg = sp.Integer(i) if double_charge else sp.Rational(i, 2)
                _emit_user_warning(
                    f"{prefix} has naive quaternionic Higgs dimension "
                    f"n_H - n_V == 0 but non-zero coefficient at t^({t_deg}), "
                    "indicating an unbroken continuous gauge subgroup "
                    "(incomplete Higgsing); the Molien--Weyl integral is not "
                    "physically valid.",
                    warn=warn,
                    stacklevel=4,
                )
                return False

    return True


def _scalar_to_exact_sympy(val: Any) -> int | sp.Expr:
    """Convert an unrefined scalar coefficient to an exact `int` or `Rational`.

    Args:
        val (Any): Scalar coefficient (`int`, `Fraction`, `float`, `complex`,
            or `sp.Basic`).

    Returns:
        int | sp.Expr: Exact Python `int` or SymPy `Rational`.
    """
    from fractions import Fraction

    if isinstance(val, int):
        return val
    if isinstance(val, sp.Integer):
        return int(val)
    if isinstance(val, Fraction):
        if val.denominator == 1:
            return int(val.numerator)
        return sp.Rational(val.numerator, val.denominator)
    if isinstance(val, sp.Rational):
        return int(val) if val.q == 1 else val
    val_r = val.real if isinstance(val, complex) else float(val)
    if abs(val_r - round(val_r)) < _INT_ROUND_TOL:
        return int(round(val_r))
    return sp.nsimplify(val_r, rational=True, tolerance=_INT_ROUND_TOL)


def _compute_flipped_edge_sign_cosets(
    quiver: Any,
    group_perms: list[dict[int, int]],
    prim_constraints: Sequence[dict[int, int]],
) -> list[frozenset[tuple[int, int]]]:
    """Compute central `Z_2` edge-sign cosets needed for symplectic closure.

    For each `g in Gamma`, an undirected `same_sign` complex edge orbit `O`
    with `flipped=True` lifts via `(X, Y) |-> (Y, -X)`, whose `2 * |O|`-th
    power multiplies every edge in `O` by `-1`. When that `-1` action does not
    lie in the continuous/discrete gauge group `G`, closing `<hat{Gamma}> / G`
    adjoins the `F_2` coset generated by the obstructed orbit indicators.

    Args:
        quiver (Any): `Quiver` instance.
        group_perms (list[dict[int, int]]): Vertex permutation maps of `Gamma`.
        prim_constraints (Sequence[dict[int, int]]): Primitive `U(N)`
            determinant constraint maps.

    Returns:
        list[frozenset[tuple[int, int]]]: Edge-sign subsets representing the
        quotient subgroup `Sigma <= F_2^E / (F_2^E cap G)`, starting with
        `frozenset()`.
    """
    symp_edges: list[tuple[int, int, int, int]] = []
    for u, v, data_edge in quiver.graph.edges(data=True):
        if u == v:
            continue
        u0, v0 = (u, v) if u < v else (v, u)
        du = quiver.graph.nodes[u0]["data"]
        dv = quiver.graph.nodes[v0]["data"]
        if (
            du.algebra in _ORTHOSYMP_SELF_DUAL_ALGS
            and dv.algebra in _ORTHOSYMP_SELF_DUAL_ALGS
        ):
            continue
        chans = _unpack_edge_channels(
            data_edge.get("weight", 1), u0, v0, du.is_flavor, dv.is_flavor
        )
        pos_chans = [
            (abs(qu), abs(qv))
            for m_e, qu, qv in chans
            if m_e > 0 and (qu * qv) > 0
        ]
        if pos_chans:
            symp_edges.append((u0, v0, pos_chans[0][0], pos_chans[0][1]))

    symp_edges.sort()
    if not symp_edges:
        return [frozenset()]

    edge_keys = [(u0, v0) for u0, v0, _, _ in symp_edges]
    edge_idx = {ek: idx for idx, ek in enumerate(edge_keys)}
    n_edges = len(edge_keys)

    # Identify gauge nodes u where -I_{N_u} lies in G_u:
    # U(N) (any N >= 1), SU(even), USp(2r), SO(even), O(N).
    central_z2_nodes: list[int] = []
    for idx_n in sorted(quiver.graph.nodes()):
        nd = quiver.graph.nodes[idx_n]["data"]
        if nd.is_flavor or int(nd.N) <= 0:
            continue
        alg = nd.algebra
        n_dim = int(nd.N)
        gf = getattr(nd, "global_form", None)
        if (
            alg == "U"
            or (alg == "SU" and n_dim % 2 == 0)
            or alg == "USp"
            or (
                alg == "SO"
                and (n_dim % 2 == 0 or gf in _DISCONNECTED_ORTHO_FORMS)
            )
        ):
            central_z2_nodes.append(idx_n)

    # Build F_2 subspace of gauge-absorbable edge signs (det=1 mod 2)
    # Parameterize s in F_2^{central_z2_nodes}: sum_u (c_u N_u) s_u = 0 mod 2
    n_z2 = len(central_z2_nodes)
    z2_pos = {u: i for i, u in enumerate(central_z2_nodes)}

    def _f2_insert(basis: dict[int, int], vec: int) -> bool:
        """Insert bitmask `vec` into an `F_2` echelon basis dictionary.

        Args:
            basis (dict[int, int]): Mapping `{pivot_bit: basis_mask}`.
            vec (int): Candidate integer bitmask vector.

        Returns:
            bool: `True` if `vec` was linearly independent and inserted.
        """
        cur = vec
        for piv_bit in sorted(basis.keys(), reverse=True):
            if (cur >> piv_bit) & 1:
                cur ^= basis[piv_bit]
        if cur == 0:
            return False
        top_bit = cur.bit_length() - 1
        basis[top_bit] = cur
        return True

    def _f2_reduce(basis: dict[int, int], vec: int) -> int:
        """Reduce bitmask `vec` modulo an `F_2` echelon basis dictionary.

        Args:
            basis (dict[int, int]): Mapping `{pivot_bit: basis_mask}`.
            vec (int): Candidate integer bitmask vector.

        Returns:
            int: Reduced bitmask remainder (`0` iff in the span of `basis`).
        """
        cur = vec
        for piv_bit in sorted(basis.keys(), reverse=True):
            if (cur >> piv_bit) & 1:
                cur ^= basis[piv_bit]
        return cur

    # Constraint equations on s in F_2^{n_z2}
    c_basis: dict[int, int] = {}
    for w_map in prim_constraints:
        mask_c = 0
        for u_c, q_c in w_map.items():
            if u_c in z2_pos:
                n_u = int(quiver.graph.nodes[u_c]["data"].N)
                if (q_c * n_u) % 2 != 0:
                    mask_c |= 1 << z2_pos[u_c]
        _f2_insert(c_basis, mask_c)

    # Nullspace generators of c_basis in F_2^{n_z2}, mapped to F_2^{n_edges}
    piv_cols = set(c_basis.keys())
    gauge_edge_basis: dict[int, int] = {}
    for free_col in range(n_z2):
        if free_col in piv_cols:
            continue
        s_vec = 1 << free_col
        for piv_col in sorted(piv_cols):
            row_m = c_basis[piv_col]
            parity = bin(row_m & s_vec).count("1") % 2
            if parity:
                s_vec |= 1 << piv_col
        e_mask = 0
        for idx_e, (u0, v0, qa, qb) in enumerate(symp_edges):
            su = (s_vec >> z2_pos[u0]) & 1 if u0 in z2_pos else 0
            sv = (s_vec >> z2_pos[v0]) & 1 if v0 in z2_pos else 0
            if (qa * su + qb * sv) % 2 != 0:
                e_mask |= 1 << idx_e
        _f2_insert(gauge_edge_basis, e_mask)

    # Collect flipped-orbit edge masks per g in Gamma (and close under Gamma)
    coset_basis: dict[int, int] = dict(gauge_edge_basis)
    coset_gens: list[int] = []
    queue_masks: list[int] = []
    all_nodes_sorted = sorted(quiver.graph.nodes())
    for p_g in group_perms:
        ord_g = 1
        vis_v: set[int] = set()
        for u_v in all_nodes_sorted:
            if u_v not in vis_v and u_v in p_g:
                c_len = 0
                cur_v = u_v
                while cur_v not in vis_v:
                    vis_v.add(cur_v)
                    cur_v = p_g[cur_v]
                    c_len += 1
                if c_len > 1:
                    ord_g = math.lcm(ord_g, c_len)

        m_elem = 0
        vis_e: set[tuple[int, int]] = set()
        for ek in edge_keys:
            if ek in vis_e:
                continue
            cu, cv = ek
            orb_e: list[tuple[int, int]] = []
            flipped = False
            while True:
                k_cur = (min(cu, cv), max(cu, cv))
                vis_e.add(k_cur)
                orb_e.append(k_cur)
                cu, cv = p_g[cu], p_g[cv]
                if (min(cu, cv), max(cu, cv)) == ek:
                    if cu == ek[1] and cv == ek[0]:
                        flipped = True
                    break
            if flipped:
                l_dir_e = 2 * len(orb_e)
                if (ord_g // l_dir_e) % 2 == 1:
                    for k_o in orb_e:
                        if k_o in edge_idx:
                            m_elem ^= 1 << edge_idx[k_o]
        if m_elem != 0 and _f2_reduce(coset_basis, m_elem) != 0:
            _f2_insert(coset_basis, m_elem)
            coset_gens.append(m_elem)
            queue_masks.append(m_elem)

    while queue_masks:
        cur_m = queue_masks.pop()
        for p_g in group_perms:
            img_m = 0
            for idx_e, (u0, v0) in enumerate(edge_keys):
                if (cur_m >> idx_e) & 1:
                    k_img = (min(p_g[u0], p_g[v0]), max(p_g[u0], p_g[v0]))
                    if k_img in edge_idx:
                        img_m |= 1 << edge_idx[k_img]
            if _f2_reduce(coset_basis, img_m) != 0:
                _f2_insert(coset_basis, img_m)
                coset_gens.append(img_m)
                queue_masks.append(img_m)

    if not coset_gens:
        return [frozenset()]

    out_cosets: list[frozenset[tuple[int, int]]] = []
    for bits in itertools.product((0, 1), repeat=len(coset_gens)):
        comb = 0
        for b_val, g_m in zip(bits, coset_gens, strict=False):
            if b_val:
                comb ^= g_m
        out_cosets.append(
            frozenset(
                edge_keys[idx_e]
                for idx_e in range(n_edges)
                if (comb >> idx_e) & 1
            )
        )
    return out_cosets


def _node_rep_character(
    alg: str,
    fam: str,
    rk: int,
    eps: int,
    dim_n: int,
    na_vars: Sequence[sp.Expr],
    x_var: sp.Expr,
    rep_kind: str,
    q_leg: int,
    slansky: bool,
    is_o_minus: bool = False,
    conjugate: bool = False,
) -> sp.Expr:
    """Return the character polynomial of a hyperedge leg representation.

    Args:
        alg (str): Node Lie algebra family (`"U"`, `"SU"`, `"SO"`, `"USp"`,
            `"G2"`, `"F4"`, `"E6"`, `"E7"`, or `"E8"`).
        fam (str): Cartan family letter (`"A"`..`"G"`).
        rk (int): Semi-simple Cartan rank.
        eps (int): Orthogonal parity (`0` or `1`).
        dim_n (int): Defining representation dimension `N`.
        na_vars (Sequence[sp.Expr]): Non-abelian fugacity symbols.
        x_var (sp.Expr): Abelian `U(1)` fugacity symbol (or `1`).
        rep_kind (str): Canonical representation name (`"fundamental"`,
            `"antifundamental"`, `"adjoint"`, `"antisymmetric"`,
            `"symmetric"`, or `"determinant"`).
        q_leg (int): Integer charge multiplier on the hyperedge leg.
        slansky (bool): Whether to use Slansky Dynkin label ordering.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.
        conjugate (bool, optional): If `True`, return the dual/conjugate
            representation character. Defaults to `False`.

    Returns:
        sp.Expr: Symbolic character polynomial over `na_vars` and `x_var`.
    """
    from mqtools.core import _canonicalize_hyperedge_rep

    rep_norm = _canonicalize_hyperedge_rep(rep_kind)
    if rep_norm in ("fundamental", "antifundamental"):
        q_eff = (
            (int(q_leg) if int(q_leg) != 0 else 1)
            if rep_norm == "fundamental"
            else (-abs(int(q_leg)) if int(q_leg) != 0 else -1)
        )
        if conjugate:
            q_eff = -q_eff
        r_sub = "fundamental" if q_eff >= 0 else "antifundamental"
        u1_fac = (
            x_var ** (-q_eff)
            if (alg in ("U", "SU") and x_var is not None)
            else sp.Integer(1)
        )
        return u1_fac * _node_fund_character(
            alg, fam, rk, eps, na_vars, r_sub, slansky, is_o_minus, q_leg=q_eff
        )

    if rep_norm == "adjoint":
        return _node_adj_character(
            alg,
            fam,
            rk,
            eps,
            na_vars,
            include_u1=(alg == "U"),
            slansky=slansky,
            is_o_minus=is_o_minus,
        )

    if rep_norm == "determinant":
        q_eff = int(q_leg) if int(q_leg) != 0 else 1
        if conjugate:
            q_eff = -q_eff
        if alg in ("U", "SU"):
            return (
                x_var ** (-q_eff * dim_n)
                if x_var is not None
                else sp.Integer(1)
            )
        if alg == "SO":
            return (
                _W_ORTHO_SIGN
                if (is_o_minus and q_eff % 2 != 0)
                else sp.Integer(1)
            )
        return sp.Integer(1)

    if rep_norm == "antisymmetric":
        q_eff = int(q_leg) if int(q_leg) != 0 else 1
        if conjugate:
            q_eff = -q_eff
        if alg in ("U", "SU"):
            u1_fac = (
                x_var ** (-2 * q_eff)
                if x_var is not None
                else sp.Integer(1)
            )
            if dim_n < 2:
                return sp.Integer(0)
            if dim_n == 2:
                return u1_fac
            dyn = (
                [0, 1] + [0] * (rk - 2)
                if q_eff >= 0
                else [0] * (rk - 2) + [1, 0]
            )
            if slansky:
                dyn = list(dynkin_bourbaki_to_slansky(f"A{rk}", tuple(dyn)))
            return (
                u1_fac
                * irrep_character(f"A{rk}", dyn, na_vars, slansky=slansky).expr
            )
        if alg == "USp":
            asym_u = sp.Integer(0)
            if rk >= 2:
                dyn_c = [0, 1] + [0] * (rk - 2)
                if slansky:
                    dyn_c = list(
                        dynkin_bourbaki_to_slansky(f"C{rk}", tuple(dyn_c))
                    )
                asym_u += irrep_character(
                    f"C{rk}", dyn_c, na_vars, slansky=slansky
                ).expr
            if rk >= 1:
                asym_u += 1
            return asym_u
        if alg in _EXCEPTIONAL_ALGEBRAS:
            return _exceptional_rank2_character(
                alg,
                fam,
                rk,
                na_vars,
                "antisymmetric",
                False,
                slansky,
                conjugate=(q_eff < 0),
            )
        return _node_adj_character(
            alg, fam, rk, eps, na_vars, False, slansky, is_o_minus
        )

    if rep_norm == "symmetric":
        q_eff = int(q_leg) if int(q_leg) != 0 else 1
        if conjugate:
            q_eff = -q_eff
        if alg in ("U", "SU"):
            u1_fac = (
                x_var ** (-2 * q_eff)
                if x_var is not None
                else sp.Integer(1)
            )
            if dim_n == 1:
                return u1_fac
            dyn = [2] + [0] * (rk - 1) if q_eff >= 0 else [0] * (rk - 1) + [2]
            if slansky:
                dyn = list(dynkin_bourbaki_to_slansky(f"A{rk}", tuple(dyn)))
            return (
                u1_fac
                * irrep_character(f"A{rk}", dyn, na_vars, slansky=slansky).expr
            )
        if alg == "SO":
            return _node_sym_character(
                fam, rk, eps, dim_n, na_vars, False, slansky, is_o_minus
            )
        if alg in _EXCEPTIONAL_ALGEBRAS:
            return _exceptional_rank2_character(
                alg,
                fam,
                rk,
                na_vars,
                "symmetric",
                False,
                slansky,
                conjugate=(q_eff < 0),
            )
        return _node_adj_character(
            alg, fam, rk, eps, na_vars, False, slansky, is_o_minus
        )

    return sp.Integer(1)


def _node_haar_measure(
    alg: str,
    rank: int,
    eps: int,
    dim_n: int,
    prefix: str,
    slansky: bool,
    is_o_minus: bool = False,
) -> sp.Expr:
    """Return the Weyl Haar measure polynomial for a gauge node or cycle.

    Args:
        alg (str): Node Lie algebra family.
        rank (int): Node rank parameter.
        eps (int): Orthogonal parity (`0` or `1`).
        dim_n (int): Defining representation dimension `N`.
        prefix (str): Fugacity variable prefix (e.g. `f"y{idx}"`).
        slansky (bool): Whether to use Slansky Dynkin label ordering.
        is_o_minus (bool, optional): Whether the node is evaluated in its
            disconnected `O_-(N)` component. Defaults to `False`.

    Returns:
        sp.Expr: Symbolic Haar measure polynomial.
    """
    if is_o_minus:
        if eps == 1:
            if rank <= 0:
                return sp.Integer(1)
            h, _ = haar_measure(
                "SO", rank, 1, fugacity_prefix=prefix, slansky=slansky
            )
            return h.expr
        if rank <= 1:
            return sp.Integer(1)
        h, _ = haar_measure(
            "USp", rank - 1, 0, fugacity_prefix=prefix, slansky=slansky
        )
        return h.expr

    if alg in ("U", "SU"):
        if dim_n > 1:
            h, _ = haar_measure(
                "SU", dim_n, eps, fugacity_prefix=prefix, slansky=slansky
            )
            return h.expr
    elif alg in ("USp", "SO") and rank > 0:
        h, _ = haar_measure(
            alg, rank, eps, fugacity_prefix=prefix, slansky=slansky
        )
        return h.expr
    elif alg in _EXCEPTIONAL_ALGEBRAS and rank > 0:
        h, _ = haar_measure(
            alg[0], rank, 0, fugacity_prefix=prefix, slansky=slansky
        )
        return h.expr
    return sp.Integer(1)


def _unitary_cc_eigs(
    dim_n: int,
    na_vars: Sequence[sp.Expr],
) -> list[sp.Expr]:
    """Return canonical eigenvalues of `D(y)` on the `U/SU` conjugation coset.

    Args:
        dim_n (int): Defining unitary dimension `N`.
        na_vars (Sequence[sp.Expr]): Fixed-subtorus fugacity symbols of length
            `floor(N / 2)`.

    Returns:
        list[sp.Expr]: Paired eigenvalues `[y_1, 1/y_1, ..., y_r, 1/y_r]`
        (appended by `1` when `N` is odd).
    """
    eigs: list[sp.Expr] = []
    for y_v in na_vars:
        eigs.append(y_v)
        eigs.append(sp.Integer(1) / y_v)
    if dim_n % 2 == 1:
        eigs.append(sp.Integer(1))
    return eigs


def _unitary_cc_haar_measure(
    alg: str,
    dim_n: int,
    na_vars: Sequence[sp.Expr],
) -> sp.Expr:
    """Return normalized Weyl Haar measure on the `(U(N) or SU(N)) * tau` coset.

    Args:
        alg (str): Gauge algebra (`"U"` or `"SU"`).
        dim_n (int): Defining unitary dimension `N`.
        na_vars (Sequence[sp.Expr]): Fixed-subtorus fugacity symbols of length
            `floor(N / 2)`.

    Returns:
        sp.Expr: Normalized Laurent polynomial Haar measure over `na_vars`.
    """
    r_cc = dim_n // 2
    if r_cc <= 0:
        return sp.Integer(1)
    eigs = _unitary_cc_eigs(dim_n, na_vars)
    prod_so = sp.Integer(1)
    zero_count = 0
    for i in range(dim_n):
        for j in range(i + 1, dim_n):
            term = sp.simplify(eigs[i] * eigs[j])
            if term == 1 and zero_count < r_cc:
                zero_count += 1
            else:
                prod_so *= 1 - term
    prod_sym = sp.Integer(1)
    for i in range(dim_n):
        for j in range(i, dim_n):
            prod_sym *= 1 + sp.simplify(eigs[i] * eigs[j])
    if alg == "SU":
        prod_sym = sp.Rational(1, 2) * prod_sym
    raw_expr = sp.expand(prod_so * prod_sym)
    sym_vars = [v for v in na_vars if isinstance(v, sp.Symbol)]
    if not sym_vars:
        return sp.Integer(1)
    ps = PolySeries.from_sympy(
        raw_expr, sym_vars, t_power=0, num_vars=len(sym_vars), order=0
    )
    c0 = complex(ps.coeffs[0].get(tuple([0] * len(sym_vars)), 1.0)).real
    return sp.expand(raw_expr / sp.Integer(round(c0)))


def _unitary_cc_adj_character(
    alg: str,
    dim_n: int,
    na_vars: Sequence[sp.Expr],
    include_u1: bool,
) -> sp.Expr:
    """Return adjoint character on the `(U(N) or SU(N)) * tau` coset.

    Args:
        alg (str): Gauge algebra (`"U"` or `"SU"`).
        dim_n (int): Defining unitary dimension `N`.
        na_vars (Sequence[sp.Expr]): Fixed-subtorus fugacity symbols of length
            `floor(N / 2)`.
        include_u1 (bool): Whether to retain the overall `u(1)` singlet mode
            (flipped by `-1` under charge conjugation).

    Returns:
        sp.Expr: Symbolic adjoint character over `na_vars` and `_W_ORTHO_SIGN`.
    """
    eigs = _unitary_cc_eigs(dim_n, na_vars)
    adj_plus = sp.Integer(0)
    for i in range(dim_n):
        for j in range(i + 1, dim_n):
            adj_plus += sp.simplify(eigs[i] * eigs[j])
    adj_minus = sp.Integer(0)
    for i in range(dim_n):
        for j in range(i, dim_n):
            adj_minus += sp.simplify(eigs[i] * eigs[j])
    if alg == "SU" or not include_u1:
        adj_minus -= 1
    return sp.expand(adj_plus + _W_ORTHO_SIGN * adj_minus)


def _folded_so_fund_character(
    dim_f: int,
    na_f: Sequence[sp.Expr],
    slansky: bool,
) -> sp.Expr:
    """Return `SO(N_f)` vector character for a folded unitary flavor node.

    Args:
        dim_f (int): Original unitary flavor dimension `N_f`.
        na_f (Sequence[sp.Expr]): Folded flavor fugacities of length
            `floor(N_f / 2)`.
        slansky (bool): Whether to use Slansky Dynkin label ordering.

    Returns:
        sp.Expr: Fundamental character of `SO(N_f)` over `na_f`.
    """
    rk_f = dim_f // 2
    eps_f = dim_f % 2
    if rk_f <= 0:
        return sp.Integer(1)
    fam_f = "B" if eps_f == 1 else "D"
    return _node_fund_character(
        "SO", fam_f, rk_f, eps_f, na_f, "fundamental", slansky, False
    )


def _is_su2_enhanced_unitary_flavor(
    quiver: Any,
    idx: int,
    he_node_set: set[int],
    blocked_gauge_nodes: set[int] | None = None,
) -> bool:
    """Check whether flavor node `idx` enhances from `U(F)` to `SO(2F)`.

    Args:
        quiver (Any): `Quiver` instance.
        idx (int): Flavor node index.
        he_node_set (set[int]): Set of nodes participating in multi-leg
            hyperedges.
        blocked_gauge_nodes (set[int] | None, optional): Gauge nodes subject
            to discrete charge conjugation (preventing full `SO(2F)` flavor
            refinement). Defaults to `None`.

    Returns:
        bool: `True` when `idx` is a `U(F)` flavor node coupled exclusively via
        unit-charge edges to non-conjugated `SU(2)` gauge nodes.
    """
    if idx in he_node_set or quiver.graph.has_edge(idx, idx):
        return False
    data_idx = quiver.graph.nodes[idx]["data"]
    if not data_idx.is_flavor or data_idx.algebra != "U" or int(data_idx.N) < 1:
        return False
    neighbors = list(quiver.graph.neighbors(idx))
    if not neighbors:
        return False
    blocked = blocked_gauge_nodes or set()
    for nb in neighbors:
        nd_nb = quiver.graph.nodes[nb]["data"]
        if (
            nd_nb.is_flavor
            or nd_nb.N != 2
            or nd_nb.algebra != "SU"
            or nb in blocked
        ):
            return False
        raw_w = quiver.graph.edges[idx, nb].get("weight", 1)
        chans = _unpack_edge_channels(raw_w, idx, nb, True, False)
        if not chans or any(
            abs(q_u) != 1 or abs(q_v) != 1 for m_e, q_u, q_v in chans if m_e > 0
        ):
            return False
    return True


def _validate_cc_subsets_higgs(
    quiver: Any,
    cc_subsets: Sequence[set[int]],
    warn: bool = True,
) -> bool:
    """Validate that charge-conjugation subsets preserve matter pairing.

    Args:
        quiver (Any): `Quiver` instance.
        cc_subsets (Sequence[set[int]]): Expanded `Z_2^k` gauge-node subsets.
        warn (bool, optional): Whether to emit an `MqtoolsWarning` when an
            unsupported partial conjugation is detected. Defaults to `True`.

    Returns:
        bool: `True` if every subset defines a valid hypermultiplet involution,
        `False` otherwise.
    """
    from mqtools.physics import _get_quiver_hyperedges

    for cc_s in cc_subsets:
        if not cc_s:
            continue
        cc_u = {
            u
            for u in cc_s
            if quiver.graph.nodes[u]["data"].algebra in ("U", "SU")
        }
        if not cc_u:
            continue
        for u, v, edata in quiver.graph.edges(data=True):
            if u == v:
                continue
            chans = _unpack_edge_channels(
                edata.get("weight", 1),
                u,
                v,
                quiver.graph.nodes[u]["data"].is_flavor,
                quiver.graph.nodes[v]["data"].is_flavor,
            )
            if not any(m > 0 for m, _, _ in chans):
                continue
            for a, b in ((u, v), (v, u)):
                if a in cc_u and b not in cc_s:
                    nd_b = quiver.graph.nodes[b]["data"]
                    if not nd_b.is_flavor and (
                        nd_b.algebra == "U"
                        or (nd_b.algebra == "SU" and nd_b.N >= 3)
                    ):
                        _emit_user_warning(
                            "Higgs branch discrete_gauging is not valid: "
                            f"charge conjugation on unitary gauge node {a} "
                            f"without conjugating adjacent complex gauge node "
                            f"{b} ({nd_b.label}) breaks bifundamental "
                            "hypermultiplet pairing.",
                            warn=warn,
                            stacklevel=3,
                        )
                        return False
        for he in _get_quiver_hyperedges(quiver):
            if int(he.get("multiplicity", 1)) <= 0:
                continue
            he_nodes = he.get("nodes", ())
            if any(u in cc_u for u in he_nodes):
                for b in he_nodes:
                    nd_b = quiver.graph.nodes[b]["data"]
                    if (
                        not nd_b.is_flavor
                        and b not in cc_s
                        and (
                            nd_b.algebra == "U"
                            or (nd_b.algebra == "SU" and nd_b.N >= 3)
                        )
                    ):
                        _emit_user_warning(
                            "Higgs branch discrete_gauging is not valid: "
                            f"partial charge conjugation across hyperedge "
                            f"{he_nodes} breaks hypermultiplet pairing.",
                            warn=warn,
                            stacklevel=3,
                        )
                        return False
    return True


def _orb_endpoint_char(
    is_cc_w: bool,
    fold_w: bool,
    is_flavor_w: bool,
    alg_w: str,
    fam_w: str,
    rk_w: int,
    eps_w: int,
    dim_w: int,
    na_w: Sequence[sp.Expr],
    x_w: sp.Expr,
    is_om_w: bool,
    slansky: bool,
    p_exp: int,
) -> sp.Expr:
    """Return power-scaled endpoint trace `sum_i e_i^p_exp` along an edge orbit.

    Args:
        is_cc_w (bool): Whether the endpoint cycle lies in the unitary charge
            conjugation coset.
        fold_w (bool): Whether a unitary flavor endpoint is folded to `SO(N_f)`.
        is_flavor_w (bool): Whether the endpoint is a flavor node.
        alg_w (str): Endpoint Lie algebra label.
        fam_w (str): Endpoint Cartan family letter.
        rk_w (int): Endpoint semi-simple Cartan rank.
        eps_w (int): Orthogonal parity indicator (`0` or `1`).
        dim_w (int): Defining representation dimension `N`.
        na_w (Sequence[sp.Expr]): Non-abelian fugacity expressions.
        x_w (sp.Expr): Abelian `U(1)` fugacity expression.
        is_om_w (bool): Whether an orthogonal endpoint is in `O_-(N)`.
        slansky (bool): Whether Slansky Dynkin ordering is active.
        p_exp (int): Net integer torus exponent along the orbit.

    Returns:
        sp.Expr: Symbolic character polynomial over the endpoint fugacities.
    """
    na_syms_w = [s for s in na_w if isinstance(s, sp.Symbol)]
    if is_cc_w:
        return sum(e ** abs(p_exp) for e in _unitary_cc_eigs(dim_w, na_w))
    if is_flavor_w and alg_w in ("U", "SU"):
        c0 = (
            _folded_so_fund_character(dim_w, na_w, slansky)
            if fold_w
            else sp.Integer(dim_w)
        )
        return _scale_char(c0, na_syms_w, abs(p_exp))
    if p_exp == 0:
        return sp.Integer(dim_w)
    rep_k = (
        ("antifundamental" if p_exp > 0 else "fundamental")
        if alg_w in ("U", "SU", "E6")
        else "fundamental"
    )
    c_na = _node_fund_character(
        alg_w, fam_w, rk_w, eps_w, na_w, rep_k, slansky, is_om_w
    )
    return (x_w**p_exp) * _scale_char(c_na, na_syms_w, abs(p_exp))


def _walk_cc_edge_orbit(
    orbit_pairs: Sequence[tuple[int, int]],
    cc_u_nodes: set[int],
    eps_sign: int,
    type1_u: bool,
    type1_v: bool,
    is_flavor_u: bool,
    is_flavor_v: bool,
    rep_u: int,
    rep_v: int,
    start_qt: bool,
    init_sa: int,
    init_sb: int,
) -> tuple[bool, int, int, int]:
    """Propagate one half-hypermultiplet state along an undirected edge orbit.

    Args:
        orbit_pairs (Sequence[tuple[int, int]]): Sequence of `(u_s, v_s)`
            endpoint pairs visited along the undirected edge orbit.
        cc_u_nodes (set[int]): Unitary gauge nodes carrying charge conjugation.
        eps_sign (int): Bilinear pairing sign (`+1` or `-1`) on `Q_tilde -> Q`.
        type1_u (bool): Whether endpoint `u` flips torus charge under `cc`.
        type1_v (bool): Whether endpoint `v` flips torus charge under `cc`.
        is_flavor_u (bool): Whether endpoint `u` is a flavor node.
        is_flavor_v (bool): Whether endpoint `v` is a flavor node.
        rep_u (int): Canonical gauge-cycle representative `cyc_u[0]`.
        rep_v (int): Canonical gauge-cycle representative `cyc_v[0]`.
        start_qt (bool): Initial half-hypermultiplet branch (`False` for `Q`,
            `True` for `Q_tilde`).
        init_sa (int): Initial torus charge on endpoint `u`.
        init_sb (int): Initial torus charge on endpoint `v`.

    Returns:
        tuple[bool, int, int, int]: Final `(in_qt, pow_a, pow_b, phase)`
        monodromy state after `len(orbit_pairs)` steps.
    """
    in_qt = start_qt
    sa = init_sa
    sb = init_sb
    pa = 0
    pb = 0
    ph = 1
    for nu, nv in orbit_pairs:
        if nu in cc_u_nodes or nv in cc_u_nodes:
            if in_qt:
                ph *= eps_sign
                in_qt = False
            else:
                in_qt = True
            if type1_u:
                sa = -sa
            if type1_v:
                sb = -sb
        if is_flavor_u or nu == rep_u:
            pa += sa
        if is_flavor_v or nv == rep_v:
            pb += sb
    return in_qt, pa, pb, ph


def _resolve_custom_flavor_syms(spec: Any, count: int) -> list[sp.Expr]:
    """Coerce a custom flavor fugacity specification into symbols or 1.

    Args:
        spec (Any): Fugacity specification (integer `1`, boolean `False`,
            SymPy expression, string, or sequence).
        count (int): Expected number of fugacity variables.

    Returns:
        list[sp.Expr]: Resolved list of SymPy symbols or `sp.Integer(1)`.
    """
    if spec == 1 or spec is False:
        return [sp.Integer(1)] * count
    if isinstance(spec, sp.Basic):
        return [spec] * count if count > 1 and spec == 1 else [spec]
    if isinstance(spec, str):
        if spec.strip() == "1":
            return [sp.Integer(1)] * count
        if "," in spec or " " in spec:
            parts = [
                p.strip() for p in spec.replace(",", " ").split() if p.strip()
            ]
            return [sp.Integer(1) if p == "1" else sp.Symbol(p) for p in parts]
        if count == 1:
            return [sp.Symbol(spec)]
        return [sp.Symbol(f"{spec}_{i + 1}") for i in range(count)]
    if isinstance(spec, (list, tuple)):
        out = []
        for s in spec:
            if s == 1 or s == "1" or s is False:
                out.append(sp.Integer(1))
            elif isinstance(s, sp.Basic):
                out.append(s)
            else:
                out.append(sp.Symbol(str(s)))
        return out
    return [sp.Symbol(str(spec))]


def _scale_char(
    expr: sp.Expr | SeriesResult,
    vars_list: list[sp.Symbol],
    power: int,
) -> sp.Expr:
    """Substitute each symbol `v` in `vars_list` with `v^power`.

    Args:
        expr (sp.Expr | SeriesResult): Character expression or series result.
        vars_list (list[sp.Symbol]): Fugacity symbols to raise to `power`.
        power (int): Exponent applied to each symbol in `vars_list`.

    Returns:
        sp.Expr: Scaled SymPy character expression.
    """
    raw = expr.expr if isinstance(expr, SeriesResult) else expr
    if power == 1:
        return raw
    subs_map = {v: v**power for v in vars_list if isinstance(v, sp.Symbol)}
    if hasattr(raw, "free_symbols") and _W_ORTHO_SIGN in raw.free_symbols:
        subs_map[_W_ORTHO_SIGN] = (
            sp.Integer(1) if power % 2 == 0 else _W_ORTHO_SIGN
        )
    if not subs_map:
        return raw
    return raw.subs(subs_map)


def _eliminate_gauge_vars(
    factors: list[PolySeries],
    gauge_vars: list[sp.Symbol],
    var_to_idx: dict[sp.Symbol, int],
    var_moduli: dict[int, int] | None = None,
    verbose: bool = False,
) -> list[PolySeries]:
    """Eliminate gauge fugacities greedily by minimal coupling degree.

    Args:
        factors (list[PolySeries]): Local Laurent polynomial series factors.
        gauge_vars (list[sp.Symbol]): Gauge fugacity symbols to integrate out.
        var_to_idx (dict[sp.Symbol, int]): Mapping from fugacity symbol to
            exponent tuple index.
        var_moduli (dict[int, int] | None, optional): Optional mapping
            `{axis_idx: d_mod}` for discrete `Z_{d_mod}` torsion variables
            retaining exponents divisible by `d_mod` instead of strictly `0`.
            Defaults to `None`.
        verbose (bool, optional): If `True`, print each eliminated variable,
            merged factor count, and resulting active monomial count. Defaults
            to `False`.

    Returns:
        list[PolySeries]: Remaining factors after projecting all gauge
        fugacities onto their zero-charge (or `0 mod d_mod`) sectors.
    """
    mod_map = var_moduli or {}
    idx_to_var = {idx: sym for sym, idx in var_to_idx.items()}
    rem_indices = [var_to_idx[v] for v in gauge_vars if v in var_to_idx]
    rem_set = set(rem_indices)

    def _factor_active_gauge(f: PolySeries) -> set[int]:
        """Return remaining gauge variable indices active in `f`.

        Args:
            f (PolySeries): Polynomial series factor to inspect.

        Returns:
            set[int]: Set of active gauge variable indices in `rem_set`.
        """
        active: set[int] = set()
        for c in f.coeffs:
            for k in c:
                for vi in rem_set:
                    if k[vi] != 0:
                        active.add(vi)
        return active

    tagged: list[tuple[set[int], PolySeries]] = [
        (_factor_active_gauge(f), f) for f in factors
    ]

    while rem_indices:
        best_vi = rem_indices[0]
        best_cost: tuple[int, int, int, int] | None = None
        for vi in rem_indices:
            coupling_count = 0
            neighbors: set[int] = set()
            term_count = 0
            for af, f in tagged:
                if vi in af:
                    others = (af & rem_set) - {vi}
                    if others:
                        coupling_count += 1
                        neighbors.update(others)
                    term_count += sum(len(c) for c in f.coeffs)
            # Greedy min-degree / min-fill elimination: unary factors (Haar or
            # local F-terms with empty `others`) incur 0 coupling penalty so
            # leaf/low-coupling variables are integrated before dense hubs,
            # breaking ties by fill-in neighbor count, monomial size, and index.
            cost = (coupling_count, len(neighbors), term_count, vi)
            if best_cost is None or cost < best_cost:
                best_cost = cost
                best_vi = vi

        rem_indices.remove(best_vi)
        rem_set.remove(best_vi)

        active_tagged: list[tuple[set[int], PolySeries]] = []
        keep_tagged: list[tuple[set[int], PolySeries]] = []
        for af, f in tagged:
            if best_vi in af:
                active_tagged.append((af, f))
            else:
                keep_tagged.append((af, f))

        if active_tagged:
            active_tagged.sort(
                key=lambda item: (
                    len(item[0] & rem_set),
                    sum(len(c) for c in item[1].coeffs),
                )
            )
            merged = active_tagged[0][1]
            for _, f in active_tagged[1:]:
                merged = merged * f
            d_mod = mod_map.get(best_vi, 0)
            if d_mod > 1:
                proj_c: list[dict[tuple[int, ...], Any]] = []
                for c_d in merged.coeffs:
                    d_new: dict[tuple[int, ...], Any] = {}
                    for k_t, v_c in c_d.items():
                        if k_t[best_vi] % d_mod == 0:
                            k_zero = k_t[:best_vi] + (0,) + k_t[best_vi + 1 :]
                            nv = d_new.get(k_zero, 0) + v_c
                            if nv != 0:
                                d_new[k_zero] = nv
                            else:
                                d_new.pop(k_zero, None)
                    proj_c.append(d_new)
                merged_next = PolySeries(
                    proj_c,
                    merged.order,
                    merged.min_free_gb,
                    merged.max_terms,
                    fugacities=merged.fugacities,
                    max_mem_gb=merged.max_mem_gb,
                )
                merged = merged._copy_limits_to(merged_next)
                merged.check_memory()
            else:
                merged = merged.integrate_vars([best_vi])
            if verbose:
                v_lbl = idx_to_var.get(best_vi, best_vi)
                n_monos = sum(len(c) for c in merged.coeffs)
                print(
                    f"  Eliminated {v_lbl}: merged {len(active_tagged)} "
                    f"factor(s), {n_monos} active monomial(s)."
                )
            keep_tagged.append((_factor_active_gauge(merged), merged))
        elif verbose:
            v_lbl = idx_to_var.get(best_vi, best_vi)
            print(
                f"  Eliminated {v_lbl}: merged 0 factor(s), "
                "0 active monomial(s)."
            )

        tagged = keep_tagged

    return [f for _, f in tagged]


def _evaluate_hs_higgs(
    quiver,
    order=10,
    max_mem_gb: float = 0.0,
    max_terms=10_000_000,
    refined=True,
    unrefine_nodes=None,
    fugacities=None,
    as_list=False,
    verbose=False,
    slansky=False,
    decoupling_node=None,
    double_charge: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    cc_subsets: Sequence[set[int]] | None = None,
    *,
    warn: bool = True,
    _ortho_comp_sector: dict[int, int] | None = None,
    _cc_unitary_nodes: set[int] | None = None,
    _all_cc_unitary_nodes: set[int] | None = None,
    _folded_flavor_nodes: set[int] | None = None,
    _return_raw_poly: bool = False,
):
    """Evaluates the Higgs branch Hilbert series via Molien--Weyl integration.

    Edges and hyperedges correspond to matter transforming in bifundamental,
    fundamental, or multi-leg tensor representations, while nodes dictate
    gauge vector multiplet contributions and Haar measures. The series is
    expanded up to a specified order in the highest weight fugacities.

    Args:
        quiver (Quiver): The quiver gauge theory.
        order (int): The polynomial expansion order. Defaults to 10.
        max_mem_gb (float): Memory limit for Plethystic expansion. Defaults
            to 0.0.
        max_terms (int): Maximum terms to keep in the polynomial series.
            Defaults to 10_000_000.
        refined (bool | Sequence[int]): Whether to keep flavor fugacities
            refined, or a collection of flavor node indices to refine. Defaults
            to True.
        unrefine_nodes (Sequence[int] | int | None, optional): Flavor node
            indices to exclude from refinement when `refined=True`. Defaults
            to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping `{node_idx: symbols}` or symbol list. Defaults to
            None.
        as_list (bool): Whether to return the series as a list of
            coefficients. Defaults to False.
        verbose (bool): Whether to print progress. Defaults to False.
        slansky (bool, optional): Whether to express flavor representation
            highest weights using Slansky Dynkin labels rather than Bourbaki.
            Defaults to False.
        decoupling_node (int | bool | None, optional): Explicit gauge node index
            or boolean selector for overall U(1) decoupling. Defaults to None.
        double_charge (bool, optional): If True, rescales `t^(1/2) -> t` so
            half-hypermultiplet weights have integer degree 1. Defaults to
            False.
        ungauge_mode (str, optional): Overall U(1) ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.
        cc_subsets (Sequence[set[int]] | None, optional): Expanded `Z_2^k`
            charge-conjugation gauge-node subsets from `discrete_gauging`.
            Defaults to `None`.
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when returning `None`. Defaults to `True`.
        _ortho_comp_sector (dict[int, int] | None, optional): Internal mapping
            `{node_idx: 0 | 1}` fixing the connected (`0`) or disconnected (`1`)
            orthogonal component for each `O/Pin` or `SO` gauge node. Defaults
            to `None`.
        _cc_unitary_nodes (set[int] | None, optional): Internal set of `U(N)`
            and `SU(N)` gauge nodes active in the non-identity charge
            conjugation coset for the current sector. Defaults to `None`.
        _all_cc_unitary_nodes (set[int] | None, optional): Internal union of
            all `U(N)` and `SU(N)` gauge nodes subject to discrete charge
            conjugation across sectors. Defaults to `None`.
        _folded_flavor_nodes (set[int] | None, optional): Internal set of
            unitary flavor nodes folded to `SO(N_f)` across sectors. Defaults
            to `None`.
        _return_raw_poly (bool, optional): If `True`, return the projected
            `(PolySeries, flavor_vars, node_fugacities, any_refined)` tuple
            prior to final `SeriesResult` formatting. Defaults to `False`.

    Returns:
        SeriesResult | list | tuple | None: The Hilbert series evaluated as a
            formal expansion in the fugacity `t`, or `None` when the quiver is
            non-Lagrangian or not completely Higgsed.

    Raises:
        ValueError: If `ungauge_mode` is not `"standard"` or `"fixed-charge"`.
    """
    from mqtools.hilbert_series.branches.coulomb.evaluation import (
        _normalize_lattice_constraints,
    )
    from mqtools.physics import (
        _diagnose_higgs_branch,
        _get_quiver_hyperedges,
        _warn_parity_anomaly,
    )

    ungauge_mode = (
        str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    )
    if ungauge_mode not in ("standard", "fixed-charge"):
        raise ValueError(
            f"Unknown ungauge_mode={ungauge_mode!r}; expected 'standard' or "
            "'fixed-charge'."
        )

    eff_cc_subsets: list[set[int]] = (
        [set(s) for s in cc_subsets] if cc_subsets else [set()]
    )

    hb_val: int | None = None
    if _ortho_comp_sector is None and _cc_unitary_nodes is None:
        hb_val, hb_reason = _diagnose_higgs_branch(
            quiver,
            decoupling_node=decoupling_node,
            ungauge_mode=ungauge_mode,
            lattice_constraints=lattice_constraints,
        )
        if hb_val is None:
            if hb_reason is not None:
                _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
            return None
        if not _validate_cc_subsets_higgs(quiver, eff_cc_subsets, warn=warn):
            return None
        _warn_parity_anomaly(quiver, warn=warn, stacklevel=3)

        if verbose:
            print(
                f"Evaluating Higgs branch Hilbert series (order={order}, "
                f"refined={refined})..."
            )

    sorted_indices = sorted(quiver.graph.nodes())
    quiver_hyperedges = _get_quiver_hyperedges(quiver)
    he_node_set = {u for he in quiver_hyperedges for u in he.get("nodes", ())}

    # Identify variables
    gauge_node_indices = [
        i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_node_indices = [
        i for i in sorted_indices if quiver.graph.nodes[i]["data"].is_flavor
    ]

    disc_ortho_nodes = [
        i
        for i in gauge_node_indices
        if getattr(quiver.graph.nodes[i]["data"], "global_form", None)
        in _DISCONNECTED_ORTHO_FORMS
    ]

    has_nontrivial_cc = any(bool(s) for s in eff_cc_subsets)

    if (
        _ortho_comp_sector is None
        and _cc_unitary_nodes is None
        and (disc_ortho_nodes or has_nontrivial_cc)
    ):
        all_cc_u = {
            u
            for s in eff_cc_subsets
            for u in s
            if quiver.graph.nodes[u]["data"].algebra in ("U", "SU")
        }
        folded_flavs: set[int] = set()
        if all_cc_u:
            for f_idx in flavor_node_indices:
                if quiver.graph.nodes[f_idx]["data"].algebra not in ("U", "SU"):
                    continue
                if any(
                    nb in all_cc_u for nb in quiver.graph.neighbors(f_idx)
                ) or any(
                    f_idx in he.get("nodes", ())
                    and any(u_h in all_cc_u for u_h in he.get("nodes", ()))
                    for he in quiver_hyperedges
                ):
                    folded_flavs.add(f_idx)

        n_sectors = len(eff_cc_subsets) * (1 << len(disc_ortho_nodes))
        sector_weights: dict[
            tuple[tuple[tuple[int, int], ...], frozenset[int]], int
        ] = {}
        for cc_s in eff_cc_subsets:
            cc_u_f = frozenset(
                u
                for u in cc_s
                if quiver.graph.nodes[u]["data"].algebra in ("U", "SU")
            )
            cc_so = {
                u for u in cc_s if quiver.graph.nodes[u]["data"].algebra == "SO"
            }
            for comp_tuple in itertools.product(
                (0, 1), repeat=len(disc_ortho_nodes)
            ):
                sec_ortho = dict(
                    zip(disc_ortho_nodes, comp_tuple, strict=False)
                )
                for u_so in cc_so:
                    sec_ortho[u_so] = sec_ortho.get(u_so, 0) ^ 1
                s_key = (
                    tuple(sorted((k, v) for k, v in sec_ortho.items() if v)),
                    cc_u_f,
                )
                sector_weights[s_key] = sector_weights.get(s_key, 0) + 1

        total_series: PolySeries | None = None
        flavor_vars_out: list[sp.Symbol] = []
        node_fugacities_out: dict[int, tuple[sp.Symbol, ...]] = {}
        any_refined_out = False
        for (ortho_items, cc_u_f), w_sec in sector_weights.items():
            sec_res, f_vars, node_fugs, is_ref = _evaluate_hs_higgs(
                quiver,
                order=order,
                max_mem_gb=max_mem_gb,
                max_terms=max_terms,
                refined=refined,
                unrefine_nodes=unrefine_nodes,
                fugacities=fugacities,
                as_list=False,
                verbose=False,
                slansky=slansky,
                decoupling_node=decoupling_node,
                double_charge=double_charge,
                ungauge_mode=ungauge_mode,
                lattice_constraints=lattice_constraints,
                warn=warn,
                _ortho_comp_sector=dict(ortho_items),
                _cc_unitary_nodes=set(cc_u_f),
                _all_cc_unitary_nodes=all_cc_u,
                _folded_flavor_nodes=folded_flavs,
                _return_raw_poly=True,
            )
            flavor_vars_out = f_vars
            node_fugacities_out = node_fugs
            any_refined_out = is_ref
            weighted_res = int(w_sec) * sec_res if w_sec != 1 else sec_res
            total_series = (
                weighted_res
                if total_series is None
                else (total_series + weighted_res)
            )
        assert total_series is not None
        avg_series = _divide_poly_series_exact(total_series, n_sectors)
        if _return_raw_poly:
            return (
                avg_series,
                flavor_vars_out,
                node_fugacities_out,
                any_refined_out,
            )
        res = avg_series
        actual_vars = flavor_vars_out if any_refined_out else []
        flavor_vars = flavor_vars_out
        node_fugacities = node_fugacities_out
        any_refined = any_refined_out
    else:
        comp_sector = _ortho_comp_sector or {}
        cc_u_set = _cc_unitary_nodes or set()
        folded_flavor_set = _folded_flavor_nodes or set()

        if isinstance(refined, (list, tuple, set)):
            refined_flavor_set = {int(i) for i in refined} & set(
                flavor_node_indices
            )
        elif refined or fugacities is not None:
            refined_flavor_set = set(flavor_node_indices)
        else:
            refined_flavor_set = set()

        if unrefine_nodes is not None:
            if isinstance(unrefine_nodes, int):
                refined_flavor_set.discard(unrefine_nodes)
            else:
                refined_flavor_set -= {int(i) for i in unrefine_nodes}

        if isinstance(fugacities, dict):
            for k, v in fugacities.items():
                if v == 1 or v is False:
                    refined_flavor_set.discard(int(k))

        any_refined = len(refined_flavor_set) > 0

        is_enhanced_flavor = {
            idx: (
                idx not in folded_flavor_set
                and _is_su2_enhanced_unitary_flavor(
                    quiver, idx, he_node_set, blocked_gauge_nodes=cc_u_set
                )
            )
            for idx in flavor_node_indices
        }

        # 1. Setup Variables
        gauge_vars = []
        flavor_vars = []
        unrefined_flavor_vars = []
        node_to_vars = {}
        node_fugacities = {}

        # Normalize sequence fugacities if not a dict
        seq_fugacities_map: dict[int, Any] = {}
        if fugacities is not None and not isinstance(fugacities, dict):
            if isinstance(fugacities, (list, tuple)) and len(fugacities) == len(
                flavor_node_indices
            ):
                for f_idx, spec in zip(
                    flavor_node_indices, fugacities, strict=False
                ):
                    seq_fugacities_map[f_idx] = spec
                    if spec == 1 or spec is False:
                        refined_flavor_set.discard(f_idx)
            elif len(flavor_node_indices) == 1:
                seq_fugacities_map[flavor_node_indices[0]] = fugacities

        for idx in sorted_indices:
            data = quiver.graph.nodes[idx]["data"]
            rank = data.rank
            dim_n = data.N
            algebra = data.algebra
            is_enhanced = is_enhanced_flavor.get(idx, False)
            is_o_minus_idx = comp_sector.get(idx, 0) == 1
            is_cc_u_idx = not data.is_flavor and idx in cc_u_set
            is_folded_f_idx = data.is_flavor and idx in folded_flavor_set

            if is_cc_u_idx or is_folded_f_idx:
                alg_rank = dim_n // 2
            elif algebra in ("U", "SU"):
                alg_rank = dim_n - 1
            elif is_o_minus_idx and data.epsilon == 0:
                alg_rank = max(0, rank - 1)
            else:
                alg_rank = rank

            if alg_rank > 0 or (is_enhanced and dim_n > 0):
                if is_enhanced:
                    na_vars = [
                        sp.Symbol(f"yf{idx}_{i + 1}") for i in range(dim_n)
                    ]
                else:
                    prefix = "yf" if data.is_flavor else "y"
                    na_vars = [
                        sp.Symbol(f"{prefix}{idx}_{i + 1}")
                        for i in range(alg_rank)
                    ]
            else:
                na_vars = []

            if not is_enhanced and not is_cc_u_idx and not is_folded_f_idx:
                if not data.is_flavor and algebra != "U":
                    u1_var = sp.Integer(1)
                elif algebra == "U":
                    u1_var = (
                        sp.Symbol(f"xf{idx}")
                        if data.is_flavor
                        else sp.Symbol(f"x{idx}")
                    )
                else:
                    u1_var = sp.Integer(1)
            else:
                u1_var = sp.Integer(1)

            if data.is_flavor:
                node_syms = list(na_vars) + (
                    [u1_var] if isinstance(u1_var, sp.Symbol) else []
                )
                custom_spec = None
                if isinstance(fugacities, dict) and idx in fugacities:
                    custom_spec = fugacities[idx]
                elif idx in seq_fugacities_map:
                    custom_spec = seq_fugacities_map[idx]

                if custom_spec is not None and node_syms:
                    custom_syms = _resolve_custom_flavor_syms(
                        custom_spec, len(node_syms)
                    )
                    if len(custom_syms) == len(node_syms):
                        na_vars = custom_syms[: len(na_vars)]
                        if isinstance(u1_var, sp.Symbol):
                            u1_var = custom_syms[-1]
                        node_syms = [
                            s for s in custom_syms if isinstance(s, sp.Symbol)
                        ]
                    elif len(custom_syms) == len(na_vars) and len(na_vars) > 0:
                        na_vars = custom_syms
                        node_syms = [
                            s for s in custom_syms if isinstance(s, sp.Symbol)
                        ] + ([u1_var] if isinstance(u1_var, sp.Symbol) else [])
                if idx in refined_flavor_set and node_syms:
                    flavor_vars.extend(node_syms)
                    node_fugacities[idx] = tuple(node_syms)
                else:
                    unrefined_flavor_vars.extend(node_syms)
            else:
                gauge_vars.extend(na_vars)
                if isinstance(u1_var, sp.Symbol):
                    gauge_vars.append(u1_var)

            node_to_vars[idx] = (na_vars, u1_var)

        any_refined = len(flavor_vars) > 0

        norm_constraints = _primitive_constraint_rows(
            _normalize_lattice_constraints(quiver, lattice_constraints)
        )
        constrained_node_support = {u for w in norm_constraints for u in w}

        # U(1) decoupling early across the rational abelian matter kernel
        from fractions import Fraction

        from mqtools.hilbert_series.branches.coulomb.utils import (
            _get_abelian_matter_kernel,
            _select_decoupling_nodes_per_component,
        )

        is_fixed_charge = ungauge_mode == "fixed-charge"
        x_decouple_subs: dict[sp.Symbol, sp.Expr] = {}
        decouple_node_indices: set[int] = set()
        basis_vectors, pivot_nodes = _get_abelian_matter_kernel(quiver)
        n_dec_u1 = len(basis_vectors)

        def _apply_node_decoupling(chosen_idx: int) -> None:
            """Eliminate one `U(1)` gauge variable on node `chosen_idx`.

            Args:
                chosen_idx (int): Gauge node index to decouple.
            """
            decouple_node_indices.add(chosen_idx)
            _na_dec, u1_dec = node_to_vars[chosen_idx]
            if isinstance(u1_dec, sp.Symbol) and u1_dec in gauge_vars:
                x_decouple_subs[u1_dec] = sp.Integer(1)
                gauge_vars.remove(u1_dec)

        def _rank_of_cols(
            vecs: list[dict[int, int]], cols: list[int]
        ) -> int:
            """Compute rational column rank of `cols` on kernel rows `vecs`.

            Args:
                vecs (list[dict[int, int]]): Integer kernel basis rows.
                cols (list[int]): Candidate unitary gauge node column indices.

            Returns:
                int: Rank of the restricted submatrix over `Q`.
            """
            if not vecs or not cols:
                return 0
            mat = [
                [Fraction(int(v.get(c_u, 0)), 1) for c_u in cols]
                for v in vecs
            ]
            n_r = len(mat)
            n_c = len(cols)
            r_i = 0
            for c_i in range(n_c):
                piv = next(
                    (i for i in range(r_i, n_r) if mat[i][c_i] != 0), None
                )
                if piv is None:
                    continue
                mat[r_i], mat[piv] = mat[piv], mat[r_i]
                pv = mat[r_i][c_i]
                mat[r_i] = [val / pv for val in mat[r_i]]
                for i in range(n_r):
                    if i != r_i and mat[i][c_i] != 0:
                        fac = mat[i][c_i]
                        mat[i] = [
                            mat[i][j] - fac * mat[r_i][j] for j in range(n_c)
                        ]
                r_i += 1
            return r_i

        if decoupling_node is not False:
            if isinstance(decoupling_node, (list, tuple, set, frozenset)):
                for raw_u in decoupling_node:
                    u_int = int(raw_u)
                    if (
                        u_int in node_to_vars
                        and not quiver.graph.nodes[u_int]["data"].is_flavor
                        and quiver.graph.nodes[u_int]["data"].algebra == "U"
                    ):
                        _apply_node_decoupling(u_int)
            else:
                explicit_dn = (
                    int(decoupling_node)
                    if (
                        isinstance(decoupling_node, int)
                        and not isinstance(decoupling_node, bool)
                        and int(decoupling_node) in node_to_vars
                        and not quiver.graph.nodes[int(decoupling_node)][
                            "data"
                        ].is_flavor
                        and quiver.graph.nodes[int(decoupling_node)][
                            "data"
                        ].algebra
                        == "U"
                    )
                    else None
                )
                active_vecs = [
                    vec
                    for vec in basis_vectors
                    if not (
                        decoupling_node is None
                        and (
                            {u_k for u_k, v_k in vec.items() if v_k != 0}
                            & constrained_node_support
                        )
                    )
                ]
                if is_fixed_charge and explicit_dn is not None:
                    _apply_node_decoupling(explicit_dn)
                    chosen_cols = [explicit_dn]
                    cur_rk = _rank_of_cols(active_vecs, chosen_cols)
                    cand_pool = (
                        _select_decoupling_nodes_per_component(quiver)
                        + list(pivot_nodes)
                        + list(gauge_node_indices)
                    )
                    for c_u in cand_pool:
                        if cur_rk >= len(active_vecs):
                            break
                        if (
                            c_u in chosen_cols
                            or c_u not in node_to_vars
                            or quiver.graph.nodes[c_u]["data"].algebra != "U"
                        ):
                            continue
                        nxt_rk = _rank_of_cols(
                            active_vecs, chosen_cols + [c_u]
                        )
                        if nxt_rk > cur_rk:
                            chosen_cols.append(c_u)
                            cur_rk = nxt_rk
                            _apply_node_decoupling(c_u)
                elif (
                    is_fixed_charge
                    and decoupling_node is True
                    and n_dec_u1 == 0
                ):
                    for idx in gauge_node_indices:
                        if (
                            idx in node_to_vars
                            and quiver.graph.nodes[idx]["data"].algebra == "U"
                            and idx not in constrained_node_support
                        ):
                            _apply_node_decoupling(idx)
                            break
                    else:
                        for idx in gauge_node_indices:
                            if (
                                idx in node_to_vars
                                and quiver.graph.nodes[idx]["data"].algebra
                                == "U"
                            ):
                                _apply_node_decoupling(idx)
                                break
                elif active_vecs:
                    chosen_cols = []
                    cur_rk = 0
                    cand_pool = []
                    if explicit_dn is not None:
                        cand_pool.append(explicit_dn)
                    cand_pool.extend(
                        _select_decoupling_nodes_per_component(quiver)
                    )
                    cand_pool.extend(pivot_nodes)
                    cand_pool.extend(gauge_node_indices)
                    for c_u in cand_pool:
                        if cur_rk >= len(active_vecs):
                            break
                        if (
                            c_u in chosen_cols
                            or c_u not in node_to_vars
                            or quiver.graph.nodes[c_u]["data"].algebra != "U"
                        ):
                            continue
                        nxt_rk = _rank_of_cols(
                            active_vecs, chosen_cols + [c_u]
                        )
                        if nxt_rk > cur_rk:
                            chosen_cols.append(c_u)
                            cur_rk = nxt_rk
                            _apply_node_decoupling(c_u)

        constraint_subs: dict[sp.Symbol, sp.Expr] = {}
        constrained_u1_nodes: set[int] = set()
        gauge_sym_moduli: dict[sp.Symbol, int] = {}
        if norm_constraints:
            active_u_nodes = [
                u_c
                for u_c in gauge_node_indices
                if u_c in node_to_vars
                and isinstance(node_to_vars[u_c][1], sp.Symbol)
                and node_to_vars[u_c][1] in gauge_vars
            ]
            active_u_syms = [node_to_vars[u_c][1] for u_c in active_u_nodes]
            exp_rows = [
                [
                    int(w_map.get(u_c, 0))
                    * int(quiver.graph.nodes[u_c]["data"].N)
                    for u_c in active_u_nodes
                ]
                for w_map in norm_constraints
            ]
            c_subs, kept_c_syms, sym_mods, rank_c = (
                _solve_torus_lattice_constraints(exp_rows, active_u_syms)
            )
            if rank_c > 0:
                constraint_subs.update(c_subs)
                for s_old in active_u_syms:
                    if s_old in gauge_vars:
                        gauge_vars.remove(s_old)
                gauge_vars.extend(kept_c_syms)
                gauge_sym_moduli.update(sym_mods)
                _, col_pivs = sp.Matrix(exp_rows).rref()
                for c_piv in col_pivs[:rank_c]:
                    constrained_u1_nodes.add(active_u_nodes[int(c_piv)])
            for w_map in norm_constraints:
                if all(u_c not in active_u_nodes for u_c in w_map):
                    for u_c in sorted(w_map):
                        if (
                            u_c in cc_u_set
                            and u_c not in constrained_u1_nodes
                            and u_c not in decouple_node_indices
                        ):
                            constrained_u1_nodes.add(u_c)
                            break

        su_gauge_indices = [
            u_s
            for u_s in gauge_node_indices
            if quiver.graph.nodes[u_s]["data"].algebra == "SU"
            and int(quiver.graph.nodes[u_s]["data"].N) >= 2
        ]
        if isinstance(refined, (list, tuple, set)):
            refined_su_set = {int(i) for i in refined} & set(su_gauge_indices)
        elif refined or fugacities is not None:
            refined_su_set = set(su_gauge_indices)
        else:
            refined_su_set = set()
        if unrefine_nodes is not None:
            if isinstance(unrefine_nodes, int):
                refined_su_set.discard(unrefine_nodes)
            else:
                refined_su_set -= {int(i) for i in unrefine_nodes}
        if isinstance(fugacities, dict):
            for k, v in fugacities.items():
                if v in (1, "1") or v is False:
                    if isinstance(k, int) and not isinstance(k, bool):
                        refined_su_set.discard(k)
                    elif isinstance(k, str):
                        if k.startswith("b_") and k[2:].isdigit():
                            refined_su_set.discard(int(k[2:]))
                        elif k.startswith("b") and k[1:].isdigit():
                            refined_su_set.discard(int(k[1:]))

        if refined_su_set:
            all_cc_u_eff = (
                _all_cc_unitary_nodes
                if _all_cc_unitary_nodes is not None
                else cc_u_set
            )
            u_gauge_cov = [
                u_c
                for u_c in gauge_node_indices
                if quiver.graph.nodes[u_c]["data"].algebra == "U"
                and u_c not in decouple_node_indices
                and u_c not in all_cc_u_eff
            ]
            c_exp_cov = (
                [
                    [
                        int(w_map.get(u_c, 0))
                        * int(quiver.graph.nodes[u_c]["data"].N)
                        for u_c in u_gauge_cov
                    ]
                    for w_map in norm_constraints
                ]
                if norm_constraints
                else None
            )
            rref_su = _select_rref_baryonic_orbits(
                quiver,
                [(u_s,) for u_s in su_gauge_indices],
                u_gauge_cov,
                constraint_exp_rows=c_exp_cov,
                folded_flavor_nodes=folded_flavor_set,
                all_cc_u=all_cc_u_eff,
            )
            seq_b_map: dict[int, Any] = {}
            if (
                fugacities is not None
                and not isinstance(fugacities, dict)
                and not flavor_node_indices
                and rref_su
            ):
                if isinstance(fugacities, (list, tuple)) and len(
                    fugacities
                ) == len(rref_su):
                    for (u_b,), spec_b in zip(
                        rref_su, fugacities, strict=False
                    ):
                        seq_b_map[u_b] = spec_b
                elif len(rref_su) == 1:
                    seq_b_map[rref_su[0][0]] = fugacities
            for (u_b,) in rref_su:
                if u_b not in refined_su_set:
                    continue
                b_spec = None
                if isinstance(fugacities, dict) and u_b in fugacities:
                    b_spec = fugacities[u_b]
                elif u_b in seq_b_map:
                    b_spec = seq_b_map[u_b]
                if b_spec is not None:
                    c_b = _resolve_custom_flavor_syms(b_spec, 1)
                    b_var = c_b[0] if c_b else sp.Integer(1)
                else:
                    b_var = sp.Symbol(f"b{u_b}", positive=True)
                if isinstance(b_var, sp.Symbol):
                    na_b, _ = node_to_vars[u_b]
                    node_to_vars[u_b] = (na_b, b_var)
                    node_fugacities[u_b] = (b_var,)
                    if b_var not in flavor_vars:
                        flavor_vars.append(b_var)
            any_refined = len(flavor_vars) > 0

        actual_vars = list(gauge_vars)
        if any_refined:
            actual_vars.extend(flavor_vars)

        var_to_idx = {v: i for i, v in enumerate(actual_vars)}
        var_moduli_idx = {
            var_to_idx[s]: d_m
            for s, d_m in gauge_sym_moduli.items()
            if s in var_to_idx
        }
        actual_by_name = {v.name: v for v in actual_vars}
        num_vars = len(actual_vars)

        def prepare_expr(expr: sp.Expr | SeriesResult) -> sp.Expr:
            """Substitute decoupled and unrefined fugacities and align symbols.

            Args:
                expr (sp.Expr | SeriesResult): Raw character or measure
                    expression.

            Returns:
                sp.Expr: Normalized SymPy expression over `actual_vars`.
            """
            raw = expr.expr if isinstance(expr, SeriesResult) else expr
            if x_decouple_subs:
                raw = raw.subs(x_decouple_subs)
            if constraint_subs:
                raw = raw.subs(constraint_subs)
            if unrefined_flavor_vars:
                raw = raw.subs(dict.fromkeys(unrefined_flavor_vars, 1))
            if not any_refined and flavor_vars:
                raw = raw.subs(dict.fromkeys(flavor_vars, 1))
            if hasattr(raw, "free_symbols") and raw.free_symbols:
                rep = {
                    s: actual_by_name[s.name]
                    for s in raw.free_symbols
                    if s.name in actual_by_name and s != actual_by_name[s.name]
                }
                if rep:
                    raw = raw.xreplace(rep)
            return raw

        poly_max_mem_gb = float(max_mem_gb)
        baseline_rss = (
            psutil.Process().memory_info().rss if poly_max_mem_gb > 0.0 else 0
        )

        # 2. Local Factors
        factors = []

        edges = list(quiver.graph.edges(data=True))
        for u, v, data_edge in edges:
            na_u, x_u = node_to_vars[u]
            na_v, x_v = node_to_vars[v]
            data_u = quiver.graph.nodes[u]["data"]
            data_v = quiver.graph.nodes[v]["data"]
            rank_u = data_u.rank
            rank_v = data_v.rank
            dim_u = data_u.N
            dim_v = data_v.N
            alg_u = data_u.algebra
            alg_v = data_v.algebra
            epsilon_u = data_u.epsilon
            epsilon_v = data_v.epsilon
            is_om_u = comp_sector.get(u, 0) == 1
            is_om_v = comp_sector.get(v, 0) == 1
            is_cc_u = u in cc_u_set
            is_cc_v = v in cc_u_set

            enh_u = is_enhanced_flavor.get(u, False)
            enh_v = is_enhanced_flavor.get(v, False)

            edge_expr = sp.Integer(0)
            edge_expr_t2 = sp.Integer(0)

            fam_u = _get_cartan_fam(alg_u, epsilon_u)
            fam_v = _get_cartan_fam(alg_v, epsilon_v)

            rk_u = dim_u - 1 if alg_u in ("U", "SU") else rank_u
            rk_v = dim_v - 1 if alg_v in ("U", "SU") else rank_v

            raw_weight = data_edge.get("weight", 1)

            if u == v:
                for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                    raw_weight, alg_u
                ):
                    if mult_s <= 0:
                        continue
                    q_eff = abs(q_s)
                    q_mul = q_eff if q_eff > 0 else 1
                    if is_cc_u:
                        eigs_u = _unitary_cc_eigs(dim_u, na_u)
                        if rep_s == "determinant":
                            edge_expr_t2 += mult_s * _W_ORTHO_SIGN
                        elif (rep_s is None and q_eff > 1) or rep_s in (
                            "fundamental",
                            "antifundamental",
                        ):
                            q_f = q_mul
                            edge_expr_t2 += (
                                mult_s
                                * _W_ORTHO_SIGN
                                * sum(e ** (2 * q_f) for e in eigs_u)
                            )
                        elif rep_s == "antisymmetric":
                            edge_expr_t2 += (
                                mult_s
                                * _W_ORTHO_SIGN
                                * sum(
                                    sp.simplify((eigs_u[i] * eigs_u[j]) ** 2)
                                    for i in range(dim_u)
                                    for j in range(i + 1, dim_u)
                                )
                            )
                        elif rep_s == "symmetric":
                            edge_expr_t2 += (
                                mult_s
                                * _W_ORTHO_SIGN
                                * sum(
                                    sp.simplify((eigs_u[i] * eigs_u[j]) ** 2)
                                    for i in range(dim_u)
                                    for j in range(i, dim_u)
                                )
                            )
                        else:
                            sym_p = sum(
                                sp.simplify(eigs_u[i] * eigs_u[j])
                                for i in range(dim_u)
                                for j in range(i, dim_u)
                            ) - (1 if (alg_u == "SU" or tr_s) else 0)
                            asym_p = sum(
                                sp.simplify(eigs_u[i] * eigs_u[j])
                                for i in range(dim_u)
                                for j in range(i + 1, dim_u)
                            )
                            edge_expr += (
                                mult_s * 2 * (sym_p + _W_ORTHO_SIGN * asym_p)
                            )
                    elif rep_s == "determinant":
                        if alg_u in ("U", "SU"):
                            edge_expr += mult_s * (
                                x_u ** (-q_mul * dim_u)
                                + x_u ** (q_mul * dim_u)
                            )
                        elif alg_u == "SO":
                            det_sgn = (
                                _W_ORTHO_SIGN
                                if (is_om_u and q_mul % 2 != 0)
                                else 1
                            )
                            edge_expr += mult_s * 2 * det_sgn
                    elif (rep_s is None and q_eff > 1) or rep_s in (
                        "fundamental",
                        "antifundamental",
                    ):
                        q_f = q_mul
                        term1 = x_u ** (-q_f) * _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "fundamental",
                            slansky,
                            is_om_u,
                            q_leg=q_f,
                        )
                        term2 = (x_u**q_f) * _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "antifundamental",
                            slansky,
                            is_om_u,
                            q_leg=q_f,
                        )
                        edge_expr += mult_s * (term1 + term2)
                    elif alg_u in ("U", "SU") and rep_s == "antisymmetric":
                        if dim_u == 2:
                            if not (alg_u == "SU" and tr_s):
                                edge_expr += mult_s * (
                                    x_u ** (-2 * q_mul) + x_u ** (2 * q_mul)
                                )
                        elif dim_u >= 3:
                            dyn_a = [0, 1] + [0] * (rk_u - 2)
                            dyn_ac = [0] * (rk_u - 2) + [1, 0]
                            if slansky:
                                dyn_a = list(
                                    dynkin_bourbaki_to_slansky(
                                        f"A{rk_u}", tuple(dyn_a)
                                    )
                                )
                                dyn_ac = list(
                                    dynkin_bourbaki_to_slansky(
                                        f"A{rk_u}", tuple(dyn_ac)
                                    )
                                )
                            term1 = (x_u ** (-2 * q_mul)) * irrep_character(
                                f"A{rk_u}", dyn_a, na_u, slansky=slansky
                            )
                            term2 = (x_u ** (2 * q_mul)) * irrep_character(
                                f"A{rk_u}", dyn_ac, na_u, slansky=slansky
                            )
                            edge_expr += mult_s * (term1 + term2)
                    elif alg_u in ("U", "SU") and rep_s == "symmetric":
                        if dim_u == 1:
                            edge_expr += mult_s * (
                                x_u ** (-2 * q_mul) + x_u ** (2 * q_mul)
                            )
                        else:
                            dyn_s = [2] + [0] * (rk_u - 1)
                            dyn_sc = [0] * (rk_u - 1) + [2]
                            if slansky:
                                dyn_s = list(
                                    dynkin_bourbaki_to_slansky(
                                        f"A{rk_u}", tuple(dyn_s)
                                    )
                                )
                                dyn_sc = list(
                                    dynkin_bourbaki_to_slansky(
                                        f"A{rk_u}", tuple(dyn_sc)
                                    )
                                )
                            term1 = (x_u ** (-2 * q_mul)) * irrep_character(
                                f"A{rk_u}", dyn_s, na_u, slansky=slansky
                            )
                            term2 = (x_u ** (2 * q_mul)) * irrep_character(
                                f"A{rk_u}", dyn_sc, na_u, slansky=slansky
                            )
                            edge_expr += mult_s * (term1 + term2)
                    elif alg_u == "SO" and rep_s == "symmetric":
                        sym_u = _node_sym_character(
                            fam_u,
                            rk_u,
                            epsilon_u,
                            dim_u,
                            na_u,
                            tr_s,
                            slansky,
                            is_om_u,
                        )
                        edge_expr += mult_s * 2 * sym_u
                    elif alg_u == "USp" and rep_s in (None, "antisymmetric"):
                        asym_u = sp.Integer(0)
                        if rk_u >= 2:
                            dyn_asym = [0, 1] + [0] * (rk_u - 2)
                            if slansky:
                                dyn_asym = list(
                                    dynkin_bourbaki_to_slansky(
                                        f"C{rk_u}", tuple(dyn_asym)
                                    )
                                )
                            asym_u += irrep_character(
                                f"C{rk_u}",
                                dyn_asym,
                                na_u,
                                slansky=slansky,
                            )
                        if not tr_s and rk_u >= 1:
                            asym_u += 1
                        edge_expr += mult_s * 2 * asym_u
                    elif alg_u in _EXCEPTIONAL_ALGEBRAS and rep_s in (
                        "symmetric",
                        "antisymmetric",
                    ):
                        if alg_u == "E6":
                            c_p = _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                                conjugate=False,
                            )
                            c_n = _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                                conjugate=True,
                            )
                            edge_expr += mult_s * (c_p + c_n)
                        else:
                            c_rk2 = _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                            )
                            edge_expr += mult_s * 2 * c_rk2
                    else:
                        adj_u = _node_adj_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            not tr_s,
                            slansky,
                            is_om_u,
                        )
                        edge_expr += mult_s * 2 * adj_u
            elif (
                enh_u
                and dim_v == 2
                and alg_v == "SU"
                and not is_cc_v
                and not isinstance(x_v, sp.Symbol)
            ):
                mult_weight = sum(
                    m_e
                    for m_e, _, _ in _unpack_edge_channels(
                        raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
                    )
                    if m_e > 0
                )
                char_f = irrep_character(
                    f"D{dim_u}",
                    get_dynkin("D", dim_u, "fundamental", slansky=slansky),
                    na_u,
                    slansky=slansky,
                )
                char_g = irrep_character(
                    "A1",
                    get_dynkin("A", 1, "fundamental", slansky=slansky),
                    na_v,
                    slansky=slansky,
                )
                edge_expr += mult_weight * char_f * char_g
            elif (
                enh_v
                and dim_u == 2
                and alg_u == "SU"
                and not is_cc_u
                and not isinstance(x_u, sp.Symbol)
            ):
                mult_weight = sum(
                    m_e
                    for m_e, _, _ in _unpack_edge_channels(
                        raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
                    )
                    if m_e > 0
                )
                char_f = irrep_character(
                    f"D{dim_v}",
                    get_dynkin("D", dim_v, "fundamental", slansky=slansky),
                    na_v,
                    slansky=slansky,
                )
                char_g = irrep_character(
                    "A1",
                    get_dynkin("A", 1, "fundamental", slansky=slansky),
                    na_u,
                    slansky=slansky,
                )
                edge_expr += mult_weight * char_f * char_g
            else:
                is_both_orthosymp = (
                    alg_u in _ORTHOSYMP_SELF_DUAL_ALGS
                    and alg_v in _ORTHOSYMP_SELF_DUAL_ALGS
                )
                for mult_e, q_u, q_v in _unpack_edge_channels(
                    raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
                ):
                    if mult_e <= 0:
                        continue
                    if is_cc_u or is_cc_v:
                        if is_cc_u and is_cc_v:
                            eu_sq = sum(
                                e ** (2 * abs(q_u))
                                for e in _unitary_cc_eigs(dim_u, na_u)
                            )
                            ev_sq = sum(
                                e ** (2 * abs(q_v))
                                for e in _unitary_cc_eigs(dim_v, na_v)
                            )
                            edge_expr_t2 += (
                                mult_e * _W_ORTHO_SIGN * eu_sq * ev_sq
                            )
                        else:
                            if is_cc_u:
                                ea_sq = sum(
                                    e ** (2 * abs(q_u))
                                    for e in _unitary_cc_eigs(dim_u, na_u)
                                )
                                b_idx, data_b, alg_b, fam_b = (
                                    v,
                                    data_v,
                                    alg_v,
                                    fam_v,
                                )
                                rk_b, eps_b, dim_b, na_b = (
                                    rk_v,
                                    epsilon_v,
                                    dim_v,
                                    na_v,
                                )
                                is_om_b, qb_a = is_om_v, abs(q_v)
                            else:
                                ea_sq = sum(
                                    e ** (2 * abs(q_v))
                                    for e in _unitary_cc_eigs(dim_v, na_v)
                                )
                                b_idx, data_b, alg_b, fam_b = (
                                    u,
                                    data_u,
                                    alg_u,
                                    fam_u,
                                )
                                rk_b, eps_b, dim_b, na_b = (
                                    rk_u,
                                    epsilon_u,
                                    dim_u,
                                    na_u,
                                )
                                is_om_b, qb_a = is_om_u, abs(q_u)

                            if data_b.is_flavor and alg_b in ("U", "SU"):
                                c_b = (
                                    _folded_so_fund_character(
                                        dim_b, na_b, slansky
                                    )
                                    if b_idx in folded_flavor_set
                                    else sp.Integer(dim_b)
                                )
                                sgn_b = _W_ORTHO_SIGN
                            elif alg_b in ("USp", "E7") or (
                                alg_b == "SU" and dim_b == 2
                            ):
                                c_b = _node_fund_character(
                                    alg_b,
                                    fam_b,
                                    rk_b,
                                    eps_b,
                                    na_b,
                                    "fundamental",
                                    slansky,
                                    is_om_b,
                                )
                                sgn_b = sp.Integer(1)
                            else:
                                c_b = _node_fund_character(
                                    alg_b,
                                    fam_b,
                                    rk_b,
                                    eps_b,
                                    na_b,
                                    "fundamental",
                                    slansky,
                                    is_om_b,
                                )
                                sgn_b = _W_ORTHO_SIGN
                            na_b_syms = [
                                s for s in na_b if isinstance(s, sp.Symbol)
                            ]
                            edge_expr_t2 += (
                                mult_e
                                * sgn_b
                                * ea_sq
                                * _scale_char(c_b, na_b_syms, 2 * qb_a)
                            )
                    elif is_both_orthosymp:
                        fs_u, red_u = _self_dual_endpoint_fs(data_u, is_om_u)
                        fs_v, red_v = _self_dual_endpoint_fs(data_v, is_om_v)
                        if (
                            not red_u
                            and not red_v
                            and (fs_u * fs_v == 1)
                            and (mult_e % 2 != 0)
                        ):
                            raise ValueError(
                                f"Edge ({u}, {v}) between {data_u.label} and "
                                f"{data_v.label} has Frobenius--Schur "
                                "indicator +1 (orthogonal) and odd "
                                f"half-hypermultiplet multiplicity {mult_e}, "
                                "which does not exist in 3d N=4."
                            )
                        term = (
                            (x_u**q_u)
                            * (x_v**q_v)
                            * _node_fund_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                epsilon_u,
                                na_u,
                                "fundamental",
                                slansky,
                                is_om_u,
                                q_leg=q_u,
                            )
                            * _node_fund_character(
                                alg_v,
                                fam_v,
                                rk_v,
                                epsilon_v,
                                na_v,
                                "fundamental",
                                slansky,
                                is_om_v,
                                q_leg=q_v,
                            )
                        )
                        edge_expr += mult_e * term
                    else:
                        qa = abs(q_u)
                        qb = abs(q_v)
                        same_sign = (q_u * q_v) >= 0
                        if same_sign:
                            term1 = (x_v**qb) / (x_u**qa)
                            term2 = (x_u**qa) / (x_v**qb)
                            rep_v1 = "antifundamental"
                            rep_v2 = "fundamental"
                        else:
                            term1 = sp.Integer(1) / ((x_u**qa) * (x_v**qb))
                            term2 = (x_u**qa) * (x_v**qb)
                            rep_v1 = "fundamental"
                            rep_v2 = "antifundamental"
                        if u in folded_flavor_set:
                            c_u_pos = _folded_so_fund_character(
                                dim_u, na_u, slansky
                            )
                            c_u_neg = c_u_pos
                        else:
                            c_u_pos = _node_fund_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                epsilon_u,
                                na_u,
                                "fundamental",
                                slansky,
                                is_om_u,
                                q_leg=qa,
                            )
                            c_u_neg = _node_fund_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                epsilon_u,
                                na_u,
                                "antifundamental",
                                slansky,
                                is_om_u,
                                q_leg=qa,
                            )
                        if v in folded_flavor_set:
                            c_v_pos = _folded_so_fund_character(
                                dim_v, na_v, slansky
                            )
                            c_v_neg = c_v_pos
                        else:
                            c_v_pos = _node_fund_character(
                                alg_v,
                                fam_v,
                                rk_v,
                                epsilon_v,
                                na_v,
                                rep_v1,
                                slansky,
                                is_om_v,
                                q_leg=qb,
                            )
                            c_v_neg = _node_fund_character(
                                alg_v,
                                fam_v,
                                rk_v,
                                epsilon_v,
                                na_v,
                                rep_v2,
                                slansky,
                                is_om_v,
                                q_leg=qb,
                            )
                        term1 *= c_u_pos * c_v_pos
                        term2 *= c_u_neg * c_v_neg
                        edge_expr += mult_e * (term1 + term2)

            edge_expr = prepare_expr(edge_expr)
            if edge_expr != 0:
                pe_hyper = _pe_with_ortho_sign(
                    edge_expr,
                    actual_vars,
                    t_power=1,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_max_mem_gb=poly_max_mem_gb,
                    baseline_rss=baseline_rss,
                )
                factors.append(pe_hyper)

            edge_expr_t2 = prepare_expr(edge_expr_t2)
            if edge_expr_t2 != 0:
                pe_hyper_t2 = _pe_with_ortho_sign(
                    edge_expr_t2,
                    actual_vars,
                    t_power=2,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_max_mem_gb=poly_max_mem_gb,
                    baseline_rss=baseline_rss,
                )
                factors.append(pe_hyper_t2)

        # Hyperedges (Multi-leg hypermultiplets & half-hypermultiplets)
        for he in quiver_hyperedges:
            mult_he = int(he.get("multiplicity", 1))
            if mult_he <= 0:
                continue
            nodes_he = he.get("nodes", ())
            charges_he = he.get("charges", (1,) * len(nodes_he))
            reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
            matter_he = he.get("matter", "full")
            if matter_he == "half":
                prod_fs = 1
                for u_a, q_a, rep_a in zip(
                    nodes_he, charges_he, reps_he, strict=False
                ):
                    if u_a in quiver.graph:
                        prod_fs *= _hyperedge_leg_fs_indicator(
                            quiver.graph.nodes[u_a]["data"], rep_a, int(q_a)
                        )
                if prod_fs != -1:
                    raise ValueError(
                        f"Half-hypermultiplet hyperedge {nodes_he} has "
                        f"Frobenius--Schur indicator {prod_fs} (expected -1 "
                        "for pseudoreal pairing in 3d N=4)."
                    )

            if any(u_a in cc_u_set for u_a in nodes_he):
                he_t2 = sp.Integer(1)
                he_sgn: sp.Expr = _W_ORTHO_SIGN
                for u_a, q_a, rep_a in zip(
                    nodes_he, charges_he, reps_he, strict=False
                ):
                    if u_a not in node_to_vars:
                        continue
                    na_a, x_a = node_to_vars[u_a]
                    data_a = quiver.graph.nodes[u_a]["data"]
                    alg_a = data_a.algebra
                    eps_a = data_a.epsilon
                    dim_a = data_a.N
                    fam_a = _get_cartan_fam(alg_a, eps_a)
                    rk_a = dim_a - 1 if alg_a in ("U", "SU") else data_a.rank
                    is_om_a = comp_sector.get(u_a, 0) == 1
                    qa_abs = abs(int(q_a)) if int(q_a) != 0 else 1
                    if u_a in cc_u_set:
                        he_t2 *= _cc_unitary_leg_t2_char(
                            alg_a, dim_a, na_a, rep_a, qa_abs
                        )
                    elif data_a.is_flavor and alg_a in ("U", "SU"):
                        if u_a in folded_flavor_set:
                            c_a = _folded_so_leg_char(
                                alg_a, dim_a, na_a, rep_a, 1, slansky
                            )
                            na_a_syms = [
                                s for s in na_a if isinstance(s, sp.Symbol)
                            ]
                            he_t2 *= _scale_char(c_a, na_a_syms, 2 * qa_abs)
                        else:
                            c_a = _node_rep_character(
                                alg_a,
                                fam_a,
                                rk_a,
                                eps_a,
                                dim_a,
                                na_a,
                                x_a,
                                rep_a,
                                int(q_a),
                                slansky,
                                is_o_minus=is_om_a,
                                conjugate=False,
                            )
                            vars_a = [
                                s for s in na_a if isinstance(s, sp.Symbol)
                            ] + ([x_a] if isinstance(x_a, sp.Symbol) else [])
                            he_t2 *= _scale_char(c_a, vars_a, 2)
                    else:
                        c_a = _node_rep_character(
                            alg_a,
                            fam_a,
                            rk_a,
                            eps_a,
                            dim_a,
                            na_a,
                            x_a,
                            rep_a,
                            int(q_a),
                            slansky,
                            is_o_minus=is_om_a,
                            conjugate=False,
                        )
                        na_a_syms = [
                            s for s in na_a if isinstance(s, sp.Symbol)
                        ]
                        he_t2 *= _scale_char(c_a, na_a_syms, 2)
                        if alg_a in ("USp", "E7") or (
                            alg_a == "SU" and dim_a == 2
                        ):
                            he_sgn *= _W_ORTHO_SIGN
                he_expr_cc = prepare_expr(
                    mult_he
                    * (
                        sp.Integer(1)
                        if he_sgn.subs(_W_ORTHO_SIGN, -1) == 1
                        else _W_ORTHO_SIGN
                    )
                    * he_t2
                )
                if he_expr_cc != 0:
                    factors.append(
                        _pe_with_ortho_sign(
                            he_expr_cc,
                            actual_vars,
                            t_power=2,
                            num_vars=num_vars,
                            order_2x=2 * order,
                            max_terms=max_terms,
                            poly_max_mem_gb=poly_max_mem_gb,
                            baseline_rss=baseline_rss,
                        )
                    )
                continue

            term_pos = sp.Integer(1)
            term_neg = sp.Integer(1)
            for u_a, q_a, rep_a in zip(
                nodes_he, charges_he, reps_he, strict=False
            ):
                if u_a not in node_to_vars:
                    continue
                na_a, x_a = node_to_vars[u_a]
                data_a = quiver.graph.nodes[u_a]["data"]
                alg_a = data_a.algebra
                eps_a = data_a.epsilon
                dim_a = data_a.N
                fam_a = _get_cartan_fam(alg_a, eps_a)
                rk_a = dim_a - 1 if alg_a in ("U", "SU") else data_a.rank
                is_om_a = comp_sector.get(u_a, 0) == 1
                if u_a in folded_flavor_set:
                    qa_fl = abs(int(q_a)) if int(q_a) != 0 else 1
                    c_fl = _folded_so_leg_char(
                        alg_a, dim_a, na_a, rep_a, qa_fl, slansky
                    )
                    term_pos *= c_fl
                    if matter_he != "half":
                        term_neg *= c_fl
                else:
                    x_a_eff = sp.Integer(1) if matter_he == "half" else x_a
                    term_pos *= _node_rep_character(
                        alg_a,
                        fam_a,
                        rk_a,
                        eps_a,
                        dim_a,
                        na_a,
                        x_a_eff,
                        rep_a,
                        int(q_a),
                        slansky,
                        is_o_minus=is_om_a,
                        conjugate=False,
                    )
                    if matter_he != "half":
                        term_neg *= _node_rep_character(
                            alg_a,
                            fam_a,
                            rk_a,
                            eps_a,
                            dim_a,
                            na_a,
                            x_a_eff,
                            rep_a,
                            int(q_a),
                            slansky,
                            is_o_minus=is_om_a,
                            conjugate=True,
                        )

            he_expr = (
                mult_he * term_pos
                if matter_he == "half"
                else mult_he * (term_pos + term_neg)
            )
            he_expr = prepare_expr(he_expr)
            if he_expr != 0:
                pe_he = _pe_with_ortho_sign(
                    he_expr,
                    actual_vars,
                    t_power=1,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_max_mem_gb=poly_max_mem_gb,
                    baseline_rss=baseline_rss,
                )
                factors.append(pe_he)

        # Nodes (Vector multiplets & Haar)
        for idx in gauge_node_indices:
            na_vars, _x_var = node_to_vars[idx]
            data = quiver.graph.nodes[idx]["data"]
            rank = data.rank
            dim_n = data.N
            alg = data.algebra
            eps = data.epsilon
            is_om_idx = comp_sector.get(idx, 0) == 1
            is_cc_idx = idx in cc_u_set
            fam = _get_cartan_fam(alg, eps)
            rk_n = dim_n - 1 if alg in ("U", "SU") else rank
            inc_u1 = (
                idx not in decouple_node_indices
                and idx not in constrained_u1_nodes
            )

            if is_cc_idx:
                vectors_expr = _unitary_cc_adj_character(
                    alg, dim_n, na_vars, inc_u1
                )
            else:
                vectors_expr = _node_adj_character(
                    alg,
                    fam,
                    rk_n,
                    eps,
                    na_vars,
                    inc_u1,
                    slansky,
                    is_om_idx,
                )

            vectors_expr = prepare_expr(vectors_expr)
            pe_node = PolySeries.from_scalar(
                1,
                num_vars,
                order=2 * order,
                max_terms=max_terms,
                max_mem_gb=poly_max_mem_gb,
            )
            if baseline_rss > 0:
                pe_node._baseline_rss = baseline_rss
            pe_node.check_memory()
            if vectors_expr != 0:
                pe_vector = _pe_with_ortho_sign(
                    -vectors_expr,
                    actual_vars,
                    t_power=2,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_max_mem_gb=poly_max_mem_gb,
                    baseline_rss=baseline_rss,
                )
                pe_node = pe_node * pe_vector

            if is_cc_idx:
                haar_expr = _unitary_cc_haar_measure(alg, dim_n, na_vars)
            else:
                haar_expr = _node_haar_measure(
                    alg,
                    rank,
                    eps,
                    dim_n,
                    f"y{idx}",
                    slansky,
                    is_om_idx,
                )

            haar_expr = prepare_expr(haar_expr)
            if haar_expr != 1:
                p_haar = PolySeries.from_sympy(
                    haar_expr,
                    actual_vars,
                    t_power=0,
                    num_vars=num_vars,
                    order=2 * order,
                    max_terms=max_terms,
                    max_mem_gb=poly_max_mem_gb,
                )
                if baseline_rss > 0:
                    p_haar._baseline_rss = baseline_rss
                p_haar.check_memory()
                pe_node = pe_node * p_haar

            factors.append(pe_node)

        # 3. Variable Elimination (DP)
        factors = _eliminate_gauge_vars(
            factors,
            gauge_vars,
            var_to_idx,
            var_moduli=var_moduli_idx,
            verbose=verbose,
        )

        if factors:
            res = factors[0]
            for f in factors[1:]:
                res = res * f
        else:
            res = PolySeries.from_scalar(
                1,
                num_vars,
                2 * order,
                max_terms=max_terms,
                max_mem_gb=poly_max_mem_gb,
            )
            if baseline_rss > 0:
                res._baseline_rss = baseline_rss
            res.check_memory()

        if _return_raw_poly:
            n_fv = len(flavor_vars) if any_refined else 0
            proj_coeffs = []
            for c_dict in res.coeffs:
                if not c_dict:
                    proj_coeffs.append({})
                elif n_fv > 0:
                    proj_coeffs.append(
                        {k[-n_fv:]: v for k, v in c_dict.items()}
                    )
                else:
                    total_c = sum(c_dict.values())
                    proj_coeffs.append(
                        {(): total_c} if abs(total_c) > _ZERO_PRUNE_TOL else {}
                    )
            res_proj = PolySeries(
                proj_coeffs,
                res.order,
                res.min_free_gb,
                res.max_terms,
                max_mem_gb=res.max_mem_gb,
            )
            res._copy_limits_to(res_proj)
            res_proj.check_memory()
            return res_proj, flavor_vars, node_fugacities, any_refined

    res_orders = []
    for n in range(2 * order + 1):
        if n <= res.order and res.coeffs[n]:
            res_orders.append(ResPoly(res.coeffs[n], actual_vars))
        else:
            res_orders.append(None)

    k_free = int(getattr(quiver, "free_hypers", 0))
    hb_val_bare = (hb_val - k_free) if hb_val is not None else None
    if not _validate_higgs_res_orders(
        res_orders,
        any_refined=any_refined,
        fugacities=fugacities,
        hb_val_bare=hb_val_bare,
        order=order,
        double_charge=double_charge,
        prefix="Higgs branch Hilbert series",
        warn=warn,
    ):
        return None

    fh_quot = getattr(quiver, "free_hypers_quotient", None)
    if as_list:
        if k_free > 0:
            res_orders = _convolve_free_hypers(
                res_orders, k_free, actual_vars, quotient=fh_quot
            )
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not any_refined:
                out_list.append(_scalar_to_exact_sympy(p.get_constant_term()))
            else:
                out_list.append(sp.expand(p.to_sympy()))
        return out_list

    t_sym = sp.Symbol("t")
    res_expr = sp.Integer(0)
    for i, p in enumerate(res_orders):
        if not p:
            continue
        t_pow = sp.Integer(i) if double_charge else sp.Rational(i, 2)
        if not any_refined:
            coeff = _scalar_to_exact_sympy(p.get_constant_term())
            res_expr += coeff * (t_sym**t_pow)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**t_pow)

    out_sr = SeriesResult(
        res_expr,
        grading_var=t_sym,
        fugacities=flavor_vars if any_refined else [],
        order=2 * order if double_charge else order,
        branch="higgs",
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
    if k_free > 0:
        out_sr = out_sr.convolve_free_hypers(k_free, quotient=fh_quot)
    return out_sr


def _evaluate_hs_higgs_twisted_element(
    quiver: Any,
    element: Sequence[tuple[int, ...]],
    order: int = 10,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    refined: bool | list[int] | set[int] | tuple[int, ...] = False,
    unrefine_nodes: Sequence[int] | int | None = None,
    fugacities: dict[int, Any] | Sequence[Any] | str | None = None,
    slansky: bool = False,
    decoupling_node: int | bool | None = None,
    global_flavor_rep: dict[int, int] | None = None,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    cc_set: set[int] | None = None,
    *,
    verbose: bool = False,
    _folded_flavor_reps: set[int] | None = None,
    _global_su_orbits: Sequence[tuple[int, ...]] | None = None,
    _all_cc_unitary_nodes: set[int] | None = None,
    _cycle_comp_sector: dict[tuple[int, ...], int] | None = None,
    _cycle_cc_unitary: set[tuple[int, ...]] | None = None,
    _edge_sign_set: frozenset[tuple[int, int]] | None = None,
) -> tuple[
    PolySeries,
    list[sp.Symbol],
    dict[int, tuple[sp.Symbol, ...]],
    bool,
]:
    """Evaluate the twisted Molien--Weyl integral for `gamma in Gamma`.

    Decomposes `gamma` into disjoint gauge vertex cycles
    `c in C_gauge(gamma)` with monodromy fugacities `Z_c in T_{H_c}` and
    Haar measure `dmu_{H_c}(Z_c)`, scales vector multiplet F-term
    numerators by `t |-> t^|c|`, and evaluates directed
    half-hypermultiplet edge and hyperedge orbits of length `L` with
    `t^(1/2) |-> t^(L/2)` (represented internally on the `u = t^(1/2)` grid)
    and fugacity powers `Z_{c_u}^(L/|c_u|), Z_{c_v}^(L/|c_v|)`.

    Args:
        quiver (Quiver): The quiver gauge theory.
        element (Sequence[tuple[int, ...]]): Permutation `gamma in Gamma` in
            disjoint cycle tuple notation.
        order (int): Polynomial truncation degree in `t`. Defaults to 10.
        max_mem_gb (float): Memory cap in GB for `PolySeries`. Defaults to
            0.0.
        max_terms (int): Term cap for `PolySeries`. Defaults to 10_000_000.
        refined (bool | Sequence[int]): Flavor refinement selector. Defaults to
            False.
        unrefine_nodes (Sequence[int] | int | None, optional): Flavor nodes to
            exclude from refinement. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping. Defaults to None.
        slansky (bool, optional): Whether to use Slansky Dynkin label ordering.
            Defaults to False.
        decoupling_node (int | bool | None, optional): Node index (preferring a
            `Gamma`-fixed unitary node) or boolean flag for overall
            U(1) decoupling. Defaults to None.
        global_flavor_rep (dict[int, int] | None, optional): Mapping from each
            flavor node index to the canonical representative of its global
            `Gamma`-orbit. Defaults to None.
        ungauge_mode (str, optional): Overall U(1) ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.
        cc_set (set[int] | None, optional): Gauge nodes carrying a discrete
            `Z_2` charge-conjugation twist alongside `element`. Defaults to
            `None`.
        verbose (bool, optional): If `True`, print variable-elimination
            progress. Defaults to `False`.
        _folded_flavor_reps (set[int] | None, optional): Canonical global
            flavor orbit representatives folded from `U(N_f)` to `SO(N_f)`.
            Defaults to `None`.
        _global_su_orbits (Sequence[tuple[int, ...]] | None, optional):
            Canonical global `Gamma`-orbits of `"SU"` gauge nodes (`N >= 2`).
            Defaults to `None`.
        _all_cc_unitary_nodes (set[int] | None, optional): Union of all `U/SU`
            gauge nodes subject to discrete charge conjugation across sectors.
            Defaults to `None`.
        _cycle_comp_sector (dict[tuple[int, ...], int] | None, optional):
            Internal mapping `{cycle_tuple: 0 | 1}` fixing the connected (`0`)
            or disconnected (`1`) monodromy component for each `O/Pin` or `SO`
            gauge cycle. Defaults to `None`.
        _cycle_cc_unitary (set[tuple[int, ...]] | None, optional): Internal set
            of `U/SU` gauge cycles whose monodromy lies in the charge
            conjugation coset. Defaults to `None`.
        _edge_sign_set (frozenset[tuple[int, int]] | None, optional): Internal
            central `Z_2` edge-sign coset indicator set. Defaults to `None`.

    Returns:
        tuple: `(res_projected, flavor_vars, node_fugacities, any_refined)`.

    Raises:
        ValueError: If any node index in `element` is absent from `quiver`
            or if nodes within a cycle have mismatched algebras, dimensions,
            ranks, or flavor status.
    """
    import math
    import operator
    from collections import defaultdict

    from mqtools.hilbert_series.branches.coulomb.evaluation import (
        _normalize_lattice_constraints,
    )
    from mqtools.physics import _get_quiver_hyperedges

    sorted_indices = sorted(quiver.graph.nodes())
    quiver_hyperedges = _get_quiver_hyperedges(quiver)
    he_node_set = {u for he in quiver_hyperedges for u in he.get("nodes", ())}
    gauge_node_indices = [
        i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_node_indices = [
        i for i in sorted_indices if quiver.graph.nodes[i]["data"].is_flavor
    ]

    if global_flavor_rep is None:
        global_flavor_rep = {idx: idx for idx in flavor_node_indices}

    active_cc = set(cc_set) if cc_set else set()
    folded_flavor_reps = (
        set(_folded_flavor_reps) if _folded_flavor_reps else set()
    )

    if isinstance(refined, (list, tuple, set)):
        raw_ref = {int(i) for i in refined} & set(flavor_node_indices)
        refined_flavor_set = {
            idx
            for idx in flavor_node_indices
            if global_flavor_rep[idx] in {global_flavor_rep[r] for r in raw_ref}
        }
    elif refined or fugacities is not None:
        refined_flavor_set = set(flavor_node_indices)
    else:
        refined_flavor_set = set()

    if unrefine_nodes is not None:
        un_set = (
            {int(unrefine_nodes)}
            if isinstance(unrefine_nodes, int)
            else {int(i) for i in unrefine_nodes}
        )
        un_reps = {
            global_flavor_rep[i] for i in un_set if i in global_flavor_rep
        }
        refined_flavor_set = {
            idx
            for idx in refined_flavor_set
            if global_flavor_rep[idx] not in un_reps
        }

    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if (v == 1 or v is False) and int(k) in global_flavor_rep:
                rep_k = global_flavor_rep[int(k)]
                refined_flavor_set = {
                    idx
                    for idx in refined_flavor_set
                    if global_flavor_rep[idx] != rep_k
                }

    is_enhanced_flavor = {
        idx: (
            global_flavor_rep[idx] not in folded_flavor_reps
            and _is_su2_enhanced_unitary_flavor(
                quiver, idx, he_node_set, blocked_gauge_nodes=active_cc
            )
        )
        for idx in flavor_node_indices
    }

    # Build vertex permutation map and validate cycle node compatibility
    perm_map = {u: u for u in sorted_indices}
    for cycle in element:
        k_c = len(cycle)
        if k_c > 1:
            u_ref = cycle[0]
            if u_ref not in perm_map:
                raise ValueError(f"Cycle node {u_ref} is not in quiver.")
            d_ref = quiver.graph.nodes[u_ref]["data"]
            sig_ref = (
                d_ref.algebra,
                d_ref.N,
                d_ref.rank,
                d_ref.is_flavor,
                getattr(d_ref, "global_form", None),
            )
            for idx_c, u in enumerate(cycle):
                if u not in perm_map:
                    raise ValueError(f"Cycle node {u} is not in quiver.")
                d_u = quiver.graph.nodes[u]["data"]
                sig_u = (
                    d_u.algebra,
                    d_u.N,
                    d_u.rank,
                    d_u.is_flavor,
                    getattr(d_u, "global_form", None),
                )
                if sig_u != sig_ref:
                    raise ValueError(
                        f"Invalid wreathing cycle {cycle}: node {u} ({sig_u}) "
                        f"is incompatible with node {u_ref} ({sig_ref})."
                    )
                perm_map[u] = cycle[(idx_c + 1) % k_c]

    visited = set()
    gauge_cycles: list[tuple[int, ...]] = []
    node_to_cycle: dict[int, tuple[int, ...]] = {}
    for u in gauge_node_indices:
        if u not in visited:
            cyc = []
            curr = u
            while curr not in visited:
                visited.add(curr)
                cyc.append(curr)
                curr = perm_map[curr]
            min_pos = cyc.index(min(cyc))
            cyc_t = tuple(cyc[min_pos:] + cyc[:min_pos])
            gauge_cycles.append(cyc_t)
            for v in cyc_t:
                node_to_cycle[v] = cyc_t

    for u in flavor_node_indices:
        if u not in visited:
            cyc = []
            curr = u
            while curr not in visited:
                visited.add(curr)
                cyc.append(curr)
                curr = perm_map[curr]
            min_pos = cyc.index(min(cyc))
            cyc_t = tuple(cyc[min_pos:] + cyc[:min_pos])
            for v in cyc_t:
                node_to_cycle[v] = cyc_t

    disc_ortho_cycles = [
        cyc
        for cyc in gauge_cycles
        if getattr(quiver.graph.nodes[cyc[0]]["data"], "global_form", None)
        in _DISCONNECTED_ORTHO_FORMS
    ]

    if (
        _cycle_comp_sector is None
        and _cycle_cc_unitary is None
        and (disc_ortho_cycles or active_cc)
    ):
        cc_so_nodes = {
            u
            for u in active_cc
            if quiver.graph.nodes[u]["data"].algebra == "SO"
        }
        cc_u_nodes = {
            u
            for u in active_cc
            if quiver.graph.nodes[u]["data"].algebra in ("U", "SU")
        }
        cyc_cc_u_fixed = {
            cyc
            for cyc in gauge_cycles
            if quiver.graph.nodes[cyc[0]]["data"].algebra in ("U", "SU")
            and sum(1 for u_c in cyc if u_c in cc_u_nodes) % 2 == 1
        }
        n_sectors = 1 << len(disc_ortho_cycles)
        total_series: PolySeries | None = None
        flavor_vars_out: list[sp.Symbol] = []
        node_fugacities_out: dict[int, tuple[sp.Symbol, ...]] = {}
        any_refined_out = False
        for comp_tuple in itertools.product(
            (0, 1), repeat=len(disc_ortho_cycles)
        ):
            sector_map = dict(zip(disc_ortho_cycles, comp_tuple, strict=False))
            for cyc in gauge_cycles:
                if quiver.graph.nodes[cyc[0]]["data"].algebra == "SO":
                    cc_p = sum(1 for u_c in cyc if u_c in cc_so_nodes) % 2
                    if cc_p:
                        sector_map[cyc] = sector_map.get(cyc, 0) ^ 1
            sec_res, f_vars, node_fugs, is_ref = (
                _evaluate_hs_higgs_twisted_element(
                    quiver=quiver,
                    element=element,
                    order=order,
                    max_mem_gb=max_mem_gb,
                    max_terms=max_terms,
                    refined=refined,
                    unrefine_nodes=unrefine_nodes,
                    fugacities=fugacities,
                    slansky=slansky,
                    decoupling_node=decoupling_node,
                    global_flavor_rep=global_flavor_rep,
                    ungauge_mode=ungauge_mode,
                    lattice_constraints=lattice_constraints,
                    cc_set=active_cc,
                    _folded_flavor_reps=folded_flavor_reps,
                    _global_su_orbits=_global_su_orbits,
                    _all_cc_unitary_nodes=_all_cc_unitary_nodes,
                    _cycle_comp_sector=sector_map,
                    _cycle_cc_unitary=cyc_cc_u_fixed,
                    _edge_sign_set=_edge_sign_set,
                )
            )
            flavor_vars_out = f_vars
            node_fugacities_out = node_fugs
            any_refined_out = is_ref
            total_series = (
                sec_res if total_series is None else (total_series + sec_res)
            )
        assert total_series is not None
        avg_series = _divide_poly_series_exact(total_series, n_sectors)
        return avg_series, flavor_vars_out, node_fugacities_out, any_refined_out

    cyc_sector = _cycle_comp_sector or {}
    cyc_cc_u = _cycle_cc_unitary or set()

    # 1. Setup Cycle & Flavor Variables
    gauge_vars: list[sp.Symbol] = []
    flavor_vars: list[sp.Symbol] = []
    unrefined_flavor_vars: list[sp.Symbol] = []
    cycle_to_vars: dict[tuple[int, ...], tuple[list[sp.Symbol], sp.Expr]] = {}
    flavor_rep_to_vars: dict[int, tuple[list[sp.Expr], sp.Expr]] = {}
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}

    unique_flavor_reps = sorted(
        {global_flavor_rep[i] for i in flavor_node_indices}
    )
    seq_fugacities_map: dict[int, Any] = {}
    if fugacities is not None and not isinstance(fugacities, dict):
        if isinstance(fugacities, (list, tuple)):
            target_list = (
                unique_flavor_reps
                if len(fugacities) == len(unique_flavor_reps)
                else flavor_node_indices
            )
            for f_idx, spec in zip(target_list, fugacities, strict=False):
                rep_f = global_flavor_rep.get(f_idx, f_idx)
                seq_fugacities_map[rep_f] = spec
                if spec == 1 or spec is False:
                    refined_flavor_set = {
                        idx
                        for idx in refined_flavor_set
                        if global_flavor_rep[idx] != rep_f
                    }
        elif len(unique_flavor_reps) == 1:
            seq_fugacities_map[unique_flavor_reps[0]] = fugacities

    for rep in unique_flavor_reps:
        data = quiver.graph.nodes[rep]["data"]
        rank = data.rank
        dim_n = data.N
        algebra = data.algebra
        is_enhanced = is_enhanced_flavor.get(rep, False)
        is_folded_rep = rep in folded_flavor_reps
        if is_folded_rep:
            alg_rank = dim_n // 2
        elif algebra in ("U", "SU"):
            alg_rank = dim_n - 1
        else:
            alg_rank = rank

        if alg_rank > 0 or (is_enhanced and dim_n > 0):
            if is_enhanced:
                na_vars: list[sp.Expr] = [
                    sp.Symbol(f"yf{rep}_{i + 1}") for i in range(dim_n)
                ]
            else:
                na_vars = [
                    sp.Symbol(f"yf{rep}_{i + 1}") for i in range(alg_rank)
                ]
        else:
            na_vars = []

        if not is_enhanced and not is_folded_rep and algebra == "U":
            u1_var: sp.Expr = sp.Symbol(f"xf{rep}")
        else:
            u1_var = sp.Integer(1)

        node_syms = [s for s in na_vars if isinstance(s, sp.Symbol)] + (
            [u1_var] if isinstance(u1_var, sp.Symbol) else []
        )
        custom_spec = None
        if isinstance(fugacities, dict):
            for f_member in flavor_node_indices:
                if (
                    global_flavor_rep[f_member] == rep
                    and f_member in fugacities
                ):
                    custom_spec = fugacities[f_member]
                    break
        elif rep in seq_fugacities_map:
            custom_spec = seq_fugacities_map[rep]

        if custom_spec is not None and node_syms:
            custom_syms = _resolve_custom_flavor_syms(
                custom_spec, len(node_syms)
            )
            if len(custom_syms) == len(node_syms):
                na_vars = custom_syms[: len(na_vars)]
                if isinstance(u1_var, sp.Symbol):
                    u1_var = custom_syms[-1]
                node_syms = [s for s in custom_syms if isinstance(s, sp.Symbol)]
            elif len(custom_syms) == len(na_vars) and len(na_vars) > 0:
                na_vars = custom_syms
                node_syms = [
                    s for s in custom_syms if isinstance(s, sp.Symbol)
                ] + ([u1_var] if isinstance(u1_var, sp.Symbol) else [])

        if rep in refined_flavor_set and node_syms:
            for s in node_syms:
                if s not in flavor_vars:
                    flavor_vars.append(s)
            node_fugacities[rep] = tuple(node_syms)
        else:
            unrefined_flavor_vars.extend(node_syms)

        flavor_rep_to_vars[rep] = (na_vars, u1_var)

    for cyc in gauge_cycles:
        rep = cyc[0]
        data = quiver.graph.nodes[rep]["data"]
        rank = data.rank
        dim_n = data.N
        algebra = data.algebra
        is_om_cyc = cyc_sector.get(cyc, 0) == 1
        is_cc_cyc = cyc in cyc_cc_u
        if is_cc_cyc:
            alg_rank = dim_n // 2
        elif algebra in ("U", "SU"):
            alg_rank = dim_n - 1
        elif is_om_cyc and data.epsilon == 0:
            alg_rank = max(0, rank - 1)
        else:
            alg_rank = rank
        na_vars_g = [sp.Symbol(f"y{rep}_{i + 1}") for i in range(alg_rank)]
        u1_var_g = (
            sp.Symbol(f"x{rep}")
            if (algebra == "U" and not is_cc_cyc)
            else sp.Integer(1)
        )
        gauge_vars.extend(na_vars_g)
        if isinstance(u1_var_g, sp.Symbol):
            gauge_vars.append(u1_var_g)
        cycle_to_vars[cyc] = (na_vars_g, u1_var_g)

    any_refined = len(flavor_vars) > 0

    cc_u_nodes = {
        w
        for w in active_cc
        if w in quiver.graph
        and quiver.graph.nodes[w]["data"].algebra in ("U", "SU")
    }

    norm_constraints = _primitive_constraint_rows(
        _normalize_lattice_constraints(quiver, lattice_constraints)
    )
    constrained_node_support = {u for w in norm_constraints for u in w}

    # Overall U(1) decoupling across perm_map-orbits of the abelian kernel
    from mqtools.hilbert_series.branches.coulomb.utils import (
        _compute_twisted_abelian_kernel_action,
        _get_abelian_matter_kernel,
    )

    is_fixed_charge = ungauge_mode == "fixed-charge"
    x_decouple_subs: dict[sp.Symbol, sp.Expr] = {}
    decouple_cycle_mult: dict[tuple[int, ...], int] = {}
    kernel_fterm_inv_poly: list[int] | None = None
    basis_w_sec, _ = _get_abelian_matter_kernel(quiver)
    dec_comps = [
        sorted(u_k for u_k, v_k in vec.items() if v_k != 0)
        for vec in basis_w_sec
    ]
    n_dec_u1 = len(dec_comps)

    def _apply_cycle_decoupling(
        dec_cyc: tuple[int, ...], mult_orb: int
    ) -> None:
        """Eliminate one diagonal `U(1)` variable on wreathed cycle `dec_cyc`.

        Args:
            dec_cyc (tuple[int, ...]): Gauge cycle tuple to decouple.
            mult_orb (int): Orbit length of decoupled gauge components.
        """
        decouple_cycle_mult[dec_cyc] = mult_orb
        _na_dec, u1_dec = cycle_to_vars[dec_cyc]
        e_diag = 0
        p_par = 0
        for u_c in dec_cyc:
            e_diag += -1 if p_par else 1
            if u_c in cc_u_nodes:
                p_par ^= 1
        if (
            e_diag != 0
            and isinstance(u1_dec, sp.Symbol)
            and u1_dec in gauge_vars
        ):
            x_decouple_subs[u1_dec] = sp.Integer(1)
            gauge_vars.remove(u1_dec)

    if decoupling_node is not False:
        explicit_dn = (
            decoupling_node
            if (
                isinstance(decoupling_node, int)
                and not isinstance(decoupling_node, bool)
                and decoupling_node in node_to_cycle
                and not quiver.graph.nodes[decoupling_node]["data"].is_flavor
                and quiver.graph.nodes[decoupling_node]["data"].algebra == "U"
            )
            else None
        )
        if (
            is_fixed_charge
            and explicit_dn is not None
            and n_dec_u1 == 0
            and node_to_cycle[explicit_dn] in cycle_to_vars
        ):
            _apply_cycle_decoupling(node_to_cycle[explicit_dn], 1)
        elif n_dec_u1 > 0:
            has_dec_overlap = n_dec_u1 > 1 and any(
                bool(set(dec_comps[i_a]) & set(dec_comps[i_b]))
                for i_a in range(n_dec_u1)
                for i_b in range(i_a + 1, n_dec_u1)
            )
            all_k0_nodes = {u_c for comp in dec_comps for u_c in comp}
            if has_dec_overlap and not (
                decoupling_node is None
                and (all_k0_nodes & constrained_node_support)
            ):
                inv_piv_idxs, det_q_h = _compute_twisted_abelian_kernel_action(
                    quiver,
                    basis_w_sec,
                    perm_map,
                    cc_u_nodes,
                    gauge_cycles,
                    forbid_cc_cycles=False,
                )
                for c_idx_h in inv_piv_idxs:
                    dec_cyc_h = gauge_cycles[c_idx_h]
                    _na_d, u1_d = cycle_to_vars[dec_cyc_h]
                    if isinstance(u1_d, sp.Symbol) and u1_d in gauge_vars:
                        x_decouple_subs[u1_d] = sp.Integer(1)
                        gauge_vars.remove(u1_d)
                q_deg_h = len(det_q_h) - 1
                inv_k0 = [0] * (order + 1)
                inv_k0[0] = 1
                for n_i in range(1, order + 1):
                    acc_k0 = 0
                    for d_i in range(1, min(q_deg_h, n_i) + 1):
                        acc_k0 -= det_q_h[d_i] * inv_k0[n_i - d_i]
                    inv_k0[n_i] = acc_k0
                kernel_fterm_inv_poly = inv_k0
            else:
                node_to_dec_comp: dict[int, int] = {}
                for c_idx, comp in enumerate(dec_comps):
                    for u_c in comp:
                        node_to_dec_comp[u_c] = c_idx
                visited_comp_ids: set[int] = set()
                for c_idx in range(len(dec_comps)):
                    if c_idx in visited_comp_ids:
                        continue
                    orb_comp_ids: list[int] = []
                    curr_cid: int | None = c_idx
                    while (
                        curr_cid is not None
                        and curr_cid not in visited_comp_ids
                    ):
                        visited_comp_ids.add(curr_cid)
                        orb_comp_ids.append(curr_cid)
                        rep_u = dec_comps[curr_cid][0]
                        curr_cid = node_to_dec_comp.get(
                            perm_map.get(rep_u, rep_u)
                        )
                    orb_nodes = {
                        u_c for cid in orb_comp_ids for u_c in dec_comps[cid]
                    }
                    if decoupling_node is None and (
                        orb_nodes & constrained_node_support
                    ):
                        continue
                    m_orb = len(orb_comp_ids)

                    chosen_cyc: tuple[int, ...] | None = None
                    if explicit_dn is not None and explicit_dn in orb_nodes:
                        cand_cyc = node_to_cycle[explicit_dn]
                        if cand_cyc in cycle_to_vars:
                            chosen_cyc = cand_cyc

                    sorted_cycles = sorted(
                        gauge_cycles, key=lambda c: (len(c), c[0])
                    )
                    cand_list = (
                        [chosen_cyc]
                        + [c for c in sorted_cycles if c != chosen_cyc]
                        if chosen_cyc is not None
                        else sorted_cycles
                    )
                    decouple_cyc_orb: tuple[int, ...] | None = None
                    for cyc in cand_list:
                        if (
                            cyc[0] in orb_nodes
                            and quiver.graph.nodes[cyc[0]]["data"].algebra
                            == "U"
                        ):
                            decouple_cyc_orb = cyc
                            break
                    if decouple_cyc_orb is not None:
                        _apply_cycle_decoupling(decouple_cyc_orb, m_orb)
            if (
                is_fixed_charge
                and explicit_dn is not None
                and node_to_cycle[explicit_dn] not in decouple_cycle_mult
                and node_to_cycle[explicit_dn] in cycle_to_vars
            ):
                _apply_cycle_decoupling(node_to_cycle[explicit_dn], 1)

    constraint_subs: dict[sp.Symbol, sp.Expr] = {}
    constrained_u1_cycles: set[tuple[int, ...]] = set()
    gauge_sym_moduli: dict[sp.Symbol, int] = {}
    constraint_fterm_inv_poly: list[int] | None = None
    if norm_constraints:
        active_u_cycles = [
            cyc_c
            for cyc_c in gauge_cycles
            if cyc_c in cycle_to_vars
            and isinstance(cycle_to_vars[cyc_c][1], sp.Symbol)
            and cycle_to_vars[cyc_c][1] in gauge_vars
        ]
        active_u_syms = [cycle_to_vars[cyc_c][1] for cyc_c in active_u_cycles]
        cyc_diag_sign: dict[tuple[int, ...], dict[int, int]] = {}
        for cyc_c in active_u_cycles:
            s_map_c: dict[int, int] = {}
            p_par = 0
            for u_c in cyc_c:
                s_map_c[u_c] = -1 if p_par else 1
                if u_c in cc_u_nodes:
                    p_par ^= 1
            cyc_diag_sign[cyc_c] = s_map_c
        dec_torus_reps = {
            cyc_d[0]
            for cyc_d in decouple_cycle_mult
            if cyc_d and cycle_to_vars[cyc_d][1] in x_decouple_subs
        }
        u_torus_nodes = [
            u_g
            for u_g in gauge_node_indices
            if quiver.graph.nodes[u_g]["data"].algebra == "U"
            and u_g not in dec_torus_reps
        ]
        exp_rows = _project_wreathed_cycle_constraints(
            quiver,
            norm_constraints,
            active_u_cycles,
            cyc_diag_sign,
            u_torus_nodes,
        )
        c_subs, kept_c_syms, sym_mods, rank_c = (
            _solve_torus_lattice_constraints(exp_rows, active_u_syms)
        )
        if rank_c > 0:
            constraint_subs.update(c_subs)
            for s_old in active_u_syms:
                if s_old in gauge_vars:
                    gauge_vars.remove(s_old)
            gauge_vars.extend(kept_c_syms)
            gauge_sym_moduli.update(sym_mods)

        # Compute exact twisted F-term cancellation 1 / det_C(I - z P_C(gamma))
        dec_u_reps = {cyc_d[0] for cyc_d in decouple_cycle_mult if cyc_d}
        u_all = [
            u_g
            for u_g in gauge_node_indices
            if quiver.graph.nodes[u_g]["data"].algebra == "U"
            and u_g not in dec_u_reps
        ]
        if u_all:
            b_raw = sp.Matrix(
                [
                    [
                        int(w_map.get(u_g, 0))
                        * int(quiver.graph.nodes[u_g]["data"].N)
                        for u_g in u_all
                    ]
                    for w_map in norm_constraints
                ]
            )
            rref_b, piv_b = b_raw.T.rref()
            basis_rows = [b_raw.row(int(r_i)) for r_i in piv_b]
            if basis_rows:
                b_mat = sp.Matrix.vstack(*basis_rows)
                perm_inv = {v: k for k, v in perm_map.items()}
                img_rows = []
                for b_r in basis_rows:
                    b_dict = {u_all[j]: b_r[0, j] for j in range(len(u_all))}
                    img_rows.append(
                        [
                            (-1 if perm_inv.get(u_g, u_g) in cc_u_nodes else 1)
                            * b_dict.get(perm_inv.get(u_g, u_g), 0)
                            for u_g in u_all
                        ]
                    )
                img_mat = sp.Matrix(img_rows)
                # Solve P_mat * b_mat = img_mat over Q
                bt_b = b_mat * b_mat.T
                p_mat = img_mat * b_mat.T * bt_b.inv()
                z_chr = sp.Symbol("_z_chr")
                det_poly = sp.expand(
                    (sp.eye(len(basis_rows)) - z_chr * p_mat).det()
                )
                q_deg = len(basis_rows)
                q_coeffs = [
                    int(
                        sp.nsimplify(
                            det_poly.subs(z_chr, 0)
                            if d_i == 0
                            else det_poly.coeff(z_chr, d_i),
                            rational=True,
                        )
                    )
                    for d_i in range(q_deg + 1)
                ]
                inv_c = [0] * (order + 1)
                inv_c[0] = 1
                for n_i in range(1, order + 1):
                    acc_q = 0
                    for d_i in range(1, min(q_deg, n_i) + 1):
                        acc_q -= q_coeffs[d_i] * inv_c[n_i - d_i]
                    inv_c[n_i] = acc_q
                constraint_fterm_inv_poly = inv_c

    if kernel_fterm_inv_poly is not None:
        if constraint_fterm_inv_poly is None:
            constraint_fterm_inv_poly = kernel_fterm_inv_poly
        else:
            constraint_fterm_inv_poly = [
                sum(
                    kernel_fterm_inv_poly[a_i]
                    * constraint_fterm_inv_poly[n_i - a_i]
                    for a_i in range(n_i + 1)
                )
                for n_i in range(order + 1)
            ]

    baryonic_cycles: set[tuple[int, ...]] = set()
    cand_su_orbits = (
        list(_global_su_orbits)
        if _global_su_orbits is not None
        else sorted(
            (
                cyc
                for cyc in gauge_cycles
                if quiver.graph.nodes[cyc[0]]["data"].algebra == "SU"
                and int(quiver.graph.nodes[cyc[0]]["data"].N) >= 2
            ),
            key=lambda c: c[0],
        )
    )
    su_rep_map = {u_o: orb[0] for orb in cand_su_orbits for u_o in orb}
    if isinstance(refined, (list, tuple, set)):
        refined_su_reps = {
            su_rep_map[int(i)] for i in refined if int(i) in su_rep_map
        }
    elif refined or fugacities is not None:
        refined_su_reps = {orb[0] for orb in cand_su_orbits}
    else:
        refined_su_reps = set()
    if unrefine_nodes is not None:
        un_su = (
            {int(unrefine_nodes)}
            if isinstance(unrefine_nodes, int)
            else {int(i) for i in unrefine_nodes}
        )
        refined_su_reps -= {
            su_rep_map[i] for i in un_su if i in su_rep_map
        }
    if isinstance(fugacities, dict):
        for k, v in fugacities.items():
            if v in (1, "1") or v is False:
                if (
                    isinstance(k, int)
                    and not isinstance(k, bool)
                    and k in su_rep_map
                ):
                    refined_su_reps.discard(su_rep_map[k])
                elif isinstance(k, str):
                    if (
                        k.startswith("b_")
                        and k[2:].isdigit()
                        and int(k[2:]) in su_rep_map
                    ):
                        refined_su_reps.discard(su_rep_map[int(k[2:])])
                    elif (
                        k.startswith("b")
                        and k[1:].isdigit()
                        and int(k[1:]) in su_rep_map
                    ):
                        refined_su_reps.discard(su_rep_map[int(k[1:])])

    if refined_su_reps:
        all_cc_u_w = (
            _all_cc_unitary_nodes
            if _all_cc_unitary_nodes is not None
            else cc_u_nodes
        )
        fc_dn = (
            decoupling_node
            if (
                is_fixed_charge
                and decoupling_node is not False
                and isinstance(decoupling_node, int)
                and not isinstance(decoupling_node, bool)
            )
            else None
        )
        u_gauge_cov_w = [
            u_g
            for u_g in gauge_node_indices
            if quiver.graph.nodes[u_g]["data"].algebra == "U"
            and u_g not in all_cc_u_w
            and u_g != fc_dn
        ]
        c_exp_cov_w = (
            [
                [
                    int(w_map.get(u_g, 0))
                    * int(quiver.graph.nodes[u_g]["data"].N)
                    for u_g in u_gauge_cov_w
                ]
                for w_map in norm_constraints
            ]
            if norm_constraints
            else None
        )
        folded_f_all = {
            f_i
            for f_i in flavor_node_indices
            if global_flavor_rep[f_i] in folded_flavor_reps
        }
        rref_su_w = _select_rref_baryonic_orbits(
            quiver,
            cand_su_orbits,
            u_gauge_cov_w,
            constraint_exp_rows=c_exp_cov_w,
            folded_flavor_nodes=folded_f_all,
            all_cc_u=all_cc_u_w,
        )
        seq_b_map_w: dict[int, Any] = {}
        if (
            fugacities is not None
            and not isinstance(fugacities, dict)
            and not unique_flavor_reps
            and rref_su_w
        ):
            if isinstance(fugacities, (list, tuple)) and len(
                fugacities
            ) == len(rref_su_w):
                for orb_w, spec_bw in zip(
                    rref_su_w, fugacities, strict=False
                ):
                    seq_b_map_w[orb_w[0]] = spec_bw
            elif len(rref_su_w) == 1:
                seq_b_map_w[rref_su_w[0][0]] = fugacities
        for orb_w in rref_su_w:
            rep_b = orb_w[0]
            if rep_b not in refined_su_reps:
                continue
            b_spec_w = None
            if isinstance(fugacities, dict):
                for u_mem in orb_w:
                    if u_mem in fugacities:
                        b_spec_w = fugacities[u_mem]
                        break
            elif rep_b in seq_b_map_w:
                b_spec_w = seq_b_map_w[rep_b]
            if b_spec_w is not None:
                c_bw = _resolve_custom_flavor_syms(b_spec_w, 1)
                b_var_w = c_bw[0] if c_bw else sp.Integer(1)
            else:
                b_var_w = sp.Symbol(f"b{rep_b}", positive=True)
            if isinstance(b_var_w, sp.Symbol):
                orb_set = set(orb_w)
                for cyc_g in gauge_cycles:
                    if cyc_g[0] in orb_set:
                        na_g, _ = cycle_to_vars[cyc_g]
                        cycle_to_vars[cyc_g] = (na_g, b_var_w)
                        baryonic_cycles.add(cyc_g)
                node_fugacities[rep_b] = (b_var_w,)
                if b_var_w not in flavor_vars:
                    flavor_vars.append(b_var_w)
        any_refined = len(flavor_vars) > 0

    actual_vars = list(gauge_vars)
    if any_refined:
        actual_vars.extend(flavor_vars)

    var_to_idx = {v: i for i, v in enumerate(actual_vars)}
    var_moduli_idx = {
        var_to_idx[s]: d_m
        for s, d_m in gauge_sym_moduli.items()
        if s in var_to_idx
    }
    actual_by_name = {v.name: v for v in actual_vars}
    num_vars = len(actual_vars)

    def prepare_expr(expr: sp.Expr | SeriesResult) -> sp.Expr:
        """Substitute decoupled and unrefined fugacities and align symbols.

        Args:
            expr (sp.Expr | SeriesResult): Raw character or measure expression.

        Returns:
            sp.Expr: Normalized SymPy expression over `actual_vars`.
        """
        raw = expr.expr if isinstance(expr, SeriesResult) else expr
        if x_decouple_subs:
            raw = raw.subs(x_decouple_subs)
        if constraint_subs:
            raw = raw.subs(constraint_subs)
        if unrefined_flavor_vars:
            raw = raw.subs(dict.fromkeys(unrefined_flavor_vars, 1))
        if not any_refined and flavor_vars:
            raw = raw.subs(dict.fromkeys(flavor_vars, 1))
        if hasattr(raw, "free_symbols") and raw.free_symbols:
            rep = {
                s: actual_by_name[s.name]
                for s in raw.free_symbols
                if s.name in actual_by_name and s != actual_by_name[s.name]
            }
            if rep:
                raw = raw.xreplace(rep)
        return raw

    poly_max_mem_gb = float(max_mem_gb)
    baseline_rss = (
        psutil.Process().memory_info().rss if poly_max_mem_gb > 0.0 else 0
    )
    factors: list[PolySeries] = []

    def _get_node_vars(node_idx: int) -> tuple[list[sp.Expr], sp.Expr]:
        """Return non-abelian and U(1) fugacity variables for `node_idx`.

        Args:
            node_idx (int): Graph vertex identifier.

        Returns:
            tuple[list[sp.Expr], sp.Expr]: Pair `(na_vars, u1_var)` for the
            node's global flavor orbit or gauge cycle representative.
        """
        if quiver.graph.nodes[node_idx]["data"].is_flavor:
            return flavor_rep_to_vars[global_flavor_rep[node_idx]]
        return cycle_to_vars[node_to_cycle[node_idx]]

    # 2. Hypermultiplet Edge Orbits under element
    raw_edges = list(quiver.graph.edges(data=True))
    edge_lookup = {}
    for u, v, data_edge in raw_edges:
        key = (min(u, v), max(u, v))
        edge_lookup[key] = data_edge

    visited_edges = set()
    for key in sorted(edge_lookup.keys()):
        if key in visited_edges:
            continue
        u0, v0 = key
        data_edge = edge_lookup[key]

        curr_u, curr_v = u0, v0
        l_undir = 0
        flipped = False
        orbit_pairs: list[tuple[int, int]] = []
        orbit_edge_keys: list[tuple[int, int]] = []
        while True:
            e_key = (min(curr_u, curr_v), max(curr_u, curr_v))
            visited_edges.add(e_key)
            orbit_edge_keys.append(e_key)
            curr_u, curr_v = perm_map[curr_u], perm_map[curr_v]
            orbit_pairs.append((curr_u, curr_v))
            l_undir += 1
            if (min(curr_u, curr_v), max(curr_u, curr_v)) == key:
                if curr_u == v0 and curr_v == u0 and u0 != v0:
                    flipped = True
                break

        u, v = u0, v0
        cyc_u = node_to_cycle[u]
        cyc_v = node_to_cycle[v]
        na_u, x_u = _get_node_vars(u)
        na_v, x_v = _get_node_vars(v)
        is_om_u = cyc_sector.get(cyc_u, 0) == 1
        is_om_v = cyc_sector.get(cyc_v, 0) == 1
        is_cc_u = cyc_u in cyc_cc_u
        is_cc_v = cyc_v in cyc_cc_u

        data_u = quiver.graph.nodes[u]["data"]
        data_v = quiver.graph.nodes[v]["data"]
        rank_u = data_u.rank
        rank_v = data_v.rank
        dim_u = data_u.N
        dim_v = data_v.N
        alg_u = data_u.algebra
        alg_v = data_v.algebra
        epsilon_u = data_u.epsilon
        epsilon_v = data_v.epsilon

        enh_u = is_enhanced_flavor.get(u, False)
        enh_v = is_enhanced_flavor.get(v, False)

        l_dir = 2 * l_undir if flipped else l_undir
        d_u = l_dir if data_u.is_flavor else (l_dir // len(cyc_u))
        d_v = l_dir if data_v.is_flavor else (l_dir // len(cyc_v))
        d_x_u = (
            l_dir
            if (data_u.is_flavor or cyc_u in baryonic_cycles)
            else d_u
        )
        d_x_v = (
            l_dir
            if (data_v.is_flavor or cyc_v in baryonic_cycles)
            else d_v
        )

        x_u_s = x_u**d_x_u
        x_v_s = x_v**d_x_v

        fam_u = _get_cartan_fam(alg_u, epsilon_u)
        fam_v = _get_cartan_fam(alg_v, epsilon_v)

        rk_u = dim_u - 1 if alg_u in ("U", "SU") else rank_u
        rk_v = dim_v - 1 if alg_v in ("U", "SU") else rank_v

        raw_weight = data_edge.get("weight", 1)

        edge_expr = sp.Integer(0)
        edge_expr_t2 = sp.Integer(0)
        edge_expr_undir = sp.Integer(0)
        edge_expr_2undir = sp.Integer(0)

        if u == v:
            for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                raw_weight, alg_u
            ):
                if mult_s <= 0:
                    continue
                q_eff = abs(q_s)
                q_mul = q_eff if q_eff > 0 else 1
                if is_cc_u:
                    eigs_u = _unitary_cc_eigs(dim_u, na_u)
                    if rep_s == "determinant":
                        edge_expr_t2 += mult_s * _W_ORTHO_SIGN
                    elif (rep_s is None and q_eff > 1) or rep_s in (
                        "fundamental",
                        "antifundamental",
                    ):
                        q_f = q_mul
                        edge_expr_t2 += (
                            mult_s
                            * _W_ORTHO_SIGN
                            * sum(e ** (2 * q_f) for e in eigs_u)
                        )
                    elif rep_s == "antisymmetric":
                        edge_expr_t2 += (
                            mult_s
                            * _W_ORTHO_SIGN
                            * sum(
                                sp.simplify((eigs_u[i] * eigs_u[j]) ** 2)
                                for i in range(dim_u)
                                for j in range(i + 1, dim_u)
                            )
                        )
                    elif rep_s == "symmetric":
                        edge_expr_t2 += (
                            mult_s
                            * _W_ORTHO_SIGN
                            * sum(
                                sp.simplify((eigs_u[i] * eigs_u[j]) ** 2)
                                for i in range(dim_u)
                                for j in range(i, dim_u)
                            )
                        )
                    else:
                        sym_p = sum(
                            sp.simplify(eigs_u[i] * eigs_u[j])
                            for i in range(dim_u)
                            for j in range(i, dim_u)
                        ) - (1 if (alg_u == "SU" or tr_s) else 0)
                        asym_p = sum(
                            sp.simplify(eigs_u[i] * eigs_u[j])
                            for i in range(dim_u)
                            for j in range(i + 1, dim_u)
                        )
                        edge_expr += (
                            mult_s * 2 * (sym_p + _W_ORTHO_SIGN * asym_p)
                        )
                elif rep_s == "determinant":
                    if alg_u in ("U", "SU"):
                        edge_expr += mult_s * (
                            x_u_s ** (-q_mul * dim_u)
                            + x_u_s ** (q_mul * dim_u)
                        )
                    elif alg_u == "SO":
                        det_sgn = (
                            _W_ORTHO_SIGN
                            if (is_om_u and q_mul % 2 != 0)
                            else sp.Integer(1)
                        )
                        edge_expr += (
                            mult_s * 2 * _scale_char(det_sgn, na_u, d_u)
                        )
                elif (rep_s is None and q_eff > 1) or rep_s in (
                    "fundamental",
                    "antifundamental",
                ):
                    q_f = q_mul
                    c_u1 = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "fundamental",
                        slansky,
                        is_om_u,
                        q_leg=q_f,
                    )
                    c_u2 = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "antifundamental",
                        slansky,
                        is_om_u,
                        q_leg=q_f,
                    )
                    term1 = (x_u_s ** (-q_f)) * _scale_char(c_u1, na_u, d_u)
                    term2 = (x_u_s**q_f) * _scale_char(c_u2, na_u, d_u)
                    edge_expr += mult_s * (term1 + term2)
                elif alg_u in ("U", "SU") and rep_s == "antisymmetric":
                    if dim_u == 2:
                        if not (alg_u == "SU" and tr_s):
                            edge_expr += mult_s * (
                                x_u_s ** (-2 * q_mul) + x_u_s ** (2 * q_mul)
                            )
                    elif dim_u >= 3:
                        dyn_a = [0, 1] + [0] * (rk_u - 2)
                        dyn_ac = [0] * (rk_u - 2) + [1, 0]
                        if slansky:
                            dyn_a = list(
                                dynkin_bourbaki_to_slansky(
                                    f"A{rk_u}", tuple(dyn_a)
                                )
                            )
                            dyn_ac = list(
                                dynkin_bourbaki_to_slansky(
                                    f"A{rk_u}", tuple(dyn_ac)
                                )
                            )
                        c_a = irrep_character(
                            f"A{rk_u}", dyn_a, na_u, slansky=slansky
                        )
                        c_ac = irrep_character(
                            f"A{rk_u}", dyn_ac, na_u, slansky=slansky
                        )
                        term1 = (x_u_s ** (-2 * q_mul)) * _scale_char(
                            c_a, na_u, d_u
                        )
                        term2 = (x_u_s ** (2 * q_mul)) * _scale_char(
                            c_ac, na_u, d_u
                        )
                        edge_expr += mult_s * (term1 + term2)
                elif alg_u in ("U", "SU") and rep_s == "symmetric":
                    if dim_u == 1:
                        edge_expr += mult_s * (
                            x_u_s ** (-2 * q_mul) + x_u_s ** (2 * q_mul)
                        )
                    else:
                        dyn_s = [2] + [0] * (rk_u - 1)
                        dyn_sc = [0] * (rk_u - 1) + [2]
                        if slansky:
                            dyn_s = list(
                                dynkin_bourbaki_to_slansky(
                                    f"A{rk_u}", tuple(dyn_s)
                                )
                            )
                            dyn_sc = list(
                                dynkin_bourbaki_to_slansky(
                                    f"A{rk_u}", tuple(dyn_sc)
                                )
                            )
                        c_s = irrep_character(
                            f"A{rk_u}", dyn_s, na_u, slansky=slansky
                        )
                        c_sc = irrep_character(
                            f"A{rk_u}", dyn_sc, na_u, slansky=slansky
                        )
                        term1 = (x_u_s ** (-2 * q_mul)) * _scale_char(
                            c_s, na_u, d_u
                        )
                        term2 = (x_u_s ** (2 * q_mul)) * _scale_char(
                            c_sc, na_u, d_u
                        )
                        edge_expr += mult_s * (term1 + term2)
                elif alg_u == "SO" and rep_s == "symmetric":
                    sym_u = _scale_char(
                        _node_sym_character(
                            fam_u,
                            rk_u,
                            epsilon_u,
                            dim_u,
                            na_u,
                            tr_s,
                            slansky,
                            is_om_u,
                        ),
                        na_u,
                        d_u,
                    )
                    edge_expr += mult_s * 2 * sym_u
                elif alg_u == "USp" and rep_s in (None, "antisymmetric"):
                    asym_u = sp.Integer(0)
                    if rk_u >= 2:
                        dyn_asym = [0, 1] + [0] * (rk_u - 2)
                        if slansky:
                            dyn_asym = list(
                                dynkin_bourbaki_to_slansky(
                                    f"C{rk_u}", tuple(dyn_asym)
                                )
                            )
                        asym_u += _scale_char(
                            irrep_character(
                                f"C{rk_u}",
                                dyn_asym,
                                na_u,
                                slansky=slansky,
                            ),
                            na_u,
                            d_u,
                        )
                    if not tr_s and rk_u >= 1:
                        asym_u += 1
                    edge_expr += mult_s * 2 * asym_u
                elif alg_u in _EXCEPTIONAL_ALGEBRAS and rep_s in (
                    "symmetric",
                    "antisymmetric",
                ):
                    if alg_u == "E6":
                        c_p = _scale_char(
                            _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                                conjugate=False,
                            ),
                            na_u,
                            d_u,
                        )
                        c_n = _scale_char(
                            _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                                conjugate=True,
                            ),
                            na_u,
                            d_u,
                        )
                        edge_expr += mult_s * (c_p + c_n)
                    else:
                        c_rk2 = _scale_char(
                            _exceptional_rank2_character(
                                alg_u,
                                fam_u,
                                rk_u,
                                na_u,
                                rep_s,
                                tr_s,
                                slansky,
                            ),
                            na_u,
                            d_u,
                        )
                        edge_expr += mult_s * 2 * c_rk2
                else:
                    adj_u = _scale_char(
                        _node_adj_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            not tr_s,
                            slansky,
                            is_om_u,
                        ),
                        na_u,
                        d_u,
                    )
                    edge_expr += mult_s * 2 * adj_u
        elif (
            enh_u
            and dim_v == 2
            and alg_v == "SU"
            and not is_cc_v
            and not isinstance(x_v, sp.Symbol)
        ):
            mult_weight = sum(
                m_e
                for m_e, _, _ in _unpack_edge_channels(
                    raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
                )
                if m_e > 0
            )
            char_f = _scale_char(
                irrep_character(
                    f"D{dim_u}",
                    get_dynkin("D", dim_u, "fundamental", slansky=slansky),
                    na_u,
                    slansky=slansky,
                ),
                na_u,
                d_u,
            )
            char_g = _scale_char(
                irrep_character(
                    "A1",
                    get_dynkin("A", 1, "fundamental", slansky=slansky),
                    na_v,
                    slansky=slansky,
                ),
                na_v,
                d_v,
            )
            edge_expr += mult_weight * char_f * char_g
        elif (
            enh_v
            and dim_u == 2
            and alg_u == "SU"
            and not is_cc_u
            and not isinstance(x_u, sp.Symbol)
        ):
            mult_weight = sum(
                m_e
                for m_e, _, _ in _unpack_edge_channels(
                    raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
                )
                if m_e > 0
            )
            char_f = _scale_char(
                irrep_character(
                    f"D{dim_v}",
                    get_dynkin("D", dim_v, "fundamental", slansky=slansky),
                    na_v,
                    slansky=slansky,
                ),
                na_v,
                d_v,
            )
            char_g = _scale_char(
                irrep_character(
                    "A1",
                    get_dynkin("A", 1, "fundamental", slansky=slansky),
                    na_u,
                    slansky=slansky,
                ),
                na_u,
                d_u,
            )
            edge_expr += mult_weight * char_f * char_g
        else:
            m_cc_orb = sum(
                1
                for nu, nv in orbit_pairs
                if (nu in cc_u_nodes or nv in cc_u_nodes)
            )
            fold_u = (
                data_u.is_flavor
                and alg_u in ("U", "SU")
                and global_flavor_rep.get(u, u) in folded_flavor_reps
            )
            fold_v = (
                data_v.is_flavor
                and alg_v in ("U", "SU")
                and global_flavor_rep.get(v, v) in folded_flavor_reps
            )
            is_both_orthosymp = (
                alg_u in _ORTHOSYMP_SELF_DUAL_ALGS
                and alg_v in _ORTHOSYMP_SELF_DUAL_ALGS
            )
            u_char_args = (
                is_cc_u,
                fold_u,
                data_u.is_flavor,
                alg_u,
                fam_u,
                rk_u,
                epsilon_u,
                dim_u,
                na_u,
                x_u,
                is_om_u,
                slansky,
            )
            v_char_args = (
                is_cc_v,
                fold_v,
                data_v.is_flavor,
                alg_v,
                fam_v,
                rk_v,
                epsilon_v,
                dim_v,
                na_v,
                x_v,
                is_om_v,
                slansky,
            )

            for mult_e, q_u, q_v in _unpack_edge_channels(
                raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
            ):
                if mult_e <= 0:
                    continue
                if m_cc_orb > 0:
                    qa = abs(q_u)
                    qb = abs(q_v)
                    same_sign = (q_u * q_v) >= 0
                    type1_u = (
                        alg_u in ("U", "SU", "E6")
                        and not fold_u
                        and not is_cc_u
                        and not data_u.is_flavor
                    )
                    type1_v = (
                        alg_v in ("U", "SU", "E6")
                        and not fold_v
                        and not is_cc_v
                        and not data_v.is_flavor
                    )
                    pseudo_u = alg_u in ("USp", "E7") or (
                        alg_u == "SU"
                        and dim_u == 2
                        and (type1_u or (data_u.is_flavor and not fold_u))
                    )
                    pseudo_v = alg_v in ("USp", "E7") or (
                        alg_v == "SU"
                        and dim_v == 2
                        and (type1_v or (data_v.is_flavor and not fold_v))
                    )
                    eps_sign = 1 if (pseudo_u ^ pseudo_v) else -1

                    in_qt1, pow_a1, pow_b1, ph1 = _walk_cc_edge_orbit(
                        orbit_pairs,
                        cc_u_nodes,
                        eps_sign,
                        type1_u,
                        type1_v,
                        data_u.is_flavor,
                        data_v.is_flavor,
                        cyc_u[0],
                        cyc_v[0],
                        False,
                        -qa if type1_u else qa,
                        (qb if same_sign else -qb) if type1_v else qb,
                    )
                    _, pow_a2, pow_b2, ph2 = _walk_cc_edge_orbit(
                        orbit_pairs,
                        cc_u_nodes,
                        eps_sign,
                        type1_u,
                        type1_v,
                        data_u.is_flavor,
                        data_v.is_flavor,
                        cyc_u[0],
                        cyc_v[0],
                        True,
                        qa,
                        (-qb if same_sign else qb) if type1_v else qb,
                    )
                    net_swap = in_qt1 ^ flipped
                    if net_swap:
                        p_u = (
                            (pow_a1 + pow_b2) if flipped else (pow_a1 + pow_a2)
                        )
                        p_v = (
                            (pow_b1 + pow_a2) if flipped else (pow_b1 + pow_b2)
                        )
                        sgn_12 = (
                            _W_ORTHO_SIGN if (ph1 * ph2 < 0) else sp.Integer(1)
                        )
                        edge_expr_2undir += (
                            mult_e
                            * sgn_12
                            * _orb_endpoint_char(*u_char_args, p_u)
                            * _orb_endpoint_char(*v_char_args, p_v)
                        )
                    elif not flipped:
                        sgn1 = _W_ORTHO_SIGN if ph1 < 0 else sp.Integer(1)
                        sgn2 = _W_ORTHO_SIGN if ph2 < 0 else sp.Integer(1)
                        edge_expr_undir += mult_e * (
                            sgn1
                            * _orb_endpoint_char(*u_char_args, pow_a1)
                            * _orb_endpoint_char(*v_char_args, pow_b1)
                            + sgn2
                            * _orb_endpoint_char(*u_char_args, pow_a2)
                            * _orb_endpoint_char(*v_char_args, pow_b2)
                        )
                    else:
                        sgn1 = _W_ORTHO_SIGN if ph1 < 0 else sp.Integer(1)
                        sgn2 = _W_ORTHO_SIGN if ph2 < 0 else sp.Integer(1)
                        p1 = pow_a1 + pow_b1
                        p2 = pow_a2 + pow_b2
                        c_p1 = _orb_endpoint_char(*u_char_args, p1)
                        c_p2 = _orb_endpoint_char(*u_char_args, p2)
                        edge_expr_undir += mult_e * (sgn1 * c_p1 + sgn2 * c_p2)
                        if dim_u >= 2:
                            c_2p1 = _orb_endpoint_char(*u_char_args, 2 * p1)
                            c_2p2 = _orb_endpoint_char(*u_char_args, 2 * p2)
                            edge_expr_2undir += mult_e * sp.expand(
                                (c_p1**2 - c_2p1 + c_p2**2 - c_2p2) / 2
                            )
                elif is_both_orthosymp:
                    fs_u, red_u = _self_dual_endpoint_fs(data_u, is_om_u)
                    fs_v, red_v = _self_dual_endpoint_fs(data_v, is_om_v)
                    if (
                        not red_u
                        and not red_v
                        and (fs_u * fs_v == 1)
                        and (mult_e % 2 != 0)
                    ):
                        raise ValueError(
                            f"Edge ({u}, {v}) between {data_u.label} and "
                            f"{data_v.label} has Frobenius--Schur indicator "
                            "+1 (orthogonal) and odd half-hypermultiplet "
                            f"multiplicity {mult_e}, which does not exist in "
                            "3d N=4."
                        )
                    c_u = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "fundamental",
                        slansky,
                        is_om_u,
                        q_leg=q_u,
                    )
                    c_v = _node_fund_character(
                        alg_v,
                        fam_v,
                        rk_v,
                        epsilon_v,
                        na_v,
                        "fundamental",
                        slansky,
                        is_om_v,
                        q_leg=q_v,
                    )
                    if flipped:
                        na_u_syms = [
                            s for s in na_u if isinstance(s, sp.Symbol)
                        ]
                        c_1 = (x_u_s**q_u) * _scale_char(c_u, na_u_syms, d_u)
                        c_2 = (x_u_s ** (2 * q_u)) * _scale_char(
                            c_u, na_u_syms, 2 * d_u
                        )
                        edge_expr_undir += mult_e * c_1
                        edge_expr_2undir += mult_e * sp.expand(
                            (c_1**2 - c_2) / 2
                        ).subs(_W_ORTHO_SIGN**2, 1)
                    else:
                        term = (
                            (x_u_s**q_u)
                            * (x_v_s**q_v)
                            * _scale_char(c_u, na_u, d_u)
                            * _scale_char(c_v, na_v, d_v)
                        )
                        edge_expr += mult_e * term
                else:
                    qa = abs(q_u)
                    qb = abs(q_v)
                    same_sign = (q_u * q_v) >= 0
                    if same_sign:
                        term1 = (x_v_s**qb) / (x_u_s**qa)
                        term2 = (x_u_s**qa) / (x_v_s**qb)
                        rep_v1 = "antifundamental"
                        rep_v2 = "fundamental"
                    else:
                        term1 = sp.Integer(1) / ((x_u_s**qa) * (x_v_s**qb))
                        term2 = (x_u_s**qa) * (x_v_s**qb)
                        rep_v1 = "fundamental"
                        rep_v2 = "antifundamental"
                    if fold_u:
                        c_u1 = _folded_so_fund_character(dim_u, na_u, slansky)
                        c_u2 = c_u1
                    else:
                        c_u1 = _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "fundamental",
                            slansky,
                            is_om_u,
                            q_leg=qa,
                        )
                        c_u2 = _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "antifundamental",
                            slansky,
                            is_om_u,
                            q_leg=qa,
                        )
                    if fold_v:
                        c_v1 = _folded_so_fund_character(dim_v, na_v, slansky)
                        c_v2 = c_v1
                    else:
                        c_v1 = _node_fund_character(
                            alg_v,
                            fam_v,
                            rk_v,
                            epsilon_v,
                            na_v,
                            rep_v1,
                            slansky,
                            is_om_v,
                            q_leg=qb,
                        )
                        c_v2 = _node_fund_character(
                            alg_v,
                            fam_v,
                            rk_v,
                            epsilon_v,
                            na_v,
                            rep_v2,
                            slansky,
                            is_om_v,
                            q_leg=qb,
                        )
                    term1 *= _scale_char(c_u1, na_u, d_u) * _scale_char(
                        c_v1, na_v, d_v
                    )
                    term2 *= _scale_char(c_u2, na_u, d_u) * _scale_char(
                        c_v2, na_v, d_v
                    )

                    if flipped and not same_sign:
                        na_u_syms = [
                            s for s in na_u if isinstance(s, sp.Symbol)
                        ]
                        c_neg_1 = (
                            sp.Integer(1)
                            / (x_u_s**qa)
                            * _scale_char(c_u1, na_u_syms, d_u)
                        )
                        c_neg_2 = (
                            sp.Integer(1)
                            / (x_u_s ** (2 * qa))
                            * _scale_char(c_u1, na_u_syms, 2 * d_u)
                        )
                        c_pos_1 = (x_u_s**qa) * _scale_char(
                            c_u2, na_u_syms, d_u
                        )
                        c_pos_2 = (x_u_s ** (2 * qa)) * _scale_char(
                            c_u2, na_u_syms, 2 * d_u
                        )
                        edge_expr_undir += mult_e * (c_pos_1 + c_neg_1)
                        edge_expr_2undir += mult_e * sp.expand(
                            ((c_pos_1**2 - c_pos_2) + (c_neg_1**2 - c_neg_2))
                            / 2
                        ).subs(_W_ORTHO_SIGN**2, 1)
                    elif flipped:
                        edge_expr += mult_e * _W_ORTHO_SIGN * term1
                    else:
                        extra_sgn = (
                            _W_ORTHO_SIGN
                            if (
                                same_sign
                                and _edge_sign_set
                                and sum(
                                    1
                                    for ek_o in orbit_edge_keys
                                    if ek_o in _edge_sign_set
                                )
                                % 2
                                == 1
                            )
                            else sp.Integer(1)
                        )
                        edge_expr += mult_e * extra_sgn * (term1 + term2)

        for e_piece, t_deg_piece in (
            (edge_expr, l_dir),
            (edge_expr_t2, 2 * l_dir),
            (edge_expr_undir, l_undir),
            (edge_expr_2undir, 2 * l_undir),
        ):
            e_prep = prepare_expr(e_piece)
            if e_prep != 0:
                factors.append(
                    _pe_with_ortho_sign(
                        e_prep,
                        actual_vars,
                        t_power=t_deg_piece,
                        num_vars=num_vars,
                        order_2x=2 * order,
                        max_terms=max_terms,
                        poly_max_mem_gb=poly_max_mem_gb,
                        baseline_rss=baseline_rss,
                    )
                )

    # 2b. Hyperedge Orbits under element
    he_lookup: dict[tuple[tuple[tuple[int, int, str], ...], str], int] = (
        defaultdict(int)
    )
    for he in quiver_hyperedges:
        m_he = int(he.get("multiplicity", 1))
        if m_he <= 0:
            continue
        he_nodes_raw = he.get("nodes", ())
        he_charges_raw = he.get("charges", (1,) * len(he_nodes_raw))
        he_reps_raw = he.get("reps", ("fundamental",) * len(he_nodes_raw))
        he_matter_raw = str(he.get("matter", "full"))
        if he_matter_raw == "half":
            prod_fs = 1
            for u_a, q_a, rep_a in zip(
                he_nodes_raw, he_charges_raw, he_reps_raw, strict=False
            ):
                if u_a in quiver.graph:
                    prod_fs *= _hyperedge_leg_fs_indicator(
                        quiver.graph.nodes[u_a]["data"], rep_a, int(q_a)
                    )
            if prod_fs != -1:
                raise ValueError(
                    f"Half-hypermultiplet hyperedge {he_nodes_raw} has "
                    f"Frobenius--Schur indicator {prod_fs} (expected -1 for "
                    "pseudoreal pairing in 3d N=4)."
                )
        legs_t = tuple(
            sorted(
                zip(
                    he_nodes_raw,
                    he_charges_raw,
                    he_reps_raw,
                    strict=False,
                )
            )
        )
        he_lookup[(legs_t, he_matter_raw)] += m_he

    visited_he: set[tuple[tuple[tuple[int, int, str], ...], str]] = set()
    for he_key in sorted(he_lookup.keys()):
        if he_key in visited_he:
            continue
        legs0, matter_he = he_key
        mult_he = he_lookup[he_key]

        curr_legs = legs0
        l_he = 0
        while True:
            visited_he.add((curr_legs, matter_he))
            curr_legs = tuple(
                sorted((perm_map[u], q, r) for u, q, r in curr_legs)
            )
            l_he += 1
            if curr_legs == legs0:
                break

        def _apply_perm_l(u_in: int, steps: int) -> int:
            """Apply `perm_map` `steps` times to node index `u_in`.

            Args:
                u_in (int): Starting node index.
                steps (int): Number of permutation applications.

            Returns:
                int: Image node index `perm_map^steps(u_in)`.
            """
            cur_u = u_in
            for _ in range(steps):
                cur_u = perm_map[cur_u]
            return cur_u

        used_leg_b: set[int] = set()
        tau_leg: dict[int, int] = {}
        for idx_a, (u_a, q_a, rep_a) in enumerate(legs0):
            u_img = _apply_perm_l(u_a, l_he)
            target_b = idx_a
            for idx_b, (u_b, q_b, rep_b) in enumerate(legs0):
                if idx_b not in used_leg_b and (u_b, q_b, rep_b) == (
                    u_img,
                    q_a,
                    rep_a,
                ):
                    target_b = idx_b
                    used_leg_b.add(idx_b)
                    break
            tau_leg[idx_a] = target_b

        vis_leg: set[int] = set()
        leg_cycles: list[tuple[int, ...]] = []
        for idx_a in range(len(legs0)):
            if idx_a not in vis_leg:
                c_l: list[int] = []
                cur_l = idx_a
                while cur_l not in vis_leg:
                    vis_leg.add(cur_l)
                    c_l.append(cur_l)
                    cur_l = tau_leg[cur_l]
                leg_cycles.append(tuple(c_l))

        if any(
            node_to_cycle.get(legs0[c_l[0]][0], ()) in cyc_cc_u
            for c_l in leg_cycles
        ) and all(len(c_l) == 1 for c_l in leg_cycles):
            he_t2 = sp.Integer(1)
            he_sgn: sp.Expr = _W_ORTHO_SIGN
            for c_l in leg_cycles:
                u_a, q_a, rep_a = legs0[c_l[0]]
                na_a, x_a = _get_node_vars(u_a)
                data_a = quiver.graph.nodes[u_a]["data"]
                alg_a = data_a.algebra
                eps_a = data_a.epsilon
                dim_a = data_a.N
                fam_a = _get_cartan_fam(alg_a, eps_a)
                rk_a = dim_a - 1 if alg_a in ("U", "SU") else data_a.rank
                cyc_a = node_to_cycle[u_a]
                is_om_a = cyc_sector.get(cyc_a, 0) == 1
                s_c = l_he if data_a.is_flavor else l_he // len(cyc_a)
                qa_abs = abs(int(q_a)) if int(q_a) != 0 else 1
                if cyc_a in cyc_cc_u:
                    he_t2 *= _cc_unitary_leg_t2_char(
                        alg_a, dim_a, na_a, rep_a, qa_abs, scale_pow=s_c
                    )
                elif data_a.is_flavor and alg_a in ("U", "SU"):
                    if global_flavor_rep.get(u_a, u_a) in folded_flavor_reps:
                        c_a = _folded_so_leg_char(
                            alg_a, dim_a, na_a, rep_a, 1, slansky
                        )
                        na_a_syms = [
                            s for s in na_a if isinstance(s, sp.Symbol)
                        ]
                        he_t2 *= _scale_char(c_a, na_a_syms, 2 * s_c * qa_abs)
                    else:
                        c_a = _node_rep_character(
                            alg_a,
                            fam_a,
                            rk_a,
                            eps_a,
                            dim_a,
                            na_a,
                            x_a,
                            rep_a,
                            int(q_a),
                            slansky,
                            is_o_minus=is_om_a,
                            conjugate=False,
                        )
                        vars_a = [
                            s for s in na_a if isinstance(s, sp.Symbol)
                        ] + ([x_a] if isinstance(x_a, sp.Symbol) else [])
                        he_t2 *= _scale_char(c_a, vars_a, 2 * s_c)
                else:
                    c_a = _node_rep_character(
                        alg_a,
                        fam_a,
                        rk_a,
                        eps_a,
                        dim_a,
                        na_a,
                        x_a,
                        rep_a,
                        int(q_a),
                        slansky,
                        is_o_minus=is_om_a,
                        conjugate=False,
                    )
                    na_a_syms = [s for s in na_a if isinstance(s, sp.Symbol)]
                    he_t2 *= _scale_char(c_a, na_a_syms, 2 * s_c)
                    if alg_a in ("USp", "E7") or (alg_a == "SU" and dim_a == 2):
                        he_sgn *= _W_ORTHO_SIGN
            he_expr_cc = prepare_expr(
                mult_he
                * (
                    sp.Integer(1)
                    if he_sgn.subs(_W_ORTHO_SIGN, -1) == 1
                    else _W_ORTHO_SIGN
                )
                * he_t2
            )
            if he_expr_cc != 0:
                factors.append(
                    _pe_with_ortho_sign(
                        he_expr_cc,
                        actual_vars,
                        t_power=2 * l_he,
                        num_vars=num_vars,
                        order_2x=2 * order,
                        max_terms=max_terms,
                        poly_max_mem_gb=poly_max_mem_gb,
                        baseline_rss=baseline_rss,
                    )
                )
            continue

        leg_base_chars: list[tuple[sp.Expr, sp.Expr, list[sp.Symbol], int]] = []
        for c_l in leg_cycles:
            a0 = c_l[0]
            u_a, q_a, rep_a = legs0[a0]
            d_c = len(c_l)
            na_a, x_a = _get_node_vars(u_a)
            data_a = quiver.graph.nodes[u_a]["data"]
            alg_a = data_a.algebra
            eps_a = data_a.epsilon
            dim_a = data_a.N
            fam_a = _get_cartan_fam(alg_a, eps_a)
            rk_a = dim_a - 1 if alg_a in ("U", "SU") else data_a.rank
            cyc_a = node_to_cycle[u_a]
            is_om_a = cyc_sector.get(cyc_a, 0) == 1
            s_c = d_c * l_he if data_a.is_flavor else (d_c * l_he) // len(cyc_a)
            vars_a = [v for v in na_a if isinstance(v, sp.Symbol)] + (
                [x_a] if isinstance(x_a, sp.Symbol) else []
            )
            if (
                data_a.is_flavor
                and alg_a in ("U", "SU")
                and global_flavor_rep.get(u_a, u_a) in folded_flavor_reps
            ):
                qa_fl = abs(int(q_a)) if int(q_a) != 0 else 1
                chi_pos = _folded_so_leg_char(
                    alg_a, dim_a, na_a, rep_a, qa_fl, slansky
                )
                chi_neg = sp.Integer(0) if matter_he == "half" else chi_pos
            else:
                x_a_eff = sp.Integer(1) if matter_he == "half" else x_a
                x_a_he = (
                    x_a_eff ** len(cyc_a)
                    if (cyc_a in baryonic_cycles and not data_a.is_flavor)
                    else x_a_eff
                )
                chi_pos = _node_rep_character(
                    alg_a,
                    fam_a,
                    rk_a,
                    eps_a,
                    dim_a,
                    na_a,
                    x_a_he,
                    rep_a,
                    int(q_a),
                    slansky,
                    is_o_minus=is_om_a,
                    conjugate=False,
                )
                chi_neg = (
                    sp.Integer(0)
                    if matter_he == "half"
                    else _node_rep_character(
                        alg_a,
                        fam_a,
                        rk_a,
                        eps_a,
                        dim_a,
                        na_a,
                        x_a_he,
                        rep_a,
                        int(q_a),
                        slansky,
                        is_o_minus=is_om_a,
                        conjugate=True,
                    )
                )
            leg_base_chars.append((chi_pos, chi_neg, vars_a, s_c))

        if all(len(c_l) == 1 for c_l in leg_cycles):
            t_pos = sp.Integer(1)
            t_neg = sp.Integer(1)
            for chi_pos, chi_neg, vars_a, s_c in leg_base_chars:
                t_pos *= _scale_char(chi_pos, vars_a, s_c)
                if matter_he != "half":
                    t_neg *= _scale_char(chi_neg, vars_a, s_c)
            he_expr = (
                mult_he * t_pos
                if matter_he == "half"
                else mult_he * (t_pos + t_neg)
            )
            he_expr = prepare_expr(he_expr)
            if he_expr != 0:
                pe_he = _pe_with_ortho_sign(
                    he_expr,
                    actual_vars,
                    t_power=l_he,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_max_mem_gb=poly_max_mem_gb,
                    baseline_rss=baseline_rss,
                )
                factors.append(pe_he)
        else:
            order_2x = 2 * order
            l_coeffs = [defaultdict(float) for _ in range(order_2x + 1)]
            for m_pow in range(1, order_2x // l_he + 1):
                deg = m_pow * l_he
                tr_pos = sp.Integer(1)
                tr_neg = sp.Integer(1)
                for c_l, (chi_pos, chi_neg, vars_a, s_c) in zip(
                    leg_cycles, leg_base_chars, strict=False
                ):
                    d_c = len(c_l)
                    g_cd = math.gcd(m_pow, d_c)
                    scale_p = (m_pow // g_cd) * s_c
                    sc_pos = _scale_char(chi_pos, vars_a, scale_p)
                    tr_pos *= sc_pos**g_cd
                    if matter_he != "half":
                        sc_neg = _scale_char(chi_neg, vars_a, scale_p)
                        tr_neg *= sc_neg**g_cd
                tr_tot = (
                    mult_he * tr_pos
                    if matter_he == "half"
                    else mult_he * (tr_pos + tr_neg)
                )
                tr_tot = prepare_expr(tr_tot)
                if (
                    hasattr(tr_tot, "free_symbols")
                    and _W_ORTHO_SIGN in tr_tot.free_symbols
                ):
                    tr_tot = tr_tot.subs(_W_ORTHO_SIGN, -1)
                if tr_tot == 0:
                    continue
                p_m = PolySeries.from_sympy(
                    tr_tot,
                    actual_vars,
                    t_power=1,
                    num_vars=num_vars,
                    order=1,
                    max_terms=max_terms,
                    max_mem_gb=poly_max_mem_gb,
                )
                if baseline_rss > 0:
                    p_m._baseline_rss = baseline_rss
                p_m.check_memory()
                for p_key, c_val in p_m.coeffs[1].items():
                    c_real = (
                        float(c_val.real)
                        if isinstance(c_val, complex)
                        else float(c_val)
                    )
                    l_coeffs[deg][p_key] += c_real / m_pow

            _add = operator.add
            a_coeffs = [defaultdict(float) for _ in range(order_2x + 1)]
            a_coeffs[0][tuple([0] * num_vars)] = 1.0
            for n_deg in range(1, order_2x + 1):
                tgt = a_coeffs[n_deg]
                for k_deg in range(1, n_deg + 1):
                    l_k = l_coeffs[k_deg]
                    a_nk = a_coeffs[n_deg - k_deg]
                    if not l_k or not a_nk:
                        continue
                    for p_l, c_l_val in l_k.items():
                        for p_a, c_a_val in a_nk.items():
                            key_p = tuple(map(_add, p_l, p_a))
                            tgt[key_p] += k_deg * c_l_val * c_a_val
                for p_key in list(tgt.keys()):
                    tgt[p_key] /= n_deg
            pe_he = PolySeries(
                [dict(c) for c in a_coeffs],
                order_2x,
                0.0,
                max_terms,
                max_mem_gb=poly_max_mem_gb,
            )
            if baseline_rss > 0:
                pe_he._baseline_rss = baseline_rss
            pe_he.prune_tol()
            pe_he.check_memory()
            factors.append(pe_he)

    # 3. Gauge Cycles (Vector multiplets & Haar measure)
    for cyc in gauge_cycles:
        rep = cyc[0]
        k_c = len(cyc)
        na_vars_g, _x_var = cycle_to_vars[cyc]
        data = quiver.graph.nodes[rep]["data"]
        rank = data.rank
        dim_n = data.N
        alg = data.algebra
        eps = data.epsilon
        is_om_cyc = cyc_sector.get(cyc, 0) == 1
        is_cc_cyc = cyc in cyc_cc_u
        fam = _get_cartan_fam(alg, eps)
        rk_n = dim_n - 1 if alg in ("U", "SU") else rank
        m_dec_orb = decouple_cycle_mult.get(cyc, 0)
        inc_u1 = not (
            (m_dec_orb > 0 and k_c == m_dec_orb) or cyc in constrained_u1_cycles
        )

        if is_cc_cyc:
            vectors_expr = _unitary_cc_adj_character(
                alg, dim_n, na_vars_g, inc_u1
            )
        else:
            vectors_expr = _node_adj_character(
                alg,
                fam,
                rk_n,
                eps,
                na_vars_g,
                inc_u1,
                slansky,
                is_om_cyc,
            )

        vectors_expr = prepare_expr(vectors_expr)
        pe_node = PolySeries.from_scalar(
            1,
            num_vars,
            order=2 * order,
            max_terms=max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            pe_node._baseline_rss = baseline_rss
        pe_node.check_memory()
        if vectors_expr != 0:
            pe_vector = _pe_with_ortho_sign(
                -vectors_expr,
                actual_vars,
                t_power=2 * k_c,
                num_vars=num_vars,
                order_2x=2 * order,
                max_terms=max_terms,
                poly_max_mem_gb=poly_max_mem_gb,
                baseline_rss=baseline_rss,
            )
            pe_node = pe_node * pe_vector

        if m_dec_orb > 0 and k_c > m_dec_orb:
            dec_expr = (
                _W_ORTHO_SIGN
                if all(u_c in cc_u_nodes for u_c in cyc)
                else sp.Integer(1)
            )
            pe_dec = _pe_with_ortho_sign(
                dec_expr,
                actual_vars,
                t_power=2 * m_dec_orb,
                num_vars=num_vars,
                order_2x=2 * order,
                max_terms=max_terms,
                poly_max_mem_gb=poly_max_mem_gb,
                baseline_rss=baseline_rss,
            )
            pe_node = pe_node * pe_dec

        if is_cc_cyc:
            haar_expr = _unitary_cc_haar_measure(alg, dim_n, na_vars_g)
        else:
            haar_expr = _node_haar_measure(
                alg,
                rank,
                eps,
                dim_n,
                f"y{rep}",
                slansky,
                is_om_cyc,
            )

        haar_expr = prepare_expr(haar_expr)
        if haar_expr != 1:
            p_haar = PolySeries.from_sympy(
                haar_expr,
                actual_vars,
                t_power=0,
                num_vars=num_vars,
                order=2 * order,
                max_terms=max_terms,
                max_mem_gb=poly_max_mem_gb,
            )
            if baseline_rss > 0:
                p_haar._baseline_rss = baseline_rss
            p_haar.check_memory()
            pe_node = pe_node * p_haar

        factors.append(pe_node)

    if constraint_fterm_inv_poly is not None:
        z_zero = tuple([0] * num_vars)
        inv_coeffs: list[dict[tuple[int, ...], Any]] = [
            {} for _ in range(2 * order + 1)
        ]
        for n_i, c_v in enumerate(constraint_fterm_inv_poly):
            if c_v != 0 and 2 * n_i <= 2 * order:
                inv_coeffs[2 * n_i][z_zero] = int(c_v)
        p_inv = PolySeries(
            inv_coeffs,
            2 * order,
            0.0,
            max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            p_inv._baseline_rss = baseline_rss
        p_inv.check_memory()
        factors.append(p_inv)

    # 4. Variable Elimination (DP)
    factors = _eliminate_gauge_vars(
        factors,
        gauge_vars,
        var_to_idx,
        var_moduli=var_moduli_idx,
        verbose=verbose,
    )

    if factors:
        res = factors[0]
        for f in factors[1:]:
            res = res * f
    else:
        res = PolySeries.from_scalar(
            1,
            num_vars,
            2 * order,
            max_terms=max_terms,
            max_mem_gb=poly_max_mem_gb,
        )
        if baseline_rss > 0:
            res._baseline_rss = baseline_rss
        res.check_memory()

    # Project exponent tuples onto flavor_vars (stripping integrated gauge_vars)
    n_fv = len(flavor_vars) if any_refined else 0
    proj_coeffs_list = []
    for c_dict in res.coeffs:
        if not c_dict:
            proj_coeffs_list.append({})
        elif n_fv > 0:
            proj_coeffs_list.append({k[-n_fv:]: v for k, v in c_dict.items()})
        else:
            total_c = sum(c_dict.values())
            proj_coeffs_list.append(
                {(): total_c} if abs(total_c) > _ZERO_PRUNE_TOL else {}
            )

    res_projected = PolySeries(
        proj_coeffs_list,
        res.order,
        res.min_free_gb,
        res.max_terms,
        max_mem_gb=res.max_mem_gb,
    )
    res._copy_limits_to(res_projected)
    res_projected.check_memory()
    return res_projected, flavor_vars, node_fugacities, any_refined


def _map_conjugacy_representatives(
    group: list[list[tuple[int, ...]]],
    nodes: list[int],
) -> list[tuple[tuple[int, ...], ...]]:
    """Map each `g in Gamma` to the canonical key of its conjugacy class.

    Args:
        group (list[list[tuple[int, ...]]]): Group elements in disjoint cycle
            notation.
        nodes (list[int]): Graph node indices acted upon by `Gamma`.

    Returns:
        list[tuple[tuple[int, ...], ...]]: Canonical conjugacy class cycle keys
        aligned with `group`.
    """
    if not group:
        return [()]

    def _to_perm(cycles: Sequence[tuple[int, ...]]) -> dict[int, int]:
        """Convert disjoint cycle tuples into a node permutation dictionary.

        Args:
            cycles (Sequence[tuple[int, ...]]): Disjoint cycle tuples on nodes.

        Returns:
            dict[int, int]: Mapping from each node index to its image.
        """
        p = {u: u for u in nodes}
        for c in cycles:
            k = len(c)
            if k > 1:
                for i, u in enumerate(c):
                    if u in p:
                        p[u] = c[(i + 1) % k]
        return p

    def _to_canon_cycles(
        p: dict[int, int],
    ) -> tuple[tuple[int, ...], ...]:
        """Decompose a node permutation dictionary into canonical cycle tuples.

        Args:
            p (dict[int, int]): Node-to-node permutation mapping.

        Returns:
            tuple[tuple[int, ...], ...]: Sorted tuple of rotated non-trivial
            cycle tuples.
        """
        vis = set()
        cycs = []
        for u in sorted(nodes):
            if u not in vis:
                cur = u
                c = []
                while cur not in vis:
                    vis.add(cur)
                    c.append(cur)
                    cur = p[cur]
                if len(c) > 1:
                    m_idx = c.index(min(c))
                    cycs.append(tuple(c[m_idx:] + c[:m_idx]))
        cycs.sort()
        return tuple(cycs)

    perms = [_to_perm(g) for g in group]
    canon_elems = [_to_canon_cycles(p) for p in perms]
    elem_set = set(canon_elems)

    rep_for_elem: dict[
        tuple[tuple[int, ...], ...], tuple[tuple[int, ...], ...]
    ] = {}
    for p_g, c_g in zip(perms, canon_elems, strict=False):
        if c_g in rep_for_elem:
            continue
        conj_set: set[tuple[tuple[int, ...], ...]] = set()
        for p_h in perms:
            p_h_inv = {v: k for k, v in p_h.items()}
            p_conj = {u: p_h[p_g[p_h_inv[u]]] for u in nodes}
            c_conj = _to_canon_cycles(p_conj)
            if c_conj in elem_set:
                conj_set.add(c_conj)
        for c_el in conj_set:
            rep_for_elem[c_el] = c_g

    return [rep_for_elem[c_el] for c_el in canon_elems]


def _average_twisted_hs_higgs(
    quiver,
    group,
    order: int = 10,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    refined: bool | list[int] | set[int] | tuple[int, ...] = False,
    unrefine_nodes=None,
    fugacities=None,
    as_list: bool = False,
    verbose: bool = False,
    slansky: bool = False,
    decoupling_node=None,
    double_charge: bool = False,
    ungauge_mode: str = "standard",
    lattice_constraints: Sequence[dict[str, Any]] | None = None,
    cc_subsets: Sequence[set[int]] | None = None,
    *,
    warn: bool = True,
):
    """Average the twisted Higgs branch Hilbert series over `Gamma`.

    Computes the Molien--Weyl integral over the disconnected gauge group
    `G_tilde = G |><| Gamma`:

        HS_H^Gamma(t) = (1 / |Gamma|) sum_{g in Gamma} int_{T_G^g} dmu_{G^g}(Z)
                        det_Adj(1 - t Ad(Z g)) / det_R(1 - t^(1/2) rho(Z g))

    under default `double_charge=False` (with `double_charge=True` rescaling
    `t^(1/2) -> t`).

    Args:
        quiver (Quiver): The quiver gauge theory.
        group (Sequence[Sequence[tuple[int, ...]]]): Elements of the discrete
            automorphism subgroup `Gamma`.
        order (int): Maximum expansion order in `t`. Defaults to 10.
        max_mem_gb (float): Memory cap in GB for `PolySeries`. Defaults to
            0.0.
        max_terms (int): Term cap for `PolySeries`. Defaults to 10_000_000.
        refined (bool | Sequence[int]): Flavor refinement selector. Defaults to
            False.
        unrefine_nodes (Sequence[int] | int | None, optional): Flavor nodes to
            exclude from refinement. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping. Defaults to None.
        as_list (bool): If True, return a list of expansion coefficients.
            Defaults to False.
        verbose (bool): If True, print progress. Defaults to False.
        slansky (bool, optional): Whether to use Slansky Dynkin label ordering.
            Defaults to False.
        decoupling_node (int | bool | None, optional): Explicit gauge node index
            or boolean flag for overall U(1) decoupling. Defaults to None.
        double_charge (bool, optional): If True, rescales `t^(1/2) -> t`.
            Defaults to False.
        ungauge_mode (str, optional): Overall U(1) ungauging scheme
            (`"standard"` or `"fixed-charge"`). Defaults to `"standard"`.
        lattice_constraints (Sequence[dict[str, Any]] | None, optional):
            Linear determinant constraints on `U(N)` gauge factors. Defaults
            to `None`.
        cc_subsets (Sequence[set[int]] | None, optional): Expanded `Z_2^k`
            charge-conjugation gauge-node subsets to average alongside `Gamma`.
            Defaults to `None`.
        warn (bool, optional): If `True`, emit diagnostic `MqtoolsWarning`s
            (`UserWarning`) when returning `None` or when `decoupling_node`
            breaks wreathed symmetry. Defaults to `True`.

    Returns:
        SeriesResult | list | None: The wreathed Higgs branch Hilbert series,
            or `None` when the quiver is non-Lagrangian or not completely
            Higgsed.

    Raises:
        ValueError: If `ungauge_mode` is not `"standard"` or `"fixed-charge"`.
    """
    import multiprocessing as mp

    from tqdm import tqdm

    from mqtools.hilbert_series.branches.coulomb.evaluation import (
        _normalize_lattice_constraints,
    )
    from mqtools.hilbert_series.utils.factorization import get_best_cut_vertex
    from mqtools.physics import (
        _diagnose_higgs_branch,
        _get_quiver_hyperedges,
        _warn_parity_anomaly,
    )

    ungauge_mode = (
        str(ungauge_mode or "standard").strip().lower().replace("_", "-")
    )
    if ungauge_mode not in ("standard", "fixed-charge"):
        raise ValueError(
            f"Unknown ungauge_mode={ungauge_mode!r}; expected 'standard' or "
            "'fixed-charge'."
        )

    hb_val, hb_reason = _diagnose_higgs_branch(
        quiver,
        decoupling_node=decoupling_node,
        ungauge_mode=ungauge_mode,
        lattice_constraints=lattice_constraints,
    )
    if hb_val is None:
        if hb_reason is not None:
            _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
        return None

    eff_cc_subsets: list[set[int]] = (
        [set(s) for s in cc_subsets] if cc_subsets else [set()]
    )
    if not _validate_cc_subsets_higgs(quiver, eff_cc_subsets, warn=warn):
        return None
    _warn_parity_anomaly(quiver, warn=warn, stacklevel=3)

    sorted_indices = sorted(quiver.graph.nodes())
    gauge_node_indices = [
        i for i in sorted_indices if not quiver.graph.nodes[i]["data"].is_flavor
    ]
    flavor_node_indices = [
        i for i in sorted_indices if quiver.graph.nodes[i]["data"].is_flavor
    ]

    # Compute global orbits of flavor nodes under the full subgroup Gamma
    global_flavor_rep: dict[int, int] = {}
    visited_f = set()
    for f_u in flavor_node_indices:
        if f_u not in visited_f:
            orb = {f_u}
            queue = [f_u]
            while queue:
                curr = queue.pop(0)
                for g in group:
                    for cyc in g:
                        if curr in cyc:
                            for v in cyc:
                                if v in flavor_node_indices and v not in orb:
                                    orb.add(v)
                                    queue.append(v)
            rep_f = min(orb)
            for v in orb:
                global_flavor_rep[v] = rep_f
            visited_f.update(orb)

    all_cc_u = {
        u
        for s in eff_cc_subsets
        for u in s
        if u in quiver.graph
        and not quiver.graph.nodes[u]["data"].is_flavor
        and quiver.graph.nodes[u]["data"].algebra in ("U", "SU")
    }
    folded_flavor_reps: set[int] = set()
    if all_cc_u:
        for u_e, v_e, edata in quiver.graph.edges(data=True):
            if u_e == v_e:
                continue
            chans = _unpack_edge_channels(
                edata.get("weight", 1),
                u_e,
                v_e,
                quiver.graph.nodes[u_e]["data"].is_flavor,
                quiver.graph.nodes[v_e]["data"].is_flavor,
            )
            if not any(m_e > 0 for m_e, _, _ in chans):
                continue
            for ga, fl in ((u_e, v_e), (v_e, u_e)):
                if (
                    ga in all_cc_u
                    and fl in global_flavor_rep
                    and quiver.graph.nodes[fl]["data"].algebra in ("U", "SU")
                ):
                    folded_flavor_reps.add(global_flavor_rep[fl])
        for he in _get_quiver_hyperedges(quiver):
            if int(he.get("multiplicity", 1)) <= 0:
                continue
            he_nodes = he.get("nodes", ())
            if any(u_h in all_cc_u for u_h in he_nodes):
                for fl in he_nodes:
                    if fl in global_flavor_rep and quiver.graph.nodes[fl][
                        "data"
                    ].algebra in ("U", "SU"):
                        folded_flavor_reps.add(global_flavor_rep[fl])

    # Identify a Gamma-fixed unitary gauge node for overall U(1) decoupling
    moved_nodes = {u for g in group for cyc in g if len(cyc) > 1 for u in cyc}
    fixed_unitary = [
        u
        for u in gauge_node_indices
        if u not in moved_nodes and quiver.graph.nodes[u]["data"].algebra == "U"
    ]

    user_provided_node = (
        decoupling_node is not None and decoupling_node is not True
    )
    eff_decouple = decoupling_node

    if (
        user_provided_node
        and isinstance(decoupling_node, int)
        and not isinstance(decoupling_node, bool)
        and decoupling_node in moved_nodes
    ):
        cv = get_best_cut_vertex(quiver)
        fallback = (
            cv
            if cv in fixed_unitary
            else (fixed_unitary[0] if fixed_unitary else None)
        )
        if fallback is None:
            _emit_user_warning(
                f"Decoupling node {decoupling_node} breaks the symmetry of "
                "the wreathed group. Defaulting to automatic cycle-level "
                "U(1) decoupling.",
                warn=warn,
                stacklevel=3,
            )
        else:
            _emit_user_warning(
                f"Decoupling node {decoupling_node} breaks the symmetry of "
                f"the wreathed group. Defaulting to decoupling at the "
                f"pivotal node {fallback}.",
                warn=warn,
                stacklevel=3,
            )
        eff_decouple = fallback
    elif eff_decouple is True and ungauge_mode == "fixed-charge":
        if fixed_unitary:
            cv = get_best_cut_vertex(quiver)
            eff_decouple = cv if cv in fixed_unitary else fixed_unitary[0]
    elif eff_decouple is None or eff_decouple is True:
        from mqtools.hilbert_series.branches.coulomb.utils import (
            _get_abelian_matter_kernel,
        )

        basis_w, _ = _get_abelian_matter_kernel(quiver)
        if len(basis_w) == 1:
            vec_w = basis_w[0]
            min_w = min(
                (abs(v_k) for v_k in vec_w.values() if v_k != 0), default=1
            )
            fixed_supp = [
                u_f
                for u_f in fixed_unitary
                if abs(vec_w.get(u_f, 0)) == min_w and vec_w.get(u_f, 0) != 0
            ]
            if fixed_supp:
                cv = get_best_cut_vertex(quiver)
                eff_decouple = cv if cv in fixed_supp else fixed_supp[0]

    group_list = list(group) if group else [[]]
    group_order = len(group_list)
    conj_keys = _map_conjugacy_representatives(group_list, sorted_indices)

    group_perms: list[dict[int, int]] = []
    for g in group_list:
        p_g = {u: u for u in sorted_indices}
        for cyc in g:
            k_c = len(cyc)
            if k_c > 1:
                for i_c, u_c in enumerate(cyc):
                    if u_c in p_g:
                        p_g[u_c] = cyc[(i_c + 1) % k_c]
        group_perms.append(p_g)

    su_gauge_set_w = {
        u_g
        for u_g in gauge_node_indices
        if quiver.graph.nodes[u_g]["data"].algebra == "SU"
        and int(quiver.graph.nodes[u_g]["data"].N) >= 2
    }
    global_su_orbits: list[tuple[int, ...]] = []
    visited_su_w: set[int] = set()
    for u_s in sorted(su_gauge_set_w):
        if u_s in visited_su_w:
            continue
        orb_su = {u_s}
        q_su = [u_s]
        while q_su:
            cur_su = q_su.pop(0)
            for p_g in group_perms:
                nxt_su = p_g.get(cur_su, cur_su)
                if nxt_su in su_gauge_set_w and nxt_su not in orb_su:
                    orb_su.add(nxt_su)
                    q_su.append(nxt_su)
        visited_su_w.update(orb_su)
        global_su_orbits.append(tuple(sorted(orb_su)))
    global_su_orbits.sort(key=lambda o: o[0])

    prim_constraints = _primitive_constraint_rows(
        _normalize_lattice_constraints(quiver, lattice_constraints)
    )
    if prim_constraints and gauge_node_indices:
        r_mat = sp.Matrix(
            [
                [w_map.get(u_g, 0) for u_g in gauge_node_indices]
                for w_map in prim_constraints
            ]
        )
        base_rank = int(r_mat.rank())
        for p_g in group_perms:
            p_g_inv = {v: k for k, v in p_g.items()}
            r_perm = sp.Matrix(
                [
                    [
                        w_map.get(p_g_inv.get(u_g, u_g), 0)
                        for u_g in gauge_node_indices
                    ]
                    for w_map in prim_constraints
                ]
            )
            if int(sp.Matrix.vstack(r_mat, r_perm).rank()) != base_rank:
                raise ValueError(
                    "Wreathing subgroup does not preserve the rational "
                    "subspace of lattice_constraints."
                )

    edge_sign_cosets = _compute_flipped_edge_sign_cosets(
        quiver, group_perms, prim_constraints
    )
    total_sector_count = (
        group_order * len(eff_cc_subsets) * len(edge_sign_cosets)
    )

    cc_gamma_inv = [
        all({p_h[u] for u in cc_s if u in p_h} == cc_s for p_h in group_perms)
        for cc_s in eff_cc_subsets
    ]

    if verbose:
        print(
            f"Evaluating wreathed Higgs branch Hilbert series "
            f"(|Gamma|={group_order}, |Z_2|={len(eff_cc_subsets)}, "
            f"order={order})..."
        )

    total_series: PolySeries | None = None
    flavor_vars: list[sp.Symbol] = []
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}
    any_refined = False

    class_cache: dict[
        tuple[Any, ...],
        tuple[
            PolySeries,
            list[sp.Symbol],
            dict[int, tuple[sp.Symbol, ...]],
            bool,
        ],
    ] = {}

    disable_bar = (
        len(group_list) <= 1 or mp.current_process().name != "MainProcess"
    )
    for i_g, g in enumerate(
        tqdm(group_list, desc="Evaluating group elements", disable=disable_bar)
    ):
        c_key = conj_keys[i_g]
        for i_cc, cc_s in enumerate(eff_cc_subsets):
            cc_fset = frozenset(cc_s)
            for es_fset in edge_sign_cosets:
                use_conj_cache = cc_gamma_inv[i_cc] and not es_fset
                cache_key = (
                    ("conj", c_key, cc_fset)
                    if use_conj_cache
                    else ("elem", i_g, cc_fset, es_fset)
                )
                if cache_key in class_cache:
                    res_g, f_vars, node_fugs, is_ref = class_cache[cache_key]
                else:
                    res_g, f_vars, node_fugs, is_ref = (
                        _evaluate_hs_higgs_twisted_element(
                            quiver=quiver,
                            element=g,
                            order=order,
                            max_mem_gb=max_mem_gb,
                            max_terms=max_terms,
                            refined=refined,
                            unrefine_nodes=unrefine_nodes,
                            fugacities=fugacities,
                            slansky=slansky,
                            decoupling_node=eff_decouple,
                            global_flavor_rep=global_flavor_rep,
                            ungauge_mode=ungauge_mode,
                            lattice_constraints=lattice_constraints,
                            cc_set=cc_s,
                            verbose=verbose,
                            _folded_flavor_reps=folded_flavor_reps,
                            _global_su_orbits=global_su_orbits,
                            _all_cc_unitary_nodes=all_cc_u,
                            _edge_sign_set=es_fset,
                        )
                    )
                    class_cache[cache_key] = (res_g, f_vars, node_fugs, is_ref)

                flavor_vars = f_vars
                node_fugacities = node_fugs
                any_refined = is_ref

                total_series = (
                    res_g if total_series is None else (total_series + res_g)
                )

    assert total_series is not None
    avg_series = _divide_poly_series_exact(total_series, total_sector_count)

    res_orders = []
    for n in range(2 * order + 1):
        if n <= avg_series.order and avg_series.coeffs[n]:
            res_orders.append(
                ResPoly(
                    avg_series.coeffs[n], flavor_vars if any_refined else []
                )
            )
        else:
            res_orders.append(None)

    k_free = int(getattr(quiver, "free_hypers", 0))
    hb_val_bare = (hb_val - k_free) if hb_val is not None else None
    if not _validate_higgs_res_orders(
        res_orders,
        any_refined=any_refined,
        fugacities=fugacities,
        hb_val_bare=hb_val_bare,
        order=order,
        double_charge=double_charge,
        prefix="Wreathed Higgs branch Hilbert series",
        warn=warn,
    ):
        return None

    fh_quot = getattr(quiver, "free_hypers_quotient", None)
    if as_list:
        if k_free > 0:
            res_orders = _convolve_free_hypers(
                res_orders,
                k_free,
                flavor_vars if any_refined else [],
                quotient=fh_quot,
            )
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not any_refined:
                out_list.append(_scalar_to_exact_sympy(p.get_constant_term()))
            else:
                out_list.append(sp.expand(p.to_sympy()))
        return out_list

    t_sym = sp.Symbol("t")
    res_expr = sp.Integer(0)
    for i, p in enumerate(res_orders):
        if not p:
            continue
        t_pow = sp.Integer(i) if double_charge else sp.Rational(i, 2)
        if not any_refined:
            coeff = _scalar_to_exact_sympy(p.get_constant_term())
            res_expr += coeff * (t_sym**t_pow)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**t_pow)

    out_sr = SeriesResult(
        res_expr,
        grading_var=t_sym,
        fugacities=flavor_vars if any_refined else [],
        order=2 * order if double_charge else order,
        branch="wreathed_higgs",
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
    if k_free > 0:
        out_sr = out_sr.convolve_free_hypers(k_free, quotient=fh_quot)
    return out_sr
