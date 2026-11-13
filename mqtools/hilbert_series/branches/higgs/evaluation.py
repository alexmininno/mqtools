"""Contour residue evaluation and character integration for Higgs branches.

Evaluates the Molien--Weyl formula by computing matrix integrals over the
compact gauge group using Haar measures and plethystic exponentials.
"""

import itertools
import math
from collections.abc import Sequence
from typing import Any

import sympy as sp

from mqtools.hilbert_series.result import SeriesResult
from mqtools.hilbert_series.utils.plethystics import PolySeries
from mqtools.liealgebras.characters import (
    adjoint_character,
    haar_measure,
    irrep_character,
)
from mqtools.utils import _emit_user_warning

from .utils import ResPoly, get_dynkin


_DISCONNECTED_ORTHO_FORMS = frozenset({"O", "O+", "O-", "Pin+", "Pin-"})
_EXCEPTIONAL_ALGEBRAS = frozenset({"G2", "F4", "E6", "E7", "E8"})
_ORTHOSYMP_SELF_DUAL_ALGS = frozenset({"SO", "USp", "G2", "F4", "E7", "E8"})
_W_ORTHO_SIGN = sp.Symbol("_w_ortho_sign")


def _convolve_free_hypers(
    res_orders: list[ResPoly | None],
    k_free: int,
    fugacities: Sequence[Any],
) -> list[ResPoly | None]:
    """Convolve half-integer graded `res_orders` with `k_free` free hypers.

    Multiplies the series by `(1 - t^(1/2))^(-2 * k_free)`, whose `m`-th
    half-integer R-charge coefficient is `comb(2 * k_free + m - 1, m)`.

    Args:
        res_orders (list[ResPoly | None]): Half-integer R-charge coefficients
            `[c_0, c_1, ..., c_{2*order}]`.
        k_free (int): Number of decoupled free hypermultiplets (`>= 0`).
        fugacities (Sequence[Any]): Active flavor fugacities carried by
            `ResPoly` entries.

    Returns:
        list[ResPoly | None]: Convolved half-integer R-charge coefficients.
    """
    if k_free <= 0:
        return res_orders
    n_steps = len(res_orders)
    f_coeffs = [math.comb(2 * k_free + m - 1, m) for m in range(n_steps)]
    convolved: list[ResPoly | None] = []
    for s in range(n_steps):
        acc: dict[tuple[int, ...], Any] = {}
        for i in range(s + 1):
            p_i = res_orders[i]
            if not p_i:
                continue
            fm = f_coeffs[s - i]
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


def _pe_with_ortho_sign(
    expr: sp.Expr,
    actual_vars: list[sp.Symbol],
    t_power: int,
    num_vars: int,
    order_2x: int,
    max_terms: int,
    poly_min_free_gb: float,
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
        poly_min_free_gb (float): Minimum free memory threshold in GB.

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
        )
        f_s.min_free_gb = poly_min_free_gb
        pe_s = PolySeries._plethystic_exp(f_s, order_2x, num_vars)
        pe_s.min_free_gb = poly_min_free_gb
        return pe_s

    e_pos = expr.subs(_W_ORTHO_SIGN, 1)
    e_neg = expr.subs(_W_ORTHO_SIGN, -1)
    expr_plus = sp.expand((e_pos + e_neg) / 2)
    expr_minus = sp.expand((e_pos - e_neg) / 2)

    out = PolySeries.from_scalar(
        1.0, num_vars, order=order_2x, max_terms=max_terms
    )
    out.min_free_gb = poly_min_free_gb

    if expr_plus != 0:
        f_p = PolySeries.from_sympy(
            expr_plus,
            actual_vars,
            t_power=t_power,
            num_vars=num_vars,
            order=order_2x,
            max_terms=max_terms,
        )
        f_p.min_free_gb = poly_min_free_gb
        pe_p = PolySeries._plethystic_exp(f_p, order_2x, num_vars)
        pe_p.min_free_gb = poly_min_free_gb
        out = out * pe_p

    if expr_minus != 0:
        f_m = PolySeries.from_sympy(
            -expr_minus,
            actual_vars,
            t_power=t_power,
            num_vars=num_vars,
            order=order_2x,
            max_terms=max_terms,
        )
        f_m.min_free_gb = poly_min_free_gb
        pe_m = PolySeries._fermionic_exp(f_m, order_2x, num_vars)
        pe_m.min_free_gb = poly_min_free_gb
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
                from mqtools.liealgebras import dynkin_bourbaki_to_slansky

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
    from mqtools.liealgebras import dynkin_bourbaki_to_slansky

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
        u1_fac = x_var ** (-q_eff) if alg == "U" else sp.Integer(1)
        return u1_fac * _node_fund_character(
            alg, fam, rk, eps, na_vars, r_sub, slansky, is_o_minus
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
            return x_var ** (-q_eff * dim_n) if alg == "U" else sp.Integer(1)
        if alg == "SO":
            return (
                _W_ORTHO_SIGN
                if (is_o_minus and q_eff % 2 != 0)
                else sp.Integer(1)
            )
        return sp.Integer(1)

    if rep_norm == "antisymmetric":
        q_eff = int(q_leg) if int(q_leg) != 0 else 2
        if conjugate:
            q_eff = -q_eff
        if alg in ("U", "SU"):
            u1_fac = x_var ** (-q_eff) if alg == "U" else sp.Integer(1)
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
        return _node_adj_character(
            alg, fam, rk, eps, na_vars, False, slansky, is_o_minus
        )

    if rep_norm == "symmetric":
        q_eff = int(q_leg) if int(q_leg) != 0 else 2
        if conjugate:
            q_eff = -q_eff
        if alg in ("U", "SU"):
            u1_fac = x_var ** (-q_eff) if alg == "U" else sp.Integer(1)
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
) -> list[PolySeries]:
    """Eliminate gauge fugacities greedily by minimal coupling degree.

    Args:
        factors (list[PolySeries]): Local Laurent polynomial series factors.
        gauge_vars (list[sp.Symbol]): Gauge fugacity symbols to integrate out.
        var_to_idx (dict[sp.Symbol, int]): Mapping from fugacity symbol to
            exponent tuple index.

    Returns:
        list[PolySeries]: Remaining factors after projecting all gauge
        fugacities onto their zero-charge sectors.
    """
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
            merged = merged.integrate_vars([best_vi])
            keep_tagged.append((_factor_active_gauge(merged), merged))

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
    *,
    warn: bool = True,
    _ortho_comp_sector: dict[int, int] | None = None,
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
        warn (bool, optional): If `True`, emit a diagnostic `MqtoolsWarning`
            (`UserWarning`) when returning `None`. Defaults to `True`.
        _ortho_comp_sector (dict[int, int] | None, optional): Internal mapping
            `{node_idx: 0 | 1}` fixing the connected (`0`) or disconnected (`1`)
            orthogonal component for each `O/Pin` gauge node. Defaults to
            `None`.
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
    from mqtools.physics import _diagnose_higgs_branch, _get_quiver_hyperedges

    um_norm = str(ungauge_mode or "standard").strip().lower()
    if um_norm not in ("standard", "fixed-charge", "fixed_charge"):
        raise ValueError(
            f"Unknown ungauge_mode={ungauge_mode!r}; expected 'standard' or "
            "'fixed-charge'."
        )

    if _ortho_comp_sector is None:
        hb_val, hb_reason = _diagnose_higgs_branch(quiver)
        if hb_val is None:
            if hb_reason is not None:
                _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
            return None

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

    if _ortho_comp_sector is None and disc_ortho_nodes:
        n_sectors = 1 << len(disc_ortho_nodes)
        total_series: PolySeries | None = None
        flavor_vars_out: list[sp.Symbol] = []
        node_fugacities_out: dict[int, tuple[sp.Symbol, ...]] = {}
        any_refined_out = False
        for comp_tuple in itertools.product(
            (0, 1), repeat=len(disc_ortho_nodes)
        ):
            sector_map = dict(zip(disc_ortho_nodes, comp_tuple, strict=False))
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
                _ortho_comp_sector=sector_map,
                _return_raw_poly=True,
            )
            flavor_vars_out = f_vars
            node_fugacities_out = node_fugs
            any_refined_out = is_ref
            total_series = (
                sec_res if total_series is None else (total_series + sec_res)
            )
        assert total_series is not None
        avg_series = (1.0 / n_sectors) * total_series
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

        is_enhanced_flavor = {}
        for idx in flavor_node_indices:
            if idx in he_node_set:
                is_enhanced_flavor[idx] = False
                continue
            neighbors = list(quiver.graph.neighbors(idx))
            gauge_neighbors = [
                n
                for n in neighbors
                if not quiver.graph.nodes[n]["data"].is_flavor
            ]
            if gauge_neighbors and all(
                quiver.graph.nodes[n]["data"].N == 2
                and quiver.graph.nodes[n]["data"].algebra == "SU"
                for n in gauge_neighbors
            ):
                is_enhanced_flavor[idx] = True
            else:
                is_enhanced_flavor[idx] = False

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

            if algebra in ("U", "SU"):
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

            if not is_enhanced:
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

        # U(1) decoupling early (whenever a cycle-consistent 1D abelian gauge
        # subgroup decouples on an unframed pure unitary quiver, unless
        # explicitly disabled by decoupling_node=False)
        from mqtools.hilbert_series.branches.coulomb.utils import (
            _select_auto_decoupling_node,
        )
        from mqtools.physics import (
            _compute_gauge_lacing_ratios,
            _has_decoupled_u1,
            _unpack_edge_weight,
        )

        x_decouple = None
        decouple_node_idx = None
        should_decouple = (
            decoupling_node is not False
            and _has_decoupled_u1(quiver)
            and bool(gauge_vars)
        )
        if should_decouple:
            _, _, components = _compute_gauge_lacing_ratios(quiver)
            consistent_nodes = {
                u for comp, ok in components if ok for u in comp
            }
            if (
                isinstance(decoupling_node, int)
                and not isinstance(decoupling_node, bool)
                and decoupling_node in node_to_vars
                and decoupling_node in consistent_nodes
            ):
                _na_v, u1_v = node_to_vars[decoupling_node]
                if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                    x_decouple = u1_v
                    decouple_node_idx = decoupling_node
            if x_decouple is None:
                auto_idx = _select_auto_decoupling_node(quiver)
                if auto_idx is not None and auto_idx in node_to_vars:
                    _na_v, u1_v = node_to_vars[auto_idx]
                    if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                        x_decouple = u1_v
                        decouple_node_idx = auto_idx
            if x_decouple is None:
                for idx in gauge_node_indices:
                    if idx not in consistent_nodes:
                        continue
                    _na_v, u1_v = node_to_vars[idx]
                    if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                        x_decouple = u1_v
                        decouple_node_idx = idx
                        break
            if x_decouple:
                gauge_vars.remove(x_decouple)

        norm_constraints = _normalize_lattice_constraints(
            quiver, lattice_constraints
        )
        constraint_subs: dict[sp.Symbol, sp.Expr] = {}
        constrained_u1_nodes: set[int] = set()
        for w_map in norm_constraints:
            valid_t = [
                (u_c, q_c)
                for u_c, q_c in sorted(w_map.items())
                if u_c in node_to_vars
                and isinstance(node_to_vars[u_c][1], sp.Symbol)
                and node_to_vars[u_c][1] in gauge_vars
                and u_c not in constrained_u1_nodes
            ]
            if not valid_t:
                continue
            piv_idx = next(
                (i_t for i_t, (_, q_c) in enumerate(valid_t) if abs(q_c) == 1),
                0,
            )
            u_piv, q_piv = valid_t[piv_idx]
            x_piv = node_to_vars[u_piv][1]
            assert isinstance(x_piv, sp.Symbol)
            rhs = sp.Integer(1)
            for i_t, (u_o, q_o) in enumerate(valid_t):
                if i_t == piv_idx:
                    continue
                x_o = node_to_vars[u_o][1]
                rhs *= x_o ** (-int(q_o // q_piv))
            constraint_subs[x_piv] = rhs
            if x_piv in gauge_vars:
                gauge_vars.remove(x_piv)
            constrained_u1_nodes.add(u_piv)

        actual_vars = list(gauge_vars)
        if any_refined:
            actual_vars.extend(flavor_vars)

        var_to_idx = {v: i for i, v in enumerate(actual_vars)}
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
            if x_decouple:
                raw = raw.subs(x_decouple, 1)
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

        poly_min_free_gb = float(max_mem_gb)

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

            enh_u = is_enhanced_flavor.get(u, False)
            enh_v = is_enhanced_flavor.get(v, False)

            edge_expr = sp.Integer(0)

            fam_u = _get_cartan_fam(alg_u, epsilon_u)
            fam_v = _get_cartan_fam(alg_v, epsilon_v)

            rk_u = dim_u - 1 if alg_u in ("U", "SU") else rank_u
            rk_v = dim_v - 1 if alg_v in ("U", "SU") else rank_v

            raw_weight = data_edge.get("weight", 1)
            from mqtools.physics import (
                _unpack_edge_channels,
                _unpack_self_loop_channels,
            )

            if u == v:
                for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                    raw_weight, alg_u
                ):
                    if mult_s <= 0:
                        continue
                    q_eff = abs(q_s)
                    if alg_u == "U" and dim_u == 1 and rep_s == "symmetric":
                        q_eff = 2
                    if rep_s == "determinant":
                        if alg_u in ("U", "SU"):
                            q_det = q_eff if q_eff > 0 else 1
                            edge_expr += mult_s * (
                                x_u ** (-q_det * dim_u) + x_u ** (q_det * dim_u)
                            )
                        elif alg_u == "SO":
                            edge_expr += (
                                mult_s * 2 * (_W_ORTHO_SIGN if is_om_u else 1)
                            )
                    elif q_eff > 1 or rep_s in (
                        "fundamental",
                        "antifundamental",
                    ):
                        q_f = q_eff if q_eff > 0 else 1
                        term1 = x_u ** (-q_f) * _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "fundamental",
                            slansky,
                            is_om_u,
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
                        )
                        edge_expr += mult_s * (term1 + term2)
                    elif alg_u in ("U", "SU") and rep_s == "antisymmetric":
                        if dim_u == 2:
                            edge_expr += mult_s * (x_u ** (-2) + x_u**2)
                        elif dim_u >= 3:
                            dyn_a = [0, 1] + [0] * (rk_u - 2)
                            dyn_ac = [0] * (rk_u - 2) + [1, 0]
                            if slansky:
                                from mqtools.liealgebras import (
                                    dynkin_bourbaki_to_slansky,
                                )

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
                            term1 = (x_u ** (-2)) * irrep_character(
                                f"A{rk_u}", dyn_a, na_u, slansky=slansky
                            )
                            term2 = (x_u**2) * irrep_character(
                                f"A{rk_u}", dyn_ac, na_u, slansky=slansky
                            )
                            edge_expr += mult_s * (term1 + term2)
                    elif alg_u in ("U", "SU") and rep_s == "symmetric":
                        if dim_u == 1:
                            edge_expr += mult_s * (x_u ** (-2) + x_u**2)
                        else:
                            dyn_s = [2] + [0] * (rk_u - 1)
                            dyn_sc = [0] * (rk_u - 1) + [2]
                            if slansky:
                                from mqtools.liealgebras import (
                                    dynkin_bourbaki_to_slansky,
                                )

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
                            term1 = (x_u ** (-2)) * irrep_character(
                                f"A{rk_u}", dyn_s, na_u, slansky=slansky
                            )
                            term2 = (x_u**2) * irrep_character(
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
                    elif alg_u == "USp" and rep_s == "antisymmetric":
                        asym_u = sp.Integer(0)
                        if rk_u >= 2:
                            dyn_asym = [0, 1] + [0] * (rk_u - 2)
                            if slansky:
                                from mqtools.liealgebras import (
                                    dynkin_bourbaki_to_slansky,
                                )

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
            elif enh_u and dim_v == 2 and alg_v == "SU":
                mult_weight, _, _ = _unpack_edge_weight(
                    raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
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
            elif enh_v and dim_u == 2 and alg_u == "SU":
                mult_weight, _, _ = _unpack_edge_weight(
                    raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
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
                    if is_both_orthosymp:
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
                        term1 *= _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "fundamental",
                            slansky,
                            is_om_u,
                        ) * _node_fund_character(
                            alg_v,
                            fam_v,
                            rk_v,
                            epsilon_v,
                            na_v,
                            rep_v1,
                            slansky,
                            is_om_v,
                        )
                        term2 *= _node_fund_character(
                            alg_u,
                            fam_u,
                            rk_u,
                            epsilon_u,
                            na_u,
                            "antifundamental",
                            slansky,
                            is_om_u,
                        ) * _node_fund_character(
                            alg_v,
                            fam_v,
                            rk_v,
                            epsilon_v,
                            na_v,
                            rep_v2,
                            slansky,
                            is_om_v,
                        )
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
                    poly_min_free_gb=poly_min_free_gb,
                )
                factors.append(pe_hyper)

        # Hyperedges (Multi-leg hypermultiplets & half-hypermultiplets)
        for he in quiver_hyperedges:
            mult_he = int(he.get("multiplicity", 1))
            if mult_he <= 0:
                continue
            nodes_he = he.get("nodes", ())
            charges_he = he.get("charges", (1,) * len(nodes_he))
            reps_he = he.get("reps", ("fundamental",) * len(nodes_he))
            matter_he = he.get("matter", "full")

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
                term_pos *= _node_rep_character(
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
                if matter_he != "half":
                    term_neg *= _node_rep_character(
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
                    poly_min_free_gb=poly_min_free_gb,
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
            fam = _get_cartan_fam(alg, eps)
            rk_n = dim_n - 1 if alg in ("U", "SU") else rank

            vectors_expr = _node_adj_character(
                alg,
                fam,
                rk_n,
                eps,
                na_vars,
                idx != decouple_node_idx and idx not in constrained_u1_nodes,
                slansky,
                is_om_idx,
            )

            vectors_expr = prepare_expr(vectors_expr)
            pe_node = PolySeries.from_scalar(
                1.0, num_vars, order=2 * order, max_terms=max_terms
            )
            pe_node.min_free_gb = poly_min_free_gb
            if vectors_expr != 0:
                pe_vector = _pe_with_ortho_sign(
                    -vectors_expr,
                    actual_vars,
                    t_power=2,
                    num_vars=num_vars,
                    order_2x=2 * order,
                    max_terms=max_terms,
                    poly_min_free_gb=poly_min_free_gb,
                )
                pe_node = pe_node * pe_vector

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
                )
                pe_node = pe_node * p_haar

            factors.append(pe_node)

        # 3. Variable Elimination (DP)
        factors = _eliminate_gauge_vars(factors, gauge_vars, var_to_idx)

        if factors:
            res = factors[0]
            for f in factors[1:]:
                res = res * f
        else:
            res = PolySeries.from_scalar(
                1.0, num_vars, 2 * order, max_terms=max_terms
            )
            res.min_free_gb = poly_min_free_gb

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
                        {(): total_c} if abs(total_c) > 1e-12 else {}
                    )
            res_proj = PolySeries(
                proj_coeffs, res.order, res.min_free_gb, res.max_terms
            )
            return res_proj, flavor_vars, node_fugacities, any_refined

    res_orders = []
    for n in range(2 * order + 1):
        if n <= res.order and res.coeffs[n]:
            res_orders.append(ResPoly(res.coeffs[n], actual_vars))
        else:
            res_orders.append(None)

    for i, p in enumerate(res_orders):
        if not p:
            continue
        unref_val = (
            p.get_constant_term()
            if not any_refined
            else sum(p.data_dict.values())
        )
        if isinstance(unref_val, (int, float, complex, sp.Number)):
            real_v = (
                complex(unref_val).real
                if isinstance(unref_val, complex)
                else float(unref_val)
            )
            if real_v < -1e-7:
                t_deg = sp.Integer(i) if double_charge else sp.Rational(i, 2)
                _emit_user_warning(
                    "Higgs branch Hilbert series contains a negative "
                    f"unrefined coefficient ({round(real_v)}) at t^({t_deg}): "
                    "F-term syzygy over-subtraction indicates incomplete "
                    "Higgsing on a subquiver, so the Molien--Weyl integral is "
                    "not physically valid.",
                    warn=warn,
                    stacklevel=3,
                )
                return None

    k_free = int(getattr(quiver, "free_hypers", 0))
    if k_free > 0:
        res_orders = _convolve_free_hypers(res_orders, k_free, actual_vars)

    if as_list:
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not any_refined:
                val = p.get_constant_term()
                out_list.append(
                    round(val.real) if isinstance(val, complex) else round(val)
                )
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
            val = p.get_constant_term()
            coeff = round(val.real) if isinstance(val, complex) else round(val)
            res_expr += coeff * (t_sym**t_pow)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**t_pow)

    return SeriesResult(
        res_expr,
        grading_var=t_sym,
        fugacities=flavor_vars if any_refined else [],
        order=2 * order if double_charge else order,
        branch="higgs",
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )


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
    *,
    _cycle_comp_sector: dict[tuple[int, ...], int] | None = None,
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
    numerators by `t^2 |-> t^(2|c|)`, and evaluates directed
    half-hypermultiplet edge and hyperedge orbits of length `L` with
    `t |-> t^L` and fugacity powers `Z_{c_u}^(L/|c_u|), Z_{c_v}^(L/|c_v|)`.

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
        _cycle_comp_sector (dict[tuple[int, ...], int] | None, optional):
            Internal mapping `{cycle_tuple: 0 | 1}` fixing the connected (`0`)
            or disconnected (`1`) monodromy component for each `O/Pin` gauge
            cycle. Defaults to `None`.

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
    from mqtools.physics import (
        _compute_gauge_lacing_ratios,
        _get_quiver_hyperedges,
        _has_decoupled_u1,
        _unpack_edge_weight,
    )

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

    is_enhanced_flavor = {}
    for idx in flavor_node_indices:
        if idx in he_node_set:
            is_enhanced_flavor[idx] = False
            continue
        neighbors = list(quiver.graph.neighbors(idx))
        gauge_neighbors = [
            n for n in neighbors if not quiver.graph.nodes[n]["data"].is_flavor
        ]
        if gauge_neighbors and all(
            quiver.graph.nodes[n]["data"].N == 2
            and quiver.graph.nodes[n]["data"].algebra == "SU"
            for n in gauge_neighbors
        ):
            is_enhanced_flavor[idx] = True
        else:
            is_enhanced_flavor[idx] = False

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

    if _cycle_comp_sector is None and disc_ortho_cycles:
        n_sectors = 1 << len(disc_ortho_cycles)
        total_series: PolySeries | None = None
        flavor_vars_out: list[sp.Symbol] = []
        node_fugacities_out: dict[int, tuple[sp.Symbol, ...]] = {}
        any_refined_out = False
        for comp_tuple in itertools.product(
            (0, 1), repeat=len(disc_ortho_cycles)
        ):
            sector_map = dict(zip(disc_ortho_cycles, comp_tuple, strict=False))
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
                    _cycle_comp_sector=sector_map,
                )
            )
            flavor_vars_out = f_vars
            node_fugacities_out = node_fugs
            any_refined_out = is_ref
            total_series = (
                sec_res if total_series is None else (total_series + sec_res)
            )
        assert total_series is not None
        avg_series = (1.0 / n_sectors) * total_series
        return avg_series, flavor_vars_out, node_fugacities_out, any_refined_out

    cyc_sector = _cycle_comp_sector or {}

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
        alg_rank = dim_n - 1 if algebra in ("U", "SU") else rank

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

        if not is_enhanced and algebra == "U":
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
        if algebra in ("U", "SU"):
            alg_rank = dim_n - 1
        elif is_om_cyc and data.epsilon == 0:
            alg_rank = max(0, rank - 1)
        else:
            alg_rank = rank
        na_vars_g = [sp.Symbol(f"y{rep}_{i + 1}") for i in range(alg_rank)]
        u1_var_g = sp.Symbol(f"x{rep}") if algebra == "U" else sp.Integer(1)
        gauge_vars.extend(na_vars_g)
        if isinstance(u1_var_g, sp.Symbol):
            gauge_vars.append(u1_var_g)
        cycle_to_vars[cyc] = (na_vars_g, u1_var_g)

    any_refined = len(flavor_vars) > 0

    # Overall U(1) decoupling
    x_decouple = None
    decouple_cycle = None
    should_decouple = (
        decoupling_node is not False
        and _has_decoupled_u1(quiver)
        and bool(gauge_vars)
    )
    if should_decouple:
        _, _, components = _compute_gauge_lacing_ratios(quiver)
        consistent_nodes = {u for comp, ok in components if ok for u in comp}
        if (
            isinstance(decoupling_node, int)
            and not isinstance(decoupling_node, bool)
            and decoupling_node in node_to_cycle
            and decoupling_node in consistent_nodes
        ):
            cand_cyc = node_to_cycle[decoupling_node]
            if cand_cyc in cycle_to_vars:
                _na_v, u1_v = cycle_to_vars[cand_cyc]
                if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                    x_decouple = u1_v
                    decouple_cycle = cand_cyc

        if x_decouple is None:
            sorted_cycles = sorted(gauge_cycles, key=lambda c: (len(c), c[0]))
            for cyc in sorted_cycles:
                if cyc[0] not in consistent_nodes:
                    continue
                _na_v, u1_v = cycle_to_vars[cyc]
                if isinstance(u1_v, sp.Symbol) and u1_v in gauge_vars:
                    x_decouple = u1_v
                    decouple_cycle = cyc
                    break
        if x_decouple:
            gauge_vars.remove(x_decouple)

    norm_constraints = _normalize_lattice_constraints(
        quiver, lattice_constraints
    )
    constraint_subs: dict[sp.Symbol, sp.Expr] = {}
    constrained_u1_cycles: set[tuple[int, ...]] = set()
    for w_map in norm_constraints:
        cyc_q: dict[tuple[int, ...], int] = defaultdict(int)
        for u_c, q_c in sorted(w_map.items()):
            if u_c in node_to_cycle and node_to_cycle[u_c] in cycle_to_vars:
                cyc_q[node_to_cycle[u_c]] += int(q_c)
        valid_t = [
            (cyc_c, q_c)
            for cyc_c, q_c in sorted(cyc_q.items())
            if q_c != 0
            and isinstance(cycle_to_vars[cyc_c][1], sp.Symbol)
            and cycle_to_vars[cyc_c][1] in gauge_vars
            and cyc_c not in constrained_u1_cycles
        ]
        if not valid_t:
            continue
        piv_idx = next(
            (i_t for i_t, (_, q_c) in enumerate(valid_t) if abs(q_c) == 1),
            0,
        )
        cyc_piv, q_piv = valid_t[piv_idx]
        x_piv = cycle_to_vars[cyc_piv][1]
        assert isinstance(x_piv, sp.Symbol)
        rhs = sp.Integer(1)
        for i_t, (cyc_o, q_o) in enumerate(valid_t):
            if i_t == piv_idx:
                continue
            x_o = cycle_to_vars[cyc_o][1]
            rhs *= x_o ** (-int(q_o // q_piv))
        constraint_subs[x_piv] = rhs
        if x_piv in gauge_vars:
            gauge_vars.remove(x_piv)
        constrained_u1_cycles.add(cyc_piv)

    actual_vars = list(gauge_vars)
    if any_refined:
        actual_vars.extend(flavor_vars)

    var_to_idx = {v: i for i, v in enumerate(actual_vars)}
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
        if x_decouple:
            raw = raw.subs(x_decouple, 1)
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

    poly_min_free_gb = float(max_mem_gb)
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
        while True:
            e_key = (min(curr_u, curr_v), max(curr_u, curr_v))
            visited_edges.add(e_key)
            curr_u, curr_v = perm_map[curr_u], perm_map[curr_v]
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

        x_u_s = x_u**d_u
        x_v_s = x_v**d_v

        fam_u = _get_cartan_fam(alg_u, epsilon_u)
        fam_v = _get_cartan_fam(alg_v, epsilon_v)

        rk_u = dim_u - 1 if alg_u in ("U", "SU") else rank_u
        rk_v = dim_v - 1 if alg_v in ("U", "SU") else rank_v

        raw_weight = data_edge.get("weight", 1)
        from mqtools.physics import (
            _unpack_edge_channels,
            _unpack_self_loop_channels,
        )

        edge_expr = sp.Integer(0)

        if u == v:
            for mult_s, q_s, rep_s, tr_s in _unpack_self_loop_channels(
                raw_weight, alg_u
            ):
                if mult_s <= 0:
                    continue
                q_eff = abs(q_s)
                if alg_u == "U" and dim_u == 1 and rep_s == "symmetric":
                    q_eff = 2
                if rep_s == "determinant":
                    if alg_u in ("U", "SU"):
                        q_det = q_eff if q_eff > 0 else 1
                        edge_expr += mult_s * (
                            x_u_s ** (-q_det * dim_u) + x_u_s ** (q_det * dim_u)
                        )
                    elif alg_u == "SO":
                        edge_expr += (
                            mult_s
                            * 2
                            * _scale_char(
                                _W_ORTHO_SIGN if is_om_u else sp.Integer(1),
                                na_u,
                                d_u,
                            )
                        )
                elif q_eff > 1 or rep_s in ("fundamental", "antifundamental"):
                    q_f = q_eff if q_eff > 0 else 1
                    c_u1 = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "fundamental",
                        slansky,
                        is_om_u,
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
                    )
                    term1 = (x_u_s ** (-q_f)) * _scale_char(c_u1, na_u, d_u)
                    term2 = (x_u_s**q_f) * _scale_char(c_u2, na_u, d_u)
                    edge_expr += mult_s * (term1 + term2)
                elif alg_u in ("U", "SU") and rep_s == "antisymmetric":
                    if dim_u == 2:
                        edge_expr += mult_s * (x_u_s ** (-2) + x_u_s**2)
                    elif dim_u >= 3:
                        dyn_a = [0, 1] + [0] * (rk_u - 2)
                        dyn_ac = [0] * (rk_u - 2) + [1, 0]
                        if slansky:
                            from mqtools.liealgebras import (
                                dynkin_bourbaki_to_slansky,
                            )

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
                        term1 = (x_u_s ** (-2)) * _scale_char(c_a, na_u, d_u)
                        term2 = (x_u_s**2) * _scale_char(c_ac, na_u, d_u)
                        edge_expr += mult_s * (term1 + term2)
                elif alg_u in ("U", "SU") and rep_s == "symmetric":
                    if dim_u == 1:
                        edge_expr += mult_s * (x_u_s ** (-2) + x_u_s**2)
                    else:
                        dyn_s = [2] + [0] * (rk_u - 1)
                        dyn_sc = [0] * (rk_u - 1) + [2]
                        if slansky:
                            from mqtools.liealgebras import (
                                dynkin_bourbaki_to_slansky,
                            )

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
                        term1 = (x_u_s ** (-2)) * _scale_char(c_s, na_u, d_u)
                        term2 = (x_u_s**2) * _scale_char(c_sc, na_u, d_u)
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
                elif alg_u == "USp" and rep_s == "antisymmetric":
                    asym_u = sp.Integer(0)
                    if rk_u >= 2:
                        dyn_asym = [0, 1] + [0] * (rk_u - 2)
                        if slansky:
                            from mqtools.liealgebras import (
                                dynkin_bourbaki_to_slansky,
                            )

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
        elif enh_u and dim_v == 2 and alg_v == "SU":
            mult_weight, _, _ = _unpack_edge_weight(
                raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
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
        elif enh_v and dim_u == 2 and alg_u == "SU":
            mult_weight, _, _ = _unpack_edge_weight(
                raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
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
            is_both_orthosymp = (
                alg_u in _ORTHOSYMP_SELF_DUAL_ALGS
                and alg_v in _ORTHOSYMP_SELF_DUAL_ALGS
            )
            for mult_e, q_u, q_v in _unpack_edge_channels(
                raw_weight, u, v, data_u.is_flavor, data_v.is_flavor
            ):
                if mult_e <= 0:
                    continue
                if is_both_orthosymp:
                    c_u = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "fundamental",
                        slansky,
                        is_om_u,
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
                    )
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
                    c_u1 = _node_fund_character(
                        alg_u,
                        fam_u,
                        rk_u,
                        epsilon_u,
                        na_u,
                        "fundamental",
                        slansky,
                        is_om_u,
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
                    )
                    c_v1 = _node_fund_character(
                        alg_v,
                        fam_v,
                        rk_v,
                        epsilon_v,
                        na_v,
                        rep_v1,
                        slansky,
                        is_om_v,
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
                    )
                    term1 *= _scale_char(c_u1, na_u, d_u) * _scale_char(
                        c_v1, na_v, d_v
                    )
                    term2 *= _scale_char(c_u2, na_u, d_u) * _scale_char(
                        c_v2, na_v, d_v
                    )

                    edge_expr += mult_e * (
                        term1 if flipped else (term1 + term2)
                    )

        edge_expr = prepare_expr(edge_expr)
        if edge_expr != 0:
            pe_hyper = _pe_with_ortho_sign(
                edge_expr,
                actual_vars,
                t_power=l_dir,
                num_vars=num_vars,
                order_2x=2 * order,
                max_terms=max_terms,
                poly_min_free_gb=poly_min_free_gb,
            )
            factors.append(pe_hyper)

    # 2b. Hyperedge Orbits under element
    he_lookup: dict[tuple[tuple[tuple[int, int, str], ...], str], int] = (
        defaultdict(int)
    )
    for he in quiver_hyperedges:
        m_he = int(he.get("multiplicity", 1))
        if m_he <= 0:
            continue
        legs_t = tuple(
            sorted(
                zip(
                    he.get("nodes", ()),
                    he.get("charges", (1,) * len(he.get("nodes", ()))),
                    he.get("reps", ("fundamental",) * len(he.get("nodes", ()))),
                    strict=False,
                )
            )
        )
        he_lookup[(legs_t, str(he.get("matter", "full")))] += m_he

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
            chi_pos = _node_rep_character(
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
                    x_a,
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
                    poly_min_free_gb=poly_min_free_gb,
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
                )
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
                poly_min_free_gb,
                max_terms,
            )
            pe_he.prune_tol()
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
        fam = _get_cartan_fam(alg, eps)
        rk_n = dim_n - 1 if alg in ("U", "SU") else rank

        vectors_expr = _node_adj_character(
            alg,
            fam,
            rk_n,
            eps,
            na_vars_g,
            not (
                (cyc == decouple_cycle and k_c == 1)
                or cyc in constrained_u1_cycles
            ),
            slansky,
            is_om_cyc,
        )

        vectors_expr = prepare_expr(vectors_expr)
        pe_node = PolySeries.from_scalar(
            1.0, num_vars, order=2 * order, max_terms=max_terms
        )
        pe_node.min_free_gb = poly_min_free_gb
        if vectors_expr != 0:
            pe_vector = _pe_with_ortho_sign(
                -vectors_expr,
                actual_vars,
                t_power=2 * k_c,
                num_vars=num_vars,
                order_2x=2 * order,
                max_terms=max_terms,
                poly_min_free_gb=poly_min_free_gb,
            )
            pe_node = pe_node * pe_vector

        if cyc == decouple_cycle and k_c > 1:
            f_dec = PolySeries.from_sympy(
                sp.Integer(1),
                actual_vars,
                t_power=2,
                num_vars=num_vars,
                order=2 * order,
                max_terms=max_terms,
            )
            f_dec.min_free_gb = poly_min_free_gb
            pe_dec = PolySeries._plethystic_exp(f_dec, 2 * order, num_vars)
            pe_dec.min_free_gb = poly_min_free_gb
            pe_node = pe_node * pe_dec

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
            )
            pe_node = pe_node * p_haar

        factors.append(pe_node)

    # 4. Variable Elimination (DP)
    factors = _eliminate_gauge_vars(factors, gauge_vars, var_to_idx)

    if factors:
        res = factors[0]
        for f in factors[1:]:
            res = res * f
    else:
        res = PolySeries.from_scalar(
            1.0, num_vars, 2 * order, max_terms=max_terms
        )
        res.min_free_gb = poly_min_free_gb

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
                {(): total_c} if abs(total_c) > 1e-12 else {}
            )

    res_projected = PolySeries(
        proj_coeffs_list, res.order, res.min_free_gb, res.max_terms
    )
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
    *,
    warn: bool = True,
):
    """Average the twisted Higgs branch Hilbert series over `Gamma`.

    Computes the Molien--Weyl integral over the disconnected gauge group
    `G_tilde = G |><| Gamma`:

        HS_H^Gamma(t) = (1 / |Gamma|) sum_{g in Gamma} int_{T_G^g} dmu_{G^g}(Z)
                        det_Adj(1 - t^2 Ad(Z g)) / det_R(1 - t rho(Z g))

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

    from mqtools.hilbert_series.utils.factorization import get_best_cut_vertex
    from mqtools.physics import _diagnose_higgs_branch

    um_norm = str(ungauge_mode or "standard").strip().lower()
    if um_norm not in ("standard", "fixed-charge", "fixed_charge"):
        raise ValueError(
            f"Unknown ungauge_mode={ungauge_mode!r}; expected 'standard' or "
            "'fixed-charge'."
        )

    hb_val, hb_reason = _diagnose_higgs_branch(quiver)
    if hb_val is None:
        if hb_reason is not None:
            _emit_user_warning(hb_reason, warn=warn, stacklevel=2)
        return None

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
            else (fixed_unitary[0] if fixed_unitary else cv)
        )
        _emit_user_warning(
            f"Decoupling node {decoupling_node} breaks the symmetry of the "
            f"wreathed group. Defaulting to decoupling at the pivotal node "
            f"{fallback}.",
            warn=warn,
            stacklevel=3,
        )
        eff_decouple = fallback
    elif eff_decouple is None or eff_decouple is True:
        if fixed_unitary:
            cv = get_best_cut_vertex(quiver)
            eff_decouple = cv if cv in fixed_unitary else fixed_unitary[0]

    group_list = list(group) if group else [[]]
    group_order = len(group_list)
    conj_keys = _map_conjugacy_representatives(group_list, sorted_indices)

    if verbose:
        print(
            f"Evaluating wreathed Higgs branch Hilbert series "
            f"(|Gamma|={group_order}, order={order})..."
        )

    total_series: PolySeries | None = None
    flavor_vars: list[sp.Symbol] = []
    node_fugacities: dict[int, tuple[sp.Symbol, ...]] = {}
    any_refined = False

    class_cache: dict[
        tuple[tuple[int, ...], ...],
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
        if c_key in class_cache:
            res_g, f_vars, node_fugs, is_ref = class_cache[c_key]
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
                )
            )
            class_cache[c_key] = (res_g, f_vars, node_fugs, is_ref)

        flavor_vars = f_vars
        node_fugacities = node_fugs
        any_refined = is_ref

        total_series = res_g if total_series is None else (total_series + res_g)

    assert total_series is not None
    avg_series = (1.0 / group_order) * total_series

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

    for i, p in enumerate(res_orders):
        if not p:
            continue
        unref_val = (
            p.get_constant_term()
            if not any_refined
            else sum(p.data_dict.values())
        )
        if isinstance(unref_val, (int, float, complex, sp.Number)):
            real_v = (
                complex(unref_val).real
                if isinstance(unref_val, complex)
                else float(unref_val)
            )
            if real_v < -1e-7:
                t_deg = sp.Integer(i) if double_charge else sp.Rational(i, 2)
                _emit_user_warning(
                    "Wreathed Higgs branch Hilbert series contains a negative "
                    f"unrefined coefficient ({round(real_v)}) at t^({t_deg}): "
                    "F-term syzygy over-subtraction indicates incomplete "
                    "Higgsing on a subquiver, so the Molien--Weyl integral is "
                    "not physically valid.",
                    warn=warn,
                    stacklevel=3,
                )
                return None

    k_free = int(getattr(quiver, "free_hypers", 0))
    if k_free > 0:
        res_orders = _convolve_free_hypers(
            res_orders, k_free, flavor_vars if any_refined else []
        )

    def _to_exact_scalar(val: float | complex) -> int | sp.Expr:
        """Convert a numerical constant term to an exact integer or rational.

        Args:
            val (float | complex): Numerical constant term.

        Returns:
            int | sp.Expr: Exact integer or rational SymPy scalar.
        """
        val_r = val.real if isinstance(val, complex) else float(val)
        if abs(val_r - round(val_r)) < 1e-9:
            return int(round(val_r))
        return sp.nsimplify(val_r, rational=True)

    if as_list:
        out_list = []
        for p in res_orders:
            if not p:
                out_list.append(0)
            elif not any_refined:
                out_list.append(_to_exact_scalar(p.get_constant_term()))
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
            coeff = _to_exact_scalar(p.get_constant_term())
            res_expr += coeff * (t_sym**t_pow)
        else:
            coeff = sp.expand(p.to_sympy())
            res_expr += coeff * (t_sym**t_pow)

    return SeriesResult(
        res_expr,
        grading_var=t_sym,
        fugacities=flavor_vars if any_refined else [],
        order=2 * order if double_charge else order,
        branch="wreathed_higgs",
        node_fugacities=node_fugacities,
        double_charge=double_charge,
    )
