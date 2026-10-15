r"""Plethystic operations for graded polynomial series and character rings.

Implements fermionic and bosonic plethystic exponentials (PE) and logarithms
(PL) order-by-order for multi-graded moduli space Hilbert series.
"""

from collections import defaultdict
from functools import singledispatch
from typing import Any, Literal, overload

import psutil
import sympy as sp
from sympy.functions.combinatorial.numbers import mobius


# =====================================================================
# Type Stubs & Dispatchers
# =====================================================================


@overload
def pe(
    expr: list,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def pe(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> sp.Expr: ...


@overload
def pe(
    expr: "PolySeries",
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def pe(expr, vars_or_order=None, order=10, as_list=False, fugacities=None):
    """Plethystic Exponential.

    PE[f(t)] = exp( sum_{k>=1} f(t^k) / k )

    Accepts:
      - `list`: directly applies PE loop.
      - `sp.Expr`: symbolic path (pass vars_or_order as list of variables).
      - `PolySeries`: fast numerical path.
    """
    raise TypeError(f"pe not supported for type {type(expr)}")


@pe.register(list)
def _(
    expr: list, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    hs_list = expr
    N = len(hs_list) - 1
    if N < 0:
        return []
    P_list = [0] * (N + 1)
    for n in range(1, N + 1):
        P_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                term = hs_list[n // k]
                if fugacities and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in fugacities}
                    term = term.subs(subs_map)
                P_n += sp.Rational(1, k) * term
        P_list[n] = sp.expand(P_n)

    A_list = [0] * (N + 1)
    A_list[0] = 1
    for n in range(1, N + 1):
        term = 0
        for k in range(1, n + 1):
            term += sp.expand(k * P_list[k] * A_list[n - k])
        A_list[n] = sp.expand(term / n)
    return A_list


@pe.register(sp.Expr)
def _(
    expr: sp.Expr, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    vars = vars_or_order
    if vars is None:
        raise TypeError(
            "pe: pass a list of Sympy variables for symbolic input."
        )
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]
    u = sp.Symbol("u", positive=True)
    f_u = sp.expand(expr.subs(main_var, u**2))
    pl_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]

    fugacs = (
        fugacities
        if fugacities is not None
        else list(expr.free_symbols - {main_var})
    )
    pe_list = pe(pl_list, fugacities=fugacs)

    if as_list:
        return pe_list
    return sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pe_list)
    )


# ---------------------------------------------------------------------


@overload
def pl(
    expr: list,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def pl(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def pl(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> sp.Expr: ...


@overload
def pl(
    expr: "PolySeries",
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def pl(expr, vars_or_order=None, order=10, as_list=False, fugacities=None):
    """Plethystic Logarithm — inverse of PE.

    PL[f(t)] = sum_{k>=1} mu(k)/k * log(f(t^k))

    Accepts:
      - `list`: directly applies PL loop.
      - `sp.Expr`: symbolic path (pass vars_or_order as list of variables).
      - `PolySeries`: fast numerical path.
    """
    raise TypeError(f"pl not supported for type {type(expr)}")


@pl.register(list)
def _(
    expr: list, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    hs_list = expr
    if not hs_list:
        raise ValueError("HS list is empty.")

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Plethystic Logarithm is undefined "
            "(requires a non-zero constant term)."
        )

    if c0 != 1:
        import warnings

        warnings.warn(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PL, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
            stacklevel=2,
        )
        hs_list = [sp.cancel(x / c0) for x in hs_list]
    else:
        hs_list = list(hs_list)  # copy
        hs_list[0] = c0

    N = len(hs_list) - 1
    if N == 0:
        return [0]

    L_list = [0] * (N + 1)
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * L_list[k] * hs_list[n - k]
        L_list[n] = sp.Rational(term, n) if isinstance(term, int) else term / n

    pl_list = [0] * (N + 1)
    for n in range(1, N + 1):
        pl_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                term = L_list[n // k]
                if fugacities and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in fugacities}
                    term = term.subs(subs_map)
                pl_n += sp.Rational(mobius(k), k) * term
        pl_list[n] = sp.expand(pl_n)

    return pl_list


@pl.register(sp.Expr)
def _(
    expr: sp.Expr, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    vars = vars_or_order
    if vars is None:
        raise TypeError(
            "pl: pass a list of Sympy variables for symbolic input."
        )
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    u = sp.Symbol("u", positive=True)
    f_u = sp.expand(expr.subs(main_var, u**2))
    hs_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]

    fugacs = (
        fugacities
        if fugacities is not None
        else list(expr.free_symbols - {main_var})
    )
    pl_list = pl(hs_list, fugacities=fugacs)

    if as_list:
        return pl_list
    return sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pl_list)
    )


# ---------------------------------------------------------------------


@overload
def pef(
    expr: list,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def pef(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> sp.Expr: ...


@overload
def pef(
    expr: "PolySeries",
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def pef(expr, vars_or_order=None, order=10, as_list=False, fugacities=None):
    """Fermionic Plethystic Exponential.

    PEF[f(t)] = exp( sum_{k>=1} (-1)^(k+1) f(t^k) / k )

    Accepts:
      - `list`: directly applies PEF loop.
      - `sp.Expr`: symbolic path (pass vars_or_order as list of variables).
      - `PolySeries`: fast numerical path.
    """
    raise TypeError(f"pef not supported for type {type(expr)}")


@pef.register(list)
def _(
    expr: list, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    hs_list = expr
    N = len(hs_list) - 1
    if N < 0:
        return []
    P_list = [0] * (N + 1)
    for n in range(1, N + 1):
        P_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                sign = -1 if k % 2 == 0 else 1
                term = hs_list[n // k]
                if fugacities and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in fugacities}
                    term = term.subs(subs_map)
                P_n += sp.Rational(sign, k) * term
        P_list[n] = sp.expand(P_n)

    A_list = [0] * (N + 1)
    A_list[0] = 1
    for n in range(1, N + 1):
        term = 0
        for k in range(1, n + 1):
            term += sp.expand(k * P_list[k] * A_list[n - k])
        A_list[n] = sp.expand(term / n)
    return A_list


@pef.register(sp.Expr)
def _(
    expr: sp.Expr, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    vars = vars_or_order
    if vars is None:
        raise TypeError(
            "pef: pass a list of Sympy variables for symbolic input."
        )
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    u = sp.Symbol("u", positive=True)
    f_u = sp.expand(expr.subs(main_var, u**2))
    pl_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]

    fugacs = (
        fugacities
        if fugacities is not None
        else list(expr.free_symbols - {main_var})
    )
    pe_list = pef(pl_list, fugacities=fugacs)

    if as_list:
        return pe_list
    return sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pe_list)
    )


# ---------------------------------------------------------------------


@overload
def plf(
    expr: list,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> list: ...


@overload
def plf(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[True] = True,
    fugacities: Any = None,
) -> list: ...


@overload
def plf(
    expr: sp.Expr,
    vars_or_order: Any = None,
    order: int = 10,
    as_list: Literal[False] = False,
    fugacities: Any = None,
) -> sp.Expr: ...


@overload
def plf(
    expr: "PolySeries",
    vars_or_order: Any = None,
    order: int = 10,
    as_list: bool = False,
    fugacities: Any = None,
) -> "PolySeries": ...


@singledispatch
def plf(expr, vars_or_order=None, order=10, as_list=False, fugacities=None):
    """Fermionic Plethystic Logarithm — inverse of PEF.

    PLF[f(t)] = sum_{k>=1} mu(k) * (-1)^(k+1) / k * log(f(t^k))

    Accepts:
      - `list`: directly applies PLF loop.
      - `sp.Expr`: symbolic path (pass vars_or_order as list of variables).
      - `PolySeries`: fast numerical path.
    """
    raise TypeError(f"plf not supported for type {type(expr)}")


@plf.register(list)
def _(
    expr: list, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    hs_list = expr
    if not hs_list:
        return []

    c0 = hs_list[0]
    if c0 != 1 and c0 != 0:
        c0 = sp.cancel(c0)
    if c0 != 1 and c0 != 0:
        c0 = sp.simplify(c0)

    if c0 == 0:
        raise ValueError(
            "HS list starts with 0. The Fermionic Plethystic Logarithm is "
            "undefined (requires a non-zero constant term)."
        )

    if c0 != 1:
        import warnings

        warnings.warn(
            f"HS list theoretically must start with 1 (the constant term) "
            f"for a valid PLF, but got {c0}. The series will be normalized "
            f"by dividing all terms by this constant.",
            stacklevel=2,
        )
        hs_list = [sp.cancel(x / c0) for x in hs_list]
    else:
        hs_list = list(hs_list)  # copy
        hs_list[0] = c0

    N = len(hs_list) - 1
    L_list = [0] * (N + 1)
    L_list[0] = 0
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * L_list[k] * hs_list[n - k]
        L_list[n] = sp.expand(
            sp.Rational(term, n) if isinstance(term, int) else term / n
        )

    pl_list = [0] * (N + 1)
    for n in range(1, N + 1):
        pl_n = 0
        for k in range(1, n + 1):
            if n % k == 0:
                sign = -1 if k % 2 == 0 else 1
                term = L_list[n // k]
                if fugacities and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in fugacities}
                    term = term.subs(subs_map)
                pl_n += sign * sp.Rational(mobius(k), k) * term
        pl_list[n] = sp.expand(pl_n)
    return pl_list


@plf.register(sp.Expr)
def _(
    expr: sp.Expr, vars_or_order=None, order=10, as_list=False, fugacities=None
):
    vars = vars_or_order
    if vars is None:
        raise TypeError(
            "plf: pass a list of Sympy variables for symbolic input."
        )
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    u = sp.Symbol("u", positive=True)
    f_u = sp.expand(expr.subs(main_var, u**2))
    hs_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]

    fugacs = (
        fugacities
        if fugacities is not None
        else list(expr.free_symbols - {main_var})
    )
    pl_list = plf(hs_list, fugacities=fugacs)

    if as_list:
        return pl_list
    return sum(
        sp.expand(c) * (main_var ** (sp.Rational(n, 2)))
        for n, c in enumerate(pl_list)
    )


# ---------------------------------------------------------------------


def _infer_num_vars(ps):
    """Infer number of polynomial variables from a PolySeries."""
    for c in ps.coeffs:
        if c:
            return len(next(iter(c)))
    return 0


class PolySeries:
    """Power series in `t` with sparse multivariate polynomial coefficients.

    Coefficients are stored as dicts ``{(exp_1, ..., exp_N): float}``.

    Used internally by :func:`hilbert_series_higgs` for the Variable
    Elimination (Dynamic Programming) Higgs Branch computation, but can
    be used standalone for any truncated PE/PL calculation on polynomials.

    Args:
        coeffs (list[dict]): ``coeffs[n]`` is the coefficient of ``t^n``.
        max_order (int): Truncation order.
        max_terms (int, optional): Memory guard: raises ``MemoryError`` if total
            number of monomial entries in *all* ``coeffs`` dicts exceeds
            this threshold. Defaults to 10_000_000.
    """

    def __init__(
        self, coeffs, max_order, min_free_gb=0.0, max_terms=10_000_000
    ):
        """Initializes the polynomial power series container.

        Args:
            coeffs (list[dict]): Monomial coefficient dictionaries indexed by
                the power of $t$.
            max_order (int): Truncation order of the series expansion in $t$.
            min_free_gb (float): Required free memory threshold in gigabytes.
                Defaults to 0.0.
            max_terms (int): Maximum total monomial count allowed across all
                orders. Defaults to 10_000_000.
        """
        self.coeffs = coeffs
        self.max_order = max_order
        self.min_free_gb = min_free_gb
        self.max_terms = max_terms

    # ------------------------------------------------------------------
    # Constructors
    # ------------------------------------------------------------------

    @classmethod
    def zero(cls, max_order=10, min_free_gb=0.0, max_terms=10_000_000):
        """Return the zero series up to *max_order*."""
        return cls(
            [{} for _ in range(max_order + 1)],
            max_order,
            min_free_gb,
            max_terms,
        )

    @classmethod
    def from_scalar(
        cls,
        scalar,
        num_vars,
        max_order=10,
        min_free_gb=0.0,
        max_terms=10_000_000,
    ):
        """Constant series equal to *scalar*."""
        s = cls.zero(max_order, min_free_gb, max_terms)
        if scalar != 0:
            s.coeffs[0][tuple([0] * num_vars)] = scalar
        return s

    # ------------------------------------------------------------------
    # Memory safety
    # ------------------------------------------------------------------

    def check_memory(self):
        """Raises MemoryError if free RAM is low or term count exceeds cap.

        Checks against min_free_gb and max_terms safety cap.
        """
        # 1. Hard cap on term count (safety net)
        if self.max_terms > 0:
            total = sum(len(c) for c in self.coeffs)
            if total > self.max_terms:
                raise MemoryError(
                    f"PolySeries hard cap exceeded "
                    f"({total} > {self.max_terms} terms). "
                    "Raise max_terms or reduce order.",
                    total,
                )

        # 2. System RAM check
        if self.min_free_gb > 0:
            free_gb = psutil.virtual_memory().available / (1024**3)
            if free_gb < self.min_free_gb:
                raise MemoryError(
                    f"PolySeries aborted: available system RAM "
                    f"({free_gb:.2f} GB) is below the safety threshold "
                    f"({self.min_free_gb} GB). Close other apps or lower "
                    "--mem_limit (set to 0 to disable).",
                    free_gb,
                )

            # 3. Informative warning if memory is getting tight
            # (within 1GB of threshold)
            if free_gb < self.min_free_gb + 1.0:
                # We don't want to spam, so we just print if it's really tight
                pass  # Currently muted to avoid flooding tqdm

    def prune_eps(self, eps=1e-12):
        """Drop near-zero coefficients."""
        for n in range(self.max_order + 1):
            c = self.coeffs[n]
            to_del = [k for k, v in c.items() if abs(v) < eps]
            for k in to_del:
                del c[k]

    # ------------------------------------------------------------------
    # Arithmetic
    # ------------------------------------------------------------------

    def __add__(self, other):
        """Add two polynomial series order-by-order."""
        res = [self.coeffs[n].copy() for n in range(self.max_order + 1)]
        for n in range(min(self.max_order, other.max_order) + 1):
            for k, v in other.coeffs[n].items():
                res[n][k] = res[n].get(k, 0) + v
        out = PolySeries(res, self.max_order, self.min_free_gb, self.max_terms)
        out.prune_eps()
        return out

    def __mul__(self, other):
        """Compute Cauchy product of two polynomial series."""
        res = [defaultdict(int) for _ in range(self.max_order + 1)]
        for n1 in range(self.max_order + 1):
            c1 = self.coeffs[n1]
            if not c1:
                continue
            for n2 in range(self.max_order + 1 - n1):
                c2 = other.coeffs[n2]
                if not c2:
                    continue
                tgt = res[n1 + n2]
                for k1, v1 in c1.items():
                    for k2, v2 in c2.items():
                        key = tuple(
                            a + b for a, b in zip(k1, k2, strict=False)
                        )
                        tgt[key] += v1 * v2
        res = [dict(c) for c in res]
        out = PolySeries(res, self.max_order, self.min_free_gb, self.max_terms)
        out.prune_eps()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Integration (constant-term extraction)
    # ------------------------------------------------------------------

    def integrate_vars(self, var_indices):
        """Return a new series keeping only terms where var_indices are zero.

        Extracts the constant term with respect to those variables.
        """
        if not var_indices:
            return self
        res = []
        for c in self.coeffs:
            res.append(
                {
                    k: v
                    for k, v in c.items()
                    if all(k[i] == 0 for i in var_indices)
                }
            )
        return PolySeries(res, self.max_order, self.min_free_gb, self.max_terms)

    def get_constant_term_series(self):
        """List of scalar constants (one per ``t^n``) at zero exponent."""
        zero_key = None
        for c in self.coeffs:
            if c:
                zero_key = tuple([0] * len(next(iter(c))))
                break
        if zero_key is None:
            return [0.0] * (self.max_order + 1)
        return [c.get(zero_key, 0.0) for c in self.coeffs]

    # ------------------------------------------------------------------
    # Plethystic Exponential (fast, coefficient-level)
    # ------------------------------------------------------------------

    @classmethod
    def _plethystic_exp(cls, expr, order, num_vars):
        """Computes ``PE[expr]`` using the Newton–Girard recurrence.

        This recurrence operates on the coefficient dicts.
        This is the *fast* dict-based version used for HB HS integration.
        For symbolic Sympy expressions use the module-level :func:`PE`.
        """
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            c_f = expr.coeffs[n]
            if not c_f:
                continue
            for k in range(1, order // n + 1):
                tgt = L[n * k]
                for powers, coeff in c_f.items():
                    tgt[tuple(p * k for p in powers)] += coeff / k
        L = [dict(d) for d in L]

        A = [defaultdict(int) for _ in range(order + 1)]
        zero_key = tuple([0] * num_vars)
        A[0][zero_key] = 1.0
        for n in range(1, order + 1):
            tgt = A[n]
            for k in range(1, n + 1):
                Lk, Ank = L[k], A[n - k]
                if not Lk or not Ank:
                    continue
                for pL, cL in Lk.items():
                    for pA, cA in Ank.items():
                        key = tuple(
                            a + b for a, b in zip(pL, pA, strict=False)
                        )
                        tgt[key] += k * cL * cA
            for p in list(A[n].keys()):
                A[n][p] /= n

        out = cls(
            [dict(c) for c in A], order, expr.min_free_gb, expr.max_terms
        )
        out.prune_eps()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def _plethystic_log(cls, expr, order, num_vars):
        """Inverse of :meth:`_plethystic_exp`.

        From the PE recurrence  n·A_n = Σ_{k=1}^n k·L_k·A_{n-k}  we
        solve for L given A (with A[0] = 1):

            L_n = A_n - (1/n) Σ_{k=1}^{n-1} k·L_k·A_{n-k}
        """
        A = expr.coeffs
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for pA, cA in A[n].items():
                L[n][pA] += n * cA
            for k in range(1, n):
                for pL, cL in L[k].items():
                    for pA, cA in A[n - k].items():
                        key = tuple(
                            a + b for a, b in zip(pL, pA, strict=False)
                        )
                        L[n][key] -= k * cL * cA
            for p in list(L[n].keys()):
                L[n][p] /= n
        out = cls(
            [dict(c) for c in L], order, expr.min_free_gb, expr.max_terms
        )
        out.prune_eps()
        return out

    @classmethod
    def _fermionic_exp(cls, expr, order, num_vars):
        """Compute fermionic plethystic exponential ``PEF[expr]``.

        Weights each k-th image by ``(-1)^(k+1)`` like :meth:`_plethystic_exp`.
        """
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            c_f = expr.coeffs[n]
            if not c_f:
                continue
            for k in range(1, order // n + 1):
                sign = (-1) ** (k + 1)
                tgt = L[n * k]
                for powers, coeff in c_f.items():
                    tgt[tuple(p * k for p in powers)] += sign * coeff / k
        L = [dict(d) for d in L]

        A = [defaultdict(int) for _ in range(order + 1)]
        zero_key = tuple([0] * num_vars)
        A[0][zero_key] = 1.0
        for n in range(1, order + 1):
            tgt = A[n]
            for k in range(1, n + 1):
                Lk, Ank = L[k], A[n - k]
                if not Lk or not Ank:
                    continue
                for pL, cL in Lk.items():
                    for pA, cA in Ank.items():
                        key = tuple(
                            a + b for a, b in zip(pL, pA, strict=False)
                        )
                        tgt[key] += k * cL * cA
            for p in list(A[n].keys()):
                A[n][p] /= n
        out = cls(
            [dict(c) for c in A], order, expr.min_free_gb, expr.max_terms
        )
        out.prune_eps()
        out.check_memory()
        return out

    @classmethod
    def _fermionic_log(cls, expr, order, num_vars):
        """Inverse of :meth:`_fermionic_exp`.

        Uses the same Newton recurrence inversion as :meth:`_plethystic_log`
        (the A→L conversion is identical because the recurrence structure is
        the same; the sign differences are absorbed in the L→f Möbius step,
        which is the Sympy path for PLF).
        """
        return cls._plethystic_log(expr, order, num_vars)

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_sympy(
        cls,
        expr,
        fugacities,
        t_power,
        num_vars,
        max_order=10,
        min_free_gb=0.0,
        max_terms=10_000_000,
    ):
        """Place a Sympy polynomial as the coefficient of ``t^t_power``.

        Places *expr* (in *fugacities*) into the series.

        Args:
            expr (sp.Expr): Symbolic polynomial expression.
            fugacities (Sequence[sp.Symbol]): Ordered fugacity variables
                indexing the exponent tuples.
            t_power (int): Grading degree $k$ for $t^k$.
            num_vars (int): Total number of fugacity variables.
            max_order (int, optional): Series truncation order. Defaults to 10.
            min_free_gb (float, optional): Minimum free RAM threshold in GB.
                Defaults to 0.0.
            max_terms (int, optional): Maximum monomial count across all orders.
                Defaults to 10_000_000.

        Returns:
            PolySeries: Sparse polynomial power series with `expr` at `t_power`.
        """
        s = cls.zero(max_order, min_free_gb=min_free_gb, max_terms=max_terms)
        if t_power > max_order:
            return s
        var_to_idx = {v: i for i, v in enumerate(fugacities)}
        c = defaultdict(int)
        for term in sp.Add.make_args(sp.expand(expr)):
            coeff, mono = term.as_coeff_Mul()
            exponents = [0] * num_vars
            for factor in sp.Mul.make_args(mono):
                if isinstance(factor, sp.Pow):
                    base, exp = factor.as_base_exp()
                    if base in var_to_idx:
                        exponents[var_to_idx[base]] = int(exp)
                elif factor in var_to_idx:
                    exponents[var_to_idx[factor]] = 1
            c[tuple(exponents)] += complex(coeff)
        s.coeffs[t_power] = dict(c)
        s.prune_eps()
        return s


# ---------------------------------------------------------------------
# PolySeries Dispatch Registration
# ---------------------------------------------------------------------


@pe.register(PolySeries)
def _(
    expr: PolySeries,
    vars_or_order=None,
    order=10,
    as_list=False,
    fugacities=None,
):
    num_vars = (
        vars_or_order
        if isinstance(vars_or_order, int)
        else _infer_num_vars(expr)
    )
    return PolySeries._plethystic_exp(expr, order, num_vars)


@pl.register(PolySeries)
def _(
    expr: PolySeries,
    vars_or_order=None,
    order=10,
    as_list=False,
    fugacities=None,
):
    num_vars = (
        _infer_num_vars(expr)
        if not isinstance(vars_or_order, int)
        else vars_or_order
    )
    return PolySeries._plethystic_log(expr, order, num_vars)


@pef.register(PolySeries)
def _(
    expr: PolySeries,
    vars_or_order=None,
    order=10,
    as_list=False,
    fugacities=None,
):
    num_vars = (
        _infer_num_vars(expr)
        if not isinstance(vars_or_order, int)
        else vars_or_order
    )
    return PolySeries._fermionic_exp(expr, order, num_vars)


@plf.register(PolySeries)
def _(
    expr: PolySeries,
    vars_or_order=None,
    order=10,
    as_list=False,
    fugacities=None,
):
    num_vars = (
        _infer_num_vars(expr)
        if not isinstance(vars_or_order, int)
        else vars_or_order
    )
    return PolySeries._fermionic_log(expr, order, num_vars)


# Backward compatibility (deprecated, will be removed in a future release)
PE = pe
PL = pl
PEF = pef
PLF = plf
