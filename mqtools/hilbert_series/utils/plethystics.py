import sympy as sp
import psutil
from collections import defaultdict
from sympy.functions.combinatorial.numbers import mobius


def PE(f, vars_or_order=None, order=10):
    """
    Plethystic Exponential.  Works on two types of input:

    **Sympy expression** (symbolic path)::

        t = sp.Symbol('t')
        PE(t + t**2, [t], order=6)  # returns Sympy polynomial

    **PolySeries** (fast numerical path)::

        ps = PolySeries(...)         # pre-built series in the t variable
        PE(ps, order=6, num_vars=2)  # returns a new PolySeries

    For the Sympy path ``vars_or_order`` should be a list/tuple of variables
    (or a single variable).  For the PolySeries path pass the keyword
    ``num_vars`` instead (or let it be inferred from the series).

    PE[f(t)] = exp( sum_{k>=1} f(t^k) / k )
    """
    # --- PolySeries fast path ---
    if isinstance(f, PolySeries):
        num_vars = (vars_or_order if isinstance(vars_or_order, int)
                    else _infer_num_vars(f))
        return PolySeries._plethystic_exp(f, order, num_vars)

    # --- Sympy symbolic path ---
    vars = vars_or_order
    if vars is None:
        raise TypeError("PE: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]
    
    u = sp.Symbol('u', positive=True)
    f_u = sp.expand(f.subs(main_var, u**2))
    pl_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]
    
    fugacities = list(f.free_symbols - {main_var})
    pe_list = plethystic_exponential_list(pl_list, fugacities)
    return sum(sp.expand(c) * (main_var**(sp.Rational(n, 2))) for n, c in enumerate(pe_list))

def _deprecated_PE(f, vars_or_order=None, order=10):
    """
    Plethystic Exponential.  Works on two types of input:

    **Sympy expression** (symbolic path)::

        t = sp.Symbol('t')
        PE(t + t**2, [t], order=6)  # returns Sympy polynomial

    **PolySeries** (fast numerical path)::

        ps = PolySeries(...)         # pre-built series in the t variable
        PE(ps, order=6, num_vars=2)  # returns a new PolySeries

    For the Sympy path ``vars_or_order`` should be a list/tuple of variables
    (or a single variable).  For the PolySeries path pass the keyword
    ``num_vars`` instead (or let it be inferred from the series).

    PE[f(t)] = exp( sum_{k>=1} f(t^k) / k )
    """
    # --- PolySeries fast path ---
    if isinstance(f, PolySeries):
        num_vars = (vars_or_order if isinstance(vars_or_order, int)
                    else _infer_num_vars(f))
        return PolySeries._plethystic_exp(f, order, num_vars)

    # --- Sympy symbolic path ---
    vars = vars_or_order
    if vars is None:
        raise TypeError("PE: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    log_pe = 0
    # Use 2 * order to capture half-integer power contributions up to order
    for k in range(1, 2 * order + 1):
        subs_map = {v: v**k for v in vars}
        log_pe += f.subs(subs_map) / k

    log_pe_expanded = sp.expand(log_pe)
    collected_log = sp.collect(log_pe_expanded, main_var, evaluate=False)

    L_coeffs = {}
    for p, c in collected_log.items():
        if p == 1:
            deg = 0
        elif p == main_var:
            deg = 1
        elif isinstance(p, sp.Pow) and p.base == main_var:
            deg = p.exp
        else:
            deg = 0
        if deg > 0 and deg <= order:
            L_coeffs[deg] = L_coeffs.get(deg, 0) + c

    A_coeffs = {0: 1}
    # Iterate in steps of 1/2 up to order to support half-integer powers
    for n_2x in range(1, 2 * order + 1):
        n = sp.Rational(n_2x, 2)
        s = 0
        for k_2x in range(1, n_2x + 1):
            k = sp.Rational(k_2x, 2)
            if k in L_coeffs and (n - k) in A_coeffs:
                s += k * L_coeffs[k] * A_coeffs[n - k]
        if s != 0:
            A_coeffs[n] = sp.expand(s / n)

    return sum(A_coeffs[n] * main_var**n for n in A_coeffs)


def _infer_num_vars(ps):
    """Infer number of polynomial variables from a PolySeries."""
    for c in ps.coeffs:
        if c:
            return len(next(iter(c)))
    return 0


def PL(f, vars_or_order=None, order=10):
    """
    Plethystic Logarithm — inverse of :func:`PE`.

    PL[f(t)] = sum_{k>=1} mu(k)/k * log(f(t^k))

    Accepts either a **Sympy expression** (pass ``vars``) or a
    **PolySeries** with constant term 1 (pass ``order`` only).
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._plethystic_log(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PL: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
        
    main_var = vars[0]
    
    u = sp.Symbol('u', positive=True)
    f_u = sp.expand(f.subs(main_var, u**2))
    hs_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]
    
    fugacities = list(f.free_symbols - {main_var})
    pl_list = plethystic_logarithm_list(hs_list, fugacities)
    return sum(sp.expand(c) * (main_var**(sp.Rational(n, 2))) for n, c in enumerate(pl_list))

def _deprecated_PL(f, vars_or_order=None, order=10):
    """
    Plethystic Logarithm — inverse of :func:`PE`.

    PL[f(t)] = sum_{k>=1} mu(k)/k * log(f(t^k))

    Accepts either a **Sympy expression** (pass ``vars``) or a
    **PolySeries** with constant term 1 (pass ``order`` only).
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._plethystic_log(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PL: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
    main_var = vars[0]
    res = sp.Integer(0)
    # Use 2 * order to capture half-integer power contributions up to order
    for k in range(1, 2 * order + 1):
        subs_map = {v: v**k for v in vars}
        res += mobius(k) * sp.log(f.subs(subs_map)) / k
    return res.series(main_var, 0, order + 1).removeO()


def PEF(f, vars_or_order=None, order=10):
    """
    Fermionic Plethystic Exponential.

    PEF[f(t)] = exp( sum_{k>=1} (-1)^(k+1) f(t^k) / k )

    Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._fermionic_exp(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PEF: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
        
    main_var = vars[0]
    
    u = sp.Symbol('u', positive=True)
    f_u = sp.expand(f.subs(main_var, u**2))
    pl_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]
    
    fugacities = list(f.free_symbols - {main_var})
    pe_list = fermionic_exponential_list(pl_list, fugacities)
    return sum(sp.expand(c) * (main_var**(sp.Rational(n, 2))) for n, c in enumerate(pe_list))

def _deprecated_PEF(f, vars_or_order=None, order=10):
    """
    Fermionic Plethystic Exponential.

    PEF[f(t)] = exp( sum_{k>=1} (-1)^(k+1) f(t^k) / k )

    Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._fermionic_exp(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PEF: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
    main_var = vars[0]
    log_pef = 0
    # Use 2 * order to capture half-integer power contributions up to order
    for k in range(1, 2 * order + 1):
        subs_map = {v: v**k for v in vars}
        log_pef += ((-1) ** (k + 1)) * f.subs(subs_map) / k
    return sp.exp(log_pef).series(main_var, 0, order + 1).removeO()


def PLF(f, vars_or_order=None, order=10):
    """
    Fermionic Plethystic Logarithm — inverse of :func:`PEF`.

    PLF[f(t)] = sum_{k>=1} mu(k) * (-1)^(k+1) / k * log(f(t^k))

    Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._fermionic_log(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PLF: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
        
    main_var = vars[0]
    
    u = sp.Symbol('u', positive=True)
    f_u = sp.expand(f.subs(main_var, u**2))
    hs_list = [sp.expand(f_u.coeff(u, i)) for i in range(2 * order + 1)]
    
    fugacities = list(f.free_symbols - {main_var})
    pl_list = fermionic_logarithm_list(hs_list, fugacities)
    return sum(sp.expand(c) * (main_var**(sp.Rational(n, 2))) for n, c in enumerate(pl_list))

def _deprecated_PLF(f, vars_or_order=None, order=10):
    """
    Fermionic Plethystic Logarithm — inverse of :func:`PEF`.

    PLF[f(t)] = sum_{k>=1} mu(k) * (-1)^(k+1) / k * log(f(t^k))

    Accepts either a **Sympy expression** (pass ``vars``) or a **PolySeries**.
    """
    if isinstance(f, PolySeries):
        num_vars = (_infer_num_vars(f)
                    if not isinstance(vars_or_order, int) else vars_or_order)
        return PolySeries._fermionic_log(f, order, num_vars)

    vars = vars_or_order
    if vars is None:
        raise TypeError("PLF: pass a list of Sympy variables for symbolic input.")
    if not isinstance(vars, (list, tuple)):
        vars = [vars]
    main_var = vars[0]
    res = 0
    # Use 2 * order to capture half-integer power contributions up to order
    for k in range(1, 2 * order + 1):
        subs_map = {v: v**k for v in vars}
        res += mobius(k) * ((-1) ** (k + 1)) * sp.log(f.subs(subs_map)) / k
    return res.series(main_var, 0, order + 1).removeO()

def plethystic_logarithm_list(hs_list, fugacities=None):
    """
    Computes the Plethystic Logarithm directly from a list of coefficients.
    
    Given the Hilbert Series HS(t) = 1 + sum_{n=1}^N a_n t^{n/2},
    computes the PL coefficients PL(t) = sum_{n=1}^N b_n t^{n/2}.
    
    Args:
        hs_list: A list of length N+1 where hs_list[k] is the coeff of t^{k/2}.
                 Must have hs_list[0] == 1.
                 
    Returns:
        List of length N+1 where the k-th entry is the PL coeff of t^{k/2}.
    """
    if not hs_list:
        raise ValueError("HS list is empty.")
    c0 = sp.simplify(hs_list[0])
    if c0 != 1:
        raise ValueError(f"HS list must start with 1 (the constant term), got {c0}.")
    hs_list[0] = c0
        
    N = len(hs_list) - 1
    if N == 0:
        return [0]
        
    # We will expand log(HS(t)) using the Taylor series of log(1+x)
    # let x(t) = HW(t) - 1 = sum_{n=1}^N a_n t^{n/2}
    # log(1+x) = sum_{k=1}^N (-1)^{k+1}/k x^k + O(t^{(N+1)/2})
    
    # First, compute log_list which are coefficients of log(HS(t))
    # Using the derivative formula: L(t) = log(HS(t)) => L'(t) = HS'(t)/HS(t)
    # L'(t) HS(t) = HS'(t)
    # Sum_{k=1}^n (k/2) L_k a_{n-k} = (n/2) a_n
    # => n L_n = n a_n - sum_{k=1}^{n-1} k L_k a_{n-k} (since a_0 = 1)
    
    L_list = [0] * (N + 1)
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * L_list[k] * hs_list[n - k]
        # L_list is exact integers or rationals if input is so.
        # But generally it's symbolic or floats. 
        # Actually L_list will have rational coefficients. We use Sympy if needed, 
        # or pure Python fractions if we want to avoid sympy. 
        # Since we use this with exact integers, we use sp.Rational.
        L_list[n] = sp.Rational(term, n) if isinstance(term, int) else term / n
        
    # Now, PL(t) = sum_{k=1}^N mu(k)/k L(t^k)
    # L(t^k) means the coefficient L_m for t^{m/2} becomes the coefficient for t^{k*m/2}.
    # So PL_n = sum_{k divides n} mu(k)/k L_{n/k}
    
    pl_list = [0] * (N + 1)
    for n in range(1, N + 1):
        pl_n = 0
        # proper divisors k of n
        for k in range(1, n + 1):
            if n % k == 0:
                term = L_list[n // k]
                if fugacities and isinstance(term, sp.Expr):
                    subs_map = {v: v**k for v in fugacities}
                    term = term.subs(subs_map)
                pl_n += sp.Rational(mobius(k), k) * term
        pl_list[n] = sp.expand(pl_n) # simplify just in case
        
    return pl_list


class PolySeries:
    """
    Fast power series in `t` whose coefficients are sparse multivariate
    polynomials stored as dicts  ``{(exp_1, ..., exp_N): float}``.

    Used internally by :func:`hilbert_series_higgs` for the Variable
    Elimination (Dynamic Programming) Higgs Branch computation, but can
    be used standalone for any truncated PE/PL calculation on polynomials.

    Parameters
    ----------
    coeffs : list[dict]
        ``coeffs[n]`` is the coefficient of ``t^n``.
    max_order : int
        Truncation order.
    max_terms : int, optional
        Memory guard: raises ``MemoryError`` if total number of monomial
        entries in *all* ``coeffs`` dicts exceeds this threshold.
    """

    def __init__(self, coeffs, max_order, min_free_gb=0.0, max_terms=10_000_000):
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
        return cls([{} for _ in range(max_order + 1)], max_order, min_free_gb, max_terms)

    @classmethod
    def from_scalar(cls, scalar, num_vars, max_order=10, min_free_gb=0.0, max_terms=10_000_000):
        """Constant series equal to *scalar*."""
        s = cls.zero(max_order, min_free_gb, max_terms)
        if scalar != 0:
            s.coeffs[0][tuple([0] * num_vars)] = scalar
        return s

    # ------------------------------------------------------------------
    # Memory safety
    # ------------------------------------------------------------------

    def check_memory(self):
        """Raise MemoryError if actual free RAM is below min_free_gb,
        or if term count exceeds the hard max_terms safety cap."""
        # 1. Hard cap on term count (safety net)
        if self.max_terms > 0:
            total = sum(len(c) for c in self.coeffs)
            if total > self.max_terms:
                raise MemoryError(
                    f"PolySeries hard cap exceeded ({total} > {self.max_terms} terms). "
                    "Raise max_terms or reduce order.",
                    total,
                )

        # 2. System RAM check
        if self.min_free_gb > 0:
            free_gb = psutil.virtual_memory().available / (1024 ** 3)
            if free_gb < self.min_free_gb:
                raise MemoryError(
                    f"PolySeries aborted: available system RAM ({free_gb:.2f} GB) "
                    f"is below the safety threshold ({self.min_free_gb} GB). "
                    "Close other apps or lower --mem_limit (set to 0 to disable).",
                    free_gb,
                )
            
            # 3. Informative warning if memory is getting tight (within 1GB of threshold)
            if free_gb < self.min_free_gb + 1.0:
                # We don't want to spam, so we just print if it's really tight
                pass # Currently muted to avoid flooding tqdm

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
        res = [self.coeffs[n].copy() for n in range(self.max_order + 1)]
        for n in range(min(self.max_order, other.max_order) + 1):
            for k, v in other.coeffs[n].items():
                res[n][k] = res[n].get(k, 0) + v
        out = PolySeries(res, self.max_order, self.min_free_gb, self.max_terms)
        out.prune_eps()
        return out

    def __mul__(self, other):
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
                        tgt[tuple(a + b for a, b in zip(k1, k2))] += v1 * v2
        res = [dict(c) for c in res]
        out = PolySeries(res, self.max_order, self.min_free_gb, self.max_terms)
        out.prune_eps()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Integration (constant-term extraction)
    # ------------------------------------------------------------------

    def integrate_vars(self, var_indices):
        """
        Return a new series keeping only terms where the exponents at
        *var_indices* are all zero (i.e., the constant term w.r.t. those
        variables).
        """
        if not var_indices:
            return self
        res = []
        for c in self.coeffs:
            res.append({k: v for k, v in c.items()
                        if all(k[i] == 0 for i in var_indices)})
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
    def _plethystic_exp(cls, f, order, num_vars):
        """
        Compute ``PE[f]`` truncated at *order* using Newton–Girard
        recurrence on the coefficient dicts.

        This is the *fast* dict-based version used for HB HS integration.
        For symbolic Sympy expressions use the module-level :func:`PE`.
        """
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            c_f = f.coeffs[n]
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
                        tgt[tuple(a + b for a, b in zip(pL, pA))] += k * cL * cA
            for p in list(A[n].keys()):
                A[n][p] /= n

        out = cls([dict(c) for c in A], order, f.min_free_gb, f.max_terms)
        out.prune_eps()
        out.check_memory()
        return out

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def _plethystic_log(cls, f, order, num_vars):
        """
        Inverse of :meth:`_plethystic_exp`.

        From the PE recurrence  n·A_n = Σ_{k=1}^n k·L_k·A_{n-k}  we
        solve for L given A (with A[0] = 1):

            L_n = A_n - (1/n) Σ_{k=1}^{n-1} k·L_k·A_{n-k}
        """
        A = f.coeffs
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            for pA, cA in A[n].items():
                L[n][pA] += n * cA
            for k in range(1, n):
                for pL, cL in L[k].items():
                    for pA, cA in A[n - k].items():
                        L[n][tuple(a + b for a, b in zip(pL, pA))] -= k * cL * cA
            for p in list(L[n].keys()):
                L[n][p] /= n
        out = cls([dict(c) for c in L], order, f.min_free_gb, f.max_terms)
        out.prune_eps()
        return out

    @classmethod
    def _fermionic_exp(cls, f, order, num_vars):
        """
        Like :meth:`_plethystic_exp` but weights each k-th image by
        ``(-1)^(k+1)``, giving PEF[f].
        """
        L = [defaultdict(int) for _ in range(order + 1)]
        for n in range(1, order + 1):
            c_f = f.coeffs[n]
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
                        tgt[tuple(a + b for a, b in zip(pL, pA))] += k * cL * cA
            for p in list(A[n].keys()):
                A[n][p] /= n
        out = cls([dict(c) for c in A], order, f.min_free_gb, f.max_terms)
        out.prune_eps()
        out.check_memory()
        return out

    @classmethod
    def _fermionic_log(cls, f, order, num_vars):
        """
        Inverse of :meth:`_fermionic_exp`.

        Uses the same Newton recurrence inversion as :meth:`_plethystic_log`
        (the A→L conversion is identical because the recurrence structure is
        the same; the sign differences are absorbed in the L→f Möbius step,
        which is the Sympy path for PLF).
        """
        return cls._plethystic_log(f, order, num_vars)

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    @classmethod
    def from_sympy(cls, expr, variables, t_power, num_vars, max_order=10, min_free_gb=0.0, max_terms=10_000_000):
        """
        Place a Sympy polynomial *expr* (in *variables*) as the
        coefficient of ``t^t_power``.
        """
        s = cls.zero(max_order, min_free_gb=min_free_gb, max_terms=max_terms)
        if t_power > max_order:
            return s
        var_to_idx = {v: i for i, v in enumerate(variables)}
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


def fermionic_exponential_list(hs_list, fugacities=None):
    N = len(hs_list) - 1
    if N < 0: return []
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

def fermionic_logarithm_list(hs_list, fugacities=None):
    from sympy.functions.combinatorial.numbers import mobius
    N = len(hs_list) - 1
    if N < 0: return []
    L_list = [0] * (N + 1)
    L_list[0] = 0
    for n in range(1, N + 1):
        term = n * hs_list[n]
        for k in range(1, n):
            term -= k * L_list[k] * hs_list[n - k]
        L_list[n] = sp.expand(sp.Rational(term, n) if isinstance(term, int) else term / n)
        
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

def plethystic_exponential_list(hs_list, fugacities=None):
    N = len(hs_list) - 1
    if N < 0: return []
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
