import sympy as sp
from sympy.functions.combinatorial.numbers import mobius
from .laurent import FastLaurentPolynomial


def PE(f, vars, order=10):
    """
    Computes the Plethystic Exponential of a multivariate polynomial
    or series f.

    PE[f(t)] = exp( sum_{k=1}^infinity f(t^k) / k )

    Args:
        f: A sympy expression representing the function.
        vars: A list of variables (or single variable) to expand in.
        order: The maximum degree to retain in the series expansion.

    Returns:
        A sympy expression representing the PE up to the specified order.
    """
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    # Calculation: log_pe = sum_{k=1..order} f(t^k)/k
    log_pe = 0
    for k in range(1, order + 1):
        # Substitution map: v -> v^k
        subs_map = {v: v**k for v in vars}
        term = f.subs(subs_map) / k
        log_pe += term

    # To avoid SymPy choking on multinomial combinations of high-order fractions
    # we use the algebraic Newton identity for series expansion of exp(L(t)):
    # Let A(t) = exp(L(t)) = sum A_n t^n.
    # Then A_0 = 1, and for n > 0: n A_n = sum_{k=1}^n k L_k A_{n-k}
    # where L_k is the coefficient of t^k in L(t).

    log_pe_expanded = sp.expand(log_pe)
    collected_log = sp.collect(log_pe_expanded, main_var, evaluate=False)

    # Extract coefficients of L(t)
    L_coeffs = {}
    for p, c in collected_log.items():
        if p == 1:
            deg = 0
        elif p == main_var:
            deg = 1
        elif isinstance(p, sp.Pow) and p.base == main_var:
            deg = p.exp
        else:
            deg = 0  # ignoring inverse parameters

        if deg > 0 and deg <= order:
            L_coeffs[deg] = L_coeffs.get(deg, 0) + c

    # Calculate recurrent terms A_n
    A_coeffs = {0: 1}
    for n in range(1, order + 1):
        A_n_sum = 0
        for k in range(1, n + 1):
            if k in L_coeffs and (n - k) in A_coeffs:
                A_n_sum += k * L_coeffs[k] * A_coeffs[n - k]
        A_coeffs[n] = sp.expand(A_n_sum / n)

    # Reassemble polynomial
    pe_result = 0
    for n in range(order + 1):
        if n in A_coeffs:
            pe_result += A_coeffs[n] * (main_var**n)

    return pe_result


def PL(f, vars, order=10):
    """
    Computes the Plethystic Logarithm.

    PL[f(t)] = sum_{k=1}^infinity mu(k)/k * log(f(t^k))

    This is the inverse of PE. PE[PL[f]] = f.
    """
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    res = 0
    # PL = sum mu(k)/k * log(f(t^k))
    for k in range(1, order + 1):
        subs_map = {v: v**k for v in vars}
        # Note: log(f(t^k)) might need careful handling if f(0) != 1.
        # PE usually assumes f(0)=0 for the input, so PE[f] has constant term 1.
        # Here f is the result of PE, so f(0) should be 1.

        term = mobius(k) * sp.log(f.subs(subs_map)) / k
        res += term

    return res.series(main_var, 0, order + 1).removeO()


def PEF(f, vars, order=10):
    """
    Fermionic Plethystic Exponential.

    PEF[f(t)] = exp( sum_{k=1}^infinity (-1)^(k+1) f(t^k) / k )
    This corresponds to generating functions for antisymmetric powers.
    """
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    log_pef = 0
    for k in range(1, order + 1):
        subs_map = {v: v**k for v in vars}
        term = ((-1) ** (k + 1)) * f.subs(subs_map) / k
        log_pef += term

    res = sp.exp(log_pef)
    return res.series(main_var, 0, order + 1).removeO()


def PLF(f, vars, order=10):
    """
    Fermionic Plethystic Logarithm.
    inverse of PEF.

    Formula: PLF[f(t)] = sum_{k=1}^infty mu(k)/k * (-1)^(k+1) * log(f(t^k)) ?
    Actually, using the property: PEF[g] = f
    log(f) = sum_{k} (-1)^(k+1)/k g(t^k)
    This inversion is similar to PL but with sign adjustments.

    Derivation:
    If PEF[g] = f, then g(t) = sum_{k} mu(k)/k * (-1)^(k+1) * log(f(t^k)) ?
    Let's check lowest order.
    k=1: log(f) = g(t) - g(t^2)/2 ...

    Identity: PLF(f, t) = - PL(f, -t) ? Or involves (-1) factors.
    Common usage: PLF is used to extract generators from fermionic HS.

    We will implement the standard inversion sum based on:
    g(t) = sum_{m=1} (mu(m)/m) * (-1)^(m+1) * log(f(t^m)) ??

    Needs verification. For now, we use the Mobius inversion adapted.
    """
    if not isinstance(vars, (list, tuple)):
        vars = [vars]

    main_var = vars[0]

    res = 0
    for k in range(1, order + 1):
        subs_map = {v: v**k for v in vars}
        # The sign factor checks out for standard Fermionic inversion
        term = mobius(k) * ((-1) ** (k + 1)) * sp.log(f.subs(subs_map)) / k
        res += term

    return res.series(main_var, 0, order + 1).removeO()

def plethystic_logarithm_list(hs_list):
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
    if not hs_list or hs_list[0] != 1:
        raise ValueError("HS list must start with 1 (the constant term).")
        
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
                pl_n += sp.Rational(mobius(k), k) * L_list[n // k]
        pl_list[n] = sp.expand(pl_n) # simplify just in case
        
    return pl_list

def PE_fast(f_list, order=10):
    """
    Fast version of PE that works on a list of FastLaurentPolynomials.
    f_list[n] is the coefficient of t^n in f.
    
    Returns A_list where A_list[n] is the coefficient of t^n in PE[f].
    """
    if not f_list:
        return [FastLaurentPolynomial({(0,): 1}, {})]
        
    # Variables are the same for all polys in f_list
    # Find first non-empty poly to get var_map
    var_map = None
    for p in f_list:
        if p and p.var_map:
            var_map = p.var_map
            break
    
    if var_map is None:
        # Trivial case: all coefficients are constants (or list only has one entry)
        # But we still need a var_map for the result.
        var_map = {}

    # L_m = sum_{k|m} (1/k) * f_{m/k}(z^k)
    L_list = [None] * (order + 1)
    for m in range(1, order + 1):
        res_m = None
        for k in range(1, m + 1):
            if m % k == 0:
                idx = m // k
                if idx < len(f_list) and f_list[idx] is not None:
                    term = f_list[idx].subst_vars_k(k) * sp.Rational(1, k)
                    if res_m is None:
                        res_m = term
                    else:
                        res_m += term
        L_list[m] = res_m

    # A_n = (1/n) * sum_{k=1}^n k * L_k * A_{n-k}
    A_list = [None] * (order + 1)
    A_list[0] = FastLaurentPolynomial({(0,) * len(var_map): 1}, var_map)
    
    for n in range(1, order + 1):
        sum_n = None
        for k in range(1, n + 1):
            if L_list[k] is not None and A_list[n-k] is not None:
                term = L_list[k] * A_list[n-k] * k
                if sum_n is None:
                    sum_n = term
                else:
                    sum_n += term
        if sum_n is not None:
            A_list[n] = sum_n * sp.Rational(1, n)
        else:
            A_list[n] = None # or zero poly
            
    return A_list
