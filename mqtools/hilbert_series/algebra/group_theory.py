import sympy as sp
from .lieart import RootSpace, StarProduct


def haar_measure(group_type: str, rank: int, vars_prefix: str = "z"):
    """
    Returns the Haar measure and the variables for the specified group.
    Implementation matches LieART positive roots mapping.

    Args:
        group_type: "U", "SU", "Sp", "SO" (case insensitive).
        rank: Rank of the group (N).
        vars_prefix: Prefix for the fugacities (default 'z').

    Returns:
        (measure_expr, variables_list)
    """
    group_type = group_type.upper()

    # Create variables z_1 ... z_N
    vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]

    if group_type == "U" or group_type == "SU":
        # U(N) is conceptually SU(N) x U(1) for our purposes.
        # Haar measure of U(N) is the same as SU(N) because Haar(U(1)) = 1.
        # However, SU(N) corresponds to Lie Algebra A_{N-1}. We need rank-1 variables for the SU(N) part
        # and one extra variable for U(1).
        if group_type == "U":
            su_rank = rank - 1
        else:
            su_rank = rank

        if su_rank == 0:
            # U(1) case
            return 1, vars_list

        rs = RootSpace(f"A{su_rank}")
        pos_roots = rs.get_positive_roots_dynkin()

        # We need su_rank variables for the Haar measure
        su_vars = vars_list[:su_rank]

        # fugroots = StarProduct[roots, fug]
        fugroots = StarProduct(pos_roots, su_vars)

        # result = Product[1 - fugroots[[i]]]
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr

        return measure, vars_list

    raise NotImplementedError(
        f"Haar measure for {group_type} not yet supported in this way."
    )


def complex_integration(integrand_series, vars_list):
    """
    Performs the Molien integration for the Hilbert Series over the given variables.
    This effectively picks out the constant term (coefficient of x^0)
    in the LAURENT series for each variable by evaluating coeff(v, 0).

    Args:
        integrand_series: A sympy expression that represents the expanded series in `t`.
        vars_list: List of sympy symbols to integrate out.
    """
    # Assuming integrand_series is an expansion in `t`
    # We want to keep the term-by-term dependency on `t`.
    # A robust way is to isolate the constant term in z variables.

    t = sp.Symbol("t")

    print("DEBUG: [complex_integration] Starting integration.")
    # Extract the coefficients of t directly
    try:
        # Assuming integrand_series is already a series in t with .removeO() called.
        # It's a polynomial in t with rational functions as coefficients.
        t_poly = sp.Poly(integrand_series, t)
        coeffs = t_poly.coeffs()
        monoms = t_poly.monoms()
    except sp.PolynomialError:
        print(
            "DEBUG: [complex_integration] Polynomial creation failed, resorting to collect."
        )
        collected = sp.collect(integrand_series, t, evaluate=False)
        coeffs = []
        monoms = []
        for k_expr, coeff_expr in collected.items():
            if k_expr == 1:
                k_power = 0
            elif k_expr == t:
                k_power = 1
            elif isinstance(k_expr, sp.Pow) and k_expr.base == t:
                k_power = k_expr.exp
            else:
                continue
            coeffs.append(coeff_expr)
            monoms.append((k_power,))

    integrated_result = 0

    print(
        f"DEBUG: [complex_integration] Extracting constant term for {len(coeffs)} t-orders."
    )
    # For each order in t
    for idx, coeff_expr in enumerate(coeffs):
        k = monoms[idx][0]
        term_const = coeff_expr

        # Now extract constant term relative to all integration vars
        for var in vars_list:
            # We need the z^0 coefficient of term_const exactly.
            term_const = sp.expand(term_const).coeff(var, 0)

        integrated_result += term_const * (t**k)

    print("DEBUG: [complex_integration] Finished integration.")
    return integrated_result
