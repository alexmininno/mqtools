import sympy as sp

def collect_expansion(expr, var):
    """
    Collects terms in an expanded Hilbert Series expansion with respect to a specific variable.
    Equivalent to Mathematica's Collect[expr, var].
    """
    return sp.collect(sp.expand(expr), var)

def omega_Z2_replace(expr, omega_var):
    """
    Replaces all integer powers of a Z2 symmetry fugacity (e.g. omega) with its Z2 equivalent:
    omega^n -> omega if n is odd else 1
    Equivalent to replacing omega^2 -> 1 iteratively.
    """
    return expr.replace(
        lambda e: e.is_Pow and e.base == omega_var and e.exp.is_Integer,
        lambda e: omega_var if e.exp % 2 != 0 else 1
    )
