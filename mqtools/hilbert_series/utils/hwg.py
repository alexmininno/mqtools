import sympy as sp

def _flatten_tuple(t):
    """
    Recursively flattens a nested tuple or list into a single flat tuple.
    """
    if not isinstance(t, (tuple, list)):
        return (t,)
    res = []
    for item in t:
        if isinstance(item, (tuple, list)):
            res.extend(_flatten_tuple(item))
        else:
            res.append(item)
    return tuple(res)

def highest_weight_generating_function(decomp_series, hw_vars, grading_var=None):
    """
    Constructs the Highest Weight Generating (HWG) function polynomial from a decomposed graded series.
    
    Given a series order-by-order (a list of dictionaries mapping representations to multiplicities),
    this constructs a polynomial where the powers of `hw_vars` correspond to the Dynkin labels 
    of the representations.
    
    Args:
        decomp_series: A list of dictionaries (or a single dictionary) mapping tuple weights to integer multiplicities.
        hw_vars (list): The list of highest weight fugacities (e.g., mu_1, mu_2, ...).
        grading_var (sympy.Symbol, optional): The grading variable. Defaults to 't'.
        
    Returns:
        sympy.Expr: The HWG polynomial.
    """
    if grading_var is None:
        grading_var = sp.Symbol('t')
        
    if isinstance(decomp_series, dict):
        decomp_series = [decomp_series]
        
    hwg_poly = sp.Integer(0)
    
    for k, order_dict in enumerate(decomp_series):
        if not isinstance(order_dict, dict):
            # Constant scalar, e.g. 1 at order 0
            if order_dict != 0:
                hwg_poly += sp.expand(order_dict * (grading_var ** k))
            continue
            
        for weight, mult in order_dict.items():
            if mult == 0:
                continue
                
            flat_weight = _flatten_tuple(weight)
            
            if len(flat_weight) != len(hw_vars):
                raise ValueError(
                    f"Length of flattened weight {flat_weight} ({len(flat_weight)}) "
                    f"does not match number of highest weight variables ({len(hw_vars)})."
                )
            
            term = sp.Integer(mult)
            for i, w_val in enumerate(flat_weight):
                term *= hw_vars[i] ** w_val
                
            hwg_poly += sp.expand(term * (grading_var ** k))
            
    return sp.expand(hwg_poly)
