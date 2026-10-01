"""
Group Theory utilities for Haar measures and group integration.

This module provides functions to construct the Haar measures for classical groups
used in Molien integration.
"""
import sympy as sp
from .lieart import RootSpace
from .characters import StarProduct


def haar_measure(group_type: str, rank: int, vars_prefix: str = "z"):
    """
    Returns the Haar measure and the variables for the specified group.
    Implementation matches LieART positive roots mapping.

    Args:
        group_type: "U", "SU", "USp", "SO" (case insensitive).
        rank: Rank of the group (N).
        vars_prefix: Prefix for the fugacities (default 'z').

    Returns:
        (measure_expr, variables_list)
    """
    group_type = group_type.upper()

    # Create variables z_1 ... z_N
    vars_list = [sp.Symbol(f"{vars_prefix}_{i+1}") for i in range(rank)]

    if group_type == "U" or group_type == "SU":
        # U(N) and SU(N) both have an SU(N) factor which corresponds to A_{N-1}.
        # For our Molien integration, we use the character of the SU(N) adjoint/fundamental reps.
        su_rank = rank - 1

        if su_rank == 0:
            # U(1) case
            if group_type == "U":
                # U(1) case, one variable
                return 1, vars_list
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


