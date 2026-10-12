r"""Core orchestration routines for Coulomb branch Hilbert series.

Provides entry points for computing unrefined and refined Coulomb branch
Hilbert series and wreathed discrete quotient averages for 3d N=4 quivers.
"""

# Numba imports


# We keep the imports for Quiver if needed for type checking or internal logic
try:
    from mqtools.core import QuiverNode
    from mqtools.quiver import Quiver
except ImportError:
    pass


from .evaluation import *
from .evaluation import (
    _average_twisted_hs,
    _evaluate_hs_coulomb,
)
from .numba_compute import *
from .utils import *


def hilbert_series_coulomb(
    quiver,
    max_flux=None,
    order=10,
    decoupling_node=None,
    as_list=True,
    double_charge=False,
    max_mem_gb=40,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
    num_cpus=1,
    force_dfs=False,
    refined=False,
):
    """Computes the Coulomb Branch Hilbert Series of the given quiver theory.

    This function implements the monopole formula. It automatically determines
    whether to use a Dynamic Programming (DP) algorithm or Depth-First Search
    (DFS) algorithm based on the estimated computational complexity (width of
    the gauge node dependency graph). For orthosymplectic quivers, it evaluates
    both integer and half-integer flux sectors and returns them as a tuple.

    Args:
        quiver (Quiver): The quiver diagram object.
        max_flux (int, optional): The maximum flux value to truncate the
            infinite sum. Defaults to `order`.
        order (int): The maximum order of the t expansion. Defaults to 10.
        decoupling_node (bool, optional): Whether to decouple an overall U(1)
            gauge node. If None, automatically determined.
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a sympy expression. Defaults to True.
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
        max_mem_gb (int): Maximum memory in GB allowed for the DP state space.
            Defaults to 40.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel Numba
            execution. Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        refined (bool): If True, retains global symmetry fugacities
            (topological fugacities). Defaults to False.

    Returns:
        If the quiver is purely unitary:
            List or sympy.Expr: The evaluated Coulomb branch Hilbert series.
        If the quiver contains orthosymplectic nodes:
            Tuple: (HS_integer, HS_half_integer), where each element is a
                List or sympy.Expr.
    """
    if max_flux is None:
        max_flux = order
    2 * order
    gauge_fix = decoupling_node

    has_ortho = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
                break

    if has_ortho:
        if gauge_fix is None:
            gauge_fix = False
        hs_int = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=False,
            double_charge=double_charge,
        )
        hs_half = _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=True,
            double_charge=double_charge,
        )
        return (hs_int, hs_half)
    else:
        return _evaluate_hs_coulomb(
            quiver,
            max_flux,
            order,
            gauge_fix,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            half_integer=False,
            double_charge=double_charge,
        )


def hilbert_series_wreathed_coulomb(
    quiver,
    group=None,
    generators=None,
    max_flux=None,
    order=10,
    decoupling_node=None,
    as_list=True,
    max_mem_gb=40,
    dp_width_threshold=5,
    dp_state_threshold=1000000,
    num_cpus=1,
    force_dfs=False,
    refined=False,
    double_charge=False,
):
    """Computes Wreathed Coulomb Branch Hilbert Series of quiver theory.

    This function computes the twisted Hilbert series by averaging over
    elements of a given symmetry group (typically a subgroup of the quiver
    automorphism group).

    Args:
        quiver (Quiver): The quiver diagram object.
        group (list, optional): Explicit group elements (permutations) to
            average over.
        generators (list, optional): Group generators to construct the group
            if not provided.
        max_flux (int, optional): The maximum flux value. Defaults to `order`.
        order (int): The maximum order of the t expansion. Defaults to 10.
        decoupling_node (bool, optional): Whether to decouple an overall U(1)
            gauge node. If None, automatically determined.
        as_list (bool): If True, returns a list of coefficients. If False,
            returns a sympy expression. Defaults to True.
        double_charge (bool, optional): Whether magnetic monopole charges are
            doubled in orthosymplectic quivers. Defaults to False.
        max_mem_gb (int): Maximum memory in GB allowed for the DP state space.
            Defaults to 40.
        dp_width_threshold (int): Max dependency width before switching to DFS.
            Defaults to 5.
        dp_state_threshold (int): Max expected DP states before switching to
            DFS. Defaults to 1000000.
        num_cpus (int): Number of CPU threads to use for parallel execution.
            Defaults to 1.
        force_dfs (bool): If True, forces the use of the DFS algorithm.
            Defaults to False.
        refined (bool): If True, retains global symmetry fugacities. Defaults
            to False.

    Returns:
        If the quiver is purely unitary:
            List or sympy.Expr: Averaged twisted Coulomb branch Hilbert series.
        If the quiver contains orthosymplectic nodes:
            Tuple: (HS_integer, HS_half_integer).
    """
    from mqtools.analysis import generate_subgroup, get_symmetries

    if group is None:
        if generators is None:
            generators = get_symmetries(quiver)
        nodes = list(quiver.graph.nodes())
        group = generate_subgroup(generators, nodes)

    group_elements = group

    if max_flux is None:
        max_flux = order

    has_ortho = False
    for n in quiver.graph.nodes():
        node_data = quiver.graph.nodes[n]["data"]
        if not getattr(node_data, "is_flavor", False):
            alg = getattr(node_data, "algebra", "U")
            if alg in ("SO", "USp"):
                has_ortho = True
                break

    if has_ortho:
        if decoupling_node is None:
            decoupling_node = False
        hs_int = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            False,
            double_charge,
        )
        hs_half = _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            True,
            double_charge,
        )
        return (hs_int, hs_half)
    else:
        return _average_twisted_hs(
            quiver,
            group_elements,
            max_flux,
            order,
            decoupling_node,
            as_list,
            max_mem_gb,
            dp_width_threshold,
            dp_state_threshold,
            num_cpus,
            force_dfs,
            refined,
            False,
            double_charge,
        )
