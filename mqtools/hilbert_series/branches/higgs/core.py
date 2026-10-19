r"""Core orchestration routines for Higgs branch Hilbert series calculations.

Provides the primary interface for evaluating refined and unrefined Higgs branch
Hilbert series via plethystic exponentials and Molien--Weyl integrals.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from mqtools.analysis import _resolve_wreathing_group
from mqtools.hilbert_series.result import SeriesResult

from .evaluation import _average_twisted_hs_higgs, _evaluate_hs_higgs


if TYPE_CHECKING:
    from mqtools.quiver import Quiver


def hilbert_series_higgs_branch(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] = False,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    generators: list | None = None,
    wreathed: bool | Any = False,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
) -> list | SeriesResult:
    r"""Evaluate the Higgs branch Hilbert series via Molien--Weyl integration.

    Computes the Higgs branch Hilbert series
    $\text{HS}_{\mathcal{H}}(t; \vec{f})$ of a $3\text{d}$ $\mathcal{N}=4$
    quiver gauge theory $\mathcal{Q}$ by evaluating the plethystic exponential
    of the hypermultiplet representation minus the $\mathcal{N}=2$ adjoint
    chiral F-term constraint contribution and integrating over the maximal
    torus of each gauge group using Weyl's integration formula. Gauge variables
    are eliminated sequentially via greedy minimum-degree variable elimination.
    When ``wreathed``, ``group``, or ``generators`` is supplied, delegates to
    :func:`hilbert_series_higgs_branch_wreathed`.

    Args:
        quiver (Quiver): The quiver diagram $\mathcal{Q}$.
        order (int): Maximum truncation degree in $t$. Defaults to 10.
        refined (bool | Sequence[int]): If True, retains flavor fugacities. If
            a collection of flavor node indices, refines only those nodes.
            Defaults to False.
        unrefine_nodes (Sequence[int] | None, optional): Flavor node indices to
            exclude from refinement when ``refined=True``. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping ``{node_idx: symbols}`` or symbol list. Defaults
            to None.
        as_list (bool): If True, returns a dense list of coefficients per $t^n$.
            Defaults to False.
        group (str | Sequence | None, optional): Discrete wreathing subgroup
            $\Gamma \subset \text{Aut}(\mathcal{Q})$ specification. If not None,
            evaluates the wreathed Higgs branch Hilbert series. Defaults to
            None.
        generators (list | None, optional): Permutation generators for the
            discrete wreathing subgroup $\Gamma$. Defaults to None.
        wreathed (bool | Any, optional): If True (or a group specification),
            evaluates the wreathed Higgs branch Hilbert series. Defaults to
            False.
        decoupling_node (int | bool | None, optional): Unitary node index (or
            boolean toggle) at which an overall $\text{U}(1)$ factor is
            decoupled in unframed unitary quivers. Defaults to None (automatic).
        double_charge (bool, optional): If True, rescales the R-charge grading
            $t \to t^2$ in the returned :class:`SeriesResult`. Defaults to
            False.
        max_mem_gb (float): Minimum free memory required to continue
            computation, in GB. Defaults to 0.0.
        max_terms (int): Maximum number of terms allowed in ``PolySeries``
            accumulators. Defaults to 10_000_000.
        verbose (bool): If True, prints integration progress. Defaults to False.
        slansky (bool): If True, uses the Slansky ordering convention for
            Dynkin labels. Defaults to False.

    Returns:
        list | SeriesResult: The evaluated Higgs branch Hilbert series.
    """
    if wreathed not in (False, None) and group is None:
        group = None if wreathed is True else wreathed
    if (
        (wreathed not in (False, None))
        or (group not in (False, None))
        or (generators is not None)
    ):
        return hilbert_series_higgs_branch_wreathed(
            quiver=quiver,
            order=order,
            refined=refined,
            unrefine_nodes=unrefine_nodes,
            fugacities=fugacities,
            as_list=as_list,
            group=None if group is True else group,
            generators=generators,
            decoupling_node=decoupling_node,
            double_charge=double_charge,
            max_mem_gb=max_mem_gb,
            max_terms=max_terms,
            verbose=verbose,
            slansky=slansky,
        )

    return _evaluate_hs_higgs(
        quiver=quiver,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
        decoupling_node=decoupling_node,
        double_charge=double_charge,
    )


def hilbert_series_higgs_branch_wreathed(
    quiver: Quiver,
    order: int = 10,
    refined: bool | list[int] | set[int] | tuple[int, ...] = False,
    unrefine_nodes: list[int] | set[int] | tuple[int, ...] | None = None,
    fugacities: Any = None,
    as_list: bool = False,
    group: Any = None,
    generators: list | None = None,
    decoupling_node: int | bool | None = None,
    double_charge: bool = False,
    max_mem_gb: float = 0.0,
    max_terms: int = 10_000_000,
    verbose: bool = False,
    slansky: bool = False,
) -> list | SeriesResult:
    r"""Evaluate the wreathed Higgs branch Hilbert series over $\Gamma$.

    Computes the Molien--Weyl integral over the disconnected gauge group
    $\text{G} \rtimes \Gamma$ by averaging the $\gamma$-twisted characters over
    the conjugacy classes of $\Gamma$:

    .. math::
        \text{HS}\left[\mathcal{H}(\mathcal{Q}) / \Gamma\right](t; \vec{f}) =
        \frac{1}{|\Gamma|} \sum_{\gamma \in \Gamma}
        \int_{\text{T}_{\text{G}^\gamma}}
        \text{d}\mu_{\text{G}^\gamma}(\vec{x}) \,
        \frac{\det_{\mathfrak{g}_{\mathbb{C}}}\!\left(
        \mathbf{1} - t^2 \mathcal{P}(\gamma) \rho_{\text{adj}}(\vec{x})\right)}
        {\det_{\mathcal{R}_{\text{hyper}}}\!\left(
        \mathbf{1} - t \mathcal{P}(\gamma)
        \rho_{\text{hyper}}(\vec{x}, \vec{f})\right)} \, .

    For each permutation $\gamma \in \Gamma$, gauge nodes in a cycle $c$ of
    length $L_c = |c|$ collapse to a single diagonal gauge subgroup
    $\text{G}_{u_0}$ with F-term denominator graded at $t^{2 L_c}$, while each
    directed edge orbit $\mathcal{O}$ of length $L_{\mathcal{O}}$ contributes
    via its cycle-holonomy character at $t^{L_{\mathcal{O}}}$.

    Args:
        quiver (Quiver): The quiver diagram $\mathcal{Q}$.
        order (int): Maximum truncation degree in $t$. Defaults to 10.
        refined (bool | Sequence[int]): If True, retains $\Gamma$-invariant
            flavor fugacities. If a collection of flavor node indices, refines
            only their $\Gamma$-orbits. Defaults to False.
        unrefine_nodes (Sequence[int] | None, optional): Flavor node indices to
            exclude from refinement. Defaults to None.
        fugacities (dict | Sequence | str | None, optional): Custom flavor
            fugacity mapping ``{node_idx: symbols}`` or symbol list. Defaults
            to None.
        as_list (bool): If True, returns a dense list of coefficients per $t^n$.
            Defaults to False.
        group (str | Sequence | None, optional): Discrete wreathing subgroup
            $\Gamma \subset \text{Aut}(\mathcal{Q})$ (group name,
            :class:`SymmetryGroup`, single cycle list, or list of permutation
            elements). If None and ``generators`` is None, uses the full
            automorphism group $\text{Aut}(\mathcal{Q})$. Defaults to None.
        generators (list | None, optional): Permutation generators used to
            construct $\Gamma$ when ``group`` is None. Defaults to None.
        decoupling_node (int | bool | None, optional): Unitary node index (or
            boolean toggle) at which an overall $\text{U}(1)$ factor is
            decoupled in unframed unitary quivers. Defaults to None (automatic).
        double_charge (bool, optional): If True, rescales the R-charge grading
            $t \to t^2$ in the returned :class:`SeriesResult`. Defaults to
            False.
        max_mem_gb (float): Minimum free memory required to continue
            computation, in GB. Defaults to 0.0.
        max_terms (int): Maximum number of terms allowed in ``PolySeries``
            accumulators. Defaults to 10_000_000.
        verbose (bool): If True, prints integration progress. Defaults to False.
        slansky (bool): If True, uses the Slansky ordering convention for
            Dynkin labels. Defaults to False.

    Returns:
        list | SeriesResult: The wreathed Higgs branch Hilbert series.
    """
    group_elements = _resolve_wreathing_group(
        quiver, group=group, generators=generators
    )
    return _average_twisted_hs_higgs(
        quiver=quiver,
        group=group_elements,
        order=order,
        max_mem_gb=max_mem_gb,
        max_terms=max_terms,
        refined=refined,
        unrefine_nodes=unrefine_nodes,
        fugacities=fugacities,
        as_list=as_list,
        verbose=verbose,
        slansky=slansky,
        decoupling_node=decoupling_node,
        double_charge=double_charge,
    )
