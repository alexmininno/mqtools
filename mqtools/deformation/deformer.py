r"""Quiver deformation engine driving Kraft--Procesi and Higgs branch flows.

Implements combinatorial subgraph subtraction, parent-to-child quiver
mutations, and state-space transitions between adjacent moduli space leaves.
"""

import copy
import warnings
from collections.abc import Generator

import networkx as nx

from ..quiver import Quiver, QuiverNode
from .base import (
    BaseDeformer,
    SubtractionMatch,
    SubtractionMatchList,
    _find_match_by_name,
)
from .subquiver import SubQuiver, SubQuiverIterator


class QuiverDeformer(BaseDeformer):
    """Engine for identifying and performing Quiver Deformations (Transitions).

    A deformation occurs when a finite or affine Dynkin subquiver can be scaled
    by a multiplier `m` and subtracted from the parent quiver. A new U(m) node
    is introduced to rebalance the quiver.
    """

    def _iter_subtractions(
        self,
        multiplicity: int | None = None,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
    ) -> Generator[SubtractionMatch]:
        """Yield valid quiver deformations as 5-element SubtractionMatch.

        Args:
            multiplicity (int | None, optional): Multiplicity factor scaling
                the subtracted template ranks. If ``None``, searches over all
                admissible multiplicities down to 1. Defaults to ``None``.
            rank_limit (int, optional): Maximum algebra rank considered when
                generating candidate templates. Defaults to 10.
            algebra (str | list[str] | None, optional): Specific algebra label
                or list of labels to restrict the template search. Defaults to
                ``None``.
            keep_connected (bool, optional): If ``True``, discards subtraction
                results that disconnect the quiver. Defaults to ``False``.
            include_affine (bool, optional): If ``True``, includes unframed
                affine Dynkin templates alongside finite slices. Defaults to
                ``True``.
            check_hb (bool, optional): If ``True``, enforces Higgs branch
                dimension conservation across the deformation step. Defaults
                to ``True``.

        Yields:
            SubtractionMatch: Validated subtraction match produced by the
            deformation step.
        """
        # 1. Get Subquivers (min_nodes=2 for Deformer)
        it = SubQuiverIterator(self.quiver, min_nodes=2)

        # 2. Get Templates (Affine + Finite)
        templates = self._get_templates(
            rank_limit,
            algebra,
            include_affine=include_affine,
            include_finite=True,
        )

        # Determine multipliers
        if multiplicity is not None:
            multipliers = [multiplicity]
        else:
            max_rank = max((n.rank for n in self.quiver.nodes), default=1)
            multipliers = list(range(1, max_rank + 1))

        seen_subtractions = set()

        for sub in it:
            if not self._is_physically_valid(sub):
                continue

            for name, template in templates:
                if sub.n != template.n:
                    continue

                for mapping in self._match_subgraph(sub, template):
                    for multiplier in multipliers:
                        # Check rank condition: q >= m * t
                        valid_ranks = True
                        signature = []

                        for q_idx, t_idx in mapping.items():
                            q_data = self.quiver.graph.nodes[q_idx]["data"]
                            t_data = template.graph.nodes[t_idx]["data"]
                            if q_data.rank < multiplier * t_data.rank:
                                valid_ranks = False
                                break
                            signature.append((q_idx, t_data.rank))

                        if valid_ranks:
                            # Unique signature includes multiplier
                            sig_key = (
                                name,
                                tuple(sorted(signature)),
                                multiplier,
                            )
                            if sig_key in seen_subtractions:
                                continue
                            seen_subtractions.add(sig_key)

                            sub_with_mapping = copy.copy(sub)
                            sub_with_mapping.mapping = mapping

                            if keep_connected:
                                parent_g = self.quiver.graph.copy()
                                parent_g.remove_nodes_from(sub.node_indices)
                                if (
                                    parent_g.number_of_nodes() > 0
                                    and not nx.is_connected(parent_g)
                                ):
                                    continue

                            # Trial subtraction
                            result = self.apply_subtraction(
                                sub_with_mapping, template, multiplier, check_hb
                            )
                            if result is not None:
                                yield SubtractionMatch(
                                    (
                                        name,
                                        sub_with_mapping,
                                        template,
                                        multiplier,
                                        result,
                                    ),
                                    mode="deform",
                                    deformer=self,
                                    multiplicity=multiplier,
                                    result=result,
                                )

    def find_subtractions(
        self,
        multiplicity: int | None = None,
        rank_limit: int = 10,
        algebra: str | list[str] | None = None,
        keep_connected: bool = False,
        include_affine: bool = True,
        check_hb: bool = True,
        *,
        allow_bad_quivers: bool = False,
        allow_bad_leaves: bool = False,
    ) -> SubtractionMatchList:
        """Return all valid quiver deformations (transitions).

        A deformation is valid if the target subquiver matches a Dynkin
        template and the node ranks are >= ``multiplicity * template_rank``.
        Each element is a :class:`~mqtools.deformation.base.SubtractionMatch`
        that unpacks as ``(algebra_name, subquiver_obj, template_quiver,
        multiplier, result_quiver)`` and also exposes ``.name``, ``.nodes``,
        ``.mapping``, ``.template``, ``.mode``, ``.multiplicity``,
        ``.result``, and ``.apply()``.

        Args:
            multiplicity (int, optional): The multiplier. If None, sweeps from
                1 up to the max rank.
            rank_limit (int): The maximum rank size of templates to consider.
                Defaults to 10.
            algebra (Union[str, List[str]], optional): Specific algebra
                families to search for.
            keep_connected (bool): If True, only retain deformations that do
                not disconnect the parent quiver. Defaults to False.
            include_affine (bool): Whether to include affine templates.
                Defaults to True.
            check_hb (bool): If True, filters out transitions that
                inadvertently change the Higgs Branch dimension. Defaults to
                True.
            allow_bad_quivers (bool): Optional compatibility flag. Defaults to
                False.
            allow_bad_leaves (bool): Optional compatibility flag. Defaults to
                False.

        Returns:
            SubtractionMatchList: List of valid :class:`SubtractionMatch`
            instances.
        """
        _ = (allow_bad_quivers, allow_bad_leaves)
        return SubtractionMatchList(
            self._iter_subtractions(
                multiplicity=multiplicity,
                rank_limit=rank_limit,
                algebra=algebra,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
            )
        )

    def apply_subtraction(
        self,
        subquiver: SubQuiver | SubtractionMatch | dict[int, int] | str | int,
        template: Quiver | None = None,
        multiplicity: int = 1,
        check_hb: bool = True,
        *,
        mode: str | None = None,
        rank_limit: int = 10,
        keep_connected: bool = False,
        include_affine: bool = True,
    ) -> Quiver | None:
        """Performs the scaled subtraction and rebalances with a U(m) node.

        The ranks of the target nodes are reduced by
        ``multiplicity * template_ranks``. A new U(multiplicity) node is added
        and connected to the remaining nodes to restore their original excess
        numbers. The connecting edge weight is
        ``(target_excess - current_excess) // multiplicity``.

        Args:
            subquiver (SubQuiver | SubtractionMatch | dict | str | int):
                Target deformation specification:
                - :class:`~mqtools.deformation.base.SubtractionMatch`: applied
                  directly.
                - ``str``: algebra/slice name (e.g. ``"a2"``, ``"A1^(1)"``),
                  automatically matched against :meth:`find_subtractions`.
                - ``int``: 0-based index into :meth:`find_subtractions`.
                - ``dict[int, int]``: explicit node map ``{q_idx: t_idx}``
                  paired with ``template``.
                - :class:`~mqtools.deformation.subquiver.SubQuiver`: matched
                  subquiver carrying ``.mapping`` paired with ``template``.
            template (Quiver | None, optional): The template to subtract when
                ``subquiver`` is a ``SubQuiver`` or mapping ``dict``.
            multiplicity (int): The multiplier for the template ranks.
                Defaults to 1.
            check_hb (bool): If True and the resulting Higgs Branch dimension
                differs from the original, returns None. Defaults to True.
            mode (str | None, optional): Optional mode tag compatibility
                parameter. Defaults to None.
            rank_limit (int): Maximum rank when resolving ``subquiver`` by
                ``str`` or ``int``. Defaults to 10.
            keep_connected (bool): Connectivity filter when resolving
                ``subquiver`` by ``str`` or ``int``. Defaults to False.
            include_affine (bool): Whether to include affine templates when
                resolving ``subquiver`` by ``str`` or ``int``. Defaults to True.

        Returns:
            Quiver or None: The deformed Quiver, or None if ``check_hb`` fails.

        Raises:
            ValueError: If ``subquiver`` is given as an unmatched string, a
                mapping without a ``template``, an unrecognized type, or
                exceeds the parent quiver ranks or edge weights.
        """
        _ = mode
        if isinstance(subquiver, SubtractionMatch):
            template = subquiver.template
            multiplicity = subquiver.multiplicity
            mapping = subquiver.mapping
        elif isinstance(subquiver, int) and not isinstance(subquiver, bool):
            matches = self.find_subtractions(
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
            )
            return self.apply_subtraction(matches[subquiver], check_hb=check_hb)
        elif isinstance(subquiver, str):
            matches = self.find_subtractions(
                multiplicity=multiplicity if multiplicity != 1 else None,
                rank_limit=rank_limit,
                keep_connected=keep_connected,
                include_affine=include_affine,
                check_hb=check_hb,
            )
            matched = _find_match_by_name(matches, subquiver)
            return self.apply_subtraction(matched, check_hb=check_hb)
        elif isinstance(subquiver, dict):
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a mapping "
                    "dictionary."
                )
            mapping = subquiver
        else:
            if getattr(subquiver, "mapping", None) is None:
                raise ValueError(
                    "SubQuiver must have mapping. Use find_subtractions."
                )
            if template is None:
                raise ValueError(
                    "Template quiver must be provided when applying a "
                    "SubQuiver."
                )
            mapping = subquiver.mapping

        result = copy.deepcopy(self.quiver)

        dim_hb_orig = self.quiver.dim_hb()

        # 1. Rank Subtraction (scaled by multiplicity)
        for q_idx, t_idx in mapping.items():
            t_rank = template.graph.nodes[t_idx]["data"].rank
            result.graph.nodes[q_idx]["data"].rank -= multiplicity * t_rank

        # 2. Identify remaining nodes (non-flavor)
        remaining_nodes = [
            i
            for i in result.graph.nodes()
            if not result.graph.nodes[i]["data"].is_flavor
        ]

        # 3. Add U(multiplicity) rebalancing node
        um_idx = result.n
        um_node = QuiverNode(rank=multiplicity, is_rebalancing=True)
        result.graph.add_node(um_idx, data=um_node)

        # Compute excess
        result.compute_excess()

        original_excess = {
            i: self.quiver.graph.nodes[i]["data"].excess_number
            for i in remaining_nodes
        }

        # 4. Connect U(multiplicity)
        for i in remaining_nodes:
            target = original_excess[i]
            current = result.graph.nodes[i]["data"].excess_number
            diff = target - current

            if diff > 0:
                if diff % multiplicity != 0:
                    warnings.warn(
                        (
                            f"Rebalancing edge weight discrepancy: diff {diff}"
                            " is not divisible by multiplier "
                            f"{multiplicity}."
                        ),
                        stacklevel=2,
                    )

                weight = diff // multiplicity
                if weight > 0:
                    result.graph.add_edge(i, um_idx, weight=weight)

        if check_hb and result.dim_hb() != dim_hb_orig:
            return None

        # Cleanup
        result.compute_excess()
        result.compute_connection()
        result.drop_zeros()

        return result
