"""Deformer diagram generation tracking full quiver mutation networks.

Constructs directed state-space graphs capturing elementary quiver
deformations and leaf transitions across parent and daughter theories.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from ..deformation.deformer import QuiverDeformer
from ..physics import dim_hb as _dim_hb
from ..quiver import Quiver
from .base import BaseDiagram


class DeformerDiagram(BaseDiagram):
    """Constructs a directed graph of valid quiver deformations (transitions).

    This diagram represents the flow from a parent quiver to smaller quivers
    via scaled Dynkin subtractions. The resulting diagram maps the landscape
    of accessible Good theories with matching Higgs Branch dimensions.
    """

    def _get_quiver_hash(self, quiver: Quiver) -> str:
        """Generate a Weisfeiler--Lehman hash ignoring `is_rebalancing`.

        Args:
            quiver (Quiver): The quiver graph to hash.

        Returns:
            str: Hexadecimal Weisfeiler--Lehman graph hash.
        """
        return quiver.get_wl_hash(include_rebalancing=False)

    def _are_isomorphic(self, quiver1: Quiver, quiver2: Quiver) -> bool:
        """Check whether two quivers are isomorphic ignoring `is_rebalancing`.

        Physically, quivers with the same rank and flavor structure are
        identical even if the rebalancing flag differs.

        Args:
            quiver1 (Quiver): First quiver graph.
            quiver2 (Quiver): Second quiver graph.

        Returns:
            bool: True if `quiver1` and `quiver2` are isomorphic.
        """
        return quiver1.is_isomorphic(quiver2, include_rebalancing=False)

    def build(
        self,
        rank_limit: int | None = None,
        algebra: str | list[str] | None = None,
        max_depth: int | None = None,
        *,
        include_affine: bool = True,
        fi_only: bool = False,
        check_hb: bool = True,
        unit_ranks: bool | str = False,
    ) -> DeformerDiagram:
        """Recursively build the deformation diagram via `QuiverDeformer`.

        Valid transitions are retained when the resulting quiver is connected,
        classified as a `"Good"` 3d N=4 theory, not a non-trivially scaled
        affine Dynkin quiver, and (when `check_hb=True`) preserves the Higgs
        branch dimension `dim_hb()` of the root quiver.

        Args:
            rank_limit (int | None, optional): Maximum Cartan rank of Dynkin
                templates considered during deformation. When `None`, scales
                automatically to `max(10, current_quiver.n)`. Defaults to
                `None`.
            algebra (str | list[str] | None, optional): Specific algebra
                families or slice labels to search for. Defaults to `None`.
            max_depth (int | None, optional): Maximum BFS traversal depth from
                the root quiver. Defaults to `None`.
            include_affine (bool): Whether to include affine Dynkin templates
                alongside finite Dynkin templates. Defaults to `True`.
            fi_only (bool): If `True`, restrict templates strictly to finite
                (non-good) Fayet--Iliopoulos templates. Defaults to `False`.
            check_hb (bool): If `True`, retain only transitions that conserve
                `dim_hb()`. Defaults to `True`.
            unit_ranks (bool | str): Finite Dynkin template rank convention
                (`False` for Kac / highest-root marks, `True` for all-`U(1)`
                templates, or `"both"`). Defaults to `False`.

        Returns:
            DeformerDiagram: The populated diagram instance (`self`).
        """
        if self._build_kwargs:
            if rank_limit is None and "rank_limit" in self._build_kwargs:
                rank_limit = self._build_kwargs["rank_limit"]
            if algebra is None and "algebra" in self._build_kwargs:
                algebra = self._build_kwargs["algebra"]
            if max_depth is None and "max_depth" in self._build_kwargs:
                max_depth = self._build_kwargs["max_depth"]
            if (
                include_affine is True
                and "include_affine" in self._build_kwargs
            ):
                include_affine = self._build_kwargs["include_affine"]
            if fi_only is False and "fi_only" in self._build_kwargs:
                fi_only = self._build_kwargs["fi_only"]
            if check_hb is True and "check_hb" in self._build_kwargs:
                check_hb = self._build_kwargs["check_hb"]
            if unit_ranks is False and "unit_ranks" in self._build_kwargs:
                unit_ranks = self._build_kwargs["unit_ranks"]

        self._reset_state()
        root_quiver = self.quiver._prepare_for_deformation()
        root_id = self._add_quiver_node(root_quiver)
        target_hb = _dim_hb(root_quiver, warn=False)

        queue = [(root_id, 0)]
        processed = set()

        while queue:
            current_id, depth = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            if current_id in processed:
                continue

            current_quiver = self.theory_store[current_id]
            # Additional stopping condition: single node or empty quiver
            if current_quiver.n <= 1:
                processed.add(current_id)
                continue

            processed.add(current_id)

            deformer = QuiverDeformer(current_quiver)

            for (
                name,
                _,
                _,
                multiplier,
                result_quiver,
            ) in deformer.find_subtractions(
                check_hb=check_hb,
                rank_limit=rank_limit,
                algebra=algebra,
                include_affine=include_affine,
                fi_only=fi_only,
                unit_ranks=unit_ranks,
            ):
                # 1. Non-empty and connected
                if result_quiver.n == 0 or not nx.is_connected(
                    result_quiver.graph
                ):
                    continue

                # 2. Good
                if result_quiver.classify_quiver() != "Good":
                    continue

                # 3. Same HB Dimension (when check_hb is active)
                if check_hb and (
                    target_hb is None
                    or _dim_hb(result_quiver, warn=False) != target_hb
                ):
                    continue

                # 4. Not Scaled Affine
                if result_quiver.is_scaled_affine():
                    continue

                result_id = self._add_quiver_node(result_quiver)
                if result_id == current_id:
                    continue
                edge_label = f"{name} (x{multiplier})"

                if not self.graph.has_edge(current_id, result_id):
                    self.graph.add_edge(
                        current_id, result_id, types=[edge_label]
                    )
                else:
                    edge_data = self.graph.get_edge_data(current_id, result_id)
                    if edge_label not in edge_data["types"]:
                        edge_data["types"].append(edge_label)

                if result_id not in processed:
                    queue.append((result_id, depth + 1))

        self._built = True
        return self

    def plot(self, **kwargs: Any) -> Any:
        """Render the directed graph of valid quiver deformations.

        Nodes are labelled by their respective quiver geometries and connected
        by directed edges that correspond to the applied scaled Dynkin
        subtractions.

        Args:
            **kwargs (Any): Arbitrary keyword arguments passed directly to the
                `BaseDiagram.plot` method.

        Returns:
            Any: Result returned by `BaseDiagram.plot`.
        """
        self._ensure_built()
        if "title" not in kwargs:
            kwargs["title"] = "Deformer Diagram of Quiver Deformations"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightgreen"
        return super().plot(**kwargs)
