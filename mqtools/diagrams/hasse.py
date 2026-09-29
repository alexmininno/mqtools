from typing import Optional, List

from ..deformation.subtraction import QuiverSubtraction
from .base import BaseDiagram


class HasseDiagram(BaseDiagram):
    """
    Constructs a Hasse diagram of quiver subtractions.

    This diagram represents the partially ordered set of theories reachable via 
    affine Dynkin quiver subtractions. It is often used to map out the symplectic 
    leaves of the moduli space (e.g., nilpotent orbit closures).
    """

    def build(
        self,
        rank_limit: int = 10,
        algebra: Optional[List[str]] = None,
        max_depth: Optional[int] = None,
    ):
        """
        Recursively builds the Hasse diagram by applying `QuiverSubtraction`.

        It starts with the parent quiver at the root and recursively finds all valid 
        affine subtractions. The result is a directed acyclic graph mapping the 
        hierarchy of accessible quivers.

        Args:
            rank_limit (int): The maximum rank of affine Dynkin templates to consider. Defaults to 10.
            algebra (List[str], optional): Specific algebra families to restrict the search to.
            max_depth (int, optional): The maximum recursion depth for diagram generation.
        """
        root_id = self._add_quiver_node(self.parent_quiver)
        queue = [(root_id, 0)]
        processed = set()

        while queue:
            current_id, depth = queue.pop(0)

            if max_depth is not None and depth >= max_depth:
                continue

            if current_id in processed:
                continue

            processed.add(current_id)
            current_quiver = self.theory_store[current_id]

            sub_tool = QuiverSubtraction(current_quiver)
            for name, sub, template in sub_tool.find_subtractions(
                rank_limit=rank_limit, algebra=algebra
            ):
                result_quiver = sub_tool.apply_subtraction(sub, template)
                result_id = self._add_quiver_node(result_quiver)

                # Add edge with subtraction type
                if not self.graph.has_edge(current_id, result_id):
                    self.graph.add_edge(current_id, result_id, types=[name])
                else:
                    edge_data = self.graph.get_edge_data(current_id, result_id)
                    if name not in edge_data["types"]:
                        edge_data["types"].append(name)

                if result_id not in processed:
                    queue.append((result_id, depth + 1))

    def plot(self, **kwargs):
        """
        Renders the topological structure of the computed Hasse diagram.

        This method visually instantiates the partially ordered set of theories 
        computed via quiver subtraction. It inherits the graph generation 
        routines from the base diagram class while enforcing the standard 
        topological presentation properties characteristic of Hasse diagrams.

        Args:
            **kwargs: Arbitrary keyword arguments parsed to the underlying 
                plotting backend. Overrides default title and color if specified.
        """
        # Default title and color for Hasse
        if "title" not in kwargs:
            kwargs["title"] = "Hasse Diagram of Quiver Subtractions"
        if "node_color" not in kwargs:
            kwargs["node_color"] = "lightblue"
        super().plot(**kwargs)

    def identify_nilpotent_orbit(self, algebra_str: str) -> List[str]:
        """
        Attempts to identify the nilpotent orbit that this Hasse diagram represents.
        It does this by calculating the complex dimension of the Coulomb branch
        (which is the dimension of the orbit closure) and searching the catalog.
        
        Args:
            algebra_str: The flavor symmetry algebra (e.g. 'A2', 'B3', 'C4', 'D5', 'E6', 'F4').
        Returns:
            A list of matching partitions or Bala-Carter labels.
        """
        from ..nilpotent_orbits.catalog import NilpotentOrbitCatalog
        target_dim = self.parent_quiver.dimCB()
        return NilpotentOrbitCatalog.identify_orbit(algebra_str, target_dim)
