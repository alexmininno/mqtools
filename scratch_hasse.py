import os
from mqtools.quiver import Quiver
from mqtools.diagrams.hasse import HasseDiagram
from mqtools.generation.dynkin import AffineDynkinQuivers

# Required Modules:
import mqtools.deformation.subtraction
import mqtools.nilpotent_orbits.catalog
import mqtools.diagrams.base

def main():
    print("=== Testing HasseDiagram ===")
    # Get a parent quiver, e.g., affine A3 or something that can be subtracted
    # Since HasseDiagram explores subtractions, we should use a quiver with some excess
    # Let's create an affine quiver or a nilpotent orbit quiver.
    # Actually, a single node with adjoint, or a simple A_n affine.
    # Actually, the subtraction tool itself subtracts affine Dynkin quivers.
    # Let's construct a quiver with a central node of rank 3 and a few legs.
    
    # Or just use an affine D4
    q = AffineDynkinQuivers(rank_algebra="U(1)").get_dn(4)
    print("Parent Quiver Nodes:", q.nodes)
    
    # Initialize diagram
    diagram = HasseDiagram(parent_quiver=q)
    
    # 1. build
    diagram.build(rank_limit=4, max_depth=2)
    print("Graph Nodes:", diagram.graph.nodes)
    print("Graph Edges:", diagram.graph.edges(data=True))
    
    # 2. plot
    import matplotlib.pyplot as plt
    diagram.plot(title="Hasse Diagram of Affine D4", draw_quivers=True, quiver_size=0.15, filename="docs/images/mqtools_hasse_diagram.png")
    
    # 3. identify_nilpotent_orbit
    # We provide an algebra_str, say "D4"
    orbit = diagram.identify_nilpotent_orbit("D4")
    print("Identified Orbit:", orbit)

if __name__ == "__main__":
    main()
