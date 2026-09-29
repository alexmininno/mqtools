from mqtools.generation.t_rho_sigma import TSU
from mqtools.diagrams.hasse import HasseDiagram

def test():
    q = TSU([1, 1, 1, 1], [1, 1, 1, 1])
    diagram = HasseDiagram(parent_quiver=q)
    orbit = diagram.identify_nilpotent_orbit("A3")
    print("T(SU(4)) orbit: ", orbit)
    print("T(SU(4)) CB dim: ", q.dimCB())
    
    q2 = TSU([2, 1, 1], [1, 1, 1, 1])
    diagram2 = HasseDiagram(parent_quiver=q2)
    orbit2 = diagram2.identify_nilpotent_orbit("A3")
    print("T_[2,1,1](SU(4)) orbit: ", orbit2)
    print("T_[2,1,1](SU(4)) CB dim: ", q2.dimCB())
    
    q3 = TSU([2, 2], [1, 1, 1, 1])
    diagram3 = HasseDiagram(parent_quiver=q3)
    orbit3 = diagram3.identify_nilpotent_orbit("A3")
    print("T_[2,2](SU(4)) orbit: ", orbit3)
    print("T_[2,2](SU(4)) CB dim: ", q3.dimCB())

if __name__ == "__main__":
    test()
