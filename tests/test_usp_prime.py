from mqtools.generation.t_rho_sigma import TUSp_prime
from mqtools.quiver import Quiver

def compare_quivers(q1: Quiver, q2: Quiver) -> bool:
    s1 = []
    for i, node in enumerate(q1.nodes):
        node_str = f"[{node.algebra}({node.N})]" if node.is_flavor else f"({node.algebra}({node.N}))"
        s1.append(node_str)
        
    s2 = []
    for i, node in enumerate(q2.nodes):
        node_str = f"[{node.algebra}({node.N})]" if node.is_flavor else f"({node.algebra}({node.N}))"
        s2.append(node_str)
        
    print("Q1:", " - ".join(s1))
    print("Q2:", " - ".join(s2))
    
    if s1 == s2 or s1 == s2[::-1]:
        return True
    return False

print("--- Test: T_rho^sigma(USp'(2N)) Self-Duality ---")
rho = [2, 1, 1]
sig = [1, 1, 1, 1]

q1 = TUSp_prime(rho, sig)
q2 = TUSp_prime(sig, rho)
print("TUSp_prime(rho, sig):")
compare_quivers(q1, q1)
print("TUSp_prime(sig, rho):")
compare_quivers(q2, q2)
print("Match (or reversed)?", compare_quivers(q1, q2))
