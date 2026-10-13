from mqtools.generation.t_rho_sigma import t_so_even, t_so_odd, t_usp
from mqtools.quiver import Quiver


def compare_quivers(q1: Quiver, q2: Quiver) -> bool:
    # A naive comparison for mirror symmetry checks.
    # The mirror might be generated in reverse order.
    # We will just print them and visually inspect or do a structural check.
    s1 = []
    for node in q1.nodes:
        node_str = (
            f"[{node.algebra}({node.N})]"
            if node.is_flavor
            else f"({node.algebra}({node.N}))"
        )
        s1.append(node_str)

    s2 = []
    for node in q2.nodes:
        node_str = (
            f"[{node.algebra}({node.N})]"
            if node.is_flavor
            else f"({node.algebra}({node.N}))"
        )
        s2.append(node_str)

    print("Q1:", " - ".join(s1))
    print("Q2:", " - ".join(s2))

    # Are they equal or reversed?
    if s1 == s2 or s1 == s2[::-1]:
        return True
    return False


print("--- Test 1: T_rho^sigma(SO(2N)) Mirror Symmetry ---")
# N = 4 (2N = 8)
# D-type partition: even parts have even multiplicity.
# Let's take rho = [3, 3, 1, 1], sig = [2, 2, 2, 2]
rho = [3, 3, 1, 1]
sig = [2, 2, 2, 2]
q_d1 = t_so_even(rho, sig)
q_d2 = t_so_even(sig, rho)
print("t_so_even(rho, sig):")
compare_quivers(q_d1, q_d1)
print("t_so_even(sig, rho):")
compare_quivers(q_d2, q_d2)
print("Match (or reversed)?", compare_quivers(q_d1, q_d2))

print(
    "\n--- Test 2: T_rho^sigma(USp(2N)) vs T_sigma^rho(SO(2N+1)) "
    "Mirror Symmetry ---"
)
# N = 2 (2N = 4)
# C-type partition (USp): odd parts have even multiplicity.
# B-type partition (SO odd): even parts have even multiplicity.
# USp(4) partition rho: [2, 2] (C-type)
# SO(5) partition sig: [3, 1, 1] (B-type)
rho_c = [2, 2]
sig_b = [3, 1, 1]

q_c = t_usp(rho_c, sig_b)
q_b = t_so_odd(sig_b, rho_c)
print("t_usp(rho_c, sig_b):")
compare_quivers(q_c, q_c)
print("t_so_odd(sig_b, rho_c):")
compare_quivers(q_b, q_b)
print("Match (or reversed)?", compare_quivers(q_c, q_b))
