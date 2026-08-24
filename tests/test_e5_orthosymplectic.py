from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb_sub import hilbert_series_coulomb
import sympy

# SO(2) - USp(2) - SO(4) - USp(2) - SO(2)
#                   |
#                  U(1)
nodes = [
    QuiverNode(rank=1, algebra="SO"),    # 0: SO(2) -> rank 1
    QuiverNode(rank=1, algebra="USp"),   # 1: USp(2) -> rank 1
    QuiverNode(rank=2, algebra="SO"),    # 2: SO(4) -> rank 2
    QuiverNode(rank=1, algebra="USp"),   # 3: USp(2) -> rank 1
    QuiverNode(rank=1, algebra="SO"),    # 4: SO(2) -> rank 1
    QuiverNode(rank=1, algebra="U"),     # 5: U(1) -> rank 1
]

edges = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (2, 5)
]

q = Quiver(nodes, edges)

hs_int, hs_half = hilbert_series_coulomb(q, order=6, as_list=False, recursive_dp=True, force_dfs=False, double_charge=True)

# Plethystic Logarithm
t = sympy.Symbol('t')
omega = sympy.Symbol('omega')

H = hs_int + omega * hs_half

print("H(t, w) =", H)

from mqtools.hilbert_series.utils.plethystics import PL
from mqtools.hilbert_series.utils.utils import collect_expansion, omega_Z2_replace

print("Computing PL...")
try:
    pl_H = PL(H, [t], order=6)
    print("PL(H) =", sympy.expand(pl_H))
    
    pl_z2 = omega_Z2_replace(pl_H, omega)
    pl_collected = collect_expansion(pl_z2, t)

    print("\nAfter Z2 replacement and Collect[%, t]:")
    print("PL(t, w) =", pl_collected)

except Exception as e:
    print("PL failed:", e)

