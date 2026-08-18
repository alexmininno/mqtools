from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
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

hs_int, hs_half = hilbert_series_coulomb(q, order=5, force_dfs=True)

print("HS int:", hs_int)
print("HS half:", hs_half)

# Plethystic Logarithm
t = sympy.Symbol('t')
omega = sympy.Symbol('omega')

H = 0
for i in range(len(hs_int)):
    H += hs_int[i] * t**i
for i in range(len(hs_half)):
    H += hs_half[i] * omega * t**i

print("H(t, w) =", H)

from utils.plethystics import PL
try:
    pl_H = PL(H, vars_or_order=[t], order=10)
    print("PL(H) =", sympy.expand(pl_H))
except Exception as e:
    print("PL failed:", e)

