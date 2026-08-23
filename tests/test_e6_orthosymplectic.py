from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb
import sympy

nodes = [
    QuiverNode(rank=1, algebra="SO"),  # 0: SO(2) left
    QuiverNode(rank=1, algebra="USp"),  # 1: USp(2) left
    QuiverNode(rank=2, algebra="SO"),  # 2: SO(4) left
    QuiverNode(rank=2, algebra="USp"),  # 3: USp(4) center
    QuiverNode(rank=2, algebra="SO"),  # 4: SO(4) right
    QuiverNode(rank=1, algebra="USp"),  # 5: USp(2) right
    QuiverNode(rank=1, algebra="SO"),  # 6: SO(2) right
    QuiverNode(rank=1, algebra="SO"),  # 7: SO(2) top
]


edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (3, 7)]

q = Quiver(nodes, edges)

hs_int, hs_half = hilbert_series_coulomb(q, order=3, force_dfs=True)

from mqtools.hilbert_series.utils.plethystics import PL

t = sympy.Symbol("t")
omega = sympy.Symbol("omega")

H = sum(hs_int[i] * (t**sympy.Rational(i, 2)) for i in range(len(hs_int))) + sum(
    hs_half[i] * omega * (t**sympy.Rational(i, 2)) for i in range(len(hs_half))
)

print("Computing PL...")
pl = PL(H, [t, omega], order=3)
print("PL(t, w) =", sympy.expand(pl))
