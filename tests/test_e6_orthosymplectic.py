from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb_sub import hilbert_series_coulomb
import sympy
from mqtools.hilbert_series.utils.plethystics import PL
from mqtools.hilbert_series.utils.utils import collect_expansion, omega_Z2_replace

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

from mqtools.hilbert_series.utils.plethystics import PL
import sympy

t = sympy.Symbol("t")
omega = sympy.Symbol("omega")

hs_int, hs_half = hilbert_series_coulomb(q, order=6, as_list=False, recursive_dp=True, force_dfs=False, double_charge=True)

H = hs_int + omega * hs_half

# Output the original result
print("Computing PL...")
pl = PL(H, [t], order=5)
print("PL(t, w) =", sympy.expand(pl))

# Apply the Z2 omega transformation
pl_z2 = omega_Z2_replace(pl, omega)

# Collect with respect to t for a cleaner output
pl_collected = collect_expansion(pl_z2, t)

print("\nAfter Z2 replacement and Collect[%, t]:")
print("PL(t, w) =", pl_collected)
