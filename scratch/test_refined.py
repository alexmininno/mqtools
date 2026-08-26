import sys
import sympy as sp
from mqtools.quiver import Quiver, QuiverNode
from mqtools.hilbert_series.branches.coulomb_sub import hilbert_series_coulomb

q = Quiver([
    QuiverNode(rank=2),  # 0
    QuiverNode(rank=2),  # 1
    QuiverNode(rank=1),  # 2
    QuiverNode(rank=1),  # 3
    QuiverNode(rank=1),  # 4
    QuiverNode(rank=1),  # 5
], [(0, 1, 1), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)])

vals = hilbert_series_coulomb(
    q,
    order=1,
    refined=True,
    as_list=False,
    double_charge=False,
)

print("Return from hilbert_series_coulomb refined:")
print(sp.simplify(vals.subs({s: 1 for s in vals.free_symbols if str(s).startswith('z')})))

vals_un = hilbert_series_coulomb(
    q,
    order=1,
    refined=False,
    as_list=False,
    double_charge=False,
)
print("Return from hilbert_series_coulomb unrefined:")
print(vals_un)
