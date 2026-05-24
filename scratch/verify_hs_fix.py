
import sys
import os

# Add the mqtools path
sys.path.append(os.getcwd())

from mqtools.quiver import Quiver
from mqtools.core import QuiverNode
from mqtools.hilbert_series.branches.coulomb import hilbert_series_coulomb

# Quiver details from user
ranks = [[2, False], [1, False], [2, False], [2, False]]
adj = [
    [0, 0, 1, 1],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
    [1, 1, 1, 0]
]

nodes = [QuiverNode(rank=r[0], is_flavor=r[1]) for r in ranks]
edges = []
for i in range(len(adj)):
    for j in range(i + 1, len(adj)):
        if adj[i][j] > 0 and adj[i][j] != float('inf'):
            edges.append((i, j, int(adj[i][j])))

q = Quiver(nodes, edges)

# Compute HS Coulomb with and without gauge fix
hs_fixed = hilbert_series_coulomb(q, order=5, gauge_fix=True, as_list=True)
hs_raw = hilbert_series_coulomb(q, order=5, gauge_fix=False, as_list=True)

print(f"HS Fixed (length {len(hs_fixed)}): {hs_fixed}")
print(f"HS Raw   (length {len(hs_raw)}):   {hs_raw}")

# Let's manually check the "division by 1-t"
# hs_fixed[e] = hs_raw[e] - hs_raw[e-2]
manual_fixed = []
for e in range(len(hs_raw)):
    if e < 2:
        manual_fixed.append(hs_raw[e])
    else:
        manual_fixed.append(hs_raw[e] - hs_raw[e-2])

print(f"Manual Fixed: {manual_fixed}")
print(f"Match: {hs_fixed == manual_fixed}")
