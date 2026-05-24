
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

# Create nodes
nodes = [QuiverNode(rank=r[0], is_flavor=r[1]) for r in ranks]

# Create edges
edges = []
for i in range(len(adj)):
    for j in range(i + 1, len(adj)):
        if adj[i][j] > 0 and adj[i][j] != float('inf'):
            edges.append((i, j, int(adj[i][j])))

q = Quiver(nodes, edges)

print(f"Classification: {q.classify_quiver()}")
print(f"dimCB: {q.dimCB()}")
print(f"dimHB: {q.dimHB()}")

# Compute HS Coulomb
# Let's use order 30 to get 31 elements if we only look at integer powers,
# OR if the user's list IS the output of hilbert_series_coulomb(order=15).
hs = hilbert_series_coulomb(q, order=15, as_list=True)
print(f"HS Coulomb (order 15, length {len(hs)}): {hs}")

user_hs = [1, 2, 14, 42, 135, 370, 960, 2250, 5082, 10702, 21672, 41930, 78372, 141344, 247968, 422704, 703780, 1145025, 1825620, 2854590, 4386755, 6629270, 9865914, 14471039, 20937644, 29907728, 42201079, 58871709, 81223454, 110926682, 149977241]
print(f"Match length: {len(hs) == len(user_hs)}")
if len(hs) == len(user_hs):
    print(f"Identical: {hs == user_hs}")
else:
    print(f"First few elements of user_hs: {user_hs[:len(hs)]}")
