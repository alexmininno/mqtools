import mqtools
from mqtools.generation.merging import TRhoSigmaMerger
from mqtools.physics import classify_quiver, _compute_node_excess

q = TRhoSigmaMerger.merge([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], central_node_type="USp")
print(f"Quiver Classification: {classify_quiver(q)}")
for i, node in q.graph.nodes(data=True):
    d = node['data']
    print(f"Node {i}: {d.algebra}({d.N}) - Excess: {_compute_node_excess(q, i)}")
