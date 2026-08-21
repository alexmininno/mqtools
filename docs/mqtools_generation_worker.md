# Module: `mqtools.generation_worker`

## Function `expand_batch`

**Signature:** `expand_batch(batch_data)`


Expands a batch of quivers by finding valid subtractions.
Args:
    batch_data: columns containing (quiver_list, n_val, hb_val, max_depth)
    quiver_list is list of tuples: (quiver, depth, ancestor_id, path_str)

Returns:
    results: List of dicts with keys:
        - type: "star" or "tunnel"
        - res_q: The resulting quiver
        - parent_id: ID of the parent (or ancestor if coming from tunnel)
        - edge_info: (deformation_name, multiplier) or None

        For "tunnel" type, also includes:
        - new_depth
        - ancestor_id
        - new_path_str


#### Example
```python
from mqtools.generation_worker import expand_batch
output = expand_batch(batch_data=None)
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (cannot unpack non-iterable NoneType object). It has been documented without execution output.*
```

## Function `get_quiver_id`

**Signature:** `get_quiver_id(q: mqtools.quiver.Quiver) -> str`

Generate a unique ID based on graph structure, ranks, and edge weights.

#### Example
```python
from mqtools.generation_worker import get_quiver_id
output = get_quiver_id(q=Quiver(node_list=[2, 1, 1, 1, 1], edges_list=[(0,1), (0,2), (0,3), (0,4)]))
```
**Output:**
```
'd0901f483cf1eb7a41c231b2f544b674'
```

## Function `load_database_graph`

**Signature:** `load_database_graph(filename: str) -> networkx.classes.digraph.DiGraph`

#### Example
```python
from mqtools.generation_worker import load_database_graph
output = load_database_graph(filename='docs/index.md')
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Expecting value: line 1 column 1 (char 0)). It has been documented without execution output.*
```

## Function `load_visited_ids`

**Signature:** `load_visited_ids(filename: str) -> set`


Efficiently load only the node IDs from a JSON graph file.
Avoids constructing the full NetworkX graph to save memory.


#### Example
```python
from mqtools.generation_worker import load_visited_ids
output = load_visited_ids(filename='docs/index.md')
```
**Output:**
```
set()
```

## Function `process_hb_seeds`

**Signature:** `process_hb_seeds(n_val, hb, seeds, current_max_depth, output_dir)`


Worker function to process seeds for a specific (N, HB).
Args:
    n_val: Central Node Rank
    hb: Higgs Branch Dimension
    seeds: List of seed Quivers
    current_max_depth: Maximum recursion depth for non-star quivers
    output_dir: Directory to save database files


#### Example
```python
from mqtools.generation_worker import process_hb_seeds
output = process_hb_seeds(n_val=2, hb=2, seeds=[], current_max_depth=None, output_dir='docs')
```
**Output:**
```
'  HB=2: No seeds to process.'
```

## Function `save_database_graph`

**Signature:** `save_database_graph(graph: networkx.classes.digraph.DiGraph, filename: str)`

#### Example
```python
from mqtools.generation_worker import save_database_graph
output = save_database_graph(graph=nx.DiGraph(), filename='docs/index.md')
```
**Output:**
```
*Note: The automated mock generator could not provide the specific input required to execute this function (Object of type QuiverNode is not JSON serializable). It has been documented without execution output.*
```
