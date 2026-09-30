# Module: `mqtools.generation_worker`

**Required Modules:** `mqtools.generation.worker`, `mqtools.core`, `mqtools.quiver`, `networkx`

The `mqtools.generation_worker` module provides the routines required to generate and persist the landscape of quiver gauge theories through Kraft--Procesi subtractions. It implements parallelizable search algorithms that iterate over candidate quivers, apply deformations, and record the resulting network of theories into a directed graph database.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

### `get_quiver_id`

Generates a unique string identifier for a given quiver $\mathcal{Q}$ using the Weisfeiler--Lehman graph hashing algorithm.

The identifier is evaluated on the underlying quiver graph $G = (\mathcal{V}, \mathcal{E})$. Each node $v \in \mathcal{V}$ is assigned its rank $N_v$, and each edge $e = (v, v') \in \mathcal{E}$ is assigned its multiplicity $w_e$. The hash uniquely identifies the isomorphism class of the quiver:
\begin{equation}
    \text{id}(\mathcal{Q}) = \text{WL-Hash}\Big(G, \{N_v\}_{v \in \mathcal{V}}, \{w_e\}_{e \in \mathcal{E}}\Big)
\end{equation}

**Arguments:**
- `q` (`Quiver`): The quiver object.

**Example Usage:**
```python
from mqtools.core import QuiverNode
from mqtools.quiver import Quiver
from mqtools.generation_worker import get_quiver_id

nodes = [
    QuiverNode(rank=1, algebra="U"),
    QuiverNode(rank=2, algebra="U"),
    QuiverNode(rank=3, algebra="U")
]
edges = [(0, 1, 1), (1, 2, 1)]
q = Quiver(node_list=nodes, edges_list=edges)

qid = get_quiver_id(q)
print(f"Quiver ID: {qid}")
```
*Output:*
```text
Quiver ID: 18accab9f60333a80c422eea3800ea33
```

### `save_database_graph`

Persists a directed graph containing the explored quiver network into a JSON file. The function writes the graph data $G$ to a temporary file before atomically replacing the target destination file to prevent corruption from concurrent access.

**Arguments:**
- `graph` (`nx.DiGraph`): The directed graph to save.
- `filename` (`str`): The path for the output JSON file.

**Example Usage:**
```python
import networkx as nx
from mqtools.generation_worker import save_database_graph

g = nx.DiGraph()
g.add_node("18accab9f60333a80c422eea3800ea33", rank=[1,2,3], dimHB=5)

save_database_graph(g, "test_db.json")
```
*Output:*
```text
Saved DB to test_db.json
```

### `load_database_graph`

Retrieves a directed graph representation of the quiver network from a JSON database file. If the requested file does not exist, it initializes and returns an empty directed graph.

**Arguments:**
- `filename` (`str`): The path to the input JSON file.

**Example Usage:**
```python
from mqtools.generation_worker import load_database_graph

g_loaded = load_database_graph("test_db.json")
print(f"Loaded DB nodes: {g_loaded.number_of_nodes()}")
```
*Output:*
```text
Loaded DB nodes: 1
```

### `load_visited_ids`

Extracts the set of all unique quiver identifiers (node IDs) previously processed and stored in the database. It streams the JSON file directly, bypassing the full instantiation of the `networkx` graph to minimize memory usage.

\begin{equation}
    \mathcal{I}_{\text{visited}} = \{ \text{id}(\mathcal{Q}_i) \,|\, \mathcal{Q}_i \in \text{database} \}
\end{equation}

**Arguments:**
- `filename` (`str`): The path to the input JSON file.

**Example Usage:**
```python
from mqtools.generation_worker import load_visited_ids

visited_ids = load_visited_ids("test_db.json")
print(f"Visited IDs: {len(visited_ids)}")
```
*Output:*
```text
Visited IDs: 1
```

### `process_hb_seeds`

Executes the breadth-first search of quiver deformations for a specific Higgs branch dimension $d_H$. It receives a set of initial seed quivers and applies Kraft--Procesi subtractions. 

The search imposes a strict condition that any daughter quiver $\widetilde{\mathcal{Q}}$ obtained via a subtraction $\mathcal{Q} \to \widetilde{\mathcal{Q}}$ must preserve the Higgs branch dimension, $d_H(\widetilde{\mathcal{Q}}) = d_H(\mathcal{Q}) = d_H$, and be classified as a "Good" theory. The exploration allows for tunneling through intermediate non-star-shaped quivers up to a specified recursion depth $D$. A new state is permanently recorded in the database if it satisfies the physical constraints and recovers a star-shaped topology.

\begin{equation}
    \mathcal{Q}_{k+1} \in \text{Deform}(\mathcal{Q}_k) \quad \text{subject to} \quad d_H(\mathcal{Q}_{k+1}) = d_H \quad \text{and} \quad \text{class}(\mathcal{Q}_{k+1}) = \text{Good}
\end{equation}

**Arguments:**
- `n_val` (`int`): Central node rank.
- `hb` (`int`): Higgs branch dimension.
- `seeds` (`List[Quiver]`): List of seed quivers.
- `current_max_depth` (`int`): Maximum recursion depth for non-star quivers.
- `output_dir` (`str`): Directory to save database files.

**Example Usage:**
```python
from mqtools.generation_worker import process_hb_seeds

out_msg = process_hb_seeds(
    n_val=2, 
    hb=-5, 
    seeds=[q], 
    current_max_depth=1, 
    output_dir="."
)
print(out_msg)
```
*Output:*
```text
  HB=-5: Processed 1 items. Saved to ./dataquiver_hb-5.json.
```

### `expand_batch`

Parallelizes the generation process by expanding a batch of quivers across multiple CPU cores. It iterates through the batch of candidates, identifies valid subtractions that preserve the Higgs branch dimension $d_H$ and yield "Good" theories, and returns a structured record of the transitions.

The resulting records distinguish between transitions that immediately arrive at a valid star-shaped quiver ("star" transitions) and those that traverse a non-star-shaped intermediate geometry ("tunnel" transitions). The depth of the non-star-shaped chain is monitored, terminating if it exceeds the maximum allowed depth $D_{\text{max}}$.

\begin{equation}
    \Delta(\mathcal{Q}) = \{ \widetilde{\mathcal{Q}} \mid \widetilde{\mathcal{Q}} \leftarrow \mathcal{Q}, \, d_H(\widetilde{\mathcal{Q}}) = d_H, \, \text{depth}(\widetilde{\mathcal{Q}}) < D_{\text{max}} \}
\end{equation}

**Arguments:**
- `batch_data` (`Tuple`): Data packet containing `(quivers_with_meta, n_val, hb_val, max_depth)`.

**Example Usage:**
```python
from mqtools.generation_worker import expand_batch

batch_data = ([(q, 0, None, "")], 2, -5, 1)
batch_results = expand_batch(batch_data)
print(f"Number of generated descendants: {len(batch_results)}")
```
*Output:*
```text
Number of generated descendants: 0
```
