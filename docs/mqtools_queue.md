# Module: `mqtools.queue`

**Required Modules:** `mqtools.queue`, `os`, `tempfile`

The `mqtools.queue` module implements the disk-backed data structures for large-scale breadth-first search (BFS) state-space exploration. It manages serialized states directly on disk to bypass memory limitations when evaluating states at fixed $N$ and $\text{dim}(\mathcal{H}_{H})$.

*Note: All functions and classes include native Python docstrings accessible via the `help()` function.*

## Class: `DiskQueue`

The `DiskQueue` class implements a disk-backed queue for BFS level-order traversals.

### `__init__`

The constructor allocates binary files within a specified directory: one representing the current level of exploration and one for accumulating the descendant states.

The initialization establishes the discrete state-space levels governed by fixed values of $N$ and $\text{dim}(\mathcal{H}_{H})$. We denote the set of states at the current depth $d$ as $\mathcal{Q}^{(d)}_{\text{current}}$, and the descendants forming the next layer as $\mathcal{Q}^{(d+1)}_{\text{next}}$. The constructor prepares the initial condition:
\begin{equation}
\mathcal{Q}_{\text{next}} = \emptyset, \quad \mathcal{Q}_{\text{current}} = \emptyset \, .
\end{equation}

**Arguments:**
- `directory` (`str`): The directory to store the queue files.
- `n_val` (`int`): Central node rank.
- `hb` (`int`): Higgs branch dimension.

**Example Usage:**
```python
import os
import tempfile
from mqtools.queue import DiskQueue

temp_dir = tempfile.mkdtemp()
queue = DiskQueue(directory=temp_dir, n_val=4, hb=10)
print(f"Queue directory created: {os.path.exists(temp_dir)}")
print(f"Initial length: {len(queue)}")
```
**Output:**
```
Queue directory created: True
Initial length: 0
```

### `enqueue`

This method writes a new state into the subsequent BFS layer. It serializes the state to disk and increments the internal state counter.

For a generated state $s$, the method performs the union operation into the descendant layer:
\begin{equation}
\mathcal{Q}^{(d+1)}_{\text{next}} \to \mathcal{Q}^{(d+1)}_{\text{next}} \cup \{ s \} \, .
\end{equation}
The internal state tracks the cardinality $|\mathcal{Q}^{(d+1)}_{\text{next}}|$.

**Arguments:**
- `item` (`Any`): The item to add to the next layer queue.

**Example Usage:**
```python
queue.enqueue({"node": 1, "data": "A"})
queue.enqueue({"node": 2, "data": "B"})
queue.enqueue({"node": 3, "data": "C"})
queue.enqueue({"node": 4, "data": "D"})
queue.enqueue({"node": 5, "data": "E"})
print(f"Length after enqueue: {len(queue)}")
```
**Output:**
```
Length after enqueue: 5
```

### `swap_layers`

This method advances the BFS depth. It rotates the file handles, deleting the exhausted current layer and renaming the subsequent layer file to become the new active layer.

The method performs the discrete level transition $d \to d+1$ via the replacement:
\begin{equation}
\mathcal{Q}^{(d+1)}_{\text{current}} = \mathcal{Q}^{(d+1)}_{\text{next}}, \quad \mathcal{Q}^{(d+2)}_{\text{next}} = \emptyset \, .
\end{equation}
It evaluates the condition $|\mathcal{Q}^{(d+1)}_{\text{current}}| > 0$ to determine if the traversal continues.

**Example Usage:**
```python
has_items = queue.swap_layers()
print(f"Swap successful (items exist): {has_items}")
```
**Output:**
```
Swap successful (items exist): True
```

### `fetch_batch`

This method retrieves a continuous subset of states from the current processing layer. It sequentially reads the current file until an `EOFError` is encountered.

Let $b$ denote the batch size. We extract a subset $\mathcal{B} \subset \mathcal{Q}^{(d)}_{\text{current}}$ such that $|\mathcal{B}| \leq b$, and subsequently update the active layer:
\begin{equation}
\mathcal{Q}^{(d)}_{\text{current}} \to \mathcal{Q}^{(d)}_{\text{current}} \setminus \mathcal{B} \, .
\end{equation}

**Arguments:**
- `batch_size` (`int`): The maximum number of items to fetch.

**Example Usage:**
```python
batch1 = queue.fetch_batch(2)
print(f"Batch 1 (size 2): {batch1}")

batch2 = queue.fetch_batch(2)
print(f"Batch 2 (size 2): {batch2}")

batch3 = queue.fetch_batch(2)
print(f"Batch 3 (size 2, only 1 left): {batch3}")
```
**Output:**
```
Batch 1 (size 2): [{'node': 1, 'data': 'A'}, {'node': 2, 'data': 'B'}]
Batch 2 (size 2): [{'node': 3, 'data': 'C'}, {'node': 4, 'data': 'D'}]
Batch 3 (size 2, only 1 left): [{'node': 5, 'data': 'E'}]
```

### `cleanup`

This method closes all file handles and deletes the binary files from the disk.

It implements the strict annihilation of both state sets:
\begin{equation}
\mathcal{Q}_{\text{current}} = \emptyset, \quad \mathcal{Q}_{\text{next}} = \emptyset \, .
\end{equation}

**Example Usage:**
```python
queue.cleanup()
print("Done.")
```
**Output:**
```
Done.
```
