# ML Strategy: Inverse Quiver Deformations (Generative Regression)

## 1. The Challenge

**Problem**: Given a "daughter" quiver $Q'$ (which is the result of a deformation/subtraction from a parent $Q$), can we reconstruct the parent $Q$?

**Why is it hard?**
- **Many-to-One**: Multiple parents can decay into the same daughter. The inverse mapping is not unique.
- **Dimensionality Change**: The parent $Q$ often has more nodes and edges than $Q'$. A simple fixed-size regression cannot output a variable-sized graph.
- **Discrete Structure**: Quivers are defined by integer ranks and binary/integer adjacency matrices.

## 2. The Solution: Generative Regression with Ghost Nodes

Instead of treating this as a classification problem (which limits us to a fixed set of known "seeds"), we treat it as a **Generative Regression** problem.

### Key Innovation: Ghost Nodes
To handle the variable size of the parent graph, we pad the daughter graph with "Ghost Nodes" (nodes with rank 0) to match the maximum possible size of the parent.
- **Input**: Daughter Quiver + $K$ Ghost Nodes.
- **Output**: Predict the new ranks and adjacency matrix for *all* nodes (Real + Ghost).

The model learns to:
1.  **Activate** specific ghost nodes (give them non-zero rank).
2.  **Rewire** the connections (predict new adjacency values) between real and ghost nodes.

### 2. Architecture: Graph Neural Network (GNN)

We use a **GNN** (specifically, a custom encoder-decoder architecture) to process the topological information.

- **Encoder**: A Graph Isomorphism Network (GIN) extracts high-level structural features from the input daughter quiver.
- **Decoder**: A Multi-Layer Perceptron (MLP) takes the graph embedding and the individual node embeddings to predict:
    - **Rank Vector**: Continuous values for every node (representing the parent ranks).
    - **Adjacency Matrix**: Continuous values for every edge pair (representing connection strength).

## 3. Training Strategy

### Loss Function
We train using a combination of Multi-class Cross Entropy (or MSE for regression) and structural constraints.
Currently, we use **MSE (Mean Squared Error)** on the ranks and adjacency entries, treating the problem as a continuous regression.
- **Post-Processing**: The continuous outputs are rounded to the nearest integers to recover the discrete quiver structure.

### Data Generation
- We generate a massive database of (Parent $\to$ Daughter) pairs using `generate_star_db.py`.
- We invert these pairs to create (Daughter $\to$ Parent) training examples.

## 4. Why this approach?
- **Generalization**: Unlike classification, this model can predict *unseen* parent structures.
- **Flexibility**: The "Ghost Node" strategy allows the model to "grow" the graph size dynamically up to a limit.
- **Precision**: By predicting the exact ranks and edges, we recover the full physical theory, not just a label.
