# Future ML Strategies: The Inverse Quiver Problem

This document outlines strategies for reconstructing "parent" quivers from "daughter" quivers using a combination of deterministic physics and Machine Learning.

## 1. The Inverse Problem as a Search Tree

The core challenge is that the mapping is **one-to-many**: a single child can be reached from a parent (or multiple different parents) via many different deformations. 

As noted in the Affine E8 case:
- A single parent-child transition can occur in **7+ different ways** (using different templates or anchors).
- The "rebalancing node" in the child is not uniquely identifiable; any node could potentially be the one that was added for rebalancing.

### Decision: Direct Prediction $\to$ Guided Search
We stop trying to make the ML "calculate" the parent in one shot. Instead, we frame it as a **Guided Search** problem (similar to AlphaGo or move prediction in Chess).

1.  **Action Space**: $(Template, Multiplier, AnchorNode)$.
2.  **Inverse Deformer (Deterministic)**: A tool that takes a child $C$ and generates ALL physically valid "proposal parents" $P'_i$ by iterating over the action space and applying the inverse deformation logic.
3.  **The ML Role (The Heuristic)**:
    - **Policy Head**: Predicts which actions are most likely to lead back to a "Seed" quiver (like E8, A, D, etc.).
    - **Value Head**: Scores a proposed parent $P'_i$ on its "elegance" or "seed-proximity".

## 2. Updated Strategies

### A. Policy-Based Tree Search (MCTS / BFS)
Instead of regression, we use a **Graph-Policy Net**.
- **Input**: Current Quiver $C$.
- **Output**: Probability distribution over all possible nodes and templates.
- **Verification**: If we have 10 nodes and 10 templates, we have 100 potential "Reversed Steps". The Net just tells us which of these 100 to check first.

### B. "Universal Lattice" Delta Learning (Option 1 Refined)
If we want to use Delta Learning, we must fix the representation.
- **The Mesh**: Define a sufficiently large and symmetric "Super-Quiver" (e.g., a large Dynkin-like lattice).
- **The Task**: Predict binary masks or rank offsets on this fixed lattice.
- **Benefit**: This bypasses the disappearing node problem by always having a fixed "slot" for every potential node.

## 3. Implementation Roadmap

1.  **`mqtools.deformation.InverseDeformer`**: Implement the deterministic logic to "undue" a subtraction given $(T, m, node)$.
2.  **Dataset Update**: Modify `ml/dataset.py` to store $(C, P, Action)$ triplets.
3.  **Heuristic GNN**: Train a model to classify the *template* and *node* used in the last forward step.
