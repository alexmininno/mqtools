# QuiverFI: ML & Graph Analysis for Quiver Gauge Theories

**QuiverFI** is a Python framework designed for the generation, deformation, and analysis of **Quiver Gauge Theories** in high-energy physics. It provides tools to classify quivers, perform physical deformations (subtractions), and visualize the relationships between different theories using **Hasse** and **Deformer** diagrams.

## 🚀 Features

- **Quiver Representation**: core `Quiver` and `QuiverNode` classes with support for ranks, flavors, and edges.
- **Physical Classification**: automatic classification of quivers as "Good", "Bad", or "Ugly".
- **Database Generation**:
  - `StarQuiverDatabase`: generate star-shaped quivers with partitions.
  - `E8QuiverDatabase`, `E7QuiverDatabase`: specific databases for exceptional algebras.
- **Deformation Logic**:
  - `QuiverSubtraction`: subtract finite/affine subquivers (Higgs Branch RG flows).
  - `QuiverDeformer`: general deformation engine supporting multipliers.
- **Visualizations**:
  - `HasseDiagram`: visualize the hierarchy of theories under subtraction.
  - `DeformerDiagram`: explore the space of deformations.
  - Interactive plots using `matplotlib` and `networkx`.

## 📦 Installation

This package is designed to be used as a local Python module.

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/mqtools.git
    cd mqtools/Code/Alessandro
    ```

2.  **Run the automated installer**:
    ```bash
    bash install.sh
    ```
    *This creates the `mqtools_venv` virtual environment and installs all required dependencies.*

3.  **Activate the environment**:
    ```bash
    source mqtools_venv/bin/activate
    ```

## 🛠 Usage

### 1. Basic Quiver Creation

```python
from mqtools import Quiver, QuiverNode

# Define nodes with ranks
nodes = [QuiverNode(1), QuiverNode(2), QuiverNode(1)]
# Define edges (u, v, weight)
edges = [(0, 1, 1), (1, 2, 1)]

q = Quiver(nodes, edges)
print(q.classify_quiver())  # Output: 'Good', 'Bad', or 'Ugly'
q.plot()
```

### 2. Using Databases

```python
from mqtools.generation.dynkin import AffineDynkinQuivers

# Get Affine E8 Quiver
e8 = AffineDynkinQuivers.get_e8()
print(f"E8 dimHB: {e8.dimHB()}")
```

### 3. Hasse Diagram

```python
from mqtools import HasseDiagram

hd = HasseDiagram(e8)
hd.build(rank_limit=8, max_depth=3)
hd.plot(layout="hierarchical")
```

## 📂 Project Structure

- `mqtools/`: Main package source code.
    - `core.py`: Basic `QuiverNode` definitions.
    - `quiver.py`: Main `Quiver` class and physics logic.
    - `generation/`: Modules for `StarQuiverDatabase`, `TSU`, `Dynkin` factories.
    - `deformation/`: Logic for `QuiverSubtraction` and `QuiverDeformer`.
    - `diagrams/`: `HasseDiagram` and `DeformerDiagram` implementations.
    - `ml/`: Machine Learning models, training scripts, and datasets.
- `notebooks/`: Jupyter Notebooks (`.ipynb`) and Mathematica (`.nb`) files.
- `scripts/`: Standalone utilities (e.g. `generate_star_db.py`).
- `databases/`: Raw JSON/Pickle databases.

## 📄 Documentation

For more detailed documentation, checking the `docs/` folder:
- [Workflow Guide](docs/ml_workflow.md)
- [Code Reference](docs/code_reference.md)
