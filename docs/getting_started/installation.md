# Installation

`mqtools` requires **Python 3.13 or newer** and relies on `sympy`, `numpy`, `scipy`, `networkx`, and `matplotlib` for symbolic series manipulation, root-lattice linear algebra, graph isomorphism testing, and quiver visualization.

---

## Installing with `uv` (Recommended)

The repository is configured as a `uv`-managed project via `pyproject.toml` and `uv.lock`. From the repository root, synchronize the virtual environment (`.venv/`) and install `mqtools` in editable mode along with all runtime and development dependencies:

```bash
uv sync --all-extras
```

To execute any script or test suite inside the managed environment without manually activating the virtual environment:

```bash
uv run python -c "import mqtools as mq; print(mq.t_su(3))"
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

## Installing with `venv` and `pip`

If `uv` is not installed, create a standard Python 3.13+ virtual environment and install the package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## Registering the Jupyter Kernel

Interactive rendering of quiver HTML summary tables, LaTeX Hilbert series, and multi-panel Matplotlib figures in the `tutorials/` notebooks requires registering the project's virtual environment as a named IPython kernel:

```bash
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

When opening any notebook in JupyterLab, VS Code, or Antigravity, select the **Python 3 (mqtools)** kernel.

---

## Dependency Specification

Runtime and development dependencies declared in `pyproject.toml`:

| Package | Version Constraint | Role in `mqtools` |
| :--- | :--- | :--- |
| `sympy` | `>= 1.14.0` | Symbolic Laurent polynomials, plethystic operators ($\mathrm{PE}$, $\mathrm{PL}$), rational Padé resummation, and Weyl residue integration. |
| `numpy` | `>= 2.4.1` | Cartan matrices, root/weight lattice transformations, and fast integer polynomial convolution. |
| `scipy` | `>= 1.17.0` | Sparse linear algebra and combinatorial optimization in high-rank weight spaces. |
| `networkx` | `>= 3.6.1` | Underlying multigraph storage, Weisfeiler--Lehman hashing, VF2 subgraph/automorphism matching, and cut-vertex decomposition. |
| `matplotlib` | `>= 3.10.8` | Rendering quiver topologies, root/weight space projections, and Hasse diagrams. |
| `tqdm` | `>= 4.67.3` | Progress bars for multi-worker star quiver and deformation database pipelines. |
| `plotly` / `ipywidgets` | `>= 6.5.2` / `>= 8.1.8` | Interactive Hasse diagram and spine inspection widgets in Jupyter notebooks. |
| `mkdocs-material` | `>= 9.7.6` (dev) | Building and serving the MathJax-enabled HTML documentation suite. |

---

## Building the Documentation Locally

To preview the documentation site with live reloading at `http://127.0.0.1:8000`:

```bash
uv run mkdocs serve
```

To run a strict build check that verifies all internal Markdown links and navigation targets:

```bash
uv run mkdocs build --strict
```
