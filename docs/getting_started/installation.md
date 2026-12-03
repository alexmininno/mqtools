# Installation

`mqtools` requires **Python 3.13 or newer**, and relies on `numba`, `sympy`, `numpy`, `scipy`, `networkx`, `matplotlib`, `psutil`, and `tqdm` to compile monopole sums, manipulate symbolic power series, perform root-lattice linear algebra, test graph isomorphisms, and plot quivers and Hasse diagrams.

---

## Installing with `uv` (Recommended)

The repository is managed with `uv` through `pyproject.toml` and `uv.lock`. From the repository root, we can synchronize `.venv/` and install `mqtools` in editable mode together with all required and optional packages by running:

```bash
uv sync --all-extras
```

To run any script or test inside this environment without activating `.venv/` manually, we can use `uv run`:

```bash
uv run python -c "import mqtools as mq; print(mq.t_su(3))"
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

## Installing with `venv` and `pip`

If `uv` is not installed, one can create a Python 3.13+ environment with `venv` and install the package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## Registering the Jupyter Kernel

In order to render HTML quiver tables, typeset LaTeX Hilbert series, and display Matplotlib figures inside the `tutorials/` notebooks, we register the project environment as a named IPython kernel:

```bash
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

When opening any notebook in JupyterLab, VS Code, or Antigravity, select the **Python 3 (mqtools)** kernel.

---

## Dependency Specification

The core dependencies and optional dependency groups declared in `pyproject.toml` are summarized below.

| Package | Group | Role in `mqtools` |
| :--- | :--- | :--- |
| `numba` | Core | Multi-threaded `@njit` kernels for leaf-stripping transfer matrices, flat-slab dynamic programming, depth-first monopole sums, and isomorphism-free McKay multigraph enumeration. |
| `sympy` | Core | Symbolic Laurent polynomials, plethystic operators ($\mathrm{PE}$, $\mathrm{PL}$), rational Padé resummation, and Weyl residue integration. |
| `numpy` | Core | Cartan matrices, root and weight lattice basis transformations, and multi-dimensional integer polynomial convolution. |
| `scipy` | Core | Sparse and dense linear algebra together with combinatorial optimization in high-rank weight spaces. |
| `networkx` | Core | Multigraph storage, Weisfeiler--Lehman isomorphism hashing, VF2 subgraph and automorphism matching, and cut-vertex decomposition. |
| `matplotlib` | Core | Plotting quiver topologies, two-dimensional root and weight space projections, and Hasse or deformation diagrams. |
| `psutil` | Core | Available-memory checks for dynamic programming limits and `PolySeries` memory bounds. |
| `tqdm` | Core | Progress bars for multi-worker star quiver, connected quiver, and deformation database searches. |
| `ipykernel` / `ipywidgets` | Core | Named Jupyter kernel support and interactive spine plots in notebooks. |
| `pytest` / `ruff` / `debugpy` / `py-spy` | `dev` | Unit tests, Google-style linting and formatting, debugging, and sampling profilers (`uv sync --group dev` or `pip install -e ".[dev]"`). |
| `mkdocs-material` | `docs` | Building and serving the MathJax HTML documentation (`uv sync --group docs` or `pip install -e ".[docs]"`). |
| `pandas` | `dataframe` / `pandas` | Optional tabular conversion with `QuiverDatabase.to_dataframe()` (`uv sync --group dataframe` or `pip install -e ".[dataframe]"`). |

---

## Building & Verifying the Documentation Locally

After installing the `docs` group (`uv sync --group docs` or `pip install -e ".[docs]"`), we can preview the documentation site with live reloading at `http://127.0.0.1:8000`:

```bash
uv run mkdocs serve
```

To run the unit tests and verify that the MkDocs site builds without errors in strict mode, run:

```bash
uv run pytest
uv run mkdocs build --strict
```
