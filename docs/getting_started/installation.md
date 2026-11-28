# Installation

`mqtools` requires **Python 3.13 or newer** and relies on `numba`, `sympy`, `numpy`, `scipy`, `networkx`, `matplotlib`, `psutil`, and `tqdm` for JIT-compiled monopole evaluation, symbolic series manipulation, root-lattice linear algebra, graph isomorphism testing, and quiver visualization.

---

## Installing with `uv` (Recommended)

The repository is configured as a `uv`-managed project via `pyproject.toml` and `uv.lock`. From the repository root, synchronize the virtual environment (`.venv/`) and install `mqtools` in editable mode along with all runtime and development dependencies:

```bash
uv sync --all-extras
```

To execute any script or test suite inside the managed environment without activating `.venv/` by hand, run:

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

| Package | Group | Role in `mqtools` |
| :--- | :--- | :--- |
| `numba` | Runtime | Multi-threaded `@njit` kernels for leaf-peeling transfer matrices, flat-slab dynamic programming, depth-first monopole search, and McKay canonical multigraph enumeration. |
| `sympy` | Runtime | Symbolic Laurent polynomials, plethystic operators ($\mathrm{PE}$, $\mathrm{PL}$), rational Padé resummation, and Weyl residue integration. |
| `numpy` | Runtime | Cartan matrices, root/weight lattice transformations, and integer polynomial convolution. |
| `scipy` | Runtime | Linear algebra and combinatorial optimization in high-rank weight spaces. |
| `networkx` | Runtime | Underlying multigraph storage, Weisfeiler--Lehman hashing, VF2 subgraph/automorphism matching, and cut-vertex decomposition. |
| `matplotlib` | Runtime | Rendering quiver topologies, root/weight space projections, and Hasse diagrams. |
| `psutil` | Runtime | Available-memory inspection for soft-ceiling dynamic programming fallbacks and `PolySeries` safety guards. |
| `tqdm` | Runtime | Progress bars for multi-worker star quiver, connected quiver, and deformation database pipelines. |
| `ipykernel` / `ipywidgets` | Runtime | Named Jupyter kernel support and interactive spine inspection in notebooks. |
| `pytest` / `ruff` / `debugpy` / `py-spy` | `dev` | Automated unit test suite, Google-style linting and code-block formatting, debugging, and sampling profilers (`uv sync --group dev` or `pip install -e ".[dev]"`). |
| `mkdocs-material` | `docs` | Building and serving the MathJax-enabled HTML documentation suite (`uv sync --group docs` or `pip install -e ".[docs]"`). |
| `pandas` | `dataframe` / `pandas` | Optional tabular export via `QuiverDatabase.to_dataframe()` (`uv sync --group dataframe` or `pip install -e ".[dataframe]"`). |

---

## Building & Verifying the Documentation Locally

After installing the `docs` dependency group (`uv sync --group docs` or `pip install -e ".[docs]"`), preview the documentation site with live reloading at `http://127.0.0.1:8000`:

```bash
uv run mkdocs serve
```

To run the automated test suite and verify a strict MkDocs build locally:

```bash
uv run pytest
uv run mkdocs build --strict
```
