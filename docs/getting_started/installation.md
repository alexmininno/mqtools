# Installation

`mqtools` requires Python `3.13` or newer on Linux and macOS workstations, where all numerical and graph libraries install from prebuilt binary wheels. Since evaluating the monopole formula on a Coulomb branch $\mathcal{M}_C(Q)$ sums conformal dimensions $\Delta(\vec{m})$ over GNO magnetic charge lattices, the package compiles its lattice transfer matrices and flat-slab dynamic programs into native machine code through Numba. Here, $\vec{m}$ labels the Weyl-chamber magnetic flux sectors of $G$. Symbolic Laurent series in the fugacities $(t, \vec{z})$ (including Molien--Weyl residue integrals on $\mathcal{M}_H(Q)$ and plethystic logarithms $\mathrm{PL}$) operate over arbitrary-precision rational coefficients, whereas root and weight projections use integer Cartan matrices. We summarize each required scientific library and extra dependency group in the specification table below. Let us first set up an isolated virtual environment from the repository root so that the compiled Numba kernels and symbolic modules match the pinned versions in the lockfile. Two standard setup procedures are available depending on local workstation tooling.

---

## 1. Installing with `uv` (Recommended)

From the repository root, a single synchronization command builds the editable environment together with all testing and documentation groups:

```bash
uv sync --all-extras
```

Commands then run inside the project environment without manual shell activation. Evaluating the self-mirror linear quiver $T[\mathrm{SU}(3)]$, for example, prints $(1)-(2)-[\mathrm{U}(3)]$ with $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 3$ and vanishing Gaiotto--Witten excesses $e_i = 0$.

```bash
uv run python -c "import mqtools as mq; print(mq.t_su(3))"
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

## 2. Installing with `venv` and `pip`

On clusters where `uv` is absent, Python's standard `venv` module builds the same editable installation from `pyproject.toml`. Four shell commands initialize the environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 3. Registering the Jupyter Kernel

Notebook sessions in `mqtools` provide rich algebraic formatting beyond plain ASCII output in a terminal window. In particular, `Quiver` instances display HTML tables of Cartan ranks $r_i$ and Gaiotto--Witten node excesses $e_i$, whereas `SeriesResult` objects typeset Hilbert series and Padé rational fractions in MathJax. We register this project environment as a named IPython kernel for interactive calculations. Once `ipykernel` writes the kernel specification (under the name `mqtools`) to the user configuration directory, any notebook frontend can import the compiled monopole functions and plot quiver figures without manual path edits.

```bash
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

In JupyterLab or your editor, select the **Python 3 (mqtools)** kernel when opening a notebook.

---

## 4. Dependency Specification

The table below lists all core dependencies and extra groups declared in `pyproject.toml`.

| Package | Group | Role in `mqtools` |
| :--- | :--- | :--- |
| `numba` | Core | Multi-threaded `@njit` kernels for leaf-stripping transfer matrices, flat-slab dynamic programming, depth-first monopole sums, and isomorphism-free McKay multigraph enumeration. |
| `sympy` | Core | Symbolic Laurent polynomials, plethystic operators ($\mathrm{PE}$, $\mathrm{PL}$), rational Padé resummation, and Weyl residue integration. |
| `numpy` | Core | Cartan matrix and weight-lattice basis transformations together with multi-dimensional integer polynomial convolution. |
| `scipy` | Core | Sparse and dense linear algebra together with combinatorial optimization in high-rank weight spaces. |
| `networkx` | Core | Multigraph storage, Weisfeiler--Lehman isomorphism hashing, VF2 subgraph and automorphism matching, and cut-vertex decomposition. |
| `matplotlib` | Core | Plotting quiver topologies and two-dimensional root or weight projections, as well as Hasse and deformation diagrams. |
| `psutil` | Core | Available-memory checks for dynamic programming limits and `PolySeries` memory bounds. |
| `tqdm` | Core | Progress bars for multi-worker quiver catalog generation and breadth-first deformation database searches. |
| `ipykernel` / `ipywidgets` | Core | Named Jupyter kernel support and interactive spine plots in notebooks. |
| `pytest` / `ruff` / `debugpy` / `py-spy` | `dev` | Unit tests, Google-style linting and formatting, debugging, and sampling profilers (`uv sync --group dev` or `pip install -e ".[dev]"`). |
| `mkdocs-material` | `docs` | Building and serving the MathJax HTML documentation (`uv sync --group docs` or `pip install -e ".[docs]"`). |
| `pandas` | `dataframe` / `pandas` | Optional tabular conversion with `QuiverDatabase.to_dataframe()` (`uv sync --group dataframe` or `pip install -e ".[dataframe]"`). |

---

## 5. Building & Verifying the Documentation Locally

Adding the `docs` group brings in MkDocs Material and MathJax. With `mkdocs serve`, we preview the built HTML pages locally at `http://127.0.0.1:8000` with live reloading.

```bash
uv run mkdocs serve
```

Let us finally check the unit test suite and the strict documentation build before committing changes. Running `pytest` verifies the Hilbert series and Lie-algebra modules against known closed-form analytical expressions, while `--strict` mode in MkDocs aborts the site build whenever any internal cross-reference link or navigation target cannot be resolved.

```bash
uv run pytest
uv run mkdocs build --strict
```
