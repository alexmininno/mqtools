# Installation

`mqtools` requires Python `3.13` or newer on Linux and macOS workstations, where all numerical and graph libraries install from prebuilt binary wheels. Since evaluating the monopole formula on a Coulomb branch $\mathcal{M}_C(Q)$ sums conformal dimensions $\Delta(\vec{m})$ over GNO magnetic charge lattices, the package compiles its lattice transfer matrices and flat-slab dynamic programs into native machine code through Numba. Here, $\vec{m}$ labels the Weyl-chamber magnetic flux sectors of $G$. Symbolic Laurent series in the fugacities $(t, \vec{z})$ (including Molien--Weyl residue integrals on $\mathcal{M}_H(Q)$ and plethystic logarithms $\mathrm{PL}$) operate over arbitrary-precision rational coefficients, whereas root and weight projections use integer Cartan matrices. For daily calculations, one creates a separate working directory and installs `mqtools` as a standard package into a virtual environment from PyPI or from GitHub. Editable repository clones remain available whenever one modifies the source tree or builds the documentation locally. We summarize both installation setups and all optional dependency groups below.

---

## 1. Installing in Your Own Working Directory (Recommended)

### 1.1 Standard Virtual Environment (`venv` and `pip`)

Let us start by creating a clean project folder outside the source repository. Python's built-in `venv` module initializes a local `.venv/` environment in that folder, after which `pip` installs `mqtools` (together with all required scientific and notebook packages) from PyPI or from GitHub. We can use the same install command inside any existing Python 3.13+ virtual or Conda environment once it is activated.

```bash
mkdir my_project && cd my_project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install mqtools
# Or install the latest revision from GitHub:
pip install git+https://github.com/alexmininno/mqtools.git
```

Optional extras such as `pandas` tabular conversion (`QuiverDatabase.to_dataframe()`) can be requested in square brackets. One may also install `mqtools` from an already-downloaded local folder `/path/to/mqtools`:

```bash
pip install "mqtools[dataframe]"
# From GitHub with extras, or from a local clone on disk:
pip install "mqtools[dataframe] @ git+https://github.com/alexmininno/mqtools.git"
pip install /path/to/mqtools
```

### 1.2 Project or Virtual Environment with `uv`

When [`uv`](https://docs.astral.sh/uv/) is available on the workstation, `uv init` and `uv add` set up a standalone working folder with its own `pyproject.toml` and lockfile. Lightweight script folders, however, do not always need a project configuration file and can combine `uv venv` with `uv pip install` instead. Commands then run inside the local environment without manual shell activation.

```bash
mkdir my_project && cd my_project
uv init --python 3.13
uv add mqtools
# Or track the GitHub repository:
uv add git+https://github.com/alexmininno/mqtools.git
```

Evaluating the self-mirror linear quiver $T[\mathrm{SU}(3)]$ from `my_project/` confirms the setup, printing $(1)-(2)-[\mathrm{U}(3)]$ with $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 3$ and vanishing Gaiotto--Witten excesses $e_i = 0$.

```bash
python -c "import mqtools as mq; print(mq.t_su(3))"
# (or, in a uv project folder: uv run python -c "import mqtools as mq; print(mq.t_su(3))")
```

```text
(1) - (2) - [U(3)]
dim_CB = 3 | dim_HB = 3 | balance = Good (excess: {0:0, 1:0})
```

---

## 2. Editable Repository Setup (Development & Local Builds)

If one instead wishes to modify `mqtools`, run the unit test suite, or preview local documentation edits, cloning the GitHub repository builds an editable environment at the repository root. Both `uv sync` and `pip install -e` point Python imports to the checked-out source files. Changes under `mqtools/` therefore take effect on the next import without rebuilding a wheel.

```bash
git clone https://github.com/alexmininno/mqtools.git
cd mqtools

# Option A: using uv
uv sync --all-extras

# Option B: standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,docs]"
```

---

## 3. Registering a Jupyter Kernel

Notebook sessions provide rich algebraic formatting beyond plain ASCII output in a terminal window. In particular, `Quiver` instances display HTML tables of Cartan ranks $r_i$ and Gaiotto--Witten node excesses $e_i$, whereas `SeriesResult` objects typeset Hilbert series and Padé rational fractions in MathJax. Since `ipykernel` and `ipywidgets` belong to the core dependencies of the package, we can register any environment created in Section 1 or Section 2 as a named IPython kernel. Once the kernel specification (named `mqtools` below) is written to the user configuration folder, JupyterLab and editor-integrated notebooks can import the compiled monopole functions and plot quiver figures from any working folder on disk. Select **Python 3 (mqtools)** from the kernel menu when opening a notebook.

```bash
# Inside an activated venv (Section 1.1 or Section 2):
python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"

# Or inside a uv-managed project folder (Section 1.2 or Section 2):
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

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
| `pandas` | `dataframe` / `pandas` | Optional tabular conversion with `QuiverDatabase.to_dataframe()` (`pip install "mqtools[dataframe]"`, `uv add "mqtools[dataframe]"`, or editable `pip install -e ".[dataframe]"`). |

---

## 5. Building & Verifying the Documentation Locally

In an editable repository clone with the `docs` group installed, `mkdocs serve` previews the built HTML pages locally at `http://127.0.0.1:8000` with live reloading.

```bash
uv run mkdocs serve
```

Let us finally check the unit test suite and the strict documentation build before committing changes. Running `pytest` tests the Hilbert series and Lie-algebra modules against known closed-form analytical expressions, while `--strict` mode in MkDocs aborts the site build whenever any internal cross-reference link or navigation target cannot be resolved.

```bash
uv run pytest
uv run mkdocs build --strict
```
