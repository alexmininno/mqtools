# Installation

`mqtools` requires Python `3.11` or newer on Linux, macOS, and Windows, where all numerical and graph libraries are fetched as prebuilt wheels. Since evaluating the monopole formula on a Coulomb branch $\mathcal{M}_C(Q)$ sums conformal dimensions $\Delta(\vec{m})$ over GNO charge lattices, the package compiles its transfer matrices and dynamic-programming kernels into native machine code through Numba. Here, $\vec{m}$ labels the magnetic flux sectors of $G$ in the Weyl chamber. Symbolic Laurent series in the fugacities $(t, \vec{z})$ (including Molien--Weyl residue integrals on $\mathcal{M}_H(Q)$ and plethystic logarithms $\mathrm{PL}$) operate over rational coefficients of arbitrary precision, whereas root and weight projections use integer Cartan matrices. For daily calculations, one creates a working directory and installs `mqtools` as a standard package into a virtual environment from PyPI or from GitHub. Clones of the repository in development mode remain available whenever one modifies the source tree or builds the documentation locally. We summarize both setups and all optional groups of dependencies below.

---

## 1. Installing in Your Own Working Directory (Recommended)

### 1.1 Standard Virtual Environment (`venv` and `pip`)

Let us start by creating a clean project folder outside the source repository. Python's built-in `venv` module initializes a local `.venv/` environment in that folder, after which `pip` installs `mqtools` (together with all required scientific and notebook packages) from PyPI or from GitHub. We can run the same command inside any existing Python 3.11+ virtual or Conda environment once it is activated.

```bash
mkdir my_project && cd my_project
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install mqtools
# Or install the latest revision from GitHub:
pip install git+https://github.com/alexmininno/mqtools.git
```

Optional extras such as `pandas` tabular conversion (`QuiverDatabase.to_dataframe()`) can be requested in square brackets. One may also install `mqtools` from a local folder `/path/to/mqtools`:

```bash
pip install "mqtools[dataframe]"
# From GitHub with extras, or from a local clone on disk:
pip install "mqtools[dataframe] @ git+https://github.com/alexmininno/mqtools.git"
pip install /path/to/mqtools
```

### 1.2 Project or Virtual Environment with `uv`

When [`uv`](https://docs.astral.sh/uv/) is available on the workstation, `uv init` and `uv add` set up a working folder with its own project metadata and lockfile. Folders for quick scripts, however, do not always need project metadata and can combine `uv venv` with `uv pip install` instead. Commands then run inside the local environment without activating the shell by hand.

```bash
mkdir my_project && cd my_project
uv init --python 3.13
uv add mqtools
# Or track the GitHub repository:
uv add git+https://github.com/alexmininno/mqtools.git
```

Computing the self-mirror quiver $T[\mathrm{SU}(3)]$ from `my_project/` confirms the setup, printing $(1)-(2)-[\mathrm{U}(3)]$ with $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 3$ and vanishing Gaiotto--Witten excesses $e_i = 0$.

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

If one instead wishes to modify `mqtools`, run the unit test suite, or preview edits to the documentation, cloning the GitHub repository sets up an environment in development mode at the repository root. Both `uv sync` and `pip install -e` resolve imports against the source files on disk. Changes under `mqtools/` therefore take effect on the next import without rebuilding a wheel.

```bash
git clone https://github.com/alexmininno/mqtools.git
cd mqtools

# Option A: using uv
uv sync --all-extras

# Option B: standard venv + pip
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -e ".[dev,docs]"
```

---

## 3. Registering a Jupyter Kernel

Notebook sessions provide rich algebraic formatting beyond plain ASCII output in a terminal window. In particular, `Quiver` instances display tables in HTML showing Cartan ranks $r_i$ and Gaiotto--Witten node excesses $e_i$, whereas `SeriesResult` objects typeset Hilbert series and Padé approximants in MathJax. Since `ipykernel` and `ipywidgets` belong to the core dependencies of the package, we can register any environment created in Section 1 or Section 2 as a named IPython kernel. Once the kernel specification (named `mqtools` below) is written to the configuration folder of the user, JupyterLab and editor-integrated notebooks can import the monopole functions and plot quivers from any working folder on disk. Select **Python 3 (mqtools)** from the kernel menu when opening a notebook.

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
| `pytest` / `pytest-cov` / `ruff` / `debugpy` / `py-spy` | `dev` | Unit tests, statement and branch coverage, Google-style linting and formatting, debugging, and sampling profilers (`uv sync --group dev` or `pip install -e ".[dev]"`). |
| `mkdocs-material` | `docs` | Building and serving the MathJax HTML documentation (`uv sync --group docs` or `pip install -e ".[docs]"`). |
| `pandas` | `dataframe` / `pandas` | Optional tabular conversion with `QuiverDatabase.to_dataframe()` (`pip install "mqtools[dataframe]"`, `uv add "mqtools[dataframe]"`, or editable `pip install -e ".[dataframe]"`). |

---

## 5. Running the Test Suite & Building the Documentation

Let us first run the unit test suite from a local clone of the repository. The test tree stays in Git outside the PyPI wheel. Once the development group is installed, `pytest` runs 600 tests (closing Matplotlib figures automatically in `conftest.py`), whereas `-m "not slow"` skips nine multi-worker or large-lattice checks during quick edits to the source. At the top level, `test_public_api.py` parses every test syntax tree to confirm that all 240 symbols exported at the root appear in live checks, while companion modules cover core quivers or balance rules together with Matplotlib or TikZ plots and `.mqdb` archives. Passing the coverage flags reports both statement and branch execution.

```bash
# Full suite (600 tests; or plain `pytest` inside an activated .venv):
uv run pytest

# Fast 591-test subset skipping @pytest.mark.slow checks, or a single domain folder:
uv run pytest -m "not slow"
uv run pytest tests/liealgebras/

# Statement and branch coverage report:
uv run pytest --cov=mqtools --cov-branch
```

Five domain subdirectories mirror the layout of the package. In `tests/hilbert_series/`, closed-form Coulomb or Higgs series (including discrete wreathings) on SQED or affine ADE instantons together with Kleinian $\mathbb{C}^2/\Gamma$ quotients and $G_2$ or $F_4$ quivers are checked against 3d mirror symmetry $\mathrm{HS}_C(T_\rho^\sigma[G]) = \mathrm{HS}_H(T_\sigma^\rho[G^\vee])$ and differential comparisons of the Numba kernels against depth-first sums or Molien--Weyl integrals. Bidirectional character and HWG inversions close those checks. On the algebraic side, `tests/liealgebras/` compares Carter's Chevalley lifts against wreathed $t^1$ currents and checks Smith-normal-form centers together with Stiefel--Whitney obstructions, whereas `tests/deformation/` and `tests/diagrams/` test dimension and balance conservation under Kraft--Procesi or quotient subtractions and Fayet--Iliopoulos deformations. Catalog builders and breadth-first searches in parallel live in `tests/generation/`, and mutation tests on the syntax trees exceed a 90% score on the pure-Python algebraic, unitarity-bound, and subtraction modules.

We finally check the local documentation build with MkDocs. In an editable clone with the `docs` group installed, `mkdocs serve` previews the MathJax pages at `http://127.0.0.1:8000`, whereas `--strict` aborts the build whenever any internal link or navigation target fails to resolve.

```bash
uv run mkdocs serve
uv run mkdocs build --strict
```
