# Installation

`mqtools` requires Python 3.11 or newer on Linux and macOS, as well as on Windows. We recommend creating a separate working directory for daily calculations and installing the package into a virtual environment from PyPI or from GitHub, using either standard `venv` tools or `uv`. Every numerical package installs from a prebuilt wheel. If one instead needs to run the tutorials or modify the source files, cloning the repository sets up an editable environment.

---

## 1. Installing in Your Own Working Directory (Recommended)

### 1.1 Standard Virtual Environment (`venv` and `pip`)

Let us start by creating a working folder outside the repository. Python's built-in `venv` module initializes `.venv/` in that folder, after which `pip` fetches the package and its scientific libraries from PyPI or from GitHub (or inside any active Conda environment).

```bash
mkdir my_project && cd my_project
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install mqtools
# Or install the latest revision from GitHub:
pip install git+https://github.com/alexmininno/mqtools.git
```

Optional extras (such as `pandas` support for `QuiverDatabase.to_dataframe()`) are requested in square brackets, while passing a path on disk installs the package from a local checkout:

```bash
pip install "mqtools[dataframe]"
# From GitHub with extras, or from a local clone on disk:
pip install "mqtools[dataframe] @ git+https://github.com/alexmininno/mqtools.git"
pip install /path/to/mqtools
```

### 1.2 Project or Virtual Environment with `uv`

Workstations with [`uv`](https://docs.astral.sh/uv/) available can initialize a project folder with `uv init` and record the package in a lockfile through `uv add`, keeping scripts isolated from system libraries. Scratch folders, however, do not always need a lockfile. In that case, `uv venv` sets up a local environment for direct commands.

```bash
mkdir my_project && cd my_project
uv init --python 3.13
uv add mqtools
# Or track the GitHub repository:
uv add git+https://github.com/alexmininno/mqtools.git
```

Printing the self-mirror quiver $T[\mathrm{SU}(3)]$ from `my_project/` confirms that the environment is ready, returning $(1)-(2)-[\mathrm{U}(3)]$ with $\dim_{\mathbb{H}}\mathcal{M}_C = \dim_{\mathbb{H}}\mathcal{M}_H = 3$ and Gaiotto--Witten excesses $e_i = 0$.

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

We can also clone the GitHub repository whenever we wish to run the scripts in `tutorials/`, execute the checks, build the HTML pages, or edit the Python modules in place. Changes under `mqtools/` then take effect on the next import.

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

Since `ipykernel` and `ipywidgets` belong to the core requirements, any virtual environment from Section 1 or Section 2 can be registered as a named Jupyter kernel. Select **Python 3 (mqtools)** when opening a notebook. Inside a notebook session, `Quiver` instances format Cartan ranks $r_i$ and node excesses $e_i$ as HTML tables, whereas `SeriesResult` typesets Hilbert series and Padé fractions in MathJax. All twenty-one notebooks in the repository point to this kernel.

```bash
# Inside an activated venv (Section 1.1 or Section 2):
python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"

# Or inside a uv-managed project folder (Section 1.2 or Section 2):
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

---

## 4. Dependency Specification

The core packages and optional groups declared in `pyproject.toml` are listed below.

| Package | Group | Role in `mqtools` |
| :--- | :--- | :--- |
| `numba` | Core | Multi-threaded `@njit` routines for transfer-matrix dynamic programming, depth-first monopole sums, and McKay multigraph enumeration. |
| `sympy` | Core | Symbolic Laurent polynomials, plethystic operators ($\mathrm{PE}$ and $\mathrm{PL}$), Padé rational resummation, and Molien--Weyl residue integration. |
| `numpy` | Core | Cartan matrices, weight-lattice basis changes, and multi-variable integer polynomial convolutions. |
| `scipy` | Core | Sparse and dense linear algebra together with linear optimization in weight spaces. |
| `networkx` | Core | Multigraph storage, Weisfeiler--Lehman isomorphism hashes, VF2 subgraph and automorphism matching, and cut-vertex decomposition. |
| `matplotlib` | Core | Quiver diagrams, two-dimensional root and weight projections, and Hasse or deformation plots. |
| `psutil` | Core | Available-memory checks for dynamic-programming bounds and `PolySeries` buffers. |
| `tqdm` | Core | Progress bars for star-quiver catalogs and breadth-first FI-deformation scans. |
| `ipykernel` / `ipywidgets` | Core | Jupyter kernel registration and interactive spine plots in notebooks. |
| `pytest` / `pytest-cov` / `ruff` / `debugpy` / `py-spy` | `dev` | Unit tests, statement and branch coverage, formatting and linting, debugging, and profiling (`uv sync --group dev` or `pip install -e ".[dev]"`). |
| `mkdocs-material` | `docs` | Building and previewing the MathJax HTML documentation (`uv sync --group docs` or `pip install -e ".[docs]"`). |
| `pandas` | `dataframe` / `pandas` | Optional `DataFrame` export with `QuiverDatabase.to_dataframe()` (`pip install "mqtools[dataframe]"`, `uv add "mqtools[dataframe]"`, or `pip install -e ".[dataframe]"`). |

---

## 5. Running the Test Suite & Building the Documentation

The tests under `tests/` stay in the Git repository outside the wheel. Once the development packages are present, `pytest` executes all 695 checks (686 standard checks together with 9 `@pytest.mark.slow` runs, closing Matplotlib figures after each run), whereas passing `-m "not slow"` skips the nine multi-core or large-lattice runs during quick edits. Every public symbol is checked in `test_public_api.py`. Throughout its five subfolders, the tests compare monopole and Molien--Weyl series against closed-form expressions and 3d mirror pairs $T_\rho^\sigma[G] \leftrightarrow T_\sigma^\rho[G^\vee]$, while also checking Weyl character and HWG inversions. Algebraic and geometric checks further test Stiefel--Whitney obstructions together with quiver-subtraction rules. Passing the `--cov` flags reports both statement and branch coverage.

```bash
# Full suite (695 tests: 686 standard + 9 @pytest.mark.slow; or plain `pytest` inside an activated .venv):
uv run pytest

# Fast 686-test subset skipping @pytest.mark.slow checks, or a single domain folder:
uv run pytest -m "not slow"
uv run pytest tests/liealgebras/

# Statement and branch coverage report:
uv run pytest --cov=mqtools --cov-branch
```

Let us finally check the HTML documentation build. When `mkdocs-material` is present in an editable checkout, `mkdocs serve` previews the MathJax pages on a local port, while `--strict` ensures that every cross-reference resolves.

```bash
uv run mkdocs serve
uv run mkdocs build --strict
```
