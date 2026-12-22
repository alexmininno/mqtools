# mqtools

[![arXiv](https://img.shields.io/badge/arXiv-2612.27352-b31b1b.svg)](https://arxiv.org/abs/2612.27352)
[![PyPI version](https://img.shields.io/pypi/v/mqtools.svg)](https://pypi.org/project/mqtools/)
[![Documentation](https://img.shields.io/badge/docs-www.amininno.com%2Fmqtools-indigo?style=flat&logo=materialformkdocs)](https://www.amininno.com/mqtools/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

> 📖 **Interactive Documentation & API Reference**: For the complete searchable documentation with interactive navigation, Lie algebra conventions, domain guides, and full API reference, visit the official site at **[www.amininno.com/mqtools](https://www.amininno.com/mqtools/)**.

`mqtools` is a Python package for studying 3d *N* = 4 quiver gauge theories and magnetic quivers, together with their Coulomb and Higgs branch moduli spaces. It computes Hilbert series (unrefined, refined, or wreathed) on single quivers and on intersecting multi-cone `QuiverUnion` moduli spaces by inclusion--exclusion. Plethystic operators and Highest Weight Generating (HWG) functions extract chiral-ring generators and relations, as well as flavor symmetries, from those series. For Lie algebras, the package provides root systems and representations (including subalgebra branching rules) together with Kac automorphisms and global Lie groups with checks of discrete 't Hooft anomalies. We also implement nilpotent-orbit closure diagrams with FJLS and Kraft--Procesi slices together with Special Pieces and Slodowy intersections, as well as T<sub>ρ</sub><sup>σ</sup>[G] or pure-spinor Spin(*N*) (*N* ∈ {0, 2, 3, 4, 5, 6, 7}) magnetic quivers (including 5d infinite-coupling enhancements for Spin(5) and Spin(7)). Symplectic-leaf Hasse diagrams can be built from standard or decorated Coulomb-branch subtractions and direct Higgs-branch subtractions, or without rebalancing nodes by unitary and orthosymplectic decay and fission, paired with hyperkähler quotients and quiver polymerizations, as well as Fayet--Iliopoulos RG-flow diagrams.

In [`mqtools/__init__.py`](https://github.com/alexmininno/mqtools/blob/main/mqtools/__init__.py), the top-level namespace exports `mqtools.__version__` together with all 286 public symbols (62 classes and 220 functions, plus 4 constants), so scripts can import any routine without submodule paths. Twenty-one worked tutorials accompany the package in [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials). Each topic is provided both as a `# %%` Python script and as an executed Jupyter notebook.

---

## Installation and Virtual Environment Setup

`mqtools` runs on Linux and macOS, as well as on Windows, under Python 3.11 or newer. Package settings and dependency groups are declared in [`pyproject.toml`](https://github.com/alexmininno/mqtools/blob/main/pyproject.toml), supporting both Python `venv` + `pip` setups and [`uv`](https://docs.astral.sh/uv/):

- **Core Package & Notebook Dependencies (`[project].dependencies`)**: `matplotlib`, `networkx`, `numba`, `numpy`, `psutil`, `scipy`, `sympy`, `tqdm`, `ipykernel`, and `ipywidgets`. Installing `mqtools` from PyPI or GitHub provides everything required to import `mqtools` in standalone scripts and Jupyter notebooks.
- **Optional Extras (`[project.optional-dependencies]`)**: `dataframe` / `pandas` (`pandas` for `QuiverDatabase.to_dataframe()`), `dev` (`pytest`, `pytest-cov`, `ruff`, `debugpy`, `py-spy`), and `docs` (`mkdocs-material`).

### 1. Installing in Your Own Working Directory (Recommended)

For daily work, keep your scripts outside the repository. We recommend creating a separate project folder with its own Python 3.11+ virtual environment and installing `mqtools` as a standard package either from PyPI or from GitHub.

#### Option A: Standard `venv` + `pip`

```bash
mkdir my_project && cd my_project
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate
pip install --upgrade pip

# Install from PyPI:
pip install mqtools

# Or install the latest revision from GitHub:
pip install git+https://github.com/alexmininno/mqtools.git

# Optional: include pandas DataFrame support, or install from a local folder on disk:
pip install "mqtools[dataframe]"
pip install /path/to/mqtools
```

*(An existing virtual or Conda environment works as well. Once a Python 3.11+ environment is active, run `pip install mqtools` or `pip install git+https://github.com/alexmininno/mqtools.git` inside it.)*

#### Option B: Using `uv`

```bash
mkdir my_project && cd my_project
uv init --python 3.13

# Add from PyPI:
uv add mqtools

# Or add directly from GitHub:
uv add git+https://github.com/alexmininno/mqtools.git
```

*(If you prefer a local `.venv/` without creating a `pyproject.toml`, run `uv venv && source .venv/bin/activate && uv pip install mqtools`, or `.venv\Scripts\activate` on Windows.)*

Check the installation from `my_project/`:

```bash
python -c "import mqtools as mq; print(mq.t_su(3))"
# (or with uv: uv run python -c "import mqtools as mq; print(mq.t_su(3))")
```

### 2. Local Repository Clone (Tutorials and Development)

Clone the repository whenever you wish to run the scripts and notebooks in [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials), execute the test suite, or modify `mqtools` in editable mode:

```bash
git clone https://github.com/alexmininno/mqtools.git
cd mqtools
```

#### Option A: Using `uv`

```bash
# Create .venv/ with all core, tutorial, and dev dependencies (pytest, pytest-cov, ruff, debugpy, py-spy)
uv sync

# Or install only core and tutorial dependencies without dev tools:
uv sync --no-dev
```

`uv sync` creates `.venv/` at the repository root. From that directory, `uv run` executes any Python script or `# %%` tutorial inside `.venv` without activating the virtual environment in your shell first:

```bash
uv run python tutorials/00_configure_mqtools.py
uv run python tutorials/01_quiver_construction_and_manipulation.py
uv run python tutorials/02_quiver_topology_diagnostics_and_automorphisms.py
uv run python tutorials/03_hilbert_series_and_series_result_workflows.py
uv run python tutorials/04_plethystic_calculus_and_rational_resummation.py
uv run python tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.py
uv run python tutorials/06_gauging_haar_measures_and_weyl_integration.py
uv run python tutorials/07_wreathing_and_discrete_quotients.py
uv run python tutorials/08_lie_algebras_root_systems_and_representations.py
uv run python tutorials/09_subalgebra_embeddings_and_branching_rules.py
uv run python tutorials/10_global_symmetry_identification_and_characters.py
uv run python tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.py
uv run python tutorials/12_quiver_subtraction_and_deformations.py
uv run python tutorials/13_hasse_diagrams_and_visualization.py
uv run python tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py
uv run python tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py
uv run python tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py
uv run python tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.py
uv run python tutorials/18_parallel_hilbert_series_verification.py
uv run python tutorials/19_database_io_and_serialization.py
uv run python tutorials/20_quiver_polymerization_and_decay_fission.py
```

#### Option B: Without `uv` (Standard `venv` + `pip`)

Without `uv`, create `.venv/` under Python 3.11+. Activate that environment in your shell and install `mqtools` in editable mode with `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate          # On Windows: .venv\Scripts\activate

# Install mqtools with all core and tutorial/notebook dependencies:
pip install -e .

# Or also include development, testing, linting, and debugging tools:
pip install -e ".[dev]"
```

Once `.venv` is active, run any tutorial with `python`. Without activating the shell environment, you can invoke `.venv/bin/python` (or `.venv\Scripts\python.exe` on Windows) on any script or `# %%` tutorial file:

```bash
python tutorials/00_configure_mqtools.py
# or without activating .venv (Linux/macOS):
.venv/bin/python tutorials/00_configure_mqtools.py
```

---

## Running `.ipynb` Notebooks

Whether you created a virtual environment inside your own working folder (`my_project/`, Section 1) or inside a cloned repository (Section 2), opening an `.ipynb` notebook in Jupyter or an editor requires binding the notebook kernel to `.venv`. There are three ways to set up this connection.

### Method 1: Register `.venv` as a Named Jupyter Kernel (Recommended)

Since `mqtools` includes `ipykernel` among its core packages, you can register `.venv` once as a Jupyter kernel for your user account:

```bash
# With uv:
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"

# Without uv (inside an activated .venv, or using .venv/bin/python):
python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

Here, the command binds **"Python 3 (mqtools)"** to `.venv`. All notebooks in [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials) record `"display_name": "Python 3 (mqtools)"` in their kernel headers, so JupyterLab and classic Jupyter Notebook (as well as VS Code, Cursor, Antigravity, PyCharm, or Zed) select that kernel when opening any tutorial notebook.

### Method 2: Launch JupyterLab or Jupyter Notebook

With `uv` (launches Jupyter inside `.venv` without installing it globally):

```bash
# Launch JupyterLab inside .venv
uv run --with jupyterlab jupyter lab

# Or launch classic Jupyter Notebook inside .venv
uv run --with notebook jupyter notebook
```

Without `uv` (inside your activated `.venv`):

```bash
# Install and launch JupyterLab
pip install jupyterlab
jupyter lab

# Or install and launch classic Jupyter Notebook
pip install notebook
jupyter notebook
```

When opening a notebook in [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials), select **Python 3 (mqtools)** (or `Python 3 (ipykernel)`) from the kernel menu.

### Method 3: Select `.venv` in an IDE (VS Code, Cursor, Antigravity, PyCharm)

1. Open the `mqtools/` repository root folder in your IDE.
2. Open any `.ipynb` file in [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials) (starting with [`tutorials/00_configure_mqtools.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/00_configure_mqtools.ipynb)).
3. Click **Select Kernel** in the top-right corner of the notebook editor.
4. Select **Python Environments...** → `./.venv/bin/python` (or `.venv\Scripts\python.exe` on Windows, or **Jupyter Kernel...** → **Python 3 (mqtools)** if registered under Method 1).

---

## Interactive Tutorials (`tutorials/`)

The [`tutorials/`](https://github.com/alexmininno/mqtools/tree/main/tutorials) directory contains paired `.py` (`# %%` cell format) and `.ipynb` tutorials:

- **`00_configure_mqtools`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/00_configure_mqtools.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/00_configure_mqtools.ipynb)): Kernel and `.venv` checks, top-level imports (`import mqtools as mq` and `from mqtools import ...`), positive fugacity variables (`symbols`, `var`), terminal (`repr`, `str`, `.summary()`) and Jupyter notebook formatting (`_repr_html_`, `_repr_latex_`), and `MqtoolsWarning` controls.
- **`01_quiver_construction_and_manipulation`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/01_quiver_construction_and_manipulation.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/01_quiver_construction_and_manipulation.ipynb)): Defining unitary, SU(*N*), orthosymplectic (SO/USp), mixed, and looped quivers from node and edge lists, adjacency matrices, quiver strings, and quiver builders (`linear`, `star`, `star_quiver`, `affine`, `from_dynkin`, `t_rho_sigma`), together with framing, unframing, and TikZ, LaTeX, or Mathematica output.
- **`02_quiver_topology_diagnostics_and_automorphisms`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/02_quiver_topology_diagnostics_and_automorphisms.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/02_quiver_topology_diagnostics_and_automorphisms.ipynb)): Node excesses and Gaiotto--Witten balance classes (`Good`, `Ugly`, `Bad`), quaternionic dimensions (`dim_cb`, `dim_hb`), star, affine, and E<sub>6,7,8</sub> graph checks, generating partitions, Weisfeiler--Lehman isomorphism hashes, and graph automorphism groups (`SymmetryGroup`, `SubgroupList`).
- **`03_hilbert_series_and_series_result_workflows`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/03_hilbert_series_and_series_result_workflows.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/03_hilbert_series_and_series_result_workflows.ipynb)): Coulomb and Higgs branch Hilbert series (`hilbert_series`, `hilbert_series_coulomb_branch`, `hilbert_series_higgs_branch`, `q.coulomb_hs`, `q.higgs_hs`), full or partial node refinement (`refined`, `unrefine_nodes`, `fugacities`), U(1) ungauging via `decoupling_node`, `double_charge` and orthosymplectic `half_integer` gradings, `SeriesResult` manipulations (`.coeff()`, `.subs()`, `.unrefine()`, `.collect()`), and LaTeX or Mathematica output (`to_latex`, `to_mathematica`).
- **`04_plethystic_calculus_and_rational_resummation`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/04_plethystic_calculus_and_rational_resummation.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/04_plethystic_calculus_and_rational_resummation.ipynb)): Bosonic and fermionic plethystic exponentials and logarithms (`pl`, `pe`, `pef`, `plf`, and multivariate `PolySeries`) for extracting chiral-ring generators and relations, together with palindromic Padé rational resummation (`resum_hilbert_series`, `.resum()`, `max_pole_order`) on unrefined and refined Hilbert series.
- **`05_monopole_building_blocks_and_cut_vertex_decomposition`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.ipynb)): Weyl-ordered magnetic flux lattices (`generate_fluxes`), conformal-dimension terms (`local_monopole_dim_2x`, `mixing_dim_2x`, `delta_contribution`), residual Casimir dressing factors (`prefactor`, `prefactor_series_2x`), dynamic-programming versus depth-first complexity estimates (`estimate_hs_complexity`), and cut-vertex branch factorization (`find_cut_vertices`, `decompose_branches`, `group_isomorphic_branches`).
- **`06_gauging_haar_measures_and_weyl_integration`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/06_gauging_haar_measures_and_weyl_integration.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/06_gauging_haar_measures_and_weyl_integration.ipynb)): Reduced Weyl Haar measures (`haar_measure`), highest-weight and bifundamental characters (`get_dynkin`, `higgs_bifundamental_character`), character orthogonality and Molien--Weyl Higgs branch integration (`integrate_series`, `.integrate()`), continuous flavor gauging versus quiver unframing, McKay ADE Kleinian singularities ℂ²/Γ, and finite-group isotypic projections (`irrep_chi` over `"S3"`, `"Alt3"`).
- **`07_wreathing_and_discrete_quotients`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/07_wreathing_and_discrete_quotients.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/07_wreathing_and_discrete_quotients.ipynb)): Graph automorphisms and subgroup lattices (`q.symmetries`, `q.subgroups`, `find_all_subgroups`, `generate_subgroup`), wreathed Hilbert series (`q.wreathed_hs`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed`), twisted monopole sums on affine E<sub>6</sub><sup>(1)</sup> (S<sub>3</sub>) and D<sub>4</sub><sup>(1)</sup> (S<sub>4</sub>, including non-conjugate subgroups of equal order), orbit-folded topological fugacities (`refined=True`) with flavor folding (D<sub>4</sub> → B<sub>3</sub> → G<sub>2</sub>), and cycle-holonomy Molien--Weyl integration on wreathed Higgs branches (ℂ²/BT → ℂ²/BO and ℂ²/BD<sub>2</sub>).
- **`08_lie_algebras_root_systems_and_representations`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/08_lie_algebras_root_systems_and_representations.ipynb)): Cartan--Weyl root systems (`RootSpace`, `parse_algebra`, `canonicalize_algebra`, `rank_of`, `dim_of`), Bourbaki and Slansky conventions (`dynkin_bourbaki_to_slansky`, `dynkin_slansky_to_bourbaki`), irreducible representations (`irrep`, `Representation`, `HighestWeight`, `weyl_dimension`, `casimir_invariant`, `index_of`), Weyl orbits and Freudenthal weight multiplicities (`orbit`, `dim_orbit`), Klimyk Clebsch--Gordan tensor products (`decompose_product`, `RepSum`) on simple and composite 𝔤 ⊕ 𝔲(1) algebras, and root or weight plots (`plot_dynkin`, `plot_roots`, `plot_weights`).
- **`09_subalgebra_embeddings_and_branching_rules`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/09_subalgebra_embeddings_and_branching_rules.ipynb)): Maximal regular (`"R"`), special (`"S"`), and non-semisimple embeddings (`get_subalgebras`, `projection_matrix`, `decompose_irrep`, `.branch_to()`, `BranchingEngine`), multi-step branching chains, pairwise diagonal contractions (`"D"`), classical special families (*A*, *B*, *C*, *D*), character checks under weight projection, and branching diagrams (`plot_branching`).
- **`10_global_symmetry_identification_and_characters`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/10_global_symmetry_identification_and_characters.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/10_global_symmetry_identification_and_characters.ipynb)): Weyl characters (`irrep_character`, `adjoint_character`, `make_character`), global symmetry identification (`identify_algebra`, `find_fugacity_mapping`, `AlgebraMatch`) for simple (𝔡<sub>4</sub>, 𝔞<sub>3</sub>) and composite (𝔞<sub>2</sub> ⊕ 𝔲(1), 𝔞<sub>1</sub> ⊕ 𝔲(1)<sup>2</sup>) algebras on both branches, plethystic filtering (`use_pl=True`) for `Ugly` quivers with decoupled spin-1/2 free hypermultiplets, order-by-order character decompositions (`character_decomposition`, `.decompose()`), Highest Weight Generating (HWG) functions and inverse character reconstructions (`.to_hwg()`, `hwg_to_hs`), and flavor symmetries of wreathed E<sub>6</sub><sup>(1)</sup> and D<sub>5</sub><sup>(1)</sup> quivers.
- **`11_nilpotent_orbits_and_t_rho_sigma_theories`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.ipynb)): Classical partition and exceptional Bala--Carter nilpotent orbits (`nilpotent_orbits`, `get_nilpotent_orbit`, `identify_nilpotent_orbit`) including chiral spinor splitting (`^I`, `^II`) in D<sub>2*k*</sub> (SO(4*k*)) and Collingwood--McGovern centralizers, Jacobson--Morozov 𝔰𝔩<sub>2</sub> triples and weighted Dynkin characteristics, dominance order, *B*/*C*/*D*-collapse, Lusztig--Spaltenstein duality (`spaltenstein_dual`), Special Pieces and Lusztig quotients (`.special_piece()`, `.lusztig_quotient()`), nilpotent-orbit closure diagrams (`OrbitHasseDiagram`, `nilpotent_orbit_hasse_diagram`) with FJLS and Kraft--Procesi transverse slices, Slodowy intersection quivers (`slodowy_quiver`), and unitary or orthosymplectic T<sub>ρ</sub><sup>σ</sup>[G] builders (`t_su`, `t_so_even`, `t_so_odd`, `t_usp`, `t_usp_prime`) with SO vs. Spin magnetic lattices and Langlands-dual mirror checks.
- **`12_quiver_subtraction_and_deformations`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/12_quiver_subtraction_and_deformations.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/12_quiver_subtraction_and_deformations.ipynb)): Connected and disconnected `SubQuiver` lattices (`subquivers`), affine Dynkin Kraft--Procesi Coulomb branch subtractions with U(1) rebalancing and Crawley--Boevey flavor unframing (`available_subtractions`, `subtract_quiver`), decorated Coulomb-branch subtractions and node merges (`decorated_subtract`, `available_decorated_subtractions`), direct Higgs-branch subtractions and Namikawa--Weyl reflection groups (`higgs_subtract`, `namikawa_weyl_group`), bottom-up inverse slice additions and BFN affine Grassmannian quivers (`add_slice`, `affine_grassmannian_quiver`), multi-junction, framed orthosymplectic, and product-group (U(*n*) × U(*n*′), SU(*n*) × SU(*n*′)) hyperkähler quotients returning multi-cone `QuiverUnion` moduli spaces (`available_quotients`, `quotient_subtract`, `hk_quotient`), and Higgs-branch-preserving scaled Dynkin or Fayet--Iliopoulos RG-flow cascades (`available_deformations`, `deform_quiver`, `arXiv:2411.03425`).
- **`13_hasse_diagrams_and_visualization`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/13_hasse_diagrams_and_visualization.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/13_hasse_diagrams_and_visualization.ipynb)): Quiver plotting layouts (`q.plot`, `plot_quiver`), all eight node label modes (`"N"`, `"rank"`, `"algebra"`, `"index"`, `"excess"`, `"excess_number"`, `"cluster"`, `"count"`), and LaTeX TikZ output (`to_tikz`, `tikz_preamble`), standard, decorated, Higgs-branch, multi-cone `QuiverUnion`, and decay-and-fission `HasseDiagram` stratifications (`hasse_diagram`, `.transitive_reduction()`, `.dual_diagram()`) on T[SU(6)] and affine E<sub>6,7</sub><sup>(1)</sup> with hyperkähler quotient branches and poset-level nilpotent-orbit matching (`.identify_nilpotent_orbit()`, `.is_isomorphic()`), Higgs-branch-preserving `DeformerDiagram` flows (`deformation_diagram`), theory galleries (`.plot_theory_gallery()`), and spine isolation (`.plot_spines()`, `interactive_spine_plot`).
- **`14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.ipynb)): Untwisted and twisted affine Kac--Moody Cartan matrices, Kac marks, and dual comarks (`valid_affine_twists`, `kac_marks`, `rs.affine_cartan_matrix`, `plot_dynkin`) for all six twisted families (A<sub>2*k*</sub><sup>(2)</sup>, A<sub>2*k*−1</sub><sup>(2)</sup>, D<sub>*k*+1</sub><sup>(2)</sup>, E<sub>6</sub><sup>(2)</sup>, D<sub>4</sub><sup>(3)</sup>), outer and affine diagram automorphisms (`outer_automorphism_group`, `affine_diagram_automorphisms`), Kac classifications of finite-order automorphisms (`kac_automorphisms`, `KacAutomorphism`), and Carter's torsion-free Chevalley lift (`canonical_automorphism_lift`, `AffineDiagramHomomorphism`) matched against *t*<sup>1</sup> currents of wreathed E<sub>6</sub><sup>(1)</sup> and D<sub>5</sub><sup>(1)</sup> quivers (`arXiv:2609.20917v1`).
- **`15_global_lie_groups_centers_and_discrete_anomalies`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/15_global_lie_groups_centers_and_discrete_anomalies.ipynb)): Universal-cover centers from the Smith normal form (`center_of`, `LieGroupCenter`), compact global Lie groups (`global_forms`, `lie_group`, `simply_connected_group`, `adjoint_group`, `GlobalLieGroup`, `.admits_representation()`), and Stiefel--Whitney degree-2 cohomology obstructions (`lifting_obstruction`, `stiefel_whitney_obstruction`, `LiftingObstruction`) checking discrete 't Hooft anomalies, SO(10) → PSO(10) spinor trivialization, Ss(12)/Sc(12) chirality duality, and diagonal composite quotients.
- **`16_exotic_gauge_groups_global_forms_and_generalized_matter`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.ipynb)): Simply connected Spin(*N*), disconnected Pin<sup>±</sup>(*N*) and O<sup>±</sup>(*N*) (including rank-zero O<sup>±</sup>(1)), and exceptional (G<sub>2</sub>, F<sub>4</sub>, E<sub>6,7,8</sub>) gauge and flavor nodes, rank-2 tensor (Λ<sup>2</sup>, Sym<sup>2</sup>), determinant (det<sup>*q*</sup>), and adjoint matter (`q.add_matter`, `@asym`, `@sym`, `@det`, `@adj`), multi-node hyperedges (`q.add_hyperedge`), linear magnetic `lattice_constraints` and outer-automorphism `discrete_gauging`, 3d ℤ<sub>2</sub> parity-anomaly checks, trifundamental and quadrifundamental hyperedge quivers (`arXiv:2612.00127`), and discrete S<sub>*n*</sub> wreathing.
- **`17_quiver_catalogs_star_mergers_and_parallel_pipelines`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.ipynb)): Finite Dynkin, untwisted and twisted affine Dynkin, elementary-slice, and hyperkähler quotient catalogs (`dynkin_quiver`, `affine_dynkin_quiver`, `elementary_slice_quiver`, `os_slice_quiver`, `quotient_quiver`, `ElementarySliceQuivers`, `OrthosymplecticSliceQuivers`, `QuotientQuivers`, `identify_elementary_slice`), universal and leg-wise hyperkähler implosion quivers (`implosion_quiver`), gluing Gaiotto--Witten T<sub>ρ</sub>[G<sup>∨</sup>] legs (`star_quiver`, `TRhoSigmaMerger.merge`) and recovering generating partitions (`get_generating_partitions`) on all five central node families (`"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`), orthosymplectic Chacaltana--Distler star realizations of O<sub>min</sub>(E<sub>6,7,8</sub>), `"Good"` star-quiver catalogs (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`), connected multigraph enumeration (`connected_quiver_database`, `generate_connected_multigraphs`), frontier queues on disk with `DiskQueue` (`disk_queue`), Weisfeiler--Lehman isomorphism hashes (`get_quiver_id`), `DatabaseGraph` JSON files, and fixed-dim<sub>ℍ</sub> 𝓜<sub>H</sub> parallel breadth-first FI-deformation scans through non-star intermediates (`process_hb_seeds`, `expand_batch`, `run_bfs_pipeline`).
- **`18_parallel_hilbert_series_verification`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/18_parallel_hilbert_series_verification.ipynb)): Multi-threaded (`num_cpus > 1`) Numba transfer-matrix dynamic programming and parallel depth-first search (`force_dfs=True`) for monopole sums on full quivers, cut-vertex branches, refined topological fugacities, and root-level U(1) ungauging, comparing both methods order by order on Γ-wreathed, exceptional, and star quivers.
- **`19_database_io_and_serialization`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/19_database_io_and_serialization.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/19_database_io_and_serialization.ipynb)): Saving and loading compressed `.mqdb` archives and JSON files (`save`, `load`, `read_mqdb`, `read_json`, `read_csv`, `read_pickle`, `to_pickle`, `convert_database`) for all 44 `mqtools` data and catalog classes (including `QuiverUnion`, decorated `Quiver` metadata, `OrbitHasseDiagram`, `ElementarySliceQuivers`, `OrthosymplecticSliceQuivers`, `DecayTransition`, and `PolymerizationLeg`), inheriting `hs_kwargs` on `Quiver` for Coulomb, Higgs, and wreathed branches, querying and filtering `QuiverRecord` and `QuiverDatabase` up to isomorphism, and reading the catalog archive `mqtools_database_v1.mqdb`.
- **`20_quiver_polymerization_and_decay_fission`** ([`.py`](https://github.com/alexmininno/mqtools/blob/main/tutorials/20_quiver_polymerization_and_decay_fission.py) | [`.ipynb`](https://github.com/alexmininno/mqtools/blob/main/tutorials/20_quiver_polymerization_and_decay_fission.ipynb)): Maximal balanced leg identification (`find_maximal_legs`, `PolymerizationLeg`) and SU(*k*) chain versus U(*k*) cyclic quiver polymerization (`chain_polymerize`, `cyclic_polymerize`, `polymerize_quivers`, `quiver_extend`, `hk_quotient`, `arXiv:2406.11561`) including (F<sub>4</sub><sup>(1)</sup> × F<sub>4</sub><sup>(1)</sup>) /// SU(3) ≅ E<sub>6</sub><sup>(1)</sup> /// SO(3) and non-simply-laced *g*SO(5) or *g*SO(6) (`arXiv:2608.06451`), orthosymplectic, ON<sup>0</sup> (`arXiv:2601.10826`), and pure-spinor Spin(*N*) (*N* ∈ {0, 2, 3, 4, 5, 6, 7}) magnetic quivers including 5d infinite-coupling enhancements for Spin(5) and Spin(7) (`spinor_free_quiver`, `spin_magnetic_quiver`, `arXiv:2608.11482`), 5-brane locking multi-cone decompositions (`brane_lock_cones`, `arXiv:2111.04745`) and cyclic ℤ<sub>*q*</sub> Coulomb-branch orbifolds (`coulomb_orbifold_quiver`, `arXiv:2311.02773`), and rebalance-free unitary, non-simply-laced, (*p*, *q*), adjoint-loop, hyperedge, and collapsed orthosymplectic decay and fission (`decay_and_fission`, `available_decays`, `available_fissions`, `is_quiver_stable`, `growth_and_fusion`).

---

## Running the Test Suite (`tests/`)

The [`tests/`](https://github.com/alexmininno/mqtools/tree/main/tests) directory is tracked in the Git repository while excluded from the PyPI wheel (`.whl`) and source distribution (`MANIFEST.in`); continuous integration runs the suite both on source checkouts and against the built wheel in a separate temporary folder. Once the development group is installed in a local clone (`uv sync`), run `pytest` from the repository root:

```bash
# Full test suite (695 tests: 686 standard + 9 @pytest.mark.slow integration tests):
uv run pytest
# (or inside an activated .venv: pytest)

# Fast standard subset skipping @pytest.mark.slow multi-worker and large-lattice tests:
uv run pytest -m "not slow"
# (or inside an activated .venv: pytest -m "not slow")

# Targeted domain subfolder or single test module:
uv run pytest tests/liealgebras/
# (or inside an activated .venv: pytest tests/liealgebras/)

# Statement and branch coverage report across mqtools:
uv run pytest --cov=mqtools --cov-branch
# (or inside an activated .venv: pytest --cov=mqtools --cov-branch)
```

The mathematical and physical routines in `mqtools` are checked along three fronts, while [`tests/test_public_api.py`](https://github.com/alexmininno/mqtools/blob/main/tests/test_public_api.py) parses every `tests/**/test_*.py` file to confirm that all 286 public symbols in `mqtools.__all__` are tested:

- **Closed-Form Chiral-Ring Series & Multi-Cone Identities**: Unrefined, refined, and discrete-wreathed Coulomb and Higgs branch Hilbert series—together with multi-cone `QuiverUnion` inclusion--exclusion sums, Spin(*N*) free-spinor blocks, 5-brane locking decompositions, and cyclic Coulomb-branch orbifolds—are compared against closed-form expressions and plethystic generators on SQED, SQCD, affine ADE instanton quivers, Kleinian ℂ²/Γ singularities, and G<sub>2</sub> or F<sub>4</sub> quivers.
- **Mirror Dualities & Independent Method Comparisons**: 3d mirror symmetry HS<sub>C</sub>(T<sub>ρ</sub><sup>σ</sup>[G]) = HS<sub>H</sub>(T<sub>σ</sub><sup>ρ</sup>[G<sup>∨</sup>]) and polymerization dualities such as (F<sub>4</sub><sup>(1)</sup> × F<sub>4</sub><sup>(1)</sup>) /// SU(3) ≅ E<sub>6</sub><sup>(1)</sup> /// SO(3) are checked on unitary and Langlands-dual orthosymplectic pairs, compiled Numba transfer-matrix dynamic programming is compared against parallel depth-first sums and Molien--Weyl residue integrals, and Weyl character expansions are inverted against Highest Weight Generating functions (`to_hwg` ↔ `to_hs`).
- **Algebraic, Topological & Stratification Invariants**: Tests check Gaiotto--Witten node excesses and monopole unitarity bounds, universal-cover centers from the Smith normal form and Stiefel--Whitney lifting obstructions, Carter's Chevalley lifts against wreathed *t*<sup>1</sup> currents, FJLS and Kraft--Procesi nilpotent-orbit slice diagrams and Special Pieces, dimension and balance conservation under standard or decorated Kraft--Procesi subtractions, direct Higgs-branch subtractions, rebalance-free decay and fission, hyperkähler quotients at multi-junction vertices or by product groups, and Fayet--Iliopoulos transitions, as well as `.mqdb`, JSON, and CSV archive persistence.

```text
tests/
├── conftest.py                                    # Agg Matplotlib cleanup, slow-marker setup, and quiver fixtures
├── test_public_api.py                             # 286/286 mqtools.__all__ exports, call signatures, docstrings, and test coverage
├── test_core_and_quiver.py                        # QuiverNode, EdgeList, CoreQuiver, Quiver builders, framing, and quiver strings
├── test_physics_and_analysis.py                   # Node excess, Gaiotto--Witten balance, dim_cb/dim_hb, WL hashes, and automorphisms
├── test_plotting_and_tikz.py                      # Quiver Matplotlib layouts, node label modes, self-loops, and LaTeX/TikZ output
├── test_io_and_persistence.py                     # .mqdb, JSON, CSV, and pickle persistence for QuiverRecord and QuiverDatabase
├── deformation/
│   ├── test_subquiver_and_subtraction.py          # SubQuiver enumeration, SubtractionMatchList, and affine Kraft--Procesi subtractions
│   ├── test_decorated_and_higgs_subtraction.py    # Decorated Coulomb subtractions, direct Higgs subtractions, and inverse slice additions
│   ├── test_decay_and_fission.py                  # Unitary, NSL, loop, hyperedge, and OS decay & fission, ICSS stability, and growth/fusion
│   ├── test_quotients_and_deformer.py             # Unitary, classical, and OS hyperkähler quotients and Fayet--Iliopoulos deformations
│   ├── test_generalized_quotients_and_union.py    # Multi-junction, framed OS, and product-group quotients with QuiverUnion inclusion--exclusion
│   └── test_polymerization_and_spin_quivers.py    # Chain/cyclic polymerization, Spin(N) spinor blocks, implosion, brane locking, and orbifolds
├── diagrams/
│   ├── test_hasse_and_deformation_diagrams.py     # HasseDiagram, DeformerDiagram, nilpotent orbit matching, and spine extraction
│   └── test_exceptional_slices_and_unified_hasse.py # Exceptional FJLS/KP slice posets, Special Pieces, and multi-mode Hasse diagrams
├── generation/
│   ├── test_catalogs_and_t_rho_sigma.py           # Dynkin, slice, and quotient quivers, T_rho^sigma[G] and Slodowy builders, and star mergers
│   └── test_connected_and_bfs_pipeline.py         # Connected multigraph enumeration, DiskQueue on disk, and parallel BFS FI scans
├── hilbert_series/
│   ├── test_coulomb_monopole.py                   # Coulomb branch monopole formula on unitary, SU, OS, and exceptional quivers
│   ├── test_coulomb_engines_and_factorization.py  # Comparisons of Numba transfer-matrix DP vs. parallel DFS and cut-vertex factorization
│   ├── test_coulomb_wreathing.py                  # Discrete-wreathed Coulomb branch monopole sums and twisted-sector folding
│   ├── test_higgs_molien_weyl.py                  # Molien--Weyl residue integration, Kleinian C^2/Gamma quotients, and wreathed Higgs branches
│   └── test_series_result_and_plethystics.py      # SeriesResult operations, PE/PL/PEF/PLF operators, Padé resummation, and Weyl <-> HWG inversions
└── liealgebras/
    ├── test_algebras_roots_and_reps.py            # Cartan--Weyl root systems, Bourbaki <-> Slansky bases, irreps, and Klimyk tensor products
    ├── test_characters_and_branching.py           # Weyl characters, Haar measures, regular/special branching rules, and symmetry identification
    ├── test_groups_automorphisms_anomalies.py     # Smith-normal-form centers, global compact groups, Kac/Chevalley lifts, and Stiefel--Whitney obstructions
    ├── test_nilpotent_orbits.py                   # Classical and Bala--Carter nilpotent orbits, sl_2 triples, Spaltenstein duals, and OrbitHasseDiagram
    └── test_lie_plotting.py                       # Finite/twisted affine Dynkin diagrams, root/weight projections, and branching diagrams
```

---

## Module Structure (`mqtools/`)

```text
mqtools/
├── __init__.py                      # Top-level namespace exporting all 286 public symbols (62 classes, 220 functions, 4 constants) and __version__
├── core.py                          # QuiverNode, EdgeList, CoreQuiver (NetworkX multigraph representation)
├── quiver.py                        # Quiver class (builders, framing/unframing, balance/HS/diagram/polymerization/decay methods, TikZ output)
├── union.py                         # QuiverUnion multi-cone moduli spaces and inclusion--exclusion Hilbert series
├── physics.py                       # Node excess, balance classification (Good/Ugly/Bad), dim_cb, dim_hb
├── analysis.py                      # Star/affine/E-shape checks, WL hashes, automorphisms (SymmetryGroup, SubgroupList)
├── plotting.py                      # plot_quiver, plot_quivers (Matplotlib layouts, subplot grids, labels, self-loops)
├── io.py                            # QuiverRecord, QuiverDatabase, saving and loading .mqdb, .json, .csv, and .pkl archives
├── utils.py                         # Symbolic fugacity helpers (symbols, var), quiver-string parser, dual_partition
├── queue.py                         # DiskQueue, disk_queue for breadth-first quiver queues saved on disk
├── generation_worker.py             # DatabaseGraph, run_bfs_pipeline, process_hb_seeds, expand_batch, JSON saving and loading
├── deformation/
│   ├── __init__.py                  # Top-level subtractions, deformations, quotients, polymerization, orbifolds, and decay/fission
│   ├── base.py                      # BaseDeformer, SubtractionMatch, SubtractionMatchList
│   ├── subtraction.py               # QuiverSubtraction (Affine Dynkin Kraft--Procesi transitions and U(1)/USp(2) rebalancing)
│   ├── decorated_subtraction.py     # DecoratedQuiverSubtraction, decorated_subtract, available_decorated_subtractions
│   ├── higgs_subtraction.py         # HiggsBranchSubtraction, higgs_subtract, available_higgs_subtractions, namikawa_weyl_group
│   ├── addition.py                  # QuiverAddition, add_slice, available_additions, affine_grassmannian_quiver
│   ├── decay_fission.py             # DecayAndFission, DecayTransition, decay_and_fission, is_quiver_stable, growth_and_fusion
│   ├── deformer.py                  # QuiverDeformer (scaled Dynkin & multi-node Fayet--Iliopoulos non-good quiver deformations)
│   ├── quotient.py                  # BaseQuotientSubtraction, unitary/classical/orthosymplectic/product-group quotient subtractions
│   ├── polymerization.py            # PolymerizationLeg, chain_polymerize, cyclic_polymerize, quiver_extend, hk_quotient, fuse_quivers
│   ├── orbifolds.py                 # brane_lock_cones and coulomb_orbifold_quiver
│   └── subquiver.py                 # SubQuiver (Quiver subclass) and SubQuiverIterator
├── diagrams/
│   ├── __init__.py
│   ├── base.py                      # BaseDiagram, _TheoryStore, hierarchical and dimension layouts
│   ├── hasse.py                     # HasseDiagram (Coulomb, decorated, Higgs, quotient, union, and decay/fission posets, orbit ID)
│   ├── deformer.py                  # DeformerDiagram (FI and scaled-Dynkin deformation graphs)
│   └── cli.py                       # interactive_spine_plot (DFS spine isolation and plotting)
├── generation/
│   ├── __init__.py
│   ├── connected.py                 # ConnectedQuiverDatabase, generate_connected_multigraphs (McKay canonical enumeration)
│   ├── dynkin.py                    # DynkinDiagram, AffineDynkinQuivers, dynkin_quiver(s), affine_dynkin_quiver(s)
│   ├── slices.py                    # ElementarySliceQuivers, OrthosymplecticSliceQuivers, elementary/os_slice_quiver(s), identify_elementary_slice
│   ├── quotients.py                 # QuotientQuivers, quotient_quiver, quotient_quivers (unitary, classical, OS, product quotient quivers)
│   ├── spinor_blocks.py             # spinor_free_quiver, spin_magnetic_quiver, and implosion_quiver
│   ├── t_rho_sigma.py               # t_rho_sigma, t_su, t_so_even, t_so_odd, t_usp, t_usp_prime, slodowy_quiver, Spaltenstein duals
│   ├── merging.py                   # TRhoSigmaMerger, star_quiver (gluing T_rho[G] legs onto central nodes)
│   └── search.py                    # StarQuiverDatabase, E7/E8QuiverDatabase, star/e7/e8_quiver_database, get_partitions
├── hilbert_series/
│   ├── __init__.py
│   ├── core.py                      # Top-level hilbert_series entry point (_CallableHilbertSeriesModule)
│   ├── result.py                    # SeriesResult class (term indexing, unrefine, pl/pe, resum, integrate, HWG, LaTeX/Mathematica)
│   ├── branches/
│   │   ├── __init__.py
│   │   ├── coulomb/
│   │   │   ├── __init__.py
│   │   │   ├── core.py              # hilbert_series_coulomb_branch, hilbert_series_coulomb_branch_wreathed
│   │   │   ├── evaluation.py        # Cut-vertex branch DP/DFS monopole sums and wreathed twisted-sector averaging
│   │   │   ├── numba_compute.py     # Numba-compiled transfer-matrix DP and parallel DFS monopole routines
│   │   │   └── utils.py             # Casimir prefactors, delta_contribution, flux generators, complexity estimates
│   │   └── higgs/
│   │       ├── __init__.py
│   │       ├── core.py              # hilbert_series_higgs_branch, hilbert_series_higgs_branch_wreathed
│   │       ├── evaluation.py        # Molien--Weyl residue elimination and wreathed disconnected gauge group integration
│   │       └── utils.py             # ResPoly, get_dynkin, higgs_bifundamental_character
│   └── utils/
│       ├── __init__.py
│       ├── plethystics.py           # PolySeries arithmetic and pe, pl, pef, plf operators
│       ├── hwg.py                   # highest_weight_generating_function and hwg_to_hs
│       ├── integration.py           # integrate_series (continuous Weyl Haar residue and discrete Molien averaging)
│       ├── factorization.py         # find_cut_vertices, get_best_cut_vertex, decompose_branches, group_isomorphic_branches
│       └── utils.py                 # rewrite_in_fugacities, decompose_series_characters, collect_expansion, resum_hilbert_series, to_latex, to_mathematica
└── liealgebras/
    ├── __init__.py
    ├── properties.py                # canonicalize_algebra, rank_of, dim_of, kac_marks, valid_affine_twists, Bourbaki <-> Slansky
    ├── root_space.py                # RootSpace, parse_algebra, affine Cartan matrices, Weyl orbit, dim_orbit, lowest_orbit
    ├── representations.py           # HighestWeight, RepresentationList, Representation, Weyl dimension, Casimir, Dynkin index
    ├── tensor_products.py           # RepSum and Klimyk Clebsch--Gordan decompose_product
    ├── branching_rules.py           # BranchingEngine, get_subalgebras, projection_matrix, decompose_irrep
    ├── characters.py                # AlgebraMatch, identify_algebra, character_decomposition, irrep_character, haar_measure
    ├── nilpotent_orbits.py          # NilpotentOrbit, NilpotentOrbitList, OrbitHasseDiagram, FJLS/KP slice posets, and Special Pieces
    ├── automorphisms.py             # KacAutomorphism, AffineDiagramHomomorphism, kac_automorphisms, canonical_automorphism_lift
    ├── groups.py                    # LieGroupCenter, GlobalLieGroup, center_of, global_forms, lie_group
    ├── anomalies.py                 # LiftingObstruction, lifting_obstruction, stiefel_whitney_obstruction
    ├── plotting.py                  # plot_dynkin, plot_dynkins, plot_roots, plot_weights, plot_branching
    ├── branching_cache.json         # Precomputed maximal regular subalgebra projection matrices
    └── special_embeddings.json      # Parametric and exceptional special subalgebra projection matrices
```

---

## Citing `mqtools`

If you use `mqtools` in a publication, please cite the companion paper ([`arXiv:2612.27352`](https://arxiv.org/abs/2612.27352)) together with the software package using the BibTeX records below (citation details are also provided in [`CITATION.cff`](https://github.com/alexmininno/mqtools/blob/main/CITATION.cff)):

```bibtex
@article{Mininno:2026lnc,
    author = "Mininno, Alessandro",
    title = "{MQTools: A Python module for 3d $\mathcal{N}=4$ Superconformal Field Theories}",
    eprint = "2612.27352",
    archivePrefix = "arXiv",
    primaryClass = "hep-th",
    month = "12",
    year = "2026"
}

@misc{Mininno:2026mqtools,
    author       = "Mininno, Alessandro",
    title        = "{MQTools: Magnetic Quiver Tools}",
    year         = "2026",
    howpublished = "\url{https://github.com/alexmininno/mqtools}",
    note         = "Version 0.9.0, documentation at \url{https://www.amininno.com/mqtools/}"
}
```
