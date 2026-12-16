# mqtools

[![Documentation](https://img.shields.io/badge/docs-amininno.com%2Fmqtools-indigo?style=flat&logo=materialformkdocs)](https://amininno.com/mqtools/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
[![Python 3.13+](https://img.shields.io/badge/python-3.13+-blue.svg)](https://www.python.org/downloads/)

> 📖 **Interactive Documentation & API Reference**: For the complete searchable documentation with interactive navigation, Lie algebra conventions, 19 domain guides, and full API reference, visit the official site at **[amininno.com/mqtools](https://amininno.com/mqtools/)**.

`mqtools` is a Python library for analyzing $3\text{d}$ $\mathcal{N}=4$ quiver gauge theories and magnetic quivers, together with their Coulomb and Higgs branch moduli spaces. It computes Hilbert series (unrefined, refined, or wreathed) on both branches. Plethystic operators and Highest Weight Generating (HWG) functions extract chiral-ring generators and syzygies, as well as global flavor symmetries, from those series. For Lie-algebraic calculations, the package provides root systems and representations of semisimple Lie algebras (including subalgebra branching rules) together with Kac automorphisms of finite order and global Lie groups with checks of discrete 't Hooft anomalies. We also implement classifications of nilpotent orbits and $T^\sigma_\rho[G]$ constructions, paired with Hasse diagrams built from quiver subtraction and deformations.

In [`mqtools/__init__.py`](mqtools/__init__.py), the root namespace exports `mqtools.__version__` together with all 240 public symbols (51 classes and 185 functions, plus 4 constants), so scripts can import any routine without submodule paths. Twenty worked tutorials accompany the package in [`tutorials/`](tutorials/). Each topic there is provided both as a `# %%` cell-formatted Python script and as an executed Jupyter notebook.

---

## Installation and Virtual Environment Setup

`mqtools` requires Python `3.13` or newer. Package metadata and dependency groups are declared in [`pyproject.toml`](pyproject.toml), supporting both standard Python `venv` + `pip` setups and [`uv`](https://docs.astral.sh/uv/):

- **Core Package & Notebook Dependencies (`[project].dependencies`)**: `matplotlib`, `networkx`, `numba`, `numpy`, `psutil`, `scipy`, `sympy`, `tqdm`, `ipykernel`, and `ipywidgets`. Installing `mqtools` from PyPI or GitHub provides everything required to import `mqtools` in standalone scripts and Jupyter notebooks.
- **Optional Extras (`[project.optional-dependencies]`)**: `dataframe` / `pandas` (`pandas` for `QuiverDatabase.to_dataframe()`), `dev` (`pytest`, `pytest-cov`, `ruff`, `debugpy`, `py-spy`), and `docs` (`mkdocs-material`).

### 1. Installing in Your Own Working Directory (Recommended)

For daily work, keep your scripts outside the repository. We recommend creating a separate project folder with its own Python 3.13+ virtual environment and installing `mqtools` as a standard package either from PyPI or from GitHub.

#### Option A: Standard `venv` + `pip`

```bash
mkdir my_project && cd my_project
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Install from PyPI:
pip install mqtools

# Or install the latest revision from GitHub:
pip install git+https://github.com/alexmininno/mqtools.git

# Optional: include pandas DataFrame support, or install from a local folder on disk:
pip install "mqtools[dataframe]"
pip install /path/to/mqtools
```

*(An existing virtual or Conda environment works as well. Once a Python 3.13+ environment is active, run `pip install mqtools` or `pip install git+https://github.com/alexmininno/mqtools.git` inside it.)*

#### Option B: Using `uv`

```bash
mkdir my_project && cd my_project
uv init --python 3.13

# Add from PyPI:
uv add mqtools

# Or add directly from GitHub:
uv add git+https://github.com/alexmininno/mqtools.git
```

*(If you prefer a plain `.venv/` without creating a `pyproject.toml`, run `uv venv --python 3.13 && source .venv/bin/activate && uv pip install mqtools`.)*

Verify the installation from `my_project/`:

```bash
python -c "import mqtools as mq; print(mq.t_su(3))"
# (or with uv: uv run python -c "import mqtools as mq; print(mq.t_su(3))")
```

### 2. Local Repository Clone (Tutorials and Development)

Clone the repository for local development or testing. From a local checkout, you can run the interactive scripts and notebooks in [`tutorials/`](tutorials/), execute the test suite, or modify `mqtools` in editable mode:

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

`uv sync` creates `.venv/` at the repository root. From that directory, `uv run` executes any Python script or `# %%` tutorial inside `.venv` without requiring you to activate the virtual environment in your shell first:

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
```

#### Option B: Without `uv` (Standard `venv` + `pip`)

Without `uv`, create `.venv/` under Python 3.13+. Activate that environment in your shell and install `mqtools` in editable mode with `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate

# Install mqtools with all core and tutorial/notebook dependencies:
pip install -e .

# Or also include development, testing, linting, and debugging tools:
pip install -e ".[dev]"
```

Once `.venv` is active, run any tutorial with `python`. Without activating the shell environment, you can invoke `.venv/bin/python` on any script or `# %%` tutorial file:

```bash
python tutorials/00_configure_mqtools.py
# or without activating .venv:
.venv/bin/python tutorials/00_configure_mqtools.py
```

---

## Running `.ipynb` Notebooks

Whether you created a virtual environment inside your own working folder (`my_project/.venv`, Section 1) or inside a cloned `mqtools/` folder (Section 2), opening an `.ipynb` notebook in Jupyter or an IDE requires binding the notebook kernel to `.venv/bin/python`. There are three ways to set up this connection.

### Method 1: Register `.venv` as a Named Jupyter Kernel (Recommended)

`mqtools` installs `ipykernel` by default. Register `.venv` once as a Jupyter kernel for your user account:

```bash
# With uv:
uv run python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"

# Without uv (with .venv activated, or via .venv/bin/python):
.venv/bin/python -m ipykernel install --user --name mqtools --display-name "Python 3 (mqtools)"
```

Here, the installer binds **"Python 3 (mqtools)"** to `.venv/bin/python`. All notebooks in [`tutorials/`](tutorials/) record `"display_name": "Python 3 (mqtools)"` in their metadata, so JupyterLab and classic Jupyter Notebook (as well as VS Code, Cursor, Antigravity, PyCharm, or Zed) select that kernel when opening any tutorial notebook.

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

When opening a notebook in [`tutorials/`](tutorials/), select **Python 3 (mqtools)** (or `Python 3 (ipykernel)`) from the kernel menu.

### Method 3: Select `.venv/bin/python` in an IDE (VS Code, Cursor, Antigravity, PyCharm)

1. Open the `mqtools/` repository root folder in your IDE.
2. Open any `.ipynb` file in [`tutorials/`](tutorials/) (starting with [`tutorials/00_configure_mqtools.ipynb`](tutorials/00_configure_mqtools.ipynb)).
3. Click **Select Kernel** in the top-right corner of the notebook editor.
4. Select **Python Environments...** $\to$ `./.venv/bin/python` (or **Jupyter Kernel...** $\to$ **Python 3 (mqtools)** if registered via Method 1).

---

## Interactive Tutorials (`tutorials/`)

The [`tutorials/`](tutorials/) directory contains paired `.py` (`# %%` cell format) and `.ipynb` tutorials:

- **`00_configure_mqtools`** ([`.py`](tutorials/00_configure_mqtools.py) | [`.ipynb`](tutorials/00_configure_mqtools.ipynb)): Kernel and `.venv` checks, flat top-level namespace imports (`import mqtools as mq` and `from mqtools import ...`), symbolic variable helpers (`symbols`, `var`), and console (`repr`, `str`, `.summary()`) vs. Jupyter rich rendering (`_repr_html_`, `_repr_latex_`).
- **`01_quiver_construction_and_manipulation`** ([`.py`](tutorials/01_quiver_construction_and_manipulation.py) | [`.ipynb`](tutorials/01_quiver_construction_and_manipulation.ipynb)): Constructing unitary, $\text{SU}(N)$, orthosymplectic ($\text{SO}/\text{USp}$), mixed, and adjoint/charge-$q$ looped quivers from node/edge lists, adjacency matrices, ASCII string DSL, and parametric factories (`linear`, `star`, `star_quiver`, `affine`, `from_dynkin`, `t_rho_sigma`), together with framing, unframing, and TikZ/LaTeX/Mathematica export.
- **`02_quiver_topology_diagnostics_and_automorphisms`** ([`.py`](tutorials/02_quiver_topology_diagnostics_and_automorphisms.py) | [`.ipynb`](tutorials/02_quiver_topology_diagnostics_and_automorphisms.ipynb)): Node excess and Gaiotto--Witten balance classification (`Good`, `Ugly`, `Bad`), quaternionic Coulomb and Higgs branch dimensions (`dim_cb`, `dim_hb`), star/affine/$E_{6,7,8}$ topological recognition, generating partition recovery, Weisfeiler--Lehman isomorphism hashing, and discrete graph automorphism groups (`SymmetryGroup`) and subgroup lattices (`SubgroupList`).
- **`03_hilbert_series_and_series_result_workflows`** ([`.py`](tutorials/03_hilbert_series_and_series_result_workflows.py) | [`.ipynb`](tutorials/03_hilbert_series_and_series_result_workflows.ipynb)): Unified Coulomb and Higgs branch Hilbert series entry points (`hilbert_series`, `hilbert_series_coulomb_branch`, `hilbert_series_higgs_branch`, `q.coulomb_hs`, `q.higgs_hs`), full/partial node refinement (`refined`, `unrefine_nodes`, `fugacities`), explicit $\text{U}(1)$ `decoupling_node` selection, `double_charge` and orthosymplectic `half_integer` grading with `omega_z2_replace`, `SeriesResult` indexing/slicing/`.coeff()`/`.subs()`/`.unrefine()`/`.collect()`, and LaTeX and Mathematica export (`to_latex`, `to_mathematica`).
- **`04_plethystic_calculus_and_rational_resummation`** ([`.py`](tutorials/04_plethystic_calculus_and_rational_resummation.py) | [`.ipynb`](tutorials/04_plethystic_calculus_and_rational_resummation.ipynb)): Bosonic and fermionic Plethystic Exponentials and Logarithms (`pl`, `pe`, `pef`, `plf`, and the multivariate `PolySeries` engine) for chiral ring generator and syzygy extraction, together with palindromic rational resummation (`resum_hilbert_series`, `.resum()`, `max_pole_order`) on unrefined and refined Coulomb and Higgs branch Hilbert series.
- **`05_monopole_building_blocks_and_cut_vertex_decomposition`** ([`.py`](tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.py) | [`.ipynb`](tutorials/05_monopole_building_blocks_and_cut_vertex_decomposition.ipynb)): Weyl-ordered magnetic flux lattices (`generate_fluxes`), additive conformal dimension building blocks (`local_monopole_dim_2x`, `mixing_dim_2x`, `delta_contribution`), residual gauge group Casimir prefactors (`prefactor`, `prefactor_series_2x`), DP vs. parallel DFS complexity routing (`estimate_hs_complexity`), articulation node discovery and branch isomorphism grouping (`find_cut_vertices`, `get_best_cut_vertex`, `decompose_branches`, `group_isomorphic_branches`), and manual factorized Coulomb branch recombination.
- **`06_gauging_haar_measures_and_weyl_integration`** ([`.py`](tutorials/06_gauging_haar_measures_and_weyl_integration.py) | [`.ipynb`](tutorials/06_gauging_haar_measures_and_weyl_integration.ipynb)): Reduced Weyl Haar measures (`haar_measure`), Dynkin highest-weight and bifundamental character builders (`get_dynkin`, `higgs_bifundamental_character`), character orthogonality and manual Molien--Weyl Higgs branch integrand assembly (`integrate_series`, `.integrate()`), continuous flavor node gauging vs. quiver unframing, McKay ADE Kleinian singularities $\mathbb{C}^2 / \Gamma$, and discrete finite-group isotypic projections (`irrep_chi` over `"S3"`, `"Alt3"`).
- **`07_wreathing_and_discrete_quotients`** ([`.py`](tutorials/07_wreathing_and_discrete_quotients.py) | [`.ipynb`](tutorials/07_wreathing_and_discrete_quotients.ipynb)): Graph automorphisms and closed subgroup lattices (`q.symmetries`, `q.get_subgroups`, `q.subgroups`, `find_all_subgroups`, `generate_subgroup`), interchangeable wreathed Hilbert series entry points (`q.wreathed_hs`, `q.coulomb_hs`, `q.higgs_hs`, `hilbert_series`, `hilbert_series_coulomb_branch_wreathed`, `hilbert_series_higgs_branch_wreathed`), twisted monopole summation on affine $\hat{E}_6$ ($S_3$) and affine $\hat{D}_4$ ($S_4$, including non-conjugate equal-order subgroups `"S2"` vs. `"double_transposition"` and `"Z4"` vs. `"normal_klein"` vs. `"non_normal_klein"`), orbit-folded topological fugacities (`refined=True`) with Lie algebra identification ($D_4 \to B_3 \to G_2$), framed unitary and orthosymplectic wreathed Coulomb branches, and cycle-holonomy Molien--Weyl integration on wreathed Higgs branches ($\mathbb{C}^2 / \text{BT} \to \mathbb{C}^2 / \text{BO}$ and $\mathbb{C}^2 / \text{BD}_2$).
- **`08_lie_algebras_root_systems_and_representations`** ([`.py`](tutorials/08_lie_algebras_root_systems_and_representations.py) | [`.ipynb`](tutorials/08_lie_algebras_root_systems_and_representations.ipynb)): Cartan--Weyl root systems (`RootSpace`, `parse_algebra`, `canonicalize_algebra`, `rank_of`, `dim_of`, `dimension_of`, `find_lie_algebras_by_dimension`), Bourbaki vs. Slansky conventions (`dynkin_bourbaki_to_slansky`, `dynkin_slansky_to_bourbaki`, `get_slansky_permutation`), irreducible representations (`irrep`, `Representation`, `HighestWeight`, `RepresentationList`, `resolve_representation`, `find_highest_weights_by_dimension`, `find_name_by_highest_weights`, `weyl_dimension`, `casimir_invariant`, `index_of`, `is_real_irrep`, `is_complex_irrep`, `get_conjugate_irrep`, `get_conjugate_weight`), Weyl orbits and Freudenthal weight multiplicities (`orbit`, `dim_orbit`, `lowest_orbit`), Klimyk Clebsch--Gordan tensor products (`decompose_product`, `*`, `RepSum`) on simple and composite $\mathfrak{g} \oplus \mathfrak{u}(1)$ algebras, and root/weight lattice visualization (`plot_dynkin`, `plot_roots`, `plot_weights`).
- **`09_subalgebra_embeddings_and_branching_rules`** ([`.py`](tutorials/09_subalgebra_embeddings_and_branching_rules.py) | [`.ipynb`](tutorials/09_subalgebra_embeddings_and_branching_rules.ipynb)): Maximal regular (`"R"`), special (`"S"`), and non-semisimple embeddings (`get_subalgebras`, `projection_matrix`, `decompose_irrep`, `.branch_to()`, `BranchingEngine`), non-maximal multi-step chains, pairwise diagonal contractions (`"D"`), high-rank classical special families ($A, B, C, D$), character checks under weight-space projection, and Hasse branching lattice visualization (`plot_branching`).
- **`10_global_symmetry_identification_and_characters`** ([`.py`](tutorials/10_global_symmetry_identification_and_characters.py) | [`.ipynb`](tutorials/10_global_symmetry_identification_and_characters.ipynb)): Weyl character construction and weight-space extraction (`irrep_character`, `adjoint_character`, `make_character`, `star_product`, `monomial_coefficient`, `highest_weights_from`), automated four-depth global symmetry identification (`identify_algebra`, `.identify_algebra()`, `find_fugacity_mapping`, `AlgebraMatch`) for simple ($\mathfrak{d}_4$, $\mathfrak{a}_3$) and composite semisimple-plus-abelian ($\mathfrak{a}_2 \oplus \mathfrak{u}(1)$, $\mathfrak{a}_1 \oplus \mathfrak{u}(1)^2$) algebras on both Coulomb and Higgs branches, Plethystic Logarithm filtering (`use_pl=True`) for Gaiotto--Witten `Ugly` quivers with decoupled spin-$1/2$ free hypermultiplets under `double_charge=False` and `double_charge=True`, standard root-space fugacity rewriting and order-by-order character decomposition (`rewrite_in_fugacities`, `character_decomposition`, `decompose_series_characters`, `.decompose()`, `.unrefine()`, `.to_latex()`, `.to_mathematica()`), Highest Weight Generating (HWG) functions and inverse character reconstruction on both Coulomb and Higgs branches (`highest_weight_generating_function`, `.to_hwg()`, `hwg_to_hs`, `.to_hs()`, `.to_latex()`, `.to_mathematica()`), and automated enhanced vs. manifest flavor symmetry discovery on wreathed affine $\hat{E}_6$ ($1, \mathbb{Z}_2, \mathbb{Z}_3, S_3$) and $\hat{D}_5$ ($1, \mathbb{Z}_2, \mathbb{Z}_2^{\text{double}}, \mathbb{Z}_2^{\text{stem}}, \mathbb{Z}_2 \times \mathbb{Z}_2, \mathbb{Z}_4, D_4$) quivers.
- **`11_nilpotent_orbits_and_t_rho_sigma_theories`** ([`.py`](tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.py) | [`.ipynb`](tutorials/11_nilpotent_orbits_and_t_rho_sigma_theories.ipynb)): Classical partition and exceptional Bala--Carter nilpotent orbit catalogs (`nilpotent_orbits`, `get_nilpotent_orbit`, `identify_nilpotent_orbit`, `identify_classical`, `dim_su`, `dim_so`, `dim_usp`) including chiral spinor orbit splitting (`^I`, `^II`) in $D_{2k}$ ($\mathrm{SO}(4k)$) and Collingwood--McGovern reductive centralizers, Jacobson--Morozov $\mathfrak{sl}_2$ triples, weighted Dynkin characteristics, and $D_4$ triality branching (`classical_partition_to_weighted_dynkin`, `.weighted_dynkin_diagram()`, `.sl2_projection_matrix()`, `.branch_sl2_irrep()`, `.branch_sl2_adjoint()`, `.dim_from_branching()`), classical parity constraints, dominance partial order, $B/C/D$-collapse, and Barbasch--Vogan--Spaltenstein duality (`get_partitions`, `is_partition`, `dual_partition`, `dominates_partition`, `collapse_partition`, `spaltenstein_dual`, `.is_special`, `.spaltenstein_dual()`), unitary $T_\rho^\sigma[\mathrm{SU}(N)]$ linear quivers (`t_su`, `t_su_ranks`, `t_rho_sigma`, `Quiver.t_rho_sigma`) and Slodowy slice $3\text{d}$ mirror symmetry, orthosymplectic parity-rounding operators (`r_o_even`, `r_o_odd`, `r_usp`) and alternating $\mathrm{SO}/\mathrm{USp}$ builders (`t_so_even`, `t_so_odd`, `t_usp`, `t_usp_prime` and `*_ranks`), $\mathrm{SO}(2k)$ vs. $\mathrm{Spin}(2k)$ magnetic lattices (`half_integer=False` vs. `True`), Langlands-dual $T_\rho^\sigma[\mathrm{SO}(2n+1)] \leftrightarrow T_\sigma^\rho[\mathrm{USp}(2n)]$ mirror Hilbert series, and $\mathrm{O}(2m+1) \cong \mathrm{SO}(2m+1) \times \mathbb{Z}_2$ $\epsilon$-baryon parity projection in $T_\rho^\sigma[\mathrm{USp}'(2n)]$.
- **`12_quiver_subtraction_and_deformations`** ([`.py`](tutorials/12_quiver_subtraction_and_deformations.py) | [`.ipynb`](tutorials/12_quiver_subtraction_and_deformations.ipynb)): Connected and disconnected induced `SubQuiver` lattices (`subquivers`, `q.subquivers`, `.get_quiver`), affine Dynkin Kraft--Procesi Coulomb branch subtractions with $\mathrm{U}(1)$ rebalancing and Crawley--Boevey flavor unframing (`available_subtractions`, `subtract_quiver`, `q.available_subtractions`, `q.subtract`), Higgs-branch-preserving scaled Dynkin deformations and `SubtractionMatchList` indexing (`available_deformations`, `deform_quiver`, `q.available_deformations`, `q.deform`, `.transitions`, `.delta_cb`, `.delta_hb`, `.summary()`, `.filter()`), Fayet--Iliopoulos (FI) deformations via non-good quiver subtractions, frozen intermediate rebalancing (`fi_nodes`, `fi_only`, `freeze_rebalancing`, `q.reset_rebalancing`), and the full $E_8 \to E_7 \to E_6 (T_4) \to \text{class-}\mathcal{S}$ star-quiver RG flow cascade (`arXiv:2411.03425`), unitary $\mathrm{SU}(n)$ hyper-Kähler quotient subtractions and the Junction Union Rule (`available_quotients`, `quotient_subtract`, `q.available_quotients`, `q.quotient`), classical $\mathrm{USp}(2n)$ junction-splitting and $\mathrm{SO}(m)$ edge-folding quotients, and orthosymplectic quotient and Kraft--Procesi subtractions with $C_1 \simeq \mathrm{USp}(2)$ rebalancing and framing preservation.
- **`13_hasse_diagrams_and_visualization`** ([`.py`](tutorials/13_hasse_diagrams_and_visualization.py) | [`.ipynb`](tutorials/13_hasse_diagrams_and_visualization.ipynb)): Static quiver plotting in `"auto"` (star-aware), `"linear"`, `"circular"`, `"kamada_kawai"`, `"spring"`, `"spectral"`, and custom planar `{node_id: (x, y)}` layouts (`q.plot`, `plot_quiver`), uniform and per-node marker sizing (`node_size`, `flavor_node_size`, `font_size`, `edge_width`) and custom gauge/flavor marker shapes (`gauge_shape`, `flavor_shape`), all eight node label modes distinguishing defining vector dimension (`label="N"`) from Cartan rank (`label="rank"`) together with `"algebra"`, `"index"`, `"excess"`, `"excess_number"`, `"cluster"`, and `"count"`, self-loops, legends, and LaTeX TikZ export (`to_tikz`, `tikz_preamble`), Coulomb-branch `HasseDiagram` construction (`q.hasse_diagram`, `hasse_diagram`) with Option A multi-edge Kleinian $A_{k-1} = \mathbb{C}^2/\mathbb{Z}_k$ slices on $T[\mathrm{SU}(6)]$ ($p(6) = 11$ nilpotent orbits of $\mathfrak{sl}_6$), reconverging Sicilian $T_4$ star slices ($E_6^{(1)} / E_7^{(1)}$), unitary/classical/orthosymplectic dashed hyper-Kähler quotient branches (`quotients=...`, `max_quotient_jumps=...`), container indexing (`hd[0]`, `hd["Q0"]`, `hd.theories`, `.get_minimal_theories()`, `.get_spines()`, `.summary()`), and complex-dimension nilpotent orbit matching (`.identify_nilpotent_orbit()`), Higgs-branch-preserving strict-DAG `DeformerDiagram` flows (`q.deformation_diagram`, `q.deformer_diagram`, `deformation_diagram`, `deformer_diagram`) on $2 \cdot E_6^{(1)}$, topological vs. Coulomb/Higgs-dimension diagram stratification (`layout="hierarchical" | "dimension" | "dim_cb" | "dim_hb"`, `draw_quivers=True`, `quiver_node_size`), subplot theory galleries (`.plot_theory_gallery()`), and side-by-side spine isolation (`.plot_spines()`, `interactive_spine_plot`).
- **`14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts`** ([`.py`](tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.py) | [`.ipynb`](tutorials/14_twisted_affine_algebras_kac_automorphisms_and_chevalley_lifts.ipynb)): Untwisted and twisted affine Kac--Moody generalized Cartan matrices, Kac marks, and dual comarks (`valid_affine_twists`, `kac_marks`, `affine_marks`, `rs.affine_cartan_matrix`, `plot_dynkin`, `plot_dynkins`) for all six twisted families ($A_{2k}^{(2)}, A_{2k-1}^{(2)}, D_{k+1}^{(2)}, E_6^{(2)}, D_4^{(3)}$), outer and affine diagram automorphism groups (`outer_automorphism_group`, `affine_diagram_automorphisms`) including semisimple factor wreathing, Kac's finite-order automorphism classification (`kac_automorphisms`, `kac_automorphism`, `KacAutomorphism`) by `Aut`/`Inn`/`GlobalLieGroup` conjugacy, $\mathbb{Z}_N$ gradings, $D_4^{(3)}$ triality, and $E_8$ order-$3$/$6$ classes, and Carter's torsion-free Chevalley lift (`canonical_automorphism_lift`, `AffineDiagramHomomorphism`, `.align_quiver()`, `quiver=...`) matched 1-to-1 against $t^1$ wreathed $E_6^{(1)}$ and $D_5^{(1)}$ Coulomb branch Hilbert series (`arXiv:2609.20917v1`).
- **`15_global_lie_groups_centers_and_discrete_anomalies`** ([`.py`](tutorials/15_global_lie_groups_centers_and_discrete_anomalies.py) | [`.ipynb`](tutorials/15_global_lie_groups_centers_and_discrete_anomalies.ipynb)): Smith-normal-form universal-cover centers (`center_of`, `LieGroupCenter`), global compact Lie groups (`global_forms`, `lie_group`, `simply_connected_group`, `adjoint_group`, `GlobalLieGroup`, `.is_isomorphic_to()`, `.admits_representation()`, `.torsion_homomorphisms()`), and Stiefel--Whitney degree-2 cohomology obstructions (`lifting_obstruction`, `stiefel_whitney_obstruction`, `LiftingObstruction`) diagnosing discrete 't Hooft anomalies, $\mathrm{SO}(10) \to \mathrm{PSO}(10)$ spinor trivialization, $\mathrm{Ss}(12)/\mathrm{Sc}(12)$ chirality duality, and diagonal composite quotients.
- **`16_exotic_gauge_groups_global_forms_and_generalized_matter`** ([`.py`](tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.py) | [`.ipynb`](tutorials/16_exotic_gauge_groups_global_forms_and_generalized_matter.ipynb)): Simply connected $\mathrm{Spin}(N)$, disconnected $\mathrm{Pin}^\pm(N)$ and $\mathrm{O}^\pm(N)$ (including rank-zero $\mathrm{O}^\pm(1)$), and exceptional ($G_2, F_4, E_{6,7,8}$) gauge and flavor nodes, explicit single-node matter attachments (`q.add_matter`, `add_matter`), rank-$2$ tensor ($\Lambda^2, \mathrm{Sym}^2$), determinant ($\det^q$), and traceless self-loop hypermultiplets (`@asym`, `@sym`, `@det`, `@adj`), parallel signed unitary edges and multi-node hyperedge matter (`q.add_hyperedge`, `q.hyperedges`), fixed-charge $\mathrm{U}(1)$ ungauging, linear magnetic `lattice_constraints`, and outer-automorphism `discrete_gauging`, $3\text{d}$ $\mathbb{Z}_2$ parity-anomaly checks, multi-kernel $\mathrm{U}(1)^k$ and $\mathbb{Z}_2^m$ trifundamental and quadrifundamental point-Higgs quivers (`arXiv:2612.00127`) with $B_2$ symmetry/HWG identification and Padé resummation, and discrete $S_n$ wreathing over $G_2$, $\mathrm{O}^+(2)$, and symplectic hyperedge legs.
- **`17_quiver_catalogs_star_mergers_and_parallel_pipelines`** ([`.py`](tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.py) | [`.ipynb`](tutorials/17_quiver_catalogs_star_mergers_and_parallel_pipelines.ipynb)): Finite, untwisted affine, and hyper-Kähler $G / \mathrm{U}(1)$ quotient quiver templates (`dynkin_quiver`, `affine_dynkin_quiver`, `quotient_quiver`) from Cartan identifiers, `(series, rank)` tuples, physics group strings, and `k`-scaled dual Coxeter marks, filterable/sliceable/name-indexable template catalogs (`dynkin_quivers`, `affine_dynkin_quivers`, `quotient_quivers`, `DynkinDiagram`, `AffineDynkinQuivers`, `QuotientQuivers`), gluing Gaiotto--Witten $T_{\rho}[G^\vee]$ tails (`star_quiver`, `TRhoSigmaMerger.merge`) and recovering generating partitions (`get_generating_partitions`) on all five central hub families (`"U"`, `"SO_even"`, `"USp"`, `"SO_odd"`, `"USp_prime"`), pure orthosymplectic Chacaltana--Distler star realizations of $\overline{\mathcal{O}}_{\min}(E_{6,7,8})$, exhaustive `"Good"` star-quiver search with Lusztig/Spaltenstein single-leg collapse deduplication (`star_quiver_database`, `e7_quiver_database`, `e8_quiver_database`, `StarQuiverDatabase`, `E7QuiverDatabase`, `E8QuiverDatabase`), connected multigraph enumeration (`connected_quiver_database`, `generate_connected_multigraphs`), self-managed out-of-core `DiskQueue` (`disk_queue`) frontier rotation (`enqueue`, `swap_layers`, `fetch_batch`, `cleanup`), Weisfeiler--Lehman isomorphism hashing modulo rebalancing flags (`get_quiver_id`), atomic JSON `DatabaseGraph` persistence (`database_graph`, `save_database_graph`, `load_database_graph`, `load_visited_ids`), and fixed-$\dim_{\mathbb{H}}\mathcal{M}_H$ seed expansion and parallel BFS deformation scans tunneling through non-star intermediate quivers (`process_hb_seeds`, `expand_batch`, `run_bfs_pipeline`).
- **`18_parallel_hilbert_series_verification`** ([`.py`](tutorials/18_parallel_hilbert_series_verification.py) | [`.ipynb`](tutorials/18_parallel_hilbert_series_verification.ipynb)): Multi-threaded (`num_cpus > 1`) Numba Dynamic Programming (Phase-1 leaf stripping and Phase-2 contiguous flat-slab frontier elimination) and 3-level parallel Depth-First Search (`force_dfs=True`) monopole summation on full quivers, cut-vertex branches, topological fugacity refinement, and root-level $\mathrm{U}(1)$ decoupling. For $\Gamma$-wreathed, exotic, and star quivers, both engines match order by order.
- **`19_database_io_and_serialization`** ([`.py`](tutorials/19_database_io_and_serialization.py) | [`.ipynb`](tutorials/19_database_io_and_serialization.ipynb)): Binary `.mqdb` and JSON serialization (`save`, `load`, `read_mqdb`, `read_json`, `read_csv`, `read_pickle`, `to_pickle`, `convert_database`) for all `mqtools` domain classes, `hs_kwargs` inheritance on `Quiver` for Coulomb, Higgs, and wreathed branches, and multi-branch `QuiverRecord` and `QuiverDatabase` querying, filtering, and deduplication. In addition, it covers external JSON schema loading and inspection of the literature archive `mqtools_database_v1.mqdb`.

---

## Running the Test Suite (`tests/`)

The [`tests/`](tests/) directory is tracked in the Git repository while excluded from the PyPI wheel (`.whl`) and source distribution (`MANIFEST.in`); continuous integration runs the suite both on source checkouts and against the built wheel in an isolated temporary folder. Once the `dev` dependency group is installed in a local clone (`uv sync` or `pip install -e ".[dev]"`), run `pytest` from the repository root:

```bash
# Full test suite (600 tests: 591 standard + 9 @pytest.mark.slow integration tests):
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

Mathematical and physical routines in `mqtools` are tested along three axes. In addition, [`tests/test_public_api.py`](tests/test_public_api.py) checks all `240` exported symbols in `mqtools.__all__` and parses every `tests/**/test_*.py` syntax tree to confirm `240/240` live test coverage:

- **Closed-Form Chiral-Ring Series & Plethystic Identities**: Unrefined, refined, and discrete-wreathed Coulomb and Higgs branch Hilbert series are compared against closed-form analytical expressions and plethystic generators on SQED, SQCD, affine ADE instanton quivers, Kleinian $\mathbb{C}^2 / \Gamma$ singularities, and exceptional $G_2$ and $F_4$ quivers.
- **Cross-Branch Mirror Dualities & Cross-Engine Differential Checks**: $3\text{d}$ mirror symmetry $\mathrm{HS}_C(T_\rho^\sigma[G]) = \mathrm{HS}_H(T_\sigma^\rho[G^\vee])$ is checked on unitary and Langlands-dual orthosymplectic pairs, compiled Numba leaf-stripping and flat-slab dynamic-programming monopole kernels are compared against parallel depth-first search and Molien--Weyl residue integrals, and Weyl character expansions are inverted round-trip against Highest Weight Generating functions (`to_hwg` $\leftrightarrow$ `to_hs`).
- **Algebraic, Topological & Mutation-Tested Invariants**: Dedicated tests check Gaiotto--Witten node excesses and collective or orthosymplectic monopole unitarity bounds, Smith-normal-form universal-cover centers and Stiefel--Whitney lifting obstructions, Carter's Chevalley automorphism lifts against wreathed $t^1$ currents, dimension and balance conservation under Kraft--Procesi, hyper-Kähler quotient, and Fayet--Iliopoulos transitions, and lossless `.mqdb`, JSON, and CSV database round-trips (`~88%` pure-Python statement coverage, together with `>90%` offline AST mutation scores on core pure-Python algebraic, invariant, and subtraction modules).

```text
tests/
├── conftest.py                                    # Headless Agg Matplotlib cleanup, slow-marker setup, and quiver fixtures
├── test_public_api.py                             # 240/240 mqtools.__all__ export, signature, docstring, and live-AST gate
├── test_core_and_quiver.py                        # QuiverNode, EdgeList, CoreQuiver, Quiver builders, framing, and string DSL
├── test_physics_and_analysis.py                   # Node excess, Gaiotto--Witten balance, dim_cb/dim_hb, WL hashing, and automorphisms
├── test_plotting_and_tikz.py                      # Quiver Matplotlib layouts, node label modes, self-loops, and LaTeX/TikZ export
├── test_io_and_persistence.py                     # Lossless .mqdb, JSON, CSV, and pickle round-trips for QuiverRecord and QuiverDatabase
├── deformation/
│   ├── test_subquiver_and_subtraction.py          # SubQuiver enumeration, match containers, and affine Kraft--Procesi subtractions
│   └── test_quotients_and_deformer.py             # Unitary/classical/OS hyper-Kähler quotients and Fayet--Iliopoulos deformations
├── diagrams/
│   └── test_hasse_and_deformation_diagrams.py     # HasseDiagram, DeformerDiagram, nilpotent orbit matching, and spine isolation
├── generation/
│   ├── test_catalogs_and_t_rho_sigma.py           # Dynkin/quotient templates, T_rho^sigma[G] builders, and star-quiver mergers
│   └── test_connected_and_bfs_pipeline.py         # Connected multigraph enumeration, out-of-core DiskQueue, and parallel BFS generation
├── hilbert_series/
│   ├── test_coulomb_monopole.py                   # Coulomb branch monopole formula on unitary, SU, OS, and exceptional quivers
│   ├── test_coulomb_engines_and_factorization.py  # Differential checks of Numba leaf-stripping/flat-slab DP vs. DFS and cut-vertices
│   ├── test_coulomb_wreathing.py                  # Discrete-wreathed Coulomb branch monopole sums and twisted-sector folding
│   ├── test_higgs_molien_weyl.py                  # Molien--Weyl residue integration, Kleinian C^2/Gamma quotients, and wreathed Higgs branches
│   └── test_series_result_and_plethystics.py      # SeriesResult algebra, PE/PL/PEF/PLF operators, Padé resummation, and Weyl <-> HWG round-trips
└── liealgebras/
    ├── test_algebras_roots_and_reps.py            # Cartan--Weyl root systems, Bourbaki <-> Slansky bases, irreps, and Klimyk tensor products
    ├── test_characters_and_branching.py           # Weyl characters, Haar measures, regular/special branching rules, and symmetry identification
    ├── test_groups_automorphisms_anomalies.py     # Smith-normal-form centers, global compact groups, Kac/Chevalley lifts, and Stiefel--Whitney obstructions
    ├── test_nilpotent_orbits.py                   # Classical partition and Bala--Carter nilpotent orbits, sl_2 triples, and Spaltenstein duality
    └── test_lie_plotting.py                       # Finite/twisted affine Dynkin diagrams, root/weight projections, and branching lattices
```

---

## Module Structure (`mqtools/`)

```text
mqtools/
├── __init__.py                      # Root namespace hoisting all 240 public symbols (51 classes, 185 functions, 4 constants) and __version__
├── core.py                          # QuiverNode, EdgeList, CoreQuiver (NetworkX-backed graph container)
├── quiver.py                        # Quiver class (builders, framing/unframing, physics/HS/diagram methods, TikZ export)
├── physics.py                       # Node excess, balance classification (Good/Ugly/Bad), dim_cb, dim_hb
├── analysis.py                      # Star/affine/E-shape recognition, WL hashing, automorphisms (SymmetryGroup, SubgroupList)
├── plotting.py                      # plot_quiver, plot_quivers (Matplotlib layouts, subplot grids, labels, self-loops)
├── io.py                            # QuiverRecord, QuiverDatabase, universal .mqdb/.json/.csv/.pkl serialization
├── utils.py                         # Symbolic variable helpers (symbols, var), ASCII string DSL parser, dual_partition
├── queue.py                         # DiskQueue, disk_queue for out-of-core breadth-first quiver generation
├── generation_worker.py             # DatabaseGraph, run_bfs_pipeline, process_hb_seeds, expand_batch, JSON persistence
├── deformation/
│   ├── __init__.py                  # Top-level subquivers, subtract_quiver, deform_quiver, quotient_subtract
│   ├── base.py                      # BaseDeformer, SubtractionMatch, SubtractionMatchList
│   ├── subtraction.py               # QuiverSubtraction (Affine Dynkin Kraft--Procesi transitions and U(1)/USp(2) rebalancing)
│   ├── deformer.py                  # QuiverDeformer (scaled Dynkin & multi-node Fayet--Iliopoulos non-good quiver deformations)
│   ├── quotient.py                  # BaseQuotientSubtraction, Unitary/Classical/Orthosymplectic quotient engines
│   └── subquiver.py                 # SubQuiver (Quiver subclass) and SubQuiverIterator
├── diagrams/
│   ├── __init__.py
│   ├── base.py                      # BaseDiagram, _TheoryStore, hierarchical and dimension layouts
│   ├── hasse.py                     # HasseDiagram (Kraft--Procesi and quotient branches, spine extraction, orbit ID)
│   ├── deformer.py                  # DeformerDiagram (state-space transition graphs)
│   └── cli.py                       # interactive_spine_plot (DFS spine isolation and visualization)
├── generation/
│   ├── __init__.py
│   ├── connected.py                 # ConnectedQuiverDatabase, generate_connected_multigraphs (McKay canonical enumeration)
│   ├── dynkin.py                    # DynkinDiagram, AffineDynkinQuivers, dynkin_quiver(s), affine_dynkin_quiver(s)
│   ├── quotients.py                 # QuotientQuivers, quotient_quiver, quotient_quivers (unitary, classical, OS templates)
│   ├── t_rho_sigma.py               # t_rho_sigma, t_su, t_so_even, t_so_odd, t_usp, t_usp_prime, partition predicates & Spaltenstein duals
│   ├── merging.py                   # TRhoSigmaMerger, star_quiver (gluing T_rho[G] tails onto central nodes)
│   └── search.py                    # StarQuiverDatabase, E7/E8QuiverDatabase, star/e7/e8_quiver_database, get_partitions
├── hilbert_series/
│   ├── __init__.py
│   ├── core.py                      # Unified hilbert_series dispatcher (_CallableHilbertSeriesModule)
│   ├── result.py                    # SeriesResult wrapper (degree indexing, unrefine, pl/pe, resum, integrate, HWG, LaTeX/Mathematica)
│   ├── branches/
│   │   ├── __init__.py
│   │   ├── coulomb/
│   │   │   ├── __init__.py
│   │   │   ├── core.py              # hilbert_series_coulomb_branch, hilbert_series_coulomb_branch_wreathed
│   │   │   ├── evaluation.py        # Cut-vertex branch DP/DFS evaluation and wreathed twisted-sector averaging
│   │   │   ├── numba_compute.py     # JIT-compiled Numba DP and parallel DFS monopole kernels
│   │   │   └── utils.py             # Casimir prefactors, delta_contribution, flux generators, complexity estimation
│   │   └── higgs/
│   │       ├── __init__.py
│   │       ├── core.py              # hilbert_series_higgs_branch, hilbert_series_higgs_branch_wreathed
│   │       ├── evaluation.py        # Molien--Weyl residue elimination and wreathed disconnected gauge group integration
│   │       └── utils.py             # ResPoly, get_dynkin, higgs_bifundamental_character
│   └── utils/
│       ├── __init__.py
│       ├── plethystics.py           # PolySeries engine and singledispatch pe, pl, pef, plf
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
    ├── nilpotent_orbits.py          # NilpotentOrbit, NilpotentOrbitList, NilpotentOrbitCatalog, Bala--Carter & partition orbits
    ├── automorphisms.py             # KacAutomorphism, AffineDiagramHomomorphism, kac_automorphisms, canonical_automorphism_lift
    ├── groups.py                    # LieGroupCenter, GlobalLieGroup, center_of, global_forms, lie_group
    ├── anomalies.py                 # LiftingObstruction, lifting_obstruction, stiefel_whitney_obstruction
    ├── plotting.py                  # plot_dynkin, plot_dynkins, plot_roots, plot_weights, plot_branching
    ├── branching_cache.json         # Precomputed maximal regular subalgebra projection matrices
    └── special_embeddings.json      # Parameterized and exceptional special subalgebra projection matrices
```
