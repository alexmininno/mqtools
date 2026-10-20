"""Tutorial 00: Configuring mqtools, uv kernels, and display conventions."""

# %% [markdown]
# # Tutorial 00: Configuring `mqtools`, `uv` Kernels, and Display Conventions
#
# Every tutorial in `examples/` is distributed in two synchronized formats:
# 1. A cell-formatted Python script (`00_configure_mqtools.py` delimited by
#    `# %%` markers) for terminal execution or interactive cell stepping in
#    VS Code, Cursor, Antigravity, and PyCharm.
# 2. An executed Jupyter notebook (`00_configure_mqtools.ipynb`) with
#    pre-rendered HTML diagnostic tables (`_repr_html_`) and ascending-degree
#    LaTeX series (`_repr_latex_`).
#
# ---
#
# ## Block 0: Running `.ipynb` Notebooks and `.py` Scripts with `uv`
#
# `mqtools` manages its Python environment and locked dependencies via
# [`uv`](https://docs.astral.sh/uv/). Running `uv sync` in the repository root
# builds `.venv/` containing Python 3.13+, `mqtools` in editable mode, and
# `ipykernel`.
#
# Because `.venv/` is local to the project directory, opening an `.ipynb`
# notebook in JupyterLab, classic Jupyter Notebook, or an IDE requires binding
# the notebook kernel to `.venv/bin/python`. Any of the three workflows below
# establishes this connection:
#
# ### Method 1 — Register `.venv` as a Named Jupyter Kernel (Recommended)
# Run once from the repository root:
# ```bash
# uv run python -m ipykernel install --user \
#     --name mqtools --display-name "Python 3 (mqtools)"
# ```
# Every `.ipynb` in `examples/` embeds `"display_name": "Python 3 (mqtools)"` in
# its notebook metadata. Once registered, JupyterLab, Jupyter Notebook, VS Code,
# Cursor, Antigravity, PyCharm, and Zed bind to `.venv/bin/python` upon opening
# the file.
#
# ### Method 2 — Launch JupyterLab or Jupyter Notebook Inside `uv`
# ```bash
# uv run --with jupyterlab jupyter lab
# # or for classic Jupyter Notebook:
# uv run --with notebook jupyter notebook
# ```
#
# ### Method 3 — Select `.venv/bin/python` in an IDE or Execute the `.py` Script
# - **In VS Code / Cursor / Antigravity / PyCharm**: Click **Select Kernel** in
#   the top-right corner of the notebook editor and choose `./.venv/bin/python`
#   (or **Python 3 (mqtools)**).
# - **From the terminal**:
#   ```bash
#   uv run python examples/00_configure_mqtools.py
#   ```
#
# Run the cell below to verify that your active Python interpreter and `mqtools`
# package resolve to this repository's environment.

# %%
import inspect
import pathlib
import sys

import mqtools as mq


repo_root = pathlib.Path(mq.__file__).resolve().parent.parent
print(f"Python version   : {sys.version.split()[0]}")
print(f"Python executable: {sys.executable}")
print(f"mqtools package  : {mq.__file__}")
print(f"Repository root  : {repo_root}")

# %% [markdown]
# ---
#
# ## Block 1: Flat Top-Level Namespace and Copy-Paste Preamble
#
# ### 1.1 Root Namespace Hoisting in `mqtools/__init__.py`
#
# `mqtools/__init__.py` hoists all 42 public classes and 132 public functions to
# the root package namespace. Users never need to import from internal submodule
# paths such as `mqtools.hilbert_series.branches.coulomb` or
# `mqtools.liealgebras.branching_rules`, nor do they need to import `sympy`,
# `networkx`, or `matplotlib` to build quivers, manipulate series, or plot
# Hasse diagrams.
#
# Two import styles work interchangeably across scripts and notebooks:
# - **Qualified namespace access**: `import mqtools as mq` (calling
#   `mq.Quiver(...)`, `mq.hilbert_series(...)`, `mq.decompose_irrep(...)`).
# - **Direct symbol imports**: `from mqtools import Quiver, QuiverNode, ...`.
#
# The cell below provides a copy-paste preamble covering the primary entry
# points across quiver construction, Hilbert series, Lie algebras, nilpotent
# orbits, deformations, and Hasse diagrams, followed by an introspection of
# `mq.__all__`.

# %%
# Copy-paste top-level preamble for scripts and notebooks
from mqtools import (  # noqa: E402, F401
    AffineDynkinQuivers,
    BranchingEngine,
    DeformerDiagram,
    DynkinDiagram,
    E7QuiverDatabase,
    E8QuiverDatabase,
    EdgeList,
    HasseDiagram,
    HighestWeight,
    NilpotentOrbit,
    NilpotentOrbitCatalog,
    PolySeries,
    Quiver,
    QuiverDeformer,
    QuiverNode,
    QuiverSubtraction,
    QuotientQuivers,
    Representation,
    RepSum,
    RootSpace,
    SeriesResult,
    StarQuiverDatabase,
    SubQuiver,
    SymmetryGroup,
    TRhoSigmaMerger,
    adjoint_character,
    affine_dynkin_quiver,
    are_isomorphic,
    canonicalize_algebra,
    character_decomposition,
    classify_quiver,
    collect_expansion,
    compute_excess,
    decompose_irrep,
    decompose_product,
    decompose_series_characters,
    dim_cb,
    dim_hb,
    dim_of,
    dual_partition,
    dynkin_quiver,
    get_nilpotent_orbit,
    get_partitions,
    get_subalgebras,
    get_symmetries,
    haar_measure,
    highest_weight_generating_function,
    hilbert_series,
    hilbert_series_coulomb_branch,
    hilbert_series_coulomb_branch_wreathed,
    hilbert_series_higgs_branch,
    hilbert_series_higgs_branch_wreathed,
    hwg_to_hs,
    identify_algebra,
    integrate_series,
    interactive_spine_plot,
    irrep_character,
    is_partition,
    nilpotent_orbits,
    pe,
    pef,
    pl,
    plf,
    plot_quiver,
    projection_matrix,
    quotient_quiver,
    rank_of,
    resolve_representation,
    resum_hilbert_series,
    rewrite_in_fugacities,
    spaltenstein_dual,
    star_quiver,
    symbols,
    t_rho_sigma,
    t_so_even,
    t_so_odd,
    t_su,
    t_usp,
    t_usp_prime,
    tikz_preamble,
    to_latex,
    to_mathematica,
    to_tikz,
    unrefine,
    var,
    weyl_dimension,
)


# Partition mq.__all__ into public classes, functions, and submodules
exported_classes = []
exported_functions = []
exported_modules = []

for name in mq.__all__:
    obj = getattr(mq, name)
    if inspect.isclass(obj):
        exported_classes.append(name)
    elif inspect.ismodule(obj) and not callable(obj):
        exported_modules.append(name)
    elif callable(obj):
        exported_functions.append(name)

print(f"Total symbols in mq.__all__ : {len(mq.__all__)}")
print(f"  Public classes            : {len(exported_classes)}")
print(f"  Public functions          : {len(exported_functions)}")
print(f"  Exposed submodules        : {len(exported_modules)}")
print(f"\nSample exported classes     : {exported_classes[:8]}")
print(f"Sample exported functions   : {exported_functions[:8]}")

# %% [markdown]
# ---
#
# ## Block 2: Symbolic Variables (`symbols` / `var`) and Display Conventions
#
# ### 2.1 Positive Grading and Fugacity Variables Without Importing SymPy
#
# Refined Hilbert series, Weyl characters, and Highest Weight Generating (HWG)
# functions depend on a grading parameter $t$ and torus fugacities
# $\vec{z} = (z_1, \dots, z_r)$ or $\vec{x} = (x_1, \dots, x_f)$. When a Weyl
# root isomorphism or center-of-mass $\text{U}(1)$ decoupling relation
# $z_{u_0} = \prod_{v \neq u_0} z_v^{-N_v / N_{u_0}}$ introduces rational
# exponents $p / q \in \mathbb{Q}$, multivariate power distribution
# $$
# \left(z_1^{a_1} z_2^{a_2}\right)^{1/q}
# = z_1^{a_1 / q}\, z_2^{a_2 / q},
# \qquad z_1, z_2 \in \mathbb{R}_{>0},
# \tag{1}
# $$
# holds over the positive reals but fails in SymPy if symbols are declared as
# unconstrained complex variables.
#
# Furthermore, SymPy treats `Symbol("z1", positive=True)` and `Symbol("z1")` as
# distinct hash keys during `.subs()` and `.coeff()` lookups. To guarantee
# assumption compatibility with internal `mqtools` evaluators without importing
# `sympy`, use `mq.symbols(...)` or its alias `mq.var(...)`:
# - Both default to `positive=True`.
# - Both support space-delimited strings (`"t z1 z2"`), comma-delimited strings
#   (`"mu1, mu2, mu3"`), and slice ranges (`"z0:4"` $\to z_0, z_1, z_2, z_3$).
# - Passing `positive=False` (or conflicting assumptions such as `integer=True`
#   or `negative=True`) overrides the default positivity constraint.

# %%
import sympy as sp  # noqa: E402


# 1. Space-delimited, comma-delimited, and range-indexed positive symbols
t = symbols("t")
z0, z1, z2 = symbols("z0:3")
x1, x2, x3 = var("x1, x2, x3")

print(f"t  assumptions : is_positive={t.is_positive}, is_real={t.is_real}")
print(f"z0:3 tuple     : {(z0, z1, z2)}")
print(f"x1:3 tuple     : {(x1, x2, x3)}")

# 2. Fractional exponent expansion enabled by positive=True (Eq. 1)
frac_expr_pos = sp.expand(((z1 * z2 ** (-2)) ** sp.Rational(1, 3)) ** 3)
z1_unconstrained, z2_unconstrained = symbols("z1 z2", positive=False)
frac_expr_unconstrained = sp.expand(
    (z1_unconstrained * z2_unconstrained) ** sp.Rational(1, 3)
)

print(f"\nPositive fractional cube      : {frac_expr_pos}")
print(
    "Positive (z1*z2)**(1/3) terms : "
    f"{sp.expand((z1 * z2) ** sp.Rational(1, 3)).as_powers_dict()}"
)
print(
    "Unconstrained (z1*z2)**(1/3)  : "
    f"{frac_expr_unconstrained.as_powers_dict()} (remains unfactored)"
)

# 3. Direct substitution compatibility with refined Hilbert series fugacities
q_tsu3 = Quiver("1 - 2 - [3]")
hs_tsu3_ref = q_tsu3.coulomb_hs(order=1, refined=True)
print(f"\nRefined CB HS of 1 - 2 - [3]   : {hs_tsu3_ref}")
print(f"Substitute z0=1, z1=1 via symbols: {hs_tsu3_ref.subs({z0: 1, z1: 1})}")

# %% [markdown]
# ### 2.2 Console Output vs. Rich Display (`_repr_html_`, `_repr_latex_`)
#
# Core `mqtools` objects implement dual display representations tailored to
# both terminal scripts and interactive Jupyter notebooks:
# - **`QuiverNode`**: `str(nd)` returns `"SO(5)"`; `repr(nd)` prints the full
#   specification; `_repr_latex_()` renders $\text{SO}(5)$.
# - **`Quiver`**: `repr(q)` prints a one-line summary; `str(q)` and
#   `q.summary()` output the ASCII topology and balance table; `_repr_html_()`
#   renders an HTML diagnostic table in Jupyter.
# - **`SeriesResult`**: `__str__`, `__repr__`, `to_latex()`, `to_mathematica()`,
#   and `_repr_latex_()` format series in ascending powers of $t$
#   ($1 + c_1 t + c_2 t^2 + \dots$) rather than SymPy's default reverse-degree
#   order ($t^{10} + \dots + 1$).
# - **`RootSpace`, `Representation`, `RepSum`, and `NilpotentOrbitList`**:
#   Display Slansky dimension names and Dynkin labels in the console alongside
#   HTML and LaTeX tables in Jupyter.

# %%
# 1. Quiver console representations: repr(q), str(q), and q.summary()
print("=== 1. Quiver Console Representations (T(SU(3)): 1 - 2 - [3]) ===")
print("repr(q) :")
print(" ", repr(q_tsu3))
print("\nstr(q)  :")
print(q_tsu3)
print("\nq.summary() :")
print(q_tsu3.summary())

# 2. SeriesResult ascending-degree formatting vs. LaTeX and Mathematica export
hs_tsu3 = q_tsu3.coulomb_hs(order=3, refined=False)
pl_tsu3 = hs_tsu3.pl()

print("\n=== 2. SeriesResult Ascending-Degree Formatting ===")
print(f"Coulomb HS (str)         : {hs_tsu3}")
print(f"Coulomb HS (_repr_latex_): {hs_tsu3._repr_latex_()}")
print(f"Coulomb HS (to_latex)    : {hs_tsu3.to_latex()}")
print(f"Coulomb HS (Mathematica) : {hs_tsu3.to_mathematica()}")
print(f"Plethystic Log PL(HS)    : {pl_tsu3}  (dim su(3) = 8 at t^1)")

# 3. Lie algebra, representation, and nilpotent orbit display hooks
rs_su3 = RootSpace("SU(3)")
rep_adj = Representation("SU(3)", "adjoint")
prod_3_3bar = decompose_product("SU(3)", "3", "3bar")
orbits_su3 = nilpotent_orbits("SU(3)")

print("\n=== 3. Lie Algebra & Nilpotent Orbit Objects ===")
print(f"RootSpace repr           : {rs_su3!r}")
print(f"Representation repr      : {rep_adj!r}")
print(f"Representation latex     : {rep_adj._repr_latex_()}")
print(
    f"Tensor product 3 x 3bar  : {prod_3_3bar} "
    f"(latex: {prod_3_3bar._repr_latex_()}, "
    f"total dim = {prod_3_3bar.total_dimension})"
)
print("Nilpotent orbits of SU(3):")
print(orbits_su3)

# %% [markdown]
# ### 2.3 Interactive Jupyter Rich Rendering Preview
#
# In a Jupyter notebook cell, leaving a `Quiver`, `SeriesResult`, `RepSum`, or
# `NilpotentOrbitList` as the final expression invokes IPython's rich display
# protocol (`_repr_html_()` or `_repr_latex_()`). The three cells below
# demonstrate the rendered outputs for `q_tsu3`, `hs_tsu3`, and `prod_3_3bar`.

# %%
# Rich HTML diagnostic table for Quiver("1 - 2 - [3]") via _repr_html_()
q_tsu3  # noqa: B018

# %%
# Ascending-degree LaTeX rendering for SeriesResult via _repr_latex_()
hs_tsu3  # noqa: B018

# %%
# Direct-sum decomposition rendering for RepSum (3 x 3bar = 8 + 1)
prod_3_3bar  # noqa: B018
