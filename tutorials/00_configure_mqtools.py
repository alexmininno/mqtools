"""Tutorial 00: Configuring mqtools, uv kernels, and display conventions."""

# %% [markdown]
# # Tutorial 00: Configuring `mqtools`, `uv` Kernels, and Display Conventions
#
# Every tutorial in `tutorials/` is distributed in two synchronized formats:
# 1. A cell-formatted Python script (`00_configure_mqtools.py` delimited by
#    `# %%` markers) for terminal execution or interactive cell stepping in
#    VS Code, Cursor, Antigravity, and PyCharm.
# 2. An executed Jupyter notebook (`00_configure_mqtools.ipynb`) with
#    pre-rendered HTML diagnostic tables (`_repr_html_`) and ascending-degree
#    LaTeX series (`_repr_latex_`).
#
# ---
#
# ## Block 0: Running `.ipynb` Notebooks and `.py` Scripts (`uv` or `pip`)
#
# `mqtools` declares its dependencies in `pyproject.toml` and supports both
# [`uv`](https://docs.astral.sh/uv/) and standard `venv` + `pip` workflows:
# - **Core & Tutorial Dependencies (`[project].dependencies`)**: `matplotlib`,
#   `networkx`, `numba`, `numpy`, `psutil`, `scipy`, `sympy`, `tqdm`,
#   `ipykernel`, and `ipywidgets`—installed automatically via `uv sync`,
#   `pip install -e .`, `uv add git+...`, or `pip install git+...`.
# - **Development, Maintenance & Debugging (`[dependency-groups]` / `.[dev]`)**:
#   `pytest`, `ruff`, `debugpy`, and `py-spy` (installed by `uv sync` or
#   `pip install -e ".[dev]"`; omitted via `uv sync --no-dev` or
#   `pip install -e .`).
#
# ### Setting Up `.venv/` (`uv` vs. Standard `venv` + `pip`)
# ```bash
# # Option A — With uv:
# uv sync
#
# # Option B — Without uv (standard venv + pip):
# python3 -m venv .venv
# source .venv/bin/activate
# pip install -e .          # or: pip install -e ".[dev]"
# ```
#
# Because `.venv/` is local to the project directory, opening an `.ipynb`
# notebook in JupyterLab, classic Jupyter Notebook, or an IDE requires binding
# the notebook kernel to `.venv/bin/python`. Any of the three workflows below
# establishes this connection:
#
# ### Method 1 — Register `.venv` as a Named Jupyter Kernel (Recommended)
# Run once from the repository root:
# ```bash
# # With uv:
# uv run python -m ipykernel install --user \
#     --name mqtools --display-name "Python 3 (mqtools)"
#
# # Without uv:
# .venv/bin/python -m ipykernel install --user \
#     --name mqtools --display-name "Python 3 (mqtools)"
# ```
# Every `.ipynb` in `tutorials/` embeds `"display_name": "Python 3 (mqtools)"`
# in its notebook metadata. Once registered, JupyterLab, Jupyter Notebook,
# VS Code, Cursor, Antigravity, PyCharm, and Zed bind to `.venv/bin/python` upon
# opening the file.
#
# ### Method 2 — Launch JupyterLab or Jupyter Notebook
# ```bash
# # With uv:
# uv run --with jupyterlab jupyter lab
# # or for classic Jupyter Notebook:
# uv run --with notebook jupyter notebook
#
# # Without uv (inside activated .venv):
# pip install jupyterlab && jupyter lab
# ```
#
# ### Method 3 — Select `.venv/bin/python` in an IDE or Execute the `.py` Script
# - **In VS Code / Cursor / Antigravity / PyCharm**: Click **Select Kernel** in
#   the top-right corner of the notebook editor and choose `./.venv/bin/python`
#   (or **Python 3 (mqtools)**).
# - **From the terminal**:
#   ```bash
#   # With uv:
#   uv run python tutorials/00_configure_mqtools.py
#
#   # Without uv (with .venv activated, or via .venv/bin/python):
#   python tutorials/00_configure_mqtools.py
#   ```
#
# Run the cell below to verify that your active Python interpreter and `mqtools`
# package resolve to this repository's environment.

# %%
import inspect
import json
import pathlib
import sys
import warnings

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
# `mqtools/__init__.py` hoists every public class and function directly to the
# root package namespace. Users never need to import from internal submodule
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
    HasseDiagram,
    MqtoolsWarning,
    Quiver,
    QuiverDeformer,
    QuiverNode,
    QuiverSubtraction,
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
    mute_warnings,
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
    set_warnings,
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
# 1. Space-delimited, comma-delimited, and range-indexed positive symbols
t = symbols("t")
z0, z1, z2 = symbols("z0:3")
x1, x2, x3 = var("x1, x2, x3")

print(f"t  assumptions : is_positive={t.is_positive}, is_real={t.is_real}")
print(f"z0:3 tuple     : {(z0, z1, z2)}")
print(f"x1:3 tuple     : {(x1, x2, x3)}")

# 2. String-based plethystic & series evaluation without pre-declaring symbols
pe_from_str = pe("(z1 + 1/z1)*t", order=2)
print(f"\nString-input pe('(z1 + 1/z1)*t', order=2): {pe_from_str}")

# 3. Direct substitution compatibility with refined Hilbert series fugacities
q_tsu3 = Quiver("1 - 2 - [3]")
hs_tsu3_ref = q_tsu3.coulomb_hs(order=1, refined=True)
print(f"\nRefined CB HS of 1 - 2 - [3]     : {hs_tsu3_ref}")
print(
    f"Substitute via symbols {{z0, z1}}  : {hs_tsu3_ref.subs({z0: 1, z1: 1})}"
)
print(f"Substitute via keyword z0=1, z1=1: {hs_tsu3_ref.subs(z0=1, z1=1)}")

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
hw_adj = resolve_representation("SU(3)", "adjoint")
chi_adj = adjoint_character("SU(3)")
prod_3_3bar = decompose_product("SU(3)", "3", "3bar")
orbits_su3 = nilpotent_orbits("SU(3)")

print("\n=== 3. Lie Algebra & Nilpotent Orbit Objects ===")
print(f"Resolved adjoint weight  : {hw_adj!r} (dim = {hw_adj.dim})")
print(f"Adjoint character        : {chi_adj}")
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
# protocol (`_repr_html_()` or `_repr_latex_()`), while `q.plot()` embeds an
# inline PNG graph diagram. The three cells below demonstrate the rendered
# outputs for `q_tsu3`, `hs_tsu3`, and `prod_3_3bar`.

# %%
# Inline PNG quiver plot + rich HTML diagnostic table via _repr_html_()
q_tsu3.plot(title="T[SU(3)]: U(1) - U(2) - [3]", figsize=(5.2, 2.4))
q_tsu3  # noqa: B018

# %%
# Ascending-degree LaTeX rendering for SeriesResult via _repr_latex_()
hs_tsu3  # noqa: B018

# %%
# Direct-sum decomposition rendering for RepSum (3 x 3bar = 8 + 1)
prod_3_3bar  # noqa: B018

# %% [markdown]
# ### 2.4 Controlling Diagnostic `MqtoolsWarning`s in Batch & Database Runs
#
# Non-fatal physical diagnostics in `mqtools` emit `mq.MqtoolsWarning` (a
# subclass of Python's `UserWarning`) via Python's `warnings` module—never via
# `print(...)` to `stdout`. Return values remain structured Python objects
# (`None` $\to$ JSON `null` when a Higgs branch quantity is undefined, or
# `SeriesResult` / `Quiver` instances), so diagnostic text is never embedded in
# returned data:
# - **Higgs branch dimension (`dim_hb`, `q.dim_hb`, `q.higgs_dim`)**:
#   Non-Lagrangian NSL bond on a non-abelian node or $n_H - n_V < 0$
#   (returns `None`).
# - **Higgs branch Hilbert series (`hilbert_series_higgs_branch`, `q.higgs_hs`,
#   `q.wreathed_hs(branch="higgs")`, `hilbert_series(branch="higgs"|"both")`)**:
#   Same as above, or negative unrefined Taylor coefficients from subquiver
#   F-term syzygies (returns `None`).
# - **Coulomb balance check (`hilbert_series_coulomb_branch`, `q.coulomb_hs`,
#   `hilbert_series(branch="coulomb")`)**: Evaluating the monopole formula on
#   `'Ugly'` or `'Bad'` quivers.
# - **Mixed refinement & wreathed decoupling (`coulomb_hs(refined=True)`,
#   `wreathed_hs`)**: Mixed `SO`/`USp` + `U` refinement via discrete
#   $\mathbb{Z}_2$ fugacity $w$, or symmetry-breaking `decoupling_node`
#   fallback to the pivotal cut-vertex.
# - **Plethystic logarithms (`pl`, `plf`, `hs.pl`, `hs.plf`)**: Normalizing a
#   non-unit constant term $c_0 \neq 1$.
# - **Deformation rebalancing (`QuiverDeformer`, `deform_quiver`, `q.deform`,
#   `subtract_quiver`, `quotient_subtract`)**: Excess difference not divisible
#   by the subtraction multiplicity $m$.
#
# Four complementary controls silence `MqtoolsWarning` output so batch jobs,
# notebook cells, and captured database logs never print or record `stderr`
# warning lines:
# 1. **Per-call flag (`warn=False`)**: Supported on every warning-capable
#    function and method (`mq.dim_hb(q, warn=False)`,
#    `q.coulomb_hs(..., warn=False)`, `q.higgs_hs(..., warn=False)`,
#    `mq.pl(..., warn=False)`).
# 2. **Scoped context manager (`with mq.mute_warnings():`)**: Silences all
#    `MqtoolsWarning`s inside a `with` block, including zero-argument
#    `@property` accesses (`q.dim_hb`, `q.higgs_dim`).
# 3. **Session-wide toggle (`mq.set_warnings(False)` /
#    `mq.mute_warnings(permanent=True)`)**: Disables `MqtoolsWarning`s across
#    an entire script or database worker process until `mq.set_warnings(True)`
#    restores them.
# 4. **Standard Python `warnings` filter**:
#    `warnings.filterwarnings("ignore", category=mq.MqtoolsWarning)` silences
#    `mqtools` diagnostics while leaving `UserWarning`s from external packages
#    active.

# %%
q_f4_aff = mq.affine_dynkin_quiver("F4")
q_bad_os = mq.Quiver("SO(3) - USp(2)")

# 1. Per-call suppression via warn=False:
assert mq.dim_hb(q_f4_aff, warn=False) is None
assert q_f4_aff.higgs_hs(order=2, warn=False) is None
hs_bad_cb = q_bad_os.coulomb_hs(order=2, warn=False)

# 2. Scoped suppression (covers @property getters and JSON serialization):
with mq.mute_warnings():
    db_row = {
        "name": "F4^(1)",
        "dim_cb": int(q_f4_aff.dim_cb),
        "dim_hb": q_f4_aff.higgs_dim,
        "cb_hs_t2": q_f4_aff.coulomb_hs(order=2).to_list(),
        "hb_hs_t2": q_f4_aff.higgs_hs(order=2),
    }
json_record = json.dumps(db_row)
print(f"Clean JSON database record : {json_record}")

# 3. Session-wide toggle for batch scripts (always restore in interactive use):
mq.set_warnings(False)
try:
    assert q_f4_aff.dim_hb() is None
finally:
    mq.set_warnings(True)

# 4. Standard Python filter targeting only mq.MqtoolsWarning:
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=mq.MqtoolsWarning)
    assert q_bad_os.higgs_dim is None
print(f"SO(3)-USp(2) CB HS (muted) : {hs_bad_cb}")
