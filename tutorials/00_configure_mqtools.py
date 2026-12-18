"""Tutorial 00: Installing and configuring mqtools."""

# %% [markdown]
# # Tutorial 00: Configuring `mqtools`, Virtual Environments, and Outputs
#
# Magnetic quivers describe the Coulomb and Higgs branches of supersymmetric
# gauge theories in dimensions $3 \le d \le 6$ as symplectic singularities
# graded by flavor and topological symmetries. Each file in `tutorials/` is
# distributed both as a script with `# %%` cell markers and as an executed
# notebook in Jupyter, displaying tables in HTML and quiver plots from
# Matplotlib together with power series in MathJax. Calculations written in a
# terminal therefore run unchanged in JupyterLab.
#
# ## 1. Installing `mqtools` and Registering the Jupyter Kernel
#
# `mqtools` requires Python $\ge 3.11$ and can either be installed into a
# virtual environment or cloned from GitHub in editable mode:
#
# 1. **Install `mqtools` into a working directory (PyPI or GitHub):**
#    ```bash
#    mkdir my_project && cd my_project
#
#    # Option A -- venv and pip (use .venv\Scripts\activate on Windows):
#    python3 -m venv .venv && source .venv/bin/activate
#    pip install mqtools
#    # (or from Git: pip install git+https://github.com/alexmininno/mqtools.git)
#
#    # Option B -- With uv:
#    uv init --python 3.13
#    uv add mqtools
#    # (or from Git: uv add git+https://github.com/alexmininno/mqtools.git)
#    ```
# 2. **Or clone the repository to run `tutorials/` and `tests/` or edit the
#    source:**
#    ```bash
#    git clone https://github.com/alexmininno/mqtools.git && cd mqtools
#    uv sync                     # or: python3 -m venv .venv
#                                #     && source .venv/bin/activate
#                                #     && pip install -e ".[dev]"
#    uv run pytest -m "not slow"
#    uv run pytest --cov=mqtools --cov-branch
#    ```
# 3. **Register `.venv` as a Jupyter kernel and run notebooks or scripts:**
#    ```bash
#    # Inside an activated venv (or prefix with `uv run`):
#    python -m ipykernel install --user \
#        --name mqtools --display-name "Python 3 (mqtools)"
#    uv run --with jupyterlab jupyter lab
#    uv run python ./tutorials/00_configure_mqtools.py
#    ```
#    Since `ipykernel` is included among the core dependencies, registering the
#    `"Python 3 (mqtools)"` kernel links `.venv` to every notebook in
#    `tutorials/` without switching kernels by hand.
#
# The test suite under `tests/` checks monopole and Molien--Weyl Hilbert series
# together with Lie-algebra branching rules and Hasse diagrams. Let us first
# inspect the active interpreter and installed dependencies.

# %%
import importlib.metadata
import importlib.util
import inspect
import json
import pathlib
import sys
import warnings

import mqtools as mq
from mqtools import Quiver, QuiverNode, pe, symbols, var


pkg_spec = importlib.util.find_spec("mqtools")
raw_reqs = importlib.metadata.requires("mqtools") or []
runtime_reqs = sorted(
    req.split(";")[0].split(">")[0].split("=")[0].strip()
    for req in raw_reqs
    if "extra ==" not in req
)
dev_reqs = sorted(
    req.split(";")[0].split(">")[0].split("=")[0].strip()
    for req in raw_reqs
    if 'extra == "dev"' in req or "extra == 'dev'" in req
)

print(f"Python version          : {sys.version.split()[0]}")
print(f"Interpreter binary      : {pathlib.Path(sys.executable).name}")
print(f"Package spec discovered : {pkg_spec is not None}")
print(f"mqtools version         : {mq.__version__}")
print(f"Runtime dependencies    : {', '.join(runtime_reqs)}")
print(f"Dev extra dependencies  : {', '.join(dev_reqs)}")

# %% [markdown]
# ## 2. Top-Level Namespace
#
# All public classes and functions (together with package constants) are
# re-exported in `mq.__all__`, so scripts can access any routine either on `mq`
# (for example, `mq.Quiver`) or by direct import from `mqtools` without
# importing internal submodules. The cell below groups representative routines
# covering quiver construction and Hilbert series together with Lie-algebra
# representations and Hasse diagrams.

# %%
exported_modules = [
    name
    for name in mq.__all__
    if inspect.ismodule(getattr(mq, name)) and not callable(getattr(mq, name))
]
exported_classes = [
    name for name in mq.__all__ if inspect.isclass(getattr(mq, name))
]
exported_functions = [
    name
    for name in mq.__all__
    if callable(getattr(mq, name)) and not inspect.isclass(getattr(mq, name))
]
exported_constants = [
    name
    for name in mq.__all__
    if name not in exported_modules
    and name not in exported_classes
    and name not in exported_functions
]

role_samples = {
    "quivers": ("Quiver", "QuiverNode", "affine_dynkin_quiver", "t_rho_sigma"),
    "hilbert": ("hilbert_series", "SeriesResult", "pe", "pl", "unrefine"),
    "algebras": ("RootSpace", "Representation", "decompose_product"),
    "orbits": ("nilpotent_orbits", "get_nilpotent_orbit", "spaltenstein_dual"),
    "flows": ("QuiverSubtraction", "QuiverDeformer", "HasseDiagram"),
    "export": (
        "to_latex",
        "to_mathematica",
        "to_tikz",
        "save",
        "load",
        "MQDB_MAGIC",
    ),
}

print(
    f"mq.__all__ total={len(mq.__all__)} | classes={len(exported_classes)} | "
    f"functions={len(exported_functions)} | constants={len(exported_constants)}"
)
for category, names in role_samples.items():
    print(f"  {category:<10}: {', '.join(names)}")

# %% [markdown]
# ## 3. Grading Variables and Fugacity Symbols
#
# Refined Hilbert series and highest-weight generating functions (HWGs) depend
# on a grading variable $t$ and torus fugacities $\vec{z} = (z_1, \dots, z_r)$.
# Whenever a Weyl weight map or decoupling an overall $\mathrm{U}(1)$ sets
# $z_{u_0} = \prod_{v \neq u_0} z_v^{-N_v / N_{u_0}}$ with rational exponents,
# positive fugacities satisfy
# $$
# \bigl(z_1^{a_1} z_2^{a_2}\bigr)^{1/q}
# = z_1^{a_1 / q} z_2^{a_2 / q} \,,
# \qquad z_1, z_2 \in \mathbb{R}_{>0} \,. \tag{1}
# $$
# Complex symbols in SymPy without sign assumptions violate (1). Since SymPy
# distinguishes symbols by their assumptions, unconstrained variables also fail
# to match positive fugacities during substitution. We therefore define grading
# variables through `symbols(...)` or `var(...)`, which set `positive=True` by
# default (including range slices such as `"z0:3"` and string inputs to `pe`).
#
# Passing `integer=True` overrides this default for magnetic fluxes
# $m \in \mathbb{Z}$.

# %%
t = symbols("t")
z0, z1, z2 = symbols("z0:3")
x1, x2, x3 = var("x1, x2, x3")
m_flux = symbols("m", integer=True)

pe_from_str = pe("(z1 + 1/z1)*t", order=2)

print(f"t assumptions      : positive={t.is_positive}, real={t.is_real}")
print(
    f"m_flux assumptions : positive={m_flux.is_positive}, "
    f"int={m_flux.is_integer}"
)
print(f"z0:3 slice tuple   : {(z0, z1, z2)}")
print(f"x1:3 comma tuple   : {(x1, x2, x3)}")
print(f"String-input PE    : {pe_from_str}")
pe_from_str  # noqa: B018

# %% [markdown]
# ## 4. Fugacity Substitution on $T[\mathrm{SU}(3)]$
#
# Let us test fugacity specialization on $T[\mathrm{SU}(3)]$, given by the
# quiver $\mathrm{U}(1) - \mathrm{U}(2) - [\mathrm{U}(3)]$. Because its
# topological fugacities $z_0, z_1$ carry the same positivity assumptions as
# `symbols("z0:2")`, we can specialize `hs.subs(...)` using either a dictionary
# of symbols or keyword arguments; setting $z_0 = z_1 = 1$ at order $t$ gives
# $1 + 8t$, matching $\dim \mathfrak{su}(3) = 8$.

# %%
q_tsu3 = Quiver("1 - 2 - [3]")
hs_tsu3_ref = q_tsu3.coulomb_hs(order=1, refined=True)

sub_via_symbols = hs_tsu3_ref.subs({z0: 1, z1: 1})
sub_via_kwargs = hs_tsu3_ref.subs(z0=1, z1=1)

print(f"Refined T[SU(3)] CB HS (order=1) : {hs_tsu3_ref}")
print(f"Subs via symbol dict {{z0, z1}}    : {sub_via_symbols}")
print(f"Subs via keywords z0=1, z1=1     : {sub_via_kwargs}")
print(f"Both match unrefined 1 + 8*t     : {sub_via_symbols == sub_via_kwargs}")
hs_tsu3_ref  # noqa: B018

# %% [markdown]
# ## 5. Terminal and Notebook Display for Nodes and Quivers
#
# We next examine how nodes and quivers are formatted in the terminal and in
# notebooks. The string form `str(nd)` prints a short label for a single
# vertex, whereas `nd.latex` gives the LaTeX string (such as `"\mathrm{SO}(5)"`)
# used in figures.
#
# A quiver `q` provides `q.summary()` to print a table of vertex ranks and
# excesses together with the balance status, while `q.plot(...)` draws the
# diagram in Matplotlib. Cells in Jupyter ending with `q` display that summary
# as a table in HTML.

# %%
nd_so5 = QuiverNode("SO(5)")
print(f"QuiverNode: str={nd_so5!s} | repr={nd_so5!r} | latex={nd_so5.latex}")
print(f"Quiver repr: {q_tsu3!r}\n")
print(q_tsu3.summary())

q_tsu3.plot(title="T[SU(3)]: U(1) - U(2) - [3]", figsize=(5.2, 2.4))
q_tsu3  # noqa: B018

# %% [markdown]
# ## 6. Power-Series Ordering and Export
#
# Printouts in SymPy sort polynomials by descending degree. By contrast,
# `SeriesResult` orders terminal output as well as `to_latex` and
# `to_mathematica` strings in ascending powers of $t$, placing low-lying
# generators of the chiral ring first; for $T[\mathrm{SU}(3)]$, the unrefined
# Hilbert series of the Coulomb branch and its plethystic logarithm read
# $$
# \mathrm{HS}_{\mathcal{C}}\bigl(T[\mathrm{SU}(3)]; t\bigr)
# = 1 + 8t + 35t^2 + 111t^3 + O(t^4) \,, \qquad
# \mathrm{PL}\bigl[\mathrm{HS}_{\mathcal{C}}(t)\bigr]
# = 8t - t^2 - t^3 + O(t^4) \,, \tag{2}
# $$
# where $+8t$ counts the $\mathfrak{su}(3)$ moment-map operators and
# $-t^2 - t^3$ records the Casimir relations of degree two and three.

# %%
hs_tsu3 = q_tsu3.coulomb_hs(order=3, refined=False)
pl_tsu3 = hs_tsu3.pl()

print(f"Coulomb HS (str)         : {hs_tsu3}")
print(f"Coulomb HS (to_latex)    : {mq.to_latex(hs_tsu3)}")
print(f"Coulomb HS (Mathematica) : {mq.to_mathematica(hs_tsu3)}")
print(f"Plethystic Log PL(HS)    : {pl_tsu3}")
hs_tsu3  # noqa: B018

# %% [markdown]
# ## 7. Lie-Algebra Weights and Tensor Products
#
# We now turn to Lie-algebra weights and Weyl characters. Objects returned by
# `resolve_representation` and `decompose_product` display both Slansky
# dimension labels and Bourbaki Dynkin labels in terminal and HTML outputs. For
# $\mathfrak{su}(3)$, decomposing the tensor product of the fundamental and
# antifundamental representations by Klimyk's formula gives
# $$
# \mathbf{3} \otimes \overline{\mathbf{3}} = \mathbf{8} \oplus \mathbf{1} \,,
# \qquad [1, 0] \otimes [0, 1] = [1, 1] \oplus [0, 0] \,, \tag{3}
# $$
# of total dimension $8 + 1 = 9$.

# %%
hw_adj = mq.resolve_representation("SU(3)", "adjoint")
chi_adj = mq.adjoint_character("SU(3)")
prod_3_3bar = mq.decompose_product("SU(3)", "3", "3bar")

print(f"Resolved adjoint weight : {hw_adj!r} (dim={hw_adj.dim})")
print(f"Adjoint character       : {chi_adj}")
print(
    f"Tensor product 3 x 3bar : {prod_3_3bar} "
    f"(total_dimension={prod_3_3bar.total_dimension})"
)
prod_3_3bar  # noqa: B018

# %% [markdown]
# ## 8. Nilpotent Orbit Tables
#
# The routine `nilpotent_orbits("SU(3)")` returns a `NilpotentOrbitList`
# ordered by complex dimension $\dim_{\mathbb{C}} \mathcal{O}_\lambda$ for any
# simple Lie algebra, listing each Bala--Carter label and partition
# $\lambda \vdash 3$ together with the weighted Dynkin diagram and centralizer.

# %%
orbits_su3 = mq.nilpotent_orbits("SU(3)")

print(f"Number of SU(3) nilpotent orbits: {len(orbits_su3)}")
print(orbits_su3)
orbits_su3  # noqa: B018

# %% [markdown]
# ## 9. Consistency Warnings (`MqtoolsWarning`)
#
# Whenever a quiver lies outside the good or Lagrangian regime in 3d, the
# package issues an `MqtoolsWarning` through Python's warning filter rather
# than printing to standard output. Non-simply-laced quivers such as
# $F_4^{(1)}$ represent folded or orientifold theories without a Lagrangian
# Higgs branch in three dimensions, leaving $\dim_{\mathbb{H}} \mathcal{M}_H$
# undefined. Orthosymplectic chains with $n_H - n_V < 0$, such as
# $\mathrm{SO}(3) - \mathrm{USp}(2)$ where $n_H - n_V = -3$, violate complete
# Higgsing in a similar way. In both cases, `dim_hb` returns `None`. On the
# other hand, `coulomb_hs` expands the monopole sum to finite order in $t$ even
# when a node has negative excess. Here, each warning names the offending
# vertex or directed bond. In the cell below, we capture both warnings on
# $F_4^{(1)}$ and $\mathrm{SO}(3) - \mathrm{USp}(2)$ while computing the
# truncated series.
#
# We can pass `warn=False` to suppress these warnings on single calls.

# %%
q_f4_aff = mq.affine_dynkin_quiver("F4")
q_bad_os = Quiver("SO(3) - USp(2)")

with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    hb_f4_warn = mq.dim_hb(q_f4_aff)
    hb_bad_warn = mq.dim_hb(q_bad_os)

for item in caught:
    print(f"[{item.category.__name__}] {item.message}")

hb_f4_quiet = mq.dim_hb(q_f4_aff, warn=False)
hs_bad_cb = q_bad_os.coulomb_hs(order=2, warn=False)
print(
    f"Quiet return values: F4^(1) dim_hb={hb_f4_quiet}, "
    f"dim_cb={int(q_f4_aff.dim_cb)} | SO(3)-USp(2) CB HS={hs_bad_cb}"
)
hs_bad_cb  # noqa: B018

# %% [markdown]
# ## 10. Muting Warnings in Database Scans
#
# Properties such as `q.dim_hb` take no arguments and cannot receive
# `warn=False`. When scanning sets of quivers, we can silence `MqtoolsWarning`
# inside a `with mq.mute_warnings():` block (or for the whole session via
# `set_warnings(False)`) without hiding warnings from external packages;
# undefined quantities on the Higgs branch are then written as null entries in
# JSON.

# %%
with mq.mute_warnings():
    db_row = {
        "name": "F4^(1)",
        "dim_cb": int(q_f4_aff.dim_cb),
        "dim_hb": q_f4_aff.higgs_dim,
        "cb_hs_t2": q_f4_aff.coulomb_hs(order=2).to_list(),
        "hb_hs_t2": q_f4_aff.higgs_hs(order=2),
    }

mq.set_warnings(False)
try:
    session_muted_hb = q_f4_aff.dim_hb
finally:
    mq.set_warnings(True)

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=mq.MqtoolsWarning)
    filtered_bad_hb = q_bad_os.higgs_dim

print(f"JSON database record : {json.dumps(db_row)}")
print(
    f"Muted checks         : session={session_muted_hb}, "
    f"filtered={filtered_bad_hb}"
)
q_f4_aff  # noqa: B018
