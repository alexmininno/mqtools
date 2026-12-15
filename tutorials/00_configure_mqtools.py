"""Tutorial 00: Configuring mqtools, virtual environments, and rich outputs."""

# %% [markdown]
# # Tutorial 00: Configuring `mqtools`, Virtual Environments, and Rich Outputs
#
# Magnetic quivers describe the Coulomb and Higgs branches of supersymmetric
# gauge theories in dimensions $3 \le d \le 6$ as symplectic singularities
# graded by flavor and topological symmetries. We begin here with the local
# package configuration. Each file in `tutorials/` is provided both as a
# percent-delimited Python script for terminal runs and as an executed Jupyter
# notebook that displays HTML summary tables and Matplotlib quiver plots
# together with MathJax power series. Since terminal scripts and interactive
# notebooks share the same top-level namespace, calculations developed in a
# shell carry over without modification to JupyterLab.
#
# ## 1. Installing `mqtools` and Registering the Jupyter Kernel
#
# Under Python 3.13+, `mqtools` can either be installed as a standard package
# inside your own project folder or checked out from Git in editable mode:
#
# 1. **Install `mqtools` into your own working folder (PyPI or GitHub):**
#    ```bash
#    mkdir my_project && cd my_project
#
#    # Option A -- Standard venv + pip:
#    python3 -m venv .venv && source .venv/bin/activate
#    pip install mqtools
#    # (or from Git: pip install git+https://github.com/alexmininno/mqtools.git)
#
#    # Option B -- With uv:
#    uv init --python 3.13
#    uv add mqtools
#    # (or from Git: uv add git+https://github.com/alexmininno/mqtools.git)
#    ```
# 2. **Or clone the repository to run `tutorials/`, execute `tests/`, and edit
#    the source:**
#    ```bash
#    git clone https://github.com/alexmininno/mqtools.git && cd mqtools
#    uv sync                     # or: python3 -m venv .venv
#                                #     && source .venv/bin/activate
#                                #     && pip install -e ".[dev]"
#    uv run pytest -m "not slow"
#    uv run pytest --cov=mqtools --cov-branch
#    ```
# 3. **Register `.venv` as a Jupyter kernel and launch notebooks or scripts:**
#    ```bash
#    # Inside an activated venv (or prefix with `uv run`):
#    python -m ipykernel install --user \
#        --name mqtools --display-name "Python 3 (mqtools)"
#    uv run --with jupyterlab jupyter lab
#    uv run python tutorials/00_configure_mqtools.py
#    ```
#    Since `ipykernel` is a core dependency, both a standalone `my_project/`
#    environment and a cloned repository can register a named kernel. Every
#    `.ipynb` file in `tutorials/` records `"Python 3 (mqtools)"` in its kernel
#    metadata so that JupyterLab and editor notebooks select `.venv` by default.
#
# In a repository clone, unit tests follow domain boundaries. Subdirectories
# under `tests/hilbert_series/` and `tests/liealgebras/` check closed-form
# monopole or Molien--Weyl series together with 3d mirror symmetry and
# global-group obstructions, whereas `tests/deformation/` and
# `tests/diagrams/` pair with `tests/generation/` on Kraft--Procesi Hasse
# diagrams or Fayet--Iliopoulos RG flows and quiver catalogs. At the top
# level, `test_public_api.py` parses every test module to confirm that all
# 240 root symbols are tested.
#
# Let us first check the active interpreter and declared dependency groups
# with `importlib.metadata`.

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
# ## 2. Top-Level Namespace and Main Entry Points
#
# The package re-exports all 240 public objects in `mq.__all__`, comprising 51
# classes together with 185 functions and 4 constants. Internal submodule
# imports are therefore unnecessary in user scripts. A typical moduli-space
# calculation moves from quiver definitions to chiral-ring invariants and Hasse
# diagrams through four connected stages,
# $$
# \texttt{Quiver / Catalog} \;\longrightarrow\;
# \texttt{SeriesResult (CB / HB)} \;\longrightarrow\;
# \texttt{PL / HWG / Characters} \;\longrightarrow\;
# \texttt{HasseDiagram / Export} \,, \tag{1}
# $$
# where every routine can be accessed either on the `mq` module (such as
# `mq.Quiver`) or by named import from `mqtools`.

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
# ## 3. Positive Grading and Fugacity Symbols Without Importing SymPy
#
# Refined Hilbert series and Highest Weight Generating (HWG) functions depend
# on a grading variable $t$ and torus fugacities $\vec{z} = (z_1, \dots, z_r)$.
# When a Weyl weight map or center-of-mass $\mathfrak{u}(1)$ gauge fixing
# $z_{u_0} = \prod_{v \neq u_0} z_v^{-N_v / N_{u_0}}$ introduces rational
# exponents $p / q \in \mathbb{Q}$, fractional powers obey
# $$
# \bigl(z_1^{a_1} z_2^{a_2}\bigr)^{1/q}
# = z_1^{a_1 / q} z_2^{a_2 / q} \,,
# \qquad z_1, z_2 \in \mathbb{R}_{>0} \,, \tag{2}
# $$
# over the positive real axis. Unconstrained complex symbols in SymPy do not
# apply identity (2). Because general complex variables carry no positivity
# flag, they also hash to distinct dictionary keys from positive fugacities
# during series substitution. We therefore construct grading variables with
# `symbols(...)` or its alias `var(...)`, both of which attach `positive=True`
# by default. Tuple slices such as `"z0:3"` and string inputs to `pe` follow
# the same convention.
#
# Passing keyword flags such as `integer=True` overrides that positivity
# assumption whenever discrete magnetic fluxes are needed.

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
# ## 4. Fugacity Substitution on Self-Mirror $T[\mathrm{SU}(3)]$
#
# Let us test fugacity specialization on the self-mirror tail
# $T[\mathrm{SU}(3)] = \mathfrak{u}(1) - \mathfrak{u}(2) - [\mathrm{SU}(3)]$.
# Since internal topological variables $z_0, z_1$ carry the same positivity
# flags as `symbols("z0:2")`, passing either a symbol dictionary or keyword
# arguments to `hs.subs(...)` matches every refined variable without key
# collisions. Setting $z_0 = z_1 = 1$ at order $t^1$ recovers the unrefined
# adjoint coefficient $8 = \dim \mathfrak{su}(3)$.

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
# ## 5. Node and Quiver Console Summaries and HTML Tables
#
# We next inspect terminal and notebook formatting on quivers. For an
# individual vertex, `str(nd)` prints a short group label whereas `nd.latex`
# produces the mathematical string (such as `"\mathrm{SO}(5)"`) inserted into
# plots and TikZ figures. Note that the standard Python representation instead
# records the constructor arguments. Whole quivers admit two complementary
# views in interactive work. In the terminal, `q.summary()` formats an ASCII
# table of vertex ranks together with Gaiotto--Witten node excesses and balance
# classes. Figure layouts are drawn on the same quiver instance through
# `q.plot(...)`. When a quiver expression stands on the final line of a
# notebook cell, Jupyter displays its HTML summary table below the cell.

# %%
nd_so5 = QuiverNode("SO(5)")
print(f"QuiverNode: str={nd_so5!s} | repr={nd_so5!r} | latex={nd_so5.latex}")
print(f"Quiver repr: {q_tsu3!r}\n")
print(q_tsu3.summary())

q_tsu3.plot(title="T[SU(3)]: U(1) - U(2) - [3]", figsize=(5.2, 2.4))
q_tsu3  # noqa: B018

# %% [markdown]
# ## 6. Ascending-Degree Power Series Formatting and Export
#
# SymPy orders multivariate polynomials by descending degree in standard
# printouts. By contrast, `SeriesResult` formats terminal strings and
# `to_latex` or `to_mathematica` exports in ascending powers of $t$ so that
# low-lying chiral-ring generators appear ahead of higher-order terms,
# $$
# \mathrm{HS}_{\mathcal{C}}\bigl(T[\mathrm{SU}(3)]; t\bigr)
# = 1 + 8t + 35t^2 + 111t^3 + O(t^4) \,, \qquad
# \mathrm{PL}\bigl[\mathrm{HS}_{\mathcal{C}}(t)\bigr]
# = 8t - t^2 - t^3 + O(t^4) \,, \tag{3}
# $$
# where $+8t$ counts the $\mathfrak{su}(3)$ moment-map operators and
# $-t^2 - t^3$ records the quadratic and cubic Casimir relations.

# %%
hs_tsu3 = q_tsu3.coulomb_hs(order=3, refined=False)
pl_tsu3 = hs_tsu3.pl()

print(f"Coulomb HS (str)         : {hs_tsu3}")
print(f"Coulomb HS (to_latex)    : {mq.to_latex(hs_tsu3)}")
print(f"Coulomb HS (Mathematica) : {mq.to_mathematica(hs_tsu3)}")
print(f"Plethystic Log PL(HS)    : {pl_tsu3}")
hs_tsu3  # noqa: B018

# %% [markdown]
# ## 7. Lie Algebra Weights, Characters, and Clebsch--Gordan Sums
#
# We now turn to Lie-algebraic weights and Weyl characters. Objects returned
# by `resolve_representation` and `decompose_product` pair Slansky dimension
# labels with Bourbaki Dynkin coordinates in terminal and HTML views. For
# $\mathfrak{su}(3)$, decomposing the tensor product of the fundamental and
# antifundamental representations by Klimyk's formula gives
# $$
# \mathbf{3} \otimes \overline{\mathbf{3}} = \mathbf{8} \oplus \mathbf{1} \,,
# \qquad [1, 0] \otimes [0, 1] = [1, 1] \oplus [0, 0] \,, \tag{4}
# $$
# with total dimension $8 + 1 = 9$.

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
# For any classical or exceptional Lie algebra, `nilpotent_orbits("SU(3)")`
# builds a `NilpotentOrbitList` sorted by complex dimension
# $\dim_{\mathbb{C}} \mathcal{O}_\lambda$, recording each Bala--Carter label
# and Jordan partition $\lambda \vdash 3$. Weighted Dynkin diagrams and
# reductive centralizers appear in every row.

# %%
orbits_su3 = mq.nilpotent_orbits("SU(3)")

print(f"Number of SU(3) nilpotent orbits: {len(orbits_su3)}")
print(orbits_su3)
orbits_su3  # noqa: B018

# %% [markdown]
# ## 9. Physical Consistency Checks and `MqtoolsWarning`
#
# Quivers lying outside the balanced or Lagrangian regime trigger an
# `MqtoolsWarning` (derived from `UserWarning`) through Python's warning filter
# rather than printing raw text to standard output. Every routine nevertheless
# returns a well-defined Python object on exit. On non-Lagrangian
# non-simply-laced graphs such as $F_4^{(1)}$, Higgs-branch functions like
# `dim_hb` cannot apply naive hypermultiplet counting and therefore return
# `None` to the caller. Underbalanced orthosymplectic chains with
# $n_H - n_V < 0$ likewise give `None` on the Higgs branch. Notice that the
# Coulomb branch behaves differently in this underbalanced case. For
# $\mathrm{SO}(3) - \mathrm{USp}(2)$ ($n_H - n_V = -3 < 0$), in particular, the
# monopole formula still computes a truncated power series despite the negative
# node excess. Here, standard context managers capture each warning record
# without interrupting script execution. Note that the captured message always
# names the underbalanced vertex or non-simply-laced bond.
#
# Passing `warn=False` to a function call suppresses these physical notices
# when scanning deliberate edge cases.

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
# ## 10. Scoped and Session-Wide Warning Controls for Batch Scans
#
# Properties such as `q.dim_hb` take no arguments and cannot receive
# `warn=False`. During database scans, one can mute `MqtoolsWarning` notices
# inside a `with mq.mute_warnings():` block (or toggle `set_warnings(False)`
# for the session) without hiding unrelated warnings from external packages.
# Undefined Higgs invariants then serialize as null entries in JSON.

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
