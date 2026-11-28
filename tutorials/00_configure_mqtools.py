"""Tutorial 00: Configuring mqtools, virtual environments, and rich outputs."""

# %% [markdown]
# # Tutorial 00: Configuring `mqtools`, Virtual Environments, and Rich Outputs
#
# Magnetic quivers encode the Coulomb and Higgs branches of supersymmetric
# gauge theories in dimensions $3 \le d \le 6$ as symplectic singularities
# graded by global and topological symmetries. Every tutorial in `tutorials/`
# is distributed in two synchronized formats: a percent-delimited Python script
# (`# %%`) for terminal execution or IDE cell stepping, and an executed Jupyter
# notebook (`.ipynb`) storing formatted HTML diagnostic tables, inline quiver
# figures, and ascending-degree MathJax series.
#
# ## 1. Installing `mqtools` and Registering the Jupyter Kernel
#
# `mqtools` declares its runtime and development dependencies in
# `pyproject.toml` and supports both [`uv`](https://docs.astral.sh/uv/) and
# standard `venv` + `pip` environments:
#
# 1. **Create and synchronize `.venv/` (`uv` or `venv` + `pip`):**
#    ```bash
#    # Option A -- With uv:
#    uv sync
#
#    # Option B -- Standard venv + pip:
#    python3 -m venv .venv
#    source .venv/bin/activate
#    pip install -e ".[dev]"
#    ```
# 2. **Register `.venv` as the named Jupyter kernel `"Python 3 (mqtools)"`:**
#    ```bash
#    uv run python -m ipykernel install --user \
#        --name mqtools --display-name "Python 3 (mqtools)"
#    ```
#    Every `.ipynb` file in `tutorials/` records `"Python 3 (mqtools)"` in its
#    kernel metadata so JupyterLab, Jupyter Notebook, VS Code, Cursor,
#    Antigravity, and PyCharm bind to `.venv` upon opening the notebook.
# 3. **Launch JupyterLab or execute a `.py` tutorial from the terminal:**
#    ```bash
#    uv run --with jupyterlab jupyter lab
#    uv run python tutorials/00_configure_mqtools.py
#    ```
#
# Using `importlib.util` and `importlib.metadata`, we verify the active Python
# runtime, package version, and declared dependency groups in a path-portable
# manner.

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
# ## 2. Flat Root Namespace Hoisting and Thematic Entry Points
#
# `mqtools/__init__.py` hoists all `240` public symbols (`51` classes, `185`
# functions, and `4` constants: `EXCEPTIONAL_ORBITS`, `MQDB_FORMAT_VERSION`,
# `MQDB_MAGIC`, and `MQDB_SCHEMA`) into `mq.__all__`. Scripts and notebooks
# never need to import internal submodule paths or bring in `sympy`,
# `networkx`, or `matplotlib` to construct quivers, evaluate Hilbert series, or
# plot diagrams. Throughout the package, typical moduli-space workflows compose
# four layers,
# $$
# \texttt{Quiver / Catalog} \;\longrightarrow\;
# \texttt{SeriesResult (CB / HB)} \;\longrightarrow\;
# \texttt{PL / HWG / Characters} \;\longrightarrow\;
# \texttt{HasseDiagram / Export} \,, \tag{1}
# $$
# accessible either through qualified calls (`mq.Quiver`, `mq.hilbert_series`)
# or through top-level symbol imports (`from mqtools import Quiver, ...`).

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
# Refined Hilbert series, Weyl characters, and Highest Weight Generating (HWG)
# functions depend on a grading parameter $t$ and torus fugacities
# $\vec{z} = (z_1, \dots, z_r)$. When a Weyl root mapping or center-of-mass
# $\mathfrak{u}(1)$ gauge fixing $z_{u_0} = \prod_{v \neq u_0} z_v^{-N_v /
# N_{u_0}}$ introduces rational exponents $p / q \in \mathbb{Q}$, fractional
# power distribution
# $$
# \bigl(z_1^{a_1} z_2^{a_2}\bigr)^{1/q}
# = z_1^{a_1 / q} z_2^{a_2 / q} \,,
# \qquad z_1, z_2 \in \mathbb{R}_{>0} \,, \tag{2}
# $$
# holds over the positive reals, whereas unconstrained complex symbols in SymPy
# block simplification and hash to distinct dictionary keys from
# `Symbol("z1", positive=True)`. Both `symbols(...)` and its alias `var(...)`
# default to `positive=True` while supporting range slices (`"z0:3"`) and
# assumption overrides such as `integer=True`.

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
# ## 4. Fugacity Substitution Compatibility on Self-Mirror $T[\mathrm{SU}(3)]$
#
# Because internal `mqtools` evaluators construct topological fugacities
# $z_0, z_1, \dots$ and flavor fugacities with `positive=True`, symbols created
# by `symbols("z0:2")` share the exact SymPy assumption signature of refined
# `SeriesResult` objects. Substituting `{z0: 1, z1: 1}` or passing keyword
# arguments `z0=1, z1=1` into the refined Coulomb branch Hilbert series of
# $T[\mathrm{SU}(3)] = \mathfrak{u}(1) - \mathfrak{u}(2) - [\mathrm{SU}(3)]$
# recovers the unrefined coefficient $8 = \dim \mathfrak{su}(3)$ at order $t^1$.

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
# ## 5. Node and Quiver Console Summaries vs. Rich HTML Diagnostics
#
# Graph building blocks separate lightweight token formatting from rich
# notebook display:
# - **`QuiverNode`**: `str(nd)` returns compact labels such as `"SO(5)"`,
#   `repr(nd)` prints the constructor attributes, and `nd.latex` returns the
#   LaTeX string `"\mathrm{SO}(5)"` for plot and TikZ labels.
# - **`Quiver`**: `repr(q)` prints a one-line descriptor, `str(q)` and
#   `q.summary()` format ASCII topology and Gaiotto--Witten balance tables,
#   `q.plot(...)` draws a Matplotlib quiver diagram, and leaving `q` as the
#   final cell expression invokes `Quiver._repr_html_()` in Jupyter.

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
# SymPy formats multivariate polynomials in descending degree order by default,
# which places high-order truncation terms ahead of low-lying chiral-ring
# generators. `SeriesResult` overrides `str`, `repr`, `to_latex`,
# `to_mathematica`, and Jupyter MathJax typesetting (`_repr_latex_()`) so every
# expansion appears in ascending powers of $t$,
# $$
# \mathrm{HS}_{\mathcal{C}}\bigl(T[\mathrm{SU}(3)]; t\bigr)
# = 1 + 8t + 35t^2 + 111t^3 + O(t^4) \,, \qquad
# \mathrm{PL}\bigl[\mathrm{HS}_{\mathcal{C}}(t)\bigr]
# = 8t - t^2 - t^3 + O(t^4) \,, \tag{3}
# $$
# where the coefficient $+8$ at $t^1$ counts the $\mathfrak{su}(3)$ moment-map
# generators and $-t^2 - t^3$ records the quadratic and cubic Casimir relations.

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
# Lie-algebraic containers (`RootSpace`, `HighestWeight`, `Representation`, and
# `RepSum`) pair Slansky dimension labels and Bourbaki Dynkin coordinates in
# terminal output with typeset MathJax and HTML tables in Jupyter. On
# $\mathfrak{su}(3)$, decomposing the fundamental--antifundamental tensor
# product via Klimyk's formula gives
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
# ## 8. Nilpotent Orbit Tables and Rich Catalog Containers
#
# Calling `nilpotent_orbits("SU(3)")` returns a `NilpotentOrbitList` ordered by
# complex dimension $\dim_{\mathbb{C}} \mathcal{O}_\lambda$, recording each
# orbit's Bala--Carter label, Jordan partition $\lambda \vdash 3$, weighted
# Dynkin diagram, and reductive centralizer $\mathfrak{f}_{\text{cent}}$ for
# both console inspection and rich notebook display.

# %%
orbits_su3 = mq.nilpotent_orbits("SU(3)")

print(f"Number of SU(3) nilpotent orbits: {len(orbits_su3)}")
print(orbits_su3)
orbits_su3  # noqa: B018

# %% [markdown]
# ## 9. Diagnostic `MqtoolsWarning` Categories and Per-Call `warn=False`
#
# Non-fatal physical diagnostics emit `mq.MqtoolsWarning` (a subclass of
# `UserWarning`) through Python's `warnings` module rather than printing text
# to `stdout`, while returning structured values (`None` when a Higgs branch
# invariant is undefined, or a `SeriesResult` on underbalanced Coulomb
# evaluations):
# - Non-Lagrangian non-simply-laced quivers such as $F_4^{(1)}$ return `None`
#   from `dim_hb` and `higgs_hs`.
# - Underbalanced orthosymplectic quivers such as $\mathrm{SO}(3) -
#   \mathrm{USp}(2)$ ($n_H - n_V = -3 < 0$) return `None` on the Higgs branch
#   and emit a balance warning on `coulomb_hs` unless `warn=False` is passed.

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
# ## 10. Scoped and Session-Wide Warning Controls for Database Pipelines
#
# Zero-argument `@property` accessors such as `q.dim_hb` and `q.higgs_dim`
# cannot take `warn=False` keyword arguments. Wrapping batch extractions in
# `with mute_warnings():`, toggling `set_warnings(False)` inside a
# `try ... finally` block, or installing a `warnings.filterwarnings("ignore",
# category=mq.MqtoolsWarning)` rule suppresses `MqtoolsWarning` emissions while
# keeping `UserWarning`s from external libraries active and serializing
# undefined Higgs-branch entries to JSON `null`.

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
