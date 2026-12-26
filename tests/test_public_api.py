"""Public API export, signature, docstring, and entrypoint tests."""

from __future__ import annotations

import ast
import gzip
import inspect
import pickle
import tomllib
from importlib import metadata
from pathlib import Path

import pytest
import sympy as sp

import mqtools as mq


def test_public_namespace_and_packaging_metadata() -> None:
    """Verify `mqtools.__all__` taxonomy, submodule isolation, and metadata."""
    assert len(mq.__all__) == 293
    assert len(set(mq.__all__)) == 293

    exported_mods = [
        name
        for name in mq.__all__
        if inspect.ismodule(getattr(mq, name))
        and not callable(getattr(mq, name))
    ]
    exported_cls = [
        name for name in mq.__all__ if inspect.isclass(getattr(mq, name))
    ]
    exported_fns = [
        name
        for name in mq.__all__
        if callable(getattr(mq, name))
        and not inspect.isclass(getattr(mq, name))
    ]
    exported_consts = [
        name
        for name in mq.__all__
        if name not in exported_mods
        and name not in exported_cls
        and name not in exported_fns
    ]
    assert exported_mods == []
    assert len(exported_cls) == 62
    assert len(exported_fns) == 227
    assert exported_consts == [
        "EXCEPTIONAL_ORBITS",
        "MQDB_FORMAT_VERSION",
        "MQDB_MAGIC",
        "MQDB_SCHEMA",
    ]

    for top_sub in (
        "analysis",
        "core",
        "deformation",
        "diagrams",
        "generation",
        "generation_worker",
        "hilbert_series",
        "io",
        "liealgebras",
        "physics",
        "plotting",
        "queue",
        "quiver",
        "union",
        "utils",
    ):
        assert inspect.ismodule(getattr(mq, top_sub))

    for internal_la in (
        "anomalies",
        "automorphisms",
        "branching_rules",
        "characters",
        "groups",
        "properties",
        "representations",
        "root_space",
        "tensor_products",
    ):
        assert internal_la not in mq.__dict__

    pkg_doc = (mq.__doc__ or "").lower()
    assert "machine learning" not in pkg_doc
    assert "nilpotent" in pkg_doc
    assert "hasse" in pkg_doc

    installed_ver = metadata.version("mqtools")
    assert installed_ver == mq.__version__

    # When executing inside a repository checkout, verify pyproject.toml sync.
    repo_pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if repo_pyproject.is_file():
        pyproject = tomllib.loads(repo_pyproject.read_text(encoding="utf-8"))
        assert pyproject["project"]["version"] == mq.__version__
        opt_deps = pyproject["project"]["optional-dependencies"]
        dep_groups = pyproject["dependency-groups"]
        for grp, pkg_name in (
            ("docs", "mkdocs-material"),
            ("dataframe", "pandas"),
            ("pandas", "pandas"),
        ):
            assert pkg_name in opt_deps[grp]
            assert pkg_name in dep_groups[grp]


def test_all_public_callables_have_docstrings_and_signatures() -> None:
    """Verify every exported callable has a docstring and valid signature."""
    missing_docs: list[str] = []
    for name in mq.__all__:
        obj = getattr(mq, name)
        if callable(obj):
            if not (inspect.isclass(obj) and issubclass(obj, BaseException)):
                sig = inspect.signature(obj)
                assert sig is not None
            if not inspect.getdoc(obj):
                missing_docs.append(name)
    assert missing_docs == []


def test_find_center_node_and_get_legs_lengths() -> None:
    """Verify `find_center_node` and `get_legs_lengths` across topologies."""
    q_e6 = mq.affine_dynkin_quiver("E6")
    center = mq.find_center_node(q_e6)
    assert center is not None
    assert q_e6.graph.degree(center) == 3
    assert mq.get_legs_lengths(q_e6) == [2, 2, 2]

    q_e7 = mq.affine_dynkin_quiver("E7")
    assert mq.get_legs_lengths(q_e7) == [1, 3, 3]

    # Multi-hub graph (affine D5 has two degree-3 nodes) -> None and []
    q_d5 = mq.affine_dynkin_quiver("D5")
    assert mq.find_center_node(q_d5) is None
    assert mq.get_legs_lengths(q_d5) == []

    # Linear quiver picks maximum-N node; empty quiver returns None and []
    q_lin = mq.Quiver.from_string("(1)-(3)-(2)")
    assert mq.find_center_node(q_lin) == 1
    assert mq.get_legs_lengths(q_lin) == [1, 1]
    assert mq.find_center_node(mq.Quiver([])) is None
    assert mq.get_legs_lengths(mq.Quiver([])) == []


def test_validate_excess_non_strict_and_strict() -> None:
    """Verify `validate_excess` boolean return and `strict=True` exception."""
    q_good = mq.t_su(3)
    assert mq.validate_excess(q_good) is True
    assert mq.validate_excess(q_good, strict=True) is True

    q_ugly = mq.Quiver.from_string("(1)-[1]")
    assert mq.validate_excess(q_ugly) is False
    with pytest.raises(ValueError, match="underbalanced quiver"):
        mq.validate_excess(q_ugly, strict=True)


def test_star_product_and_find_fugacity_mapping() -> None:
    """Verify `star_product` monomial evaluation and `find_fugacity_mapping`."""
    x1, x2 = sp.symbols("x1 x2", positive=True)
    y1, y2 = sp.symbols("y1 y2", positive=True)

    monomials = mq.star_product([[1, -1], [0, 2]], [x1, x2])
    assert monomials == [x1 / x2, x2**2]
    assert mq.star_product([], [x1, x2]) == []

    ch_src = mq.irrep_character("A2", (1, 1), [x1, x2])
    ch_tgt = mq.irrep_character("A2", (1, 1), [y2, y1])
    mapping = mq.find_fugacity_mapping(ch_src, [x1, x2], ch_tgt, [y1, y2])
    assert mapping is not None
    substituted = sp.expand(ch_src.expr.subs(mapping))
    assert sp.simplify(substituted - ch_tgt.expr) == 0


def test_get_slansky_permutation_simple_and_composite() -> None:
    """Verify `get_slansky_permutation` on simple, `U(1)`, and sum algebras."""
    p_e6 = mq.get_slansky_permutation("E6")
    assert p_e6 == [0, 2, 3, 4, 5, 1]
    # Applying Bourbaki->Slansky permutation to E6 fundamental weights
    fund_dims = [
        mq.Representation("E6", [int(i == j) for i in range(6)]).dim
        for j in p_e6
    ]
    assert fund_dims == [27, 351, 2925, 351, 27, 78]

    p_prod = mq.get_slansky_permutation("A2 + U(1) + E6")
    assert p_prod == [0, 1, 2, 3, 5, 6, 7, 8, 4]


def test_highest_weight_generating_function_entrypoint() -> None:
    """Verify `highest_weight_generating_function` on `T[SU(3)]` HWG."""
    # Hanany--Kalveks (arXiv:1512.06436): HWG(T[SU(3)]) = PE[mu1*mu2*(t + t^2)]
    q_tsu3 = mq.t_su(3)
    hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
    hwg_direct = mq.highest_weight_generating_function(
        hs_ref, algebra="A2", order=2
    )
    hwg_method = hs_ref.to_hwg(algebra="A2", order=2)
    t = hwg_direct.grading_var
    m1, m2 = hwg_direct.fugacities
    exp_hwg = 1 + m1 * m2 * t + (m1 * m2 + m1**2 * m2**2) * t**2
    assert sp.expand(hwg_direct.expr - exp_hwg) == 0
    assert sp.expand(hwg_method.expr - exp_hwg) == 0


def test_read_pickle_plain_and_gzip_roundtrip(tmp_path: Path) -> None:
    """Verify `read_pickle` loads both plain `.pkl` and `.pkl.gz` payloads.

    Args:
        tmp_path (Path): Temporary pytest directory fixture.
    """
    q_orig = mq.t_su(3)
    pkl_plain = tmp_path / "tsu3.pkl"
    pkl_gz = tmp_path / "tsu3.pkl.gz"

    pkl_plain.write_bytes(pickle.dumps(q_orig))
    with gzip.open(pkl_gz, "wb") as fh:
        fh.write(pickle.dumps(q_orig))

    q_plain = mq.read_pickle(pkl_plain)
    q_gzip = mq.read_pickle(pkl_gz)
    assert isinstance(q_plain, mq.Quiver)
    assert isinstance(q_gzip, mq.Quiver)
    assert q_plain.equals(q_orig)
    assert q_gzip.equals(q_orig)


def test_collect_expansion_and_tikz_preamble_entrypoints() -> None:
    """Verify `collect_expansion` and `tikz_preamble` top-level entrypoints."""
    t, z = sp.symbols("t z", positive=True)
    raw = 1 + z * t + (t / z) + 3 * t**2
    collected = mq.collect_expansion(raw, grading_var=t)
    assert isinstance(collected, mq.SeriesResult)
    assert collected.expr == 1 + t * (z + 1 / z) + 3 * t**2
    assert sp.expand(collected[1] - (z + 1 / z)) == 0
    assert collected[2] == 3

    from_coeffs = mq.collect_expansion([1, 0, 8, 0, 35], grading_var="t")
    assert str(from_coeffs) == "1 + 8*t + 35*t**2"

    preamble = mq.tikz_preamble()
    assert r"\usepackage{tikz,tikz-cd}" in preamble
    assert r"\tikzset" in preamble


def test_global_group_outer_automorphism_and_database_graph_helpers(
    tmp_path: Path,
) -> None:
    """Verify global group, outer automorphism, and `database_graph` helpers.

    Args:
        tmp_path (Path): Temporary pytest directory fixture.
    """
    g_sc = mq.simply_connected_group("E6")
    g_ad = mq.adjoint_group("E6")
    assert g_sc.is_simply_connected is True
    assert g_ad.is_adjoint is True
    assert g_sc.center_order == 3
    assert g_ad.center_order == 1
    assert g_sc.fundamental_group_order == 1
    assert g_ad.fundamental_group_order == 3

    out_d4 = mq.outer_automorphism_group("D4")
    assert out_d4.order == 6
    out_a2_pair = mq.outer_automorphism_group(
        "A2 + A2", allow_factor_permutations=False
    )
    assert out_a2_pair.order == 4

    q_disc = mq.Quiver([1, "[2]", 1, "[2]"], [(0, 1), (2, 3)])
    assert mq.compute_connection(q_disc) == 2

    dd_e6 = mq.deformer_diagram(
        mq.affine_dynkin_quiver("E6", k=2), max_depth=1
    )
    assert isinstance(dd_e6, mq.DeformerDiagram)
    assert len(dd_e6) == 2 and len(dd_e6.edges) == 1

    assert mq.r_o_even(4) == 4
    assert mq.r_o_odd(4) == 5
    assert mq.r_usp(4) == 4

    assert issubclass(mq.QuiverSubtraction, mq.BaseDeformer)
    assert issubclass(mq.QuiverDeformer, mq.BaseDeformer)

    dbg = mq.database_graph()
    assert isinstance(dbg, mq.DatabaseGraph)
    dbg.add_quiver(mq.t_su(3))
    out_json = tmp_path / "db_graph.json"
    dbg.save(str(out_json))
    dbg_loaded = mq.database_graph(str(out_json))
    assert isinstance(dbg_loaded, mq.DatabaseGraph)
    assert dbg_loaded.number_of_nodes() == 1
    assert dbg_loaded.to_dict() == dbg.to_dict()


def test_v090_public_symbols_smoke() -> None:
    """Verify all new `v0.9.0` public classes and functions on `mq`."""
    new_classes = (
        mq.DecayAndFission,
        mq.DecayTransition,
        mq.DecoratedQuiverSubtraction,
        mq.ElementarySliceQuivers,
        mq.HiggsBranchSubtraction,
        mq.OrbitHasseDiagram,
        mq.OrthosymplecticSliceQuivers,
        mq.PolymerizationLeg,
        mq.ProductGroupQuotientSubtraction,
        mq.QuiverAddition,
        mq.QuiverUnion,
    )
    for cls_obj in new_classes:
        assert inspect.isclass(cls_obj)

    new_functions = (
        mq.add_slice,
        mq.affine_grassmannian_quiver,
        mq.available_additions,
        mq.available_decays,
        mq.available_decorated_subtractions,
        mq.available_fissions,
        mq.available_higgs_subtractions,
        mq.available_polymerizations,
        mq.brane_lock_cones,
        mq.chain_polymerize,
        mq.coulomb_orbifold_quiver,
        mq.cyclic_polymerize,
        mq.decay_and_fission,
        mq.decorated_subtract,
        mq.elementary_slice_quiver,
        mq.elementary_slice_quivers,
        mq.find_maximal_legs,
        mq.fold_quiver,
        mq.fuse_quivers,
        mq.growth_and_fusion,
        mq.higgs_subtract,
        mq.hk_quotient,
        mq.identify_elementary_slice,
        mq.implosion_quiver,
        mq.is_isolated_singularity,
        mq.is_quiver_stable,
        mq.namikawa_weyl_group,
        mq.nilpotent_orbit_hasse_diagram,
        mq.os_slice_quiver,
        mq.os_slice_quivers,
        mq.polymerize_quivers,
        mq.quiver_extend,
        mq.slodowy_quiver,
        mq.spin_magnetic_quiver,
        mq.spinor_free_quiver,
    )
    for fn_obj in new_functions:
        assert callable(fn_obj)
        assert not inspect.isclass(fn_obj)


def test_every_public_symbol_referenced_in_live_test_ast() -> None:
    """Verify 100% (`293/293`) of `mqtools.__all__` are exercised in tests."""
    tests_root = Path(__file__).resolve().parent
    excluded_fns = {
        "test_v090_public_symbols_smoke",
        "test_wave3_hall_littlewood_public_exports_and_closed_forms",
        "test_public_namespace_and_packaging_metadata",
        "test_all_public_callables_have_docstrings_and_signatures",
        "test_every_public_symbol_referenced_in_live_test_ast",
    }
    bound_refs: set[str] = set()
    called_syms: set[str] = set()

    for py_file in sorted(tests_root.rglob("test_*.py")):
        tree = ast.parse(
            py_file.read_text(encoding="utf-8"), filename=str(py_file)
        )
        mq_aliases: set[str] = set()
        imported_syms: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "mqtools" or alias.name.startswith(
                        "mqtools."
                    ):
                        mq_aliases.add(
                            alias.asname or alias.name.split(".")[0]
                        )
            elif (
                isinstance(node, ast.ImportFrom)
                and node.module
                and (
                    node.module == "mqtools"
                    or node.module.startswith("mqtools.")
                )
            ):
                for alias in node.names:
                    imported_syms[alias.asname or alias.name] = alias.name

        for top_node in tree.body:
            if (
                py_file.name == "test_public_api.py"
                and isinstance(top_node, ast.FunctionDef)
                and top_node.name in excluded_fns
            ):
                continue
            for sub in ast.walk(top_node):
                if (
                    isinstance(sub, ast.Attribute)
                    and isinstance(sub.value, ast.Name)
                    and sub.value.id in mq_aliases
                ):
                    bound_refs.add(sub.attr)
                elif isinstance(sub, ast.Name) and sub.id in imported_syms:
                    bound_refs.add(imported_syms[sub.id])
                if isinstance(sub, ast.Call):
                    fn_expr = sub.func
                    if (
                        isinstance(fn_expr, ast.Attribute)
                        and isinstance(fn_expr.value, ast.Name)
                        and fn_expr.value.id in mq_aliases
                    ):
                        called_syms.add(fn_expr.attr)
                    elif (
                        isinstance(fn_expr, ast.Name)
                        and fn_expr.id in imported_syms
                    ):
                        called_syms.add(imported_syms[fn_expr.id])

    missing_bound = [sym for sym in mq.__all__ if sym not in bound_refs]
    assert missing_bound == []

    exported_fns = [
        sym
        for sym in mq.__all__
        if callable(getattr(mq, sym))
        and not inspect.isclass(getattr(mq, sym))
    ]
    missing_calls = [sym for sym in exported_fns if sym not in called_syms]
    assert missing_calls == []




def test_liealgebras_submodule_exports_orbit_hasse_diagram() -> None:
    """Verify `mqtools.liealgebras` exports `OrbitHasseDiagram` symbols."""
    assert hasattr(mq.liealgebras, "OrbitHasseDiagram")
    assert hasattr(mq.liealgebras, "nilpotent_orbit_hasse_diagram")
    assert "OrbitHasseDiagram" in mq.liealgebras.__all__
    assert "nilpotent_orbit_hasse_diagram" in mq.liealgebras.__all__


def test_free_hypers_hilbert_series_public_entrypoint() -> None:
    """Verify `free_hypers_hilbert_series` export and `H^2` closed-form HS."""
    assert "free_hypers_hilbert_series" in mq.__all__
    assert callable(mq.free_hypers_hilbert_series)

    t = sp.Symbol("t", positive=True)
    hs_h2 = mq.free_hypers_hilbert_series(2, order=2)
    expected_h2 = (
        1
        + 4 * t ** sp.Rational(1, 2)
        + 10 * t
        + 20 * t ** sp.Rational(3, 2)
        + 35 * t**2
    )
    assert isinstance(hs_h2, mq.SeriesResult)
    assert hs_h2 == expected_h2

    hs_h2_z2 = mq.free_hypers_hilbert_series(2, quotient=2, order=2)
    assert hs_h2_z2 == 1 + 10 * t + 35 * t**2


def test_wave3_hall_littlewood_public_exports_and_closed_forms() -> None:
    """Verify Wave 3 Hall-Littlewood exports, signatures, and closed forms."""
    coulomb_mod = mq.hilbert_series.branches.coulomb
    wave3_symbols = (
        "hall_littlewood_polynomial",
        "dual_hall_littlewood_polynomial",
        "slodowy_slice_hs",
        "t_rho_sigma_coulomb_hs",
        "hilbert_series_star_quiver",
        "class_s_hl_index",
    )
    assert len(mq.__all__) == 293
    for sym in wave3_symbols:
        assert sym in mq.__all__
        assert sym in mq.hilbert_series.__all__
        assert sym in coulomb_mod.__all__
        fn_obj = getattr(mq, sym)
        assert callable(fn_obj)
        assert fn_obj is getattr(mq.hilbert_series, sym)
        assert fn_obj is getattr(coulomb_mod, sym)
        assert len(inspect.signature(fn_obj).parameters) >= 2

    assert hasattr(mq.Quiver, "hall_littlewood_hs")
    hl_sig = inspect.signature(mq.Quiver.hall_littlewood_hs)
    for param_name in (
        "self",
        "order",
        "refined",
        "cyclic_quotient",
        "baryonic_flux",
        "warn",
    ):
        assert param_name in hl_sig.parameters

    # Closed-form checks on A_1 and D_4 minimal orbit (Gadde:2011uv,
    # arXiv:1110.3740; Cremonesi:2014kwa, arXiv:1403.0585; Cremonesi:2014vla,
    # arXiv:1403.2384): (1-t^2)/(1-t)^3 = (1+t)/(1-t)^2 = 1+3t+5t^2 + O(t^3)
    # and O_min(D_4) = 1+28t+300t^2 + O(t^3).
    t = sp.Symbol("t", positive=True)
    assert (
        mq.hall_littlewood_polynomial("A1", [1, -1], order=2, refined=False)
        == 3 - t
    )
    assert (
        mq.dual_hall_littlewood_polynomial("A1", [0, 0], order=2, refined=False)
        == 1 + t
    )
    exp_sl2_nilp = 1 + 3 * t + 5 * t**2
    assert (
        mq.slodowy_slice_hs("A1", [1, 1], order=2, refined=False)
        == exp_sl2_nilp
    )
    assert (
        mq.t_rho_sigma_coulomb_hs("A1", [1, 1], [1, 1], order=2, refined=False)
        == exp_sl2_nilp
    )
    exp_d4_min = 1 + 28 * t + 300 * t**2
    assert (
        mq.hilbert_series_star_quiver(
            "A1", [[1, 1]] * 4, order=2, refined=False
        )
        == exp_d4_min
    )
    assert (
        mq.class_s_hl_index("A1", [[1, 1]] * 4, order=2, refined=False)
        == exp_d4_min
    )
    assert (
        mq.star_quiver([[1, 1]] * 4).hall_littlewood_hs(order=2, refined=False)
        == exp_d4_min
    )
