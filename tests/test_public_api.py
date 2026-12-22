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
    assert len(mq.__all__) == 286
    assert len(set(mq.__all__)) == 286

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
    assert len(exported_fns) == 220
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
    assert sorted(p_e6) == list(range(6))
    # Applying Bourbaki->Slansky permutation to E6 fundamental weights
    assert len(p_e6) == 6

    p_prod = mq.get_slansky_permutation("A2 + U(1) + E6")
    assert len(p_prod) == 2 + 1 + 6
    assert sorted(p_prod) == list(range(9))
    assert p_prod[2] == 2


def test_highest_weight_generating_function_entrypoint() -> None:
    """Verify `highest_weight_generating_function` matches `to_hwg`."""
    q_tsu3 = mq.t_su(3)
    hs_ref = q_tsu3.coulomb_hs(order=2, refined=True)
    hwg_direct = mq.highest_weight_generating_function(
        hs_ref, algebra="A2", order=2
    )
    hwg_method = hs_ref.to_hwg(algebra="A2", order=2)
    assert sp.simplify(hwg_direct.expr - hwg_method.expr) == 0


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
    assert sp.simplify(collected.expr - raw) == 0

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

    dbg = mq.database_graph()
    assert isinstance(dbg, mq.DatabaseGraph)
    out_json = tmp_path / "db_graph.json"
    dbg.save(str(out_json))
    dbg_loaded = mq.database_graph(str(out_json))
    assert isinstance(dbg_loaded, mq.DatabaseGraph)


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
    """Verify 100% (`286/286`) of `mqtools.__all__` appear in live test ASTs."""
    tests_root = Path(__file__).resolve().parent
    ast_identifiers: set[str] = set()
    for py_file in sorted(tests_root.rglob("test_*.py")):
        tree = ast.parse(
            py_file.read_text(encoding="utf-8"), filename=str(py_file)
        )
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                ast_identifiers.add(node.id)
            elif isinstance(node, ast.Attribute):
                ast_identifiers.add(node.attr)

    missing = [sym for sym in mq.__all__ if sym not in ast_identifiers]
    assert missing == []

