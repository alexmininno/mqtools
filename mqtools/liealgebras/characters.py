"""Lie algebra characters, weight systems, Haar measure, and representations."""

import itertools
import math
import random
from collections import deque
from typing import Any

import numpy as np
import sympy as sp

from .branching_rules import (
    BranchingEngine,
    decompose_irrep_by_projection,
    projection_matrix,
)
from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    find_lie_algebras_by_dimension,
    rank_of,
)
from .representations import (
    HighestWeight,
    Representation,
    _validate_dominant_dynkin_tuple,
    adjoint_highest_weight,
    irrep,
    resolve_representation,
)
from .root_space import RootSpace


__all__ = [
    # Canonical API
    "AlgebraMatch",
    "adjoint_character",
    "character_decomposition",
    "dynkin_bourbaki_to_slansky",
    "dynkin_slansky_to_bourbaki",
    "find_fugacity_mapping",
    "find_lie_algebras_by_dimension",
    "haar_measure",
    "highest_weights_from",
    "identify_algebra",
    "irrep_character",
    "make_character",
    "monomial_coefficient",
    "star_product",
]


def star_product(matrix, fugacities=None):
    """Evaluate monomial product along weight or root matrix rows.

    Given a matrix or iterable `matrix` where each row corresponds to a root or
    weight vector `alpha`, this function computes the Laurent monomial
    `prod_i x_i**(alpha_i)` for each row, mapping lattice coordinates to
    monomials in the specified fugacities.

    Args:
        matrix (Iterable[Sequence[int | float]]): Matrix or iterable of
            weight/root vectors, where each row represents integer or rational
            coordinates `(alpha_1, ..., alpha_r)`.
        fugacities (Sequence[Any] | sp.Expr | str | None, optional):
            Fugacity variables `(x_1, ..., x_r)`, string prefix (e.g. `"z"`),
            or `None` (generating `z1, ..., zr`). Defaults to `None`.

    Returns:
        list[sp.Expr]: List of symbolic monomials `prod_i x_i**(alpha_i)`
        evaluated for each row in `matrix`.
    """
    rows = list(matrix)
    rank = len(rows[0]) if rows else 0
    if (
        fugacities is None
        or isinstance(fugacities, str)
        or (
            isinstance(fugacities, (list, tuple))
            and any(isinstance(v, str) for v in fugacities)
        )
    ):
        fugacities = _coerce_character_fugacities(fugacities, rank)
    elif not isinstance(fugacities, (list, tuple)):
        fugacities = [fugacities]

    result = []
    for row in rows:
        term = 1
        for i, val in enumerate(row):
            term *= fugacities[i] ** val
        result.append(term)
    return result


def _fug_roots(algebra, fugacities, slansky: bool = False):
    """Evaluate non-zero root fugacity sum for a Lie algebra.

    Evaluates the sum over all non-zero roots `alpha in Phi` of the
    corresponding fugacity monomials `prod_i x_i**(alpha_i)`.
    Cartan elements (which evaluate to 1) are explicitly excluded from the
    summation.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "E6") or
            an existing `RootSpace` instance.
        fugacities (Sequence[sp.Expr | sp.Symbol]): Ordered list of fugacity
            variables `(x_1, ..., x_r)` matching the rank of the algebra.
        slansky (bool, optional): If True, permutes the Dynkin root coordinates
            to match the Slansky Dynkin labeling convention rather than
            Bourbaki. Defaults to False.

    Returns:
        sp.Expr: Symbolic sum
        `sum_{alpha != 0 in Phi} prod_i x_i**(alpha_i)`.
    """
    use_sl = bool(slansky)
    if isinstance(algebra, str):
        if algebra in ("U1", "A0"):
            return 0
        rs_eval = RootSpace(algebra, slansky=use_sl)
    else:
        if algebra.algebra in ("U1", "A0"):
            return 0
        rs_eval = (
            algebra
            if algebra.slansky == use_sl
            else RootSpace(algebra.algebra, slansky=use_sl)
        )

    pos_roots = rs_eval.get_positive_roots_dynkin()

    all_roots = pos_roots + [tuple(-x for x in r) for r in pos_roots]

    star_prod = star_product(all_roots, fugacities)
    # DeleteCases[..., 1]
    filtered = [term for term in star_prod if term != 1]

    return sp.Add(*filtered) if filtered else 0


def _fug_rep(algebra, highest_weight, fugacities, slansky: bool = False):
    """Generate weight monomials for a Lie algebra representation.

    Generates the list of weight monomials `prod_i x_i**(w_i)` for a
    representation of the Lie algebra characterized by the highest
    weight `highest_weight`. Weights are expanded according to their
    multiplicities.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "D4") or
            an existing `RootSpace` instance.
        highest_weight (Sequence[int]): Highest weight Dynkin labels specifying
            the irreducible representation.
        fugacities (Sequence[sp.Expr | sp.Symbol]): Ordered list of fugacity
            variables `(x_1, ..., x_r)` matching the rank of the algebra.
        slansky (bool, optional): If True, interprets and processes Dynkin
            labels in the Slansky convention rather than Bourbaki. Defaults
            to False.

    Returns:
        list[sp.Expr]: List of weight monomials `prod_i x_i**(w_i)` with
        elements duplicated according to their weight multiplicities.
    """
    if isinstance(algebra, str):
        if algebra == "U1":
            charge = highest_weight[0]
            return [fugacities[0] ** charge]
        if algebra == "D1":
            charge = highest_weight[0]
            return (
                [fugacities[0] ** charge, fugacities[0] ** (-charge)]
                if charge != 0
                else [1]
            )
        if algebra == "A0":
            return [1]
        rs = RootSpace(algebra)
    else:
        rs = algebra

    rep = Representation(rs, highest_weight, slansky=slansky)
    sys = rep.generate_full_weight_system(slansky=slansky)

    # Expand the weights by their multiplicity to match List@@@WeightSystem
    weights = []
    for w, m in sys:
        for _ in range(int(m)):
            weights.append(w)

    return star_product(weights, fugacities)


def _coerce_character_fugacities(
    fugacities: list | tuple | sp.Symbol | str | None,
    rank: int,
    expr: sp.Expr | object = None,
    default_prefix: str = "z",
) -> list[sp.Symbol]:
    """Coerce a fugacity argument into an ordered list of `sp.Symbol`.

    Args:
        fugacities (list | tuple | sp.Symbol | str | None): Fugacity
            specification (sequence of symbols/names, prefix string, or
            `None`).
        rank (int): Target Cartan rank.
        expr (sp.Expr | object, optional): Optional symbolic expression or
            `SeriesResult` from which existing `sp.Symbol` instances are
            matched. Defaults to `None`.
        default_prefix (str, optional): Default symbol prefix when
            `fugacities` is `None`. Defaults to `"z"`.

    Returns:
        list[sp.Symbol]: Ordered list of fugacity symbols.
    """
    import re

    from mqtools.hilbert_series.result import SeriesResult

    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    free_by_name = {}
    if raw_expr is not None and hasattr(raw_expr, "free_symbols"):
        for s in raw_expr.free_symbols:
            free_by_name[s.name] = s

    def _lookup_sym(name: str) -> sp.Symbol:
        """Resolves a variable name against symbols present in `expr`.

        Args:
            name (str): Variable identifier string.

        Returns:
            sp.Symbol: Matching existing symbol or newly constructed
                `sp.Symbol`.
        """
        if name in free_by_name:
            return free_by_name[name]
        m_sep = re.fullmatch(r"([a-zA-Z]+)_(\d+)", name)
        if m_sep:
            alt = f"{m_sep.group(1)}{m_sep.group(2)}"
            if alt in free_by_name:
                return free_by_name[alt]
        m_nosep = re.fullmatch(r"([a-zA-Z]+)(\d+)", name)
        if m_nosep:
            alt = f"{m_nosep.group(1)}_{m_nosep.group(2)}"
            if alt in free_by_name:
                return free_by_name[alt]
        return sp.Symbol(name)

    if fugacities is None:
        if raw_expr is not None and free_by_name:
            cands = sorted(
                [s for name, s in free_by_name.items() if name != "t"],
                key=lambda sym: tuple(
                    int(p) if p.isdigit() else p
                    for p in re.split(r"(\d+)", sym.name)
                ),
            )
            if rank == 0 or len(cands) == rank:
                return cands
            if 0 < len(cands) < rank:
                m_pref = re.match(r"^([a-zA-Z]+)", cands[0].name)
                pref = m_pref.group(1) if m_pref else default_prefix
                existing = {s.name for s in cands}
                idx = 1
                while len(cands) < rank:
                    cname = f"{pref}{idx}"
                    if cname not in existing:
                        cands.append(_lookup_sym(cname))
                        existing.add(cname)
                    idx += 1
                return cands
        return [_lookup_sym(f"{default_prefix}{i + 1}") for i in range(rank)]

    if isinstance(fugacities, sp.Symbol):
        return [free_by_name.get(fugacities.name, fugacities)]

    if isinstance(fugacities, str):
        s_clean = fugacities.strip()
        if "," in s_clean or " " in s_clean:
            names = [
                tok.strip()
                for tok in re.split(r"[,\s]+", s_clean)
                if tok.strip()
            ]
            return [_lookup_sym(n) for n in names]
        if rank == 1 and (
            s_clean in free_by_name or re.fullmatch(r"[a-zA-Z]+_?\d+", s_clean)
        ):
            return [_lookup_sym(s_clean)]
        cand_sep = [f"{s_clean}_{i + 1}" for i in range(rank)]
        if rank > 0 and all(c in free_by_name for c in cand_sep):
            return [free_by_name[c] for c in cand_sep]
        return [_lookup_sym(f"{s_clean}{i + 1}") for i in range(rank)]

    out = []
    for v in fugacities:
        if isinstance(v, str):
            out.append(_lookup_sym(v))
        elif isinstance(v, sp.Symbol):
            out.append(free_by_name.get(v.name, v))
        else:
            out.append(v)
    return out


def _resolve_slansky_flag(
    slansky: bool | None,
    *objs: Any,
) -> bool:
    """Resolve optional `slansky` override from bound Lie algebra objects.

    Args:
        slansky (bool | None): Explicit user flag or `None` to inherit.
        *objs (Any): Candidate `RootSpace`, `Representation`, `HighestWeight`,
            `RepSum`, or `SeriesResult` instances.

    Returns:
        bool: Resolved Slansky convention flag.
    """
    if slansky is not None:
        return bool(slansky)
    for obj in objs:
        if obj is None:
            continue
        if isinstance(obj, RootSpace):
            return bool(obj.slansky)
        if isinstance(obj, Representation):
            return bool(obj.root_space.slansky)
        if isinstance(obj, HighestWeight) and obj.algebra:
            return bool(getattr(obj, "_slansky", False))
        rs_attr = getattr(obj, "root_space", None)
        if isinstance(rs_attr, RootSpace):
            return bool(rs_attr.slansky)
        sl_attr = getattr(obj, "_slansky", None)
        if isinstance(sl_attr, bool):
            return sl_attr
    return False


def irrep_character(
    algebra,
    highest_weight,
    fugacities=None,
    slansky: bool | None = None,
):
    """Compute representation character polynomial.

    Computes the character `chi_R = sum_{w in R} m_w prod_i z_i**(w_i)` of
    the irreducible representation `R` of the Lie algebra characterized by the
    highest weight `highest_weight`. If no fugacity variables are provided,
    generic symbols `z_1, ..., z_r` are generated.

    Args:
        algebra (str | RootSpace): Lie algebra identifier (e.g., "A2", "E6") or
            an existing `RootSpace` instance.
        highest_weight (Sequence[int]): Highest weight Dynkin labels specifying
            the irreducible representation.
        fugacities (Sequence[sp.Expr | sp.Symbol | str] | str, optional):
            Ordered list of fugacity variables `(z_1, ..., z_r)` or a string
            prefix such as `"x"`. If None, variables `z1, z2, ...` are
            dynamically constructed. Defaults to None.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `algebra` or `highest_weight`, else defaults
            to Bourbaki (`False`). Defaults to None.

    Returns:
        SeriesResult: Character polynomial `chi_R(z)` wrapped in
        `SeriesResult`.
    """
    from mqtools.hilbert_series.result import SeriesResult

    use_slansky = _resolve_slansky_flag(slansky, algebra, highest_weight)

    if isinstance(algebra, RootSpace):
        alg_norm: str | RootSpace = (
            algebra
            if algebra.slansky == use_slansky
            else RootSpace(algebra.algebra, slansky=use_slansky)
        )
        alg_key = algebra.algebra
    elif isinstance(algebra, str) and algebra not in ("D1", "A0"):
        alg_norm = canonicalize_algebra(algebra)
        alg_key = alg_norm
    else:
        alg_norm = algebra
        alg_key = str(algebra)

    if isinstance(highest_weight, (str, int, Representation)) or (
        isinstance(highest_weight, HighestWeight) and highest_weight.algebra
    ):
        highest_weight = tuple(
            resolve_representation(
                alg_norm, highest_weight, slansky=use_slansky
            )
        )
    elif alg_key == "A0":
        highest_weight = _validate_dominant_dynkin_tuple(
            highest_weight, 0, context="irrep_character"
        )
    elif alg_key in ("U1", "D1"):
        highest_weight = _validate_dominant_dynkin_tuple(
            highest_weight,
            1,
            context="irrep_character",
            allow_negative_mask=(True,),
        )
    else:
        rs_val = (
            alg_norm
            if isinstance(alg_norm, RootSpace)
            else RootSpace(alg_norm, slansky=use_slansky)
        )
        highest_weight = _validate_dominant_dynkin_tuple(
            highest_weight, rs_val, context="irrep_character"
        )

    rank = len(highest_weight)
    fugs = _coerce_character_fugacities(fugacities, rank)
    poly = sp.Add(
        *_fug_rep(alg_norm, highest_weight, fugs, slansky=use_slansky)
    )
    return SeriesResult(poly, fugacities=fugs)


def adjoint_character(
    algebra,
    fugacities=None,
    slansky: bool | None = None,
):
    """Compute adjoint representation character for Lie algebra configurations.

    Evaluates the character `chi_adj(z)` of the adjoint
    representation for the simple Lie algebra or composite direct sum specified
    by `algebra` (e.g., "A2", "E6", "U1", or "A1 + A2").

    For direct product configurations delimited by " + ", the fugacities
    sequence is partitioned sequentially according to the rank of each
    constituent factor, and their individual adjoint characters are summed.

    Args:
        algebra (str | RootSpace): Lie algebra identifier, direct product
            sum string, or a `RootSpace` instance.
        fugacities (Sequence[sp.Expr | sp.Symbol | str] | str | None, optional):
            Ordered list of fugacity variables matching the total rank of the
            algebra, or a string prefix such as `"x"`. If None, variables
            `z1, z2, ...` are dynamically generated. Defaults to None.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits `algebra.slansky` if `algebra` is a `RootSpace`,
            else defaults to Bourbaki (`False`). Defaults to None.

    Returns:
        SeriesResult: Adjoint representation character polynomial wrapped in
        `SeriesResult`.
    """
    from mqtools.hilbert_series.result import SeriesResult

    use_slansky = _resolve_slansky_flag(slansky, algebra)
    if isinstance(algebra, RootSpace):
        alg_str = algebra.algebra
    elif isinstance(algebra, str) and algebra not in ("D1", "A0"):
        alg_str = canonicalize_algebra(algebra)
    else:
        alg_str = algebra

    if isinstance(alg_str, str) and " + " in alg_str:
        alg_strings = alg_str.split(" + ")
        total_rank = sum(
            1 if alg == "U1" else RootSpace(alg).rank for alg in alg_strings
        )
        fugs = _coerce_character_fugacities(fugacities, total_rank)
        char_val = sp.Integer(0)
        var_idx = 0
        for alg in alg_strings:
            r = 1 if alg == "U1" else RootSpace(alg).rank
            sub_vars = fugs[var_idx : var_idx + r]
            char_val += adjoint_character(
                alg, sub_vars, slansky=use_slansky
            ).expr
            var_idx += r
        return SeriesResult(char_val, fugacities=fugs)

    if isinstance(alg_str, str):
        if alg_str in ("U1", "D1"):
            fugs = _coerce_character_fugacities(fugacities, 1)
            return SeriesResult(sp.Integer(1), fugacities=fugs)
        if alg_str == "A0":
            return SeriesResult(sp.Integer(0), fugacities=[])
        rs = (
            algebra
            if isinstance(algebra, RootSpace)
            and algebra.slansky == use_slansky
            else RootSpace(alg_str, slansky=use_slansky)
        )
    else:
        rs = algebra

    fugs = _coerce_character_fugacities(fugacities, rs.rank)
    poly = _fug_roots(rs, fugs, slansky=use_slansky) + rs.rank
    return SeriesResult(poly, fugacities=fugs)


def make_character(
    configs,
    fugacities=None,
    third_arg=None,
    slansky: bool | None = None,
):
    """Evaluate composite characters for algebra configs or weight dicts.

    Supports both `make_character(["A2 + U1", "B2"], fugacities)` (returning a
    list of adjoint characters) and `make_character("A1", {1: [2]}, "x")`
    (constructing a linear combination of irreducible characters from a
    `{multiplicity: highest_weight}` or `{highest_weight: multiplicity}`
    dictionary).

    Args:
        configs: Algebra configuration string(s) (e.g. `["A2 + U1", "B2"]`)
            or a single algebra string/`RootSpace` when `fugacities` is a
            weight dictionary.
        fugacities: Fugacity variables (or weight dictionary when `configs` is
            an algebra string/`RootSpace`). Defaults to `None`.
        third_arg: Optional fugacity specification when called as
            `make_character(algebra, weight_dict, fugacities)`. Defaults to
            `None`.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `RootSpace` or bound representations, else
            defaults to `False`. Defaults to None.

    Returns:
        list[SeriesResult] | SeriesResult: Evaluated character(s).
    """
    from mqtools.hilbert_series.result import SeriesResult

    if isinstance(configs, (str, RootSpace)) and isinstance(fugacities, dict):
        use_sl = _resolve_slansky_flag(slansky, configs, fugacities)
        has_bound_ctx = (
            slansky is not None
            or isinstance(configs, RootSpace)
            or getattr(fugacities, "root_space", None) is not None
        )
        alg = canonicalize_algebra(configs)
        weight_map = fugacities
        fugs_spec = third_arg
        rs = RootSpace(alg, slansky=use_sl)
        fugs = _coerce_character_fugacities(fugs_spec, rs.rank)
        total = sp.Integer(0)
        for k, v in weight_map.items():
            if isinstance(k, (int, float, sp.Basic)) and isinstance(
                v, (list, tuple, str)
            ):
                mult, hw = k, v
            else:
                hw, mult = k, v
            item_sl = use_sl if has_bound_ctx else None
            total += (
                mult * irrep_character(alg, hw, fugs, slansky=item_sl).expr
            )
        return SeriesResult(sp.expand(total), fugacities=fugs)

    if isinstance(configs, (str, RootSpace)):
        return adjoint_character(configs, fugacities, slansky=slansky)

    return [
        adjoint_character(cfg, fugacities, slansky=slansky) for cfg in configs
    ]


def haar_measure(
    algebra: str | RootSpace,
    rank: int | None = None,
    epsilon: int = 0,
    fugacity_prefix: str = "z",
    slansky: bool | None = None,
):
    """Return Haar measure and variables for the specified algebra.

    Implementation matches LieART positive roots mapping. Supports two-argument
    group/Cartan calls (`haar_measure("SU", 3)`, `haar_measure("U", 3)`,
    `haar_measure("A", 2)`), `RootSpace` instances, direct sums (`"A2 + U1"`),
    and single-string Cartan or physics notation (`haar_measure("A2")`,
    `haar_measure("SU(3)")`, `haar_measure("SO(5)")`, `haar_measure("USp(4)")`).

    Args:
        algebra (str | RootSpace): Algebra family (`"U"`, `"SU"`, `"USp"`,
            `"SO"`, `"A"`..`"G"`), complete Cartan/physics string (`"A2"`,
            `"SU(3)"`, `"SO(5)"`, `"E6"`), or `RootSpace` instance.
        rank (int | None, optional): Defining dimension `N` for `"U"` / `"SU"`,
            half-dimension `floor(M / 2)` for `"SO"`, symplectic rank `n` for
            `"USp"` (`USp(2n)`), or Cartan rank `r` for `"A"`..`"G"`. Optional
            when encoded in `algebra`. Defaults to None.
        epsilon (int, optional): `0` for `SO(2r)`, `1` for `SO(2r + 1)`.
            Ignored for other algebras. Defaults to 0.
        fugacity_prefix (str, optional): Prefix for generated fugacity symbols.
            Defaults to `"z"`.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits `algebra.slansky` if `algebra` is a `RootSpace`,
            else defaults to `False`. Defaults to None.

    Returns:
        tuple[SeriesResult, list[sp.Symbol]]: Tuple
            `(measure_series, variables_list)`.

    Raises:
        TypeError: If `algebra` is neither a `str` nor a `RootSpace`.
        ValueError: If `rank` is missing for a bare family name, invalid, or
            an odd dimension is passed for a `USp`/`Sp` algebra.
        NotImplementedError: If the requested algebra family is unsupported.
    """
    import re

    from mqtools.hilbert_series.result import SeriesResult

    if isinstance(algebra, RootSpace):
        if rank is not None:
            raise ValueError(
                "Cannot specify 'rank' when 'algebra' is a RootSpace instance."
            )
        slansky = algebra.slansky if slansky is None else bool(slansky)
        algebra = algebra.algebra
    else:
        slansky = False if slansky is None else bool(slansky)

    if not isinstance(algebra, str):
        raise TypeError(
            f"Expected algebra string or RootSpace, got {algebra!r}."
        )

    if rank is None:
        s_clean = algebra.strip()
        if not s_clean:
            raise ValueError("Empty algebra specification.")

        if "+" in s_clean:
            parts = [p.strip() for p in s_clean.split("+") if p.strip()]
            if not parts:
                raise ValueError(f"Invalid algebra specification {algebra!r}.")
            total_measure = sp.Integer(1)
            all_vars: list[sp.Symbol] = []
            for part in parts:
                sub_sr, sub_vars = haar_measure(
                    part,
                    rank=None,
                    fugacity_prefix="__tmp_haar",
                    slansky=slansky,
                )
                offset = len(all_vars)
                ren_vars = [
                    sp.Symbol(f"{fugacity_prefix}_{offset + i + 1}")
                    for i in range(len(sub_vars))
                ]
                sub_map = dict(zip(sub_vars, ren_vars, strict=True))
                total_measure *= (
                    sub_sr.expr.subs(sub_map) if sub_map else sub_sr.expr
                )
                all_vars.extend(ren_vars)
            return SeriesResult(total_measure, fugacities=all_vars), all_vars

        if s_clean.upper() in ("U1", "U(1)", "U_1"):
            vars_u1 = [sp.Symbol(f"{fugacity_prefix}_1")]
            return SeriesResult(1, fugacities=vars_u1), vars_u1

        m_cartan = re.fullmatch(r"([A-G])_?(\d+)", s_clean, re.IGNORECASE)
        if m_cartan:
            fam = m_cartan.group(1).upper()
            r_val = int(m_cartan.group(2))
            return haar_measure(
                fam,
                r_val,
                fugacity_prefix=fugacity_prefix,
                slansky=slansky,
            )

        m_phys = re.fullmatch(
            r"(SU|U|SO|SPIN|O[+-]?|PIN[+-]?|USP|SP)\s*(?:\(\s*(\d+)\s*\)|_?(\d+))",
            s_clean,
            re.IGNORECASE,
        )
        if m_phys:
            kind = m_phys.group(1).upper()
            n_val = int(m_phys.group(2) or m_phys.group(3))
            if kind == "U":
                return haar_measure(
                    "U",
                    n_val,
                    epsilon=0,
                    fugacity_prefix=fugacity_prefix,
                    slansky=slansky,
                )
            if kind == "SU":
                return haar_measure(
                    "SU",
                    n_val,
                    epsilon=0,
                    fugacity_prefix=fugacity_prefix,
                    slansky=slansky,
                )
            if kind in ("SO", "SPIN", "O", "O+", "O-", "PIN", "PIN+", "PIN-"):
                if n_val < 1:
                    raise ValueError(f"{kind}({n_val}) requires N >= 1.")
                return haar_measure(
                    "SO",
                    n_val // 2,
                    epsilon=n_val % 2,
                    fugacity_prefix=fugacity_prefix,
                    slansky=slansky,
                )
            if kind in ("USP", "SP"):
                if n_val % 2 != 0:
                    raise ValueError(f"USp({n_val}) requires even dimension.")
                return haar_measure(
                    "USp",
                    n_val // 2,
                    epsilon=0,
                    fugacity_prefix=fugacity_prefix,
                    slansky=slansky,
                )

        if s_clean.upper() in (
            "U",
            "SU",
            "SO",
            "SPIN",
            "O",
            "O+",
            "O-",
            "PIN",
            "PIN+",
            "PIN-",
            "USP",
            "SP",
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "G",
        ):
            raise ValueError(
                f"Explicit integer 'rank' is required when calling "
                f"haar_measure({algebra!r})."
            )
        raise NotImplementedError(
            f"Haar measure for {algebra!r} not yet supported in this way."
        )

    if isinstance(rank, bool) or not isinstance(rank, (int, np.integer)):
        raise ValueError(f"rank must be an integer, got {rank!r}.")
    rank = int(rank)

    alg_up = algebra.strip().upper()
    if alg_up in ("USP", "SP"):
        algebra = "USp"
    elif alg_up in ("SPIN", "O", "O+", "O-", "PIN", "PIN+", "PIN-"):
        algebra = "SO"
    elif alg_up in ("G2", "F4", "E6", "E7", "E8"):
        rank = int(alg_up[1])
        algebra = alg_up[0]
    else:
        algebra = alg_up

    if algebra == "U":
        if rank < 1:
            raise ValueError(f"U(N) requires N >= 1, got {rank}.")
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        su_rank = rank - 1
        if su_rank == 0:
            return SeriesResult(1, fugacities=vars_list), vars_list

        alg_str = f"A{su_rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]
        su_vars = vars_list[:su_rank]
        fugroots = star_product(pos_roots, su_vars)
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr
        return SeriesResult(measure, fugacities=vars_list), vars_list

    elif algebra == "SU":
        if rank < 1:
            raise ValueError(f"SU(N) requires N >= 1, got {rank}.")
        su_rank = rank - 1
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(su_rank)
        ]
        if su_rank == 0:
            return SeriesResult(1, fugacities=vars_list), vars_list

        alg_str = f"A{su_rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]
        fugroots = star_product(pos_roots, vars_list)
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr
        return SeriesResult(measure, fugacities=vars_list), vars_list

    elif algebra == "USp":
        if rank < 0:
            raise ValueError(f"USp requires rank >= 0, got {rank}.")
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0:
            return SeriesResult(1, fugacities=vars_list), vars_list

        alg_str = f"C{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]
        fugroots = star_product(pos_roots, vars_list)
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr
        return SeriesResult(measure, fugacities=vars_list), vars_list

    elif algebra == "SO":
        if rank < 0:
            raise ValueError(f"SO requires rank >= 0, got {rank}.")
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0 or (epsilon == 0 and rank == 1):
            return SeriesResult(1, fugacities=vars_list), vars_list

        alg_fam = "B" if epsilon == 1 else "D"
        alg_str = f"{alg_fam}{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]
        fugroots = star_product(pos_roots, vars_list)
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr
        return SeriesResult(measure, fugacities=vars_list), vars_list

    elif algebra in ("A", "B", "C", "D", "E", "F", "G"):
        if rank < 0:
            raise ValueError(
                f"Cartan family {algebra!r} requires rank >= 0, got {rank}."
            )
        vars_list = [
            sp.Symbol(f"{fugacity_prefix}_{i + 1}") for i in range(rank)
        ]
        if rank == 0 or (algebra == "D" and rank == 1):
            return SeriesResult(1, fugacities=vars_list), vars_list

        alg_str = f"{algebra}{rank}"
        rs = RootSpace(alg_str)
        pos_roots = rs.get_positive_roots_dynkin()
        if slansky:
            pos_roots = [
                tuple(dynkin_bourbaki_to_slansky(alg_str, tuple(r)))
                for r in pos_roots
            ]
        fugroots = star_product(pos_roots, vars_list)
        measure = 1
        for fr in fugroots:
            measure *= 1 - fr
        return SeriesResult(measure, fugacities=vars_list), vars_list

    raise NotImplementedError(
        f"Haar measure for {algebra} not yet supported in this way."
    )


def monomial_coefficient(expr, fugacities, exponents=None):
    """Extract coefficient of monomial from a polynomial expression.

    Extracts the coefficient of the monomial
    `prod_i fugacities_i**(exponents_i)` from the polynomial
    expression `expr`.

    Args:
        expr (sp.Expr | SeriesResult): Multivariate polynomial expression.
        fugacities (Sequence[sp.Symbol | str] | dict): Ordered sequence of
            fugacity variables, or a dictionary `{var: exponent}` when
            `exponents is None`.
        exponents (Sequence[int] | int | None, optional): Target exponent tuple
            matching `fugacities`. Defaults to `None`.

    Returns:
        sp.Expr: Extracted coefficient of the target monomial.

    Raises:
        ValueError: If the number of fugacity variables and exponents do not
            match.
    """
    from mqtools.hilbert_series.result import SeriesResult

    if isinstance(fugacities, dict) and exponents is None:
        exponents = list(fugacities.values())
        fugacities = list(fugacities.keys())
    elif (
        exponents is None
        and isinstance(fugacities, (list, tuple))
        and all(isinstance(x, (int, float, sp.Number)) for x in fugacities)
    ):
        exponents = [int(x) for x in fugacities]
        fugacities = None
    elif isinstance(exponents, (int, float)):
        exponents = [int(exponents)]

    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    fugs = _coerce_character_fugacities(
        fugacities, len(exponents), expr=raw_expr
    )
    if len(fugs) != len(exponents):
        raise ValueError(
            f"Length of variables ({len(fugs)}) and "
            f"exponents ({len(exponents)}) do not match."
        )

    res = sp.expand(raw_expr)
    for v, n in zip(fugs, exponents, strict=False):
        res = res.coeff(v, n)
    return res


def highest_weights_from(
    expr,
    fugacities=None,
    algebra="A",
    slansky: bool | None = None,
):
    """Extract highest weights of all irreducible summands in a character.

    Decomposes the character polynomial `expr` into irreducible characters of
    `algebra` via `character_decomposition` and returns the distinct dominant
    highest-weight `HighestWeight` tuples appearing with non-zero multiplicity.

    Args:
        expr (sp.Expr | SeriesResult): Character polynomial expanded in
            `fugacities`.
        fugacities (Sequence[sp.Symbol | str] | str | None, optional): Fugacity
            variables of the character. If `None`, auto-detected from
            `expr`.
        algebra (str | RootSpace, optional): Target Lie algebra. Defaults to
            "A".
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `algebra` or `expr`, else defaults to
            `False`. Defaults to None.

    Returns:
        list[HighestWeight]: Dominant highest-weight tuples of all irreducible
        constituents in `character_decomposition(expr, ...)`.
    """
    return list(
        character_decomposition(
            expr, fugacities=fugacities, algebra=algebra, slansky=slansky
        ).keys()
    )


def _composite_weight_system(
    rs: RootSpace, highest_w: tuple[int, ...], slansky: bool = False
) -> list[tuple[tuple[int, ...], int]]:
    """Generates the full weight system for simple or composite RootSpaces.

    Args:
        rs (RootSpace): Simple or composite `RootSpace` instance.
        highest_w (tuple[int, ...]): Concatenated highest weight Dynkin labels.
        slansky (bool, optional): If True, evaluates weights in the Slansky
            convention. Defaults to False.

    Returns:
        list[tuple[tuple[int, ...], int]]: List of
            `(weight_tuple, multiplicity)` pairs across the representation.
    """
    if " + " not in rs.algebra:
        if rs.algebra == "U1":
            return [(tuple(highest_w), 1)]
        rep = Representation(rs, highest_w, slansky=slansky)
        return rep.generate_full_weight_system(slansky=slansky)

    comps = [s.strip() for s in rs.algebra.split("+") if s.strip()]
    ranks = [1 if c == "U1" else rank_of(c) for c in comps]
    comp_systems = []
    curr = 0
    for comp, r in zip(comps, ranks, strict=False):
        chunk = highest_w[curr : curr + r]
        if comp == "U1":
            comp_systems.append([(tuple(chunk), 1)])
        else:
            sub_rep = Representation(comp, chunk, slansky=slansky)
            comp_systems.append(
                sub_rep.generate_full_weight_system(slansky=slansky)
            )
        curr += r

    combined = []
    for combo in itertools.product(*comp_systems):
        full_w: list[int | sp.Rational] = []
        full_m = 1
        for w_part, m_part in combo:
            full_w.extend(
                int(x)
                if getattr(x, "is_Integer", isinstance(x, int))
                else sp.nsimplify(x, rational=True)
                for x in w_part
            )
            full_m *= int(m_part)
        combined.append((tuple(full_w), full_m))
    return combined


def character_decomposition(
    expr,
    fugacities=None,
    algebra="A",
    max_iter: int | None = None,
    slansky: bool | None = None,
):
    """Decompose polynomial into a sum of irreducible characters.

    Decomposes a polynomial `expr` into a sum of irreducible characters of the
    specified `algebra`. It iteratively identifies highest weights, extracts
    their coefficients, and subtracts the corresponding irreducible characters.
    Returns a `RepSum` mapping highest weights to their multiplicities.

    Args:
        expr (sp.Expr | SeriesResult): Character polynomial expanded in
            `fugacities`.
        fugacities (Sequence[sp.Symbol | str] | str | None, optional): Fugacity
            variables of the character. If `None`, auto-detected from
            `expr`.
        algebra (str | RootSpace, optional): Target Lie algebra. Defaults to
            "A".
        max_iter (int | None, optional): Maximum peeling iterations. When
            `None`, peels until the polynomial is exhausted or fails Weyl-orbit
            consistency. Defaults to `None`.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `algebra` or `expr`, else defaults to
            `False`. Defaults to None.

    Returns:
        RepSum: Mapping from highest weights to multiplicities.

    Raises:
        TypeError: If `max_iter` is not an integer or `None`.
        ValueError: If `max_iter < 0` or if `expr` cannot be decomposed into
            irreducible characters of `algebra`.
    """
    import numbers
    import re

    from mqtools.hilbert_series.result import SeriesResult
    from mqtools.liealgebras.tensor_products import RepSum

    if max_iter is not None:
        if isinstance(max_iter, bool) or not isinstance(
            max_iter, numbers.Integral
        ):
            raise TypeError(
                f"max_iter must be a non-negative integer or None, got "
                f"{max_iter!r}."
            )
        max_iter = int(max_iter)
        if max_iter < 0:
            raise ValueError(f"max_iter must be >= 0, got {max_iter}.")

    if isinstance(expr, (str, RootSpace)) and fugacities is not None:
        expr, fugacities = fugacities, expr

    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr
    free_names = (
        {s.name for s in raw_expr.free_symbols}
        if hasattr(raw_expr, "free_symbols")
        else set()
    )

    if isinstance(fugacities, RootSpace):
        if algebra == "A":
            algebra = fugacities
            fugacities = None
        else:
            fugacities, algebra = algebra, fugacities
    elif (
        isinstance(fugacities, str)
        and fugacities.strip() not in free_names
        and re.fullmatch(
            r"(?:[A-G]_?\d+|(?:SU|SL|SO|USP|SP|U)\s*(?:\(\s*\d+\s*\)|_?\d+)|U1)(?:\s*(?:\+|\\oplus)\s*(?:[A-G]_?\d+|(?:SU|SL|SO|USP|SP|U)\s*(?:\(\s*\d+\s*\)|_?\d+)|U1))*",
            fugacities.strip(),
            re.IGNORECASE,
        )
    ):
        if algebra == "A":
            algebra = fugacities.strip()
            fugacities = None
        else:
            fugacities, algebra = algebra, fugacities.strip()

    if isinstance(algebra, str) and algebra in (
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "G",
    ):
        # Infer rank from fugacities when only the family letter is given
        fugs_init = _coerce_character_fugacities(fugacities, 0, expr=raw_expr)
        algebra = f"{algebra}{len(fugs_init)}"
    use_slansky = _resolve_slansky_flag(slansky, algebra, expr)
    if isinstance(algebra, RootSpace):
        rs = (
            algebra
            if algebra.slansky == use_slansky
            else RootSpace(algebra.algebra, slansky=use_slansky)
        )
    else:
        rs = RootSpace(canonicalize_algebra(algebra), slansky=use_slansky)
    fugs = _coerce_character_fugacities(fugacities, rs.rank, expr=raw_expr)
    inv_cartan = rs.cartan_matrix_inv
    var_to_idx = {v: i for i, v in enumerate(fugs)}
    n_vars = len(fugs)

    def _build_poly_dict(expr_in: sp.Expr) -> dict[tuple[int, ...], Any] | None:
        """Extract weight-to-coefficient mapping from an expanded character.

        Args:
            expr_in (sp.Expr): Character polynomial in `fugs`.

        Returns:
            dict[tuple[int, ...], Any] | None: Weight dictionary, or `None` if
            `expr_in` contains unexpanded sums or compound powers in `fugs`.
        """
        p_dict: dict[tuple[int, ...], Any] = {}
        if expr_in == 0:
            return p_dict
        for term in sp.Add.make_args(expr_in):
            coeff, rest = term.as_coeff_Mul()
            c_val: Any = int(coeff) if coeff.is_Integer else coeff
            w = [0] * n_vars
            extra: list[sp.Expr] = []
            for f in sp.Mul.make_args(rest):
                if f == 1:
                    continue
                if f.is_Symbol and f in var_to_idx:
                    w[var_to_idx[f]] += 1
                elif isinstance(f, sp.Pow) and f.base in var_to_idx:
                    idx_v = var_to_idx[f.base]
                    if f.exp.is_Integer:
                        w[idx_v] += int(f.exp)
                    elif (
                        f.exp.is_Rational
                        and rs.cartan_matrix[idx_v, idx_v] == 0
                    ):
                        w[idx_v] += f.exp
                    else:
                        return None
                elif any(f.has(v) for v in var_to_idx):
                    return None
                else:
                    extra.append(f)
            if extra:
                c_val = c_val * sp.Mul(*extra)
            wt = tuple(w)
            p_dict[wt] = p_dict.get(wt, 0) + c_val
        return p_dict

    poly_dict = _build_poly_dict(raw_expr)
    if poly_dict is None:
        raw_expr, reps = sp.posify(raw_expr)
        raw_expr = sp.expand(raw_expr).subs(reps)
        poly_dict = _build_poly_dict(raw_expr)
        if poly_dict is None:
            poly_dict = {}
            if raw_expr != 0:
                terms = raw_expr.args if raw_expr.is_Add else [raw_expr]
                for term in terms:
                    powers = term.as_powers_dict()
                    w = tuple(
                        int(powers.get(v, 0))
                        if getattr(
                            powers.get(v, 0),
                            "is_Integer",
                            isinstance(powers.get(v, 0), int),
                        )
                        else sp.nsimplify(powers.get(v, 0), rational=True)
                        for v in fugs
                    )
                    c = term
                    for v, p in zip(fugs, w, strict=False):
                        if p != 0:
                            c = sp.cancel(c / (v**p))
                    poly_dict[w] = poly_dict.get(w, 0) + c

    cleaned_dict: dict[tuple[int, ...], Any] = {}
    for w, c in poly_dict.items():
        if isinstance(c, (int, float, sp.Integer, sp.Rational)):
            if c != 0:
                cleaned_dict[w] = int(c) if isinstance(c, sp.Integer) else c
        else:
            c_simp = sp.simplify(c)
            if c_simp != 0:
                cleaned_dict[w] = (
                    int(c_simp) if isinstance(c_simp, sp.Integer) else c_simp
                )
    poly_dict = cleaned_dict
    for w in poly_dict:
        for i in range(rs.rank):
            if rs.cartan_matrix[i, i] > 0 and not (
                isinstance(w[i], (int, sp.Integer))
                or getattr(w[i], "is_Integer", False)
            ):
                raise ValueError(
                    f"Cannot decompose character into '{rs.algebra}': "
                    f"non-integer semisimple weight {w}."
                )
    chars: dict[tuple[int, ...], Any] = {}

    iteration = 0
    while poly_dict and (max_iter is None or iteration < max_iter):
        dom_ws = [
            w
            for w in poly_dict
            if all(
                w[i] >= 0 for i in range(rs.rank) if rs.cartan_matrix[i, i] > 0
            )
        ]
        if not dom_ws:
            break

        # O(|dom_ws| * r^2) Highest Weight Search
        def get_level(
            weight: tuple[int | sp.Rational, ...],
        ) -> tuple[float, float, tuple[float, ...]]:
            """Computes the root-height level sorting key for a weight.

            Args:
                weight (tuple[int | sp.Rational, ...]): Candidate dominant
                    weight tuple in `rs.slansky` coordinates.

            Returns:
                tuple[float, float, tuple[float, ...]]: Tuple of root-height
                    level, L1 norm, and float weight tuple.
            """
            w_float = [float(x) for x in weight]
            return (
                float(sum(np.array(w_float) @ inv_cartan)),
                float(sum(abs(float(x)) for x in weight)),
                tuple(float(x) for x in weight),
            )

        highest_w = max(dom_ws, key=get_level)
        coef = poly_dict.get(highest_w, 0)

        if coef == 0:
            break

        weyl_valid = True
        for i in range(rs.rank):
            if rs.cartan_matrix[i, i] > 0 and highest_w[i] > 0:
                refl_w = tuple(
                    highest_w[j] - highest_w[i] * int(rs.cartan_matrix[i, j])
                    for j in range(rs.rank)
                )
                refl_c = poly_dict.get(refl_w, 0)
                if isinstance(
                    coef, (int, float, sp.Integer, sp.Rational)
                ) and isinstance(refl_c, (int, float, sp.Integer, sp.Rational)):
                    if refl_c != coef:
                        weyl_valid = False
                        break
                elif sp.simplify(refl_c - coef) != 0:
                    weyl_valid = False
                    break
        if not weyl_valid:
            break

        w_tuple = tuple(highest_w)
        c_val = chars.get(w_tuple, 0) + coef
        chars[w_tuple] = int(c_val) if isinstance(c_val, sp.Integer) else c_val

        # O(|Omega(highest_w)|) Hash-Table Weight Subtraction
        for weight, mult in _composite_weight_system(
            rs, highest_w, slansky=use_slansky
        ):
            new_c = poly_dict.get(weight, 0) - coef * mult
            if not isinstance(new_c, (int, float, sp.Integer, sp.Rational)):
                new_c = sp.simplify(new_c)
            if new_c == 0:
                poly_dict.pop(weight, None)
            else:
                poly_dict[weight] = new_c

        iteration += 1

    if poly_dict:
        if max_iter is not None and iteration >= max_iter:
            from mqtools.utils import _emit_user_warning

            _emit_user_warning(
                f"character_decomposition reached max_iter={max_iter} on "
                f"'{rs.algebra}' with {len(poly_dict)} undecomposed weight "
                "term(s) remaining; returning partial RepSum.",
                warn=True,
                stacklevel=2,
            )
            return RepSum(rs, chars)
        raise ValueError(
            f"Cannot decompose character into representations of "
            f"'{rs.algebra}': undecomposed weight remainder {poly_dict}."
        )

    return RepSum(rs, chars)


def find_fugacity_mapping(
    source_expr, source_fugacities, target_expr, target_fugacities
):
    """Determine variable transformation mapping source character to target.

    Determines the variable transformation from `source_fugacities` to
    `target_fugacities` that maps the character polynomial `source_expr` to
    `target_expr`. It extracts the exponent matrices for both polynomials and
    reconstructs the corresponding simple root bases to identify the
    permutation matrix.

    Args:
        source_expr: Source character polynomial in `source_fugacities`.
        source_fugacities: Sequence of source fugacity symbols.
        target_expr: Target character polynomial in `target_fugacities`.
        target_fugacities: Sequence of target fugacity symbols.

    Returns:
        dict or None: Mapping from each symbol in `source_fugacities` to a
        monomial in `target_fugacities`, or `None` if no isomorphism is
        found.
    """
    from mqtools.hilbert_series.result import SeriesResult

    s_raw = (
        source_expr.expr
        if isinstance(source_expr, SeriesResult)
        else source_expr
    )
    t_raw = (
        target_expr.expr
        if isinstance(target_expr, SeriesResult)
        else target_expr
    )
    source_expr = sp.expand(s_raw)
    target_expr = sp.expand(t_raw)
    source_fugacities = _coerce_character_fugacities(
        source_fugacities, 0, expr=source_expr
    )
    target_fugacities = _coerce_character_fugacities(
        target_fugacities, len(source_fugacities), expr=target_expr
    )

    if len(source_fugacities) == len(target_fugacities):
        id_map = {
            source_fugacities[i]: target_fugacities[i]
            for i in range(len(source_fugacities))
        }
        try:
            diff_id = sp.expand(source_expr.subs(id_map) - target_expr)
            if diff_id == 0 or sp.expand(sp.posify(diff_id)[0]) == 0:
                return id_map
        except (TypeError, ValueError, AttributeError, ZeroDivisionError):
            # Symbolic cancellation failure falls through to exponent solver
            diff_id = None

    def extract_exponents(
        expr: sp.Expr, fugacities: list[sp.Symbol]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extracts non-constant monomial exponent vectors and coefficients.

        Args:
            expr (sp.Expr): Expanded character polynomial.
            fugacities (list[sp.Symbol]): Ordered fugacity symbols.

        Returns:
            tuple[np.ndarray, np.ndarray]: Unique exponent matrix and
                corresponding coefficient array.
        """
        terms = expr.args if expr.is_Add else [expr]

        exps = []
        coeffs = []
        for term in terms:
            e = []
            is_const = True
            powers_dict = term.as_powers_dict()
            c_term = term
            for v in fugacities:
                p = powers_dict.get(v, 0)
                if p != 0:
                    is_const = False
                    c_term = c_term / (v**p)
                e.append(float(p))
            if not is_const:
                try:
                    c_val = float(sp.simplify(c_term))
                except (TypeError, ValueError):
                    c_val = 1.0
                exps.append(e)
                coeffs.append(c_val)

        # Merge duplicates
        unique_exps = []
        unique_coeffs = []
        for e, c_val in zip(exps, coeffs, strict=False):
            found = False
            for idx, ue in enumerate(unique_exps):
                if np.allclose(e, ue):
                    unique_coeffs[idx] += c_val
                    found = True
                    break
            if not found:
                unique_exps.append(e)
                unique_coeffs.append(c_val)
        return np.array(unique_exps), np.array(unique_coeffs)

    exps_src, coeffs_src = extract_exponents(source_expr, source_fugacities)
    exps_tgt, coeffs_tgt = extract_exponents(target_expr, target_fugacities)

    if len(exps_src) == 0 or len(exps_tgt) == 0:
        return None
    if len(exps_src) != len(exps_tgt):
        return None

    tgt_sorted = sorted(
        [
            (tuple(np.round(x, 6)), round(float(c), 5))
            for x, c in zip(exps_tgt, coeffs_tgt, strict=False)
        ]
    )

    n_src = len(source_fugacities)
    n_tgt = len(target_fugacities)

    def get_simple_roots(
        roots: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extracts indecomposable positive roots and positive root half-space.

        Args:
            roots (np.ndarray): Two-dimensional array of root exponent vectors.

        Returns:
            tuple[np.ndarray, np.ndarray]: Pair `(simple_roots, pos_roots)` of
                two-dimensional arrays.
        """
        rng = random.Random(42)
        while True:
            t = np.array([rng.uniform(-1, 1) for _ in range(roots.shape[1])])
            projs = roots.dot(t)
            if np.min(np.abs(projs)) >= 1e-5:
                break

        pos_roots = roots[projs > 0]

        # A root v is simple if it cannot be written as a sum of two
        # positive roots.
        # i.e., there is no u in pos_roots such that v - u is also in pos_roots.
        simple = []
        for v in pos_roots:
            is_simple = True
            for u in pos_roots:
                if not np.allclose(u, v):
                    diff = v - u
                    # check if diff is in pos_roots
                    for pr in pos_roots:
                        if np.allclose(diff, pr):
                            is_simple = False
                            break
                if not is_simple:
                    break
            if is_simple:
                simple.append(v)
        return np.array(simple), pos_roots

    def _valid_root_permutations(
        bx: np.ndarray,
        pos_x: np.ndarray,
        by: np.ndarray,
        pos_y: np.ndarray,
    ) -> list[tuple[int, ...]]:
        """Generate simple-root permutations preserving Dynkin root structure.

        Args:
            bx (np.ndarray): Source simple root basis `(r, n_src)`.
            pos_x (np.ndarray): Source positive roots `(m, n_src)`.
            by (np.ndarray): Target simple root basis `(r, n_tgt)`.
            pos_y (np.ndarray): Target positive roots `(m, n_tgt)`.

        Returns:
            list[tuple[int, ...]]: Valid permutations mapping `by` to `bx`.
        """
        r_dim = len(bx)
        if r_dim != len(by) or len(pos_x) != len(pos_y):
            return []
        if r_dim <= 1:
            return [tuple(range(r_dim))]
        try:
            sol_x, _, rank_x, _ = np.linalg.lstsq(bx.T, pos_x.T, rcond=None)
            sol_y, _, rank_y, _ = np.linalg.lstsq(by.T, pos_y.T, rcond=None)
            if rank_x < r_dim or rank_y < r_dim:
                return (
                    list(itertools.permutations(range(r_dim)))
                    if r_dim <= 7
                    else []
                )
            cx = np.rint(sol_x.T).astype(int)
            cy = np.rint(sol_y.T).astype(int)
            if (
                np.max(np.abs(sol_x.T - cx)) > 1e-3
                or np.max(np.abs(sol_y.T - cy)) > 1e-3
            ):
                return (
                    list(itertools.permutations(range(r_dim)))
                    if r_dim <= 7
                    else []
                )
        except np.linalg.LinAlgError:
            return (
                list(itertools.permutations(range(r_dim))) if r_dim <= 7 else []
            )

        def _analyze_root_coords(
            c_mat: np.ndarray,
        ) -> tuple[list[tuple], np.ndarray]:
            """Compute per-node signatures and directed bond matrix.

            Args:
                c_mat (np.ndarray): Integer root coordinate matrix `(m, r)`.

            Returns:
                tuple[list[tuple], np.ndarray]: Node signatures and `(r, r)`
                    bond multiplicity matrix.
            """
            heights = c_mat.sum(axis=1)
            b_mat = np.zeros((r_dim, r_dim), dtype=int)
            for row_k in range(c_mat.shape[0]):
                nz = np.flatnonzero(c_mat[row_k])
                if (
                    len(nz) == 2
                    and heights[row_k]
                    == c_mat[row_k, nz[0]] + c_mat[row_k, nz[1]]
                ):
                    u_i, v_i = int(nz[0]), int(nz[1])
                    cu, cv = int(c_mat[row_k, u_i]), int(c_mat[row_k, v_i])
                    if cu == 1 and cv > b_mat[u_i, v_i]:
                        b_mat[u_i, v_i] = cv
                    if cv == 1 and cu > b_mat[v_i, u_i]:
                        b_mat[v_i, u_i] = cu
            sigs = []
            for idx in range(r_dim):
                root_profile = tuple(
                    sorted(
                        (int(c_mat[row_k, idx]), int(heights[row_k]))
                        for row_k in range(c_mat.shape[0])
                        if c_mat[row_k, idx] != 0
                    )
                )
                out_bonds = tuple(sorted(int(x) for x in b_mat[idx] if x > 0))
                in_bonds = tuple(sorted(int(x) for x in b_mat[:, idx] if x > 0))
                sigs.append((root_profile, out_bonds, in_bonds))
            return sigs, b_mat

        sigs_x, bonds_x = _analyze_root_coords(cx)
        sigs_y, bonds_y = _analyze_root_coords(cy)
        if sorted(sigs_x) != sorted(sigs_y):
            return []

        cands_per_x = [
            [j for j in range(r_dim) if sigs_y[j] == sigs_x[i]]
            for i in range(r_dim)
        ]
        order_x = sorted(range(r_dim), key=lambda i: len(cands_per_x[i]))
        perm = [-1] * r_dim
        used = [False] * r_dim
        valid_perms: list[tuple[int, ...]] = []

        def _backtrack(depth_idx: int) -> None:
            """Recursively assign simple-root permutation indices.

            Args:
                depth_idx (int): Current index in `order_x`.
            """
            if depth_idx == r_dim:
                valid_perms.append(tuple(perm))
                return
            u_node = order_x[depth_idx]
            prev_nodes = order_x[:depth_idx]
            for v_node in cands_per_x[u_node]:
                if used[v_node]:
                    continue
                ok = True
                for u_prev in prev_nodes:
                    v_prev = perm[u_prev]
                    if (
                        bonds_x[u_node, u_prev] != bonds_y[v_node, v_prev]
                        or bonds_x[u_prev, u_node] != bonds_y[v_prev, v_node]
                    ):
                        ok = False
                        break
                if ok:
                    perm[u_node] = v_node
                    used[v_node] = True
                    _backtrack(depth_idx + 1)
                    used[v_node] = False
                    perm[u_node] = -1

        _backtrack(0)
        return valid_perms

    basis_x, pos_roots_x = get_simple_roots(exps_src)
    basis_y, pos_roots_y = get_simple_roots(exps_tgt)

    if len(basis_x) != len(basis_y):
        return None

    # If the number of simple roots is less than the number of variables,
    # it means there are U(1) factors (which have 0 roots) or redundant
    # fugacity combinations. We augment the basis to make the matrix square
    # and invertible, preferring unimodular standard unit vectors to avoid
    # spurious fractional exponents.
    final_m = None
    if len(basis_x) < n_src and n_src >= n_tgt:
        try:
            d_missing_x = n_src - len(basis_x)
            col_order = sorted(
                range(n_src),
                key=lambda c: (
                    0 if np.all(np.abs(basis_x[:, c]) < 1e-6) else 1,
                    -c,
                ),
            )
            best_aug_rows = None
            best_det = float("inf")
            for comb in itertools.combinations(col_order, d_missing_x):
                unit_rows = np.zeros((d_missing_x, n_src), dtype=float)
                for r_i, c_i in enumerate(sorted(comb)):
                    unit_rows[r_i, c_i] = 1.0
                cand_aug = np.vstack([basis_x, unit_rows])
                det_val = abs(float(np.linalg.det(cand_aug)))
                if det_val > 1e-5 and det_val < best_det - 1e-6:
                    best_det = det_val
                    best_aug_rows = unit_rows
                    if abs(det_val - 1.0) < 1e-6:
                        break

            if best_aug_rows is None:
                null_x = [
                    np.array(v.tolist(), dtype=float).flatten()
                    for v in sp.Matrix(basis_x).nullspace()
                ]
                if len(null_x) == d_missing_x:
                    best_aug_rows = np.array(null_x)

            null_y = [
                np.array(v.tolist(), dtype=float).flatten()
                for v in sp.Matrix(basis_y).nullspace()
            ]
            if (
                best_aug_rows is not None
                and len(null_y) + len(basis_y) == n_tgt
            ):
                basis_x_aug = np.vstack([basis_x, best_aug_rows])
                extra_zeros = (
                    [np.zeros(n_tgt, dtype=float) for _ in range(n_src - n_tgt)]
                    if n_src > n_tgt
                    else []
                )
                tail_y_list = null_y + extra_zeros
                null_y_arr = (
                    np.array(tail_y_list, dtype=float)
                    if tail_y_list
                    else np.empty((0, n_tgt), dtype=float)
                )
                cand_perms = _valid_root_permutations(
                    basis_x, pos_roots_x, basis_y, pos_roots_y
                )
                for p_idx in cand_perms:
                    basis_y_perm = basis_y[list(p_idx)]
                    basis_y_aug = (
                        np.vstack([basis_y_perm, null_y_arr])
                        if len(null_y_arr) > 0
                        else basis_y_perm
                    )
                    try:
                        mat = np.linalg.solve(basis_x_aug, basis_y_aug)
                        mapped = exps_src.dot(mat)
                        mapped_sorted = sorted(
                            [
                                (tuple(np.round(x, 6)), round(float(c), 5))
                                for x, c in zip(
                                    mapped, coeffs_src, strict=False
                                )
                            ]
                        )
                        if mapped_sorted == tgt_sorted:
                            final_m = mat
                            break
                    except np.linalg.LinAlgError:
                        continue
            else:
                return None
        except (ValueError, TypeError, AttributeError, IndexError):
            return None
    elif len(basis_x) >= n_src and n_src == n_tgt:
        # Select n_src linearly independent rows from basis_x
        bx_sub = None
        if len(basis_x) == n_src:
            bx_sub = basis_x
        else:
            for comb in itertools.combinations(range(len(basis_x)), n_src):
                cand_bx = basis_x[list(comb)]
                if abs(np.linalg.det(cand_bx)) > 1e-5:
                    bx_sub = cand_bx
                    break
        if bx_sub is None:
            return None
        cand_perms = (
            _valid_root_permutations(bx_sub, pos_roots_x, basis_y, pos_roots_y)
            if len(basis_y) == n_src
            else list(itertools.permutations(range(len(basis_y)), n_src))
        )
        for p_idx in cand_perms:
            basis_y_perm = basis_y[list(p_idx)]
            try:
                mat = np.linalg.solve(bx_sub, basis_y_perm)
                mapped = exps_src.dot(mat)
                mapped_sorted = sorted(
                    [
                        (tuple(np.round(x, 6)), round(float(c), 5))
                        for x, c in zip(mapped, coeffs_src, strict=False)
                    ]
                )
                if mapped_sorted == tgt_sorted:
                    final_m = mat
                    break
            except np.linalg.LinAlgError:
                continue
    else:
        return None

    if final_m is None:
        return None

    # Construct rules: source_fugacities[i] ->
    # prod target_fugacities[j] ** M[i, j]
    rules = {}
    for i in range(len(source_fugacities)):
        val = 1
        for j in range(len(target_fugacities)):
            power = final_m[i, j]
            if abs(power - round(power)) < 1e-6:
                power = round(power)
            else:
                power = sp.Rational(str(np.round(power, 6))).limit_denominator(
                    100
                )
            val *= target_fugacities[j] ** power
        rules[source_fugacities[i]] = val
    return rules


def _compute_inverse_monomial_map(
    mapping: dict,
    source_syms: list[sp.Symbol],
    target_syms: list[sp.Symbol],
) -> dict:
    """Computes the inverse monomial mapping from target to source.

    Args:
        mapping (dict): Forward monomial substitution map from source to
            target symbols.
        source_syms (list[sp.Symbol]): Ordered source fugacity symbols.
        target_syms (list[sp.Symbol]): Ordered target fugacity symbols.

    Returns:
        dict: Inverse monomial substitution map from target to source symbols,
            or an empty dictionary if singular.
    """
    if not mapping or not source_syms or not target_syms:
        return {}
    eff_source = list(source_syms)
    if len(eff_source) != len(target_syms):
        active_src = [s for s in eff_source if mapping.get(s) != 1]
        if len(active_src) == len(target_syms):
            eff_source = active_src
        else:
            return {}
    try:
        n = len(eff_source)
        mat = sp.zeros(n, n)
        for i, src_v in enumerate(eff_source):
            expr_v = mapping.get(src_v)
            if expr_v is None:
                return {}
            p_dict = expr_v.as_powers_dict()
            for j, tgt_v in enumerate(target_syms):
                mat[i, j] = p_dict.get(tgt_v, 0)
        if mat.det() == 0:
            return {}
        mat_inv = mat.inv()
        inv_map = {}
        for j, tgt_v in enumerate(target_syms):
            val = sp.Integer(1)
            for i, src_v in enumerate(eff_source):
                val *= src_v ** mat_inv[j, i]
            inv_map[tgt_v] = val
        return inv_map
    except (ValueError, TypeError, ArithmeticError, AttributeError):
        return {}


class AlgebraMatch(dict):
    """Dictionary subclass representing a global symmetry identification match.

    Preserves all legacy dictionary keys (`"config"`, `"mapping"`,
    `"depth"`) while exposing standardized keys and attributes
    (`"algebra"`, `"forward_map"`, `"inverse_map"`,
    `"target_fugacities"`), notebook displays, and a `.rewrite(series)`
    helper.
    """

    def __init__(
        self,
        data: dict,
        source_fugacities: list | None = None,
        target_fugacities: list | None = None,
        series: object = None,
    ) -> None:
        """Initializes an `AlgebraMatch` from a match dictionary.

        Args:
            data (dict): Raw identification dictionary containing
                `"config"`, `"mapping"`, and `"depth"`.
            source_fugacities (list | None, optional): Ordered source fugacity
                symbols. Defaults to `None`.
            target_fugacities (list | None, optional): Ordered target fugacity
                symbols. Defaults to `None`.
            series (object, optional): Originating `SeriesResult` or expression
                to bind for zero-argument `.rewrite()`, `.decompose()`, and
                `.to_hwg()` calls. Defaults to `None`.
        """
        super().__init__(data)
        self._series = series
        self["algebra"] = self.get("parent") or self.get("config", "")
        self["manifest_algebra"] = (
            self.get("manifest_algebra")
            or self.get("config")
            or self["algebra"]
        )
        self["subalgebra"] = self.get("subalgebra") or self["manifest_algebra"]
        self["forward_map"] = self.get("mapping", {})
        if target_fugacities is not None and "target_fugacities" not in self:
            self["target_fugacities"] = list(target_fugacities)
        if source_fugacities is not None and "source_fugacities" not in self:
            self["source_fugacities"] = list(source_fugacities)
        if "inverse_map" not in self:
            self["inverse_map"] = _compute_inverse_monomial_map(
                self.get("mapping", {}),
                self.get("source_fugacities", []),
                self.get("target_fugacities", []),
            )

    @property
    def algebra(self) -> str:
        """Return the identified parent Lie algebra string.

        Returns:
            str: Canonical Lie algebra string.
        """
        return self.get("algebra", self.get("config", ""))

    @property
    def manifest_algebra(self) -> str:
        """Returns the manifest subalgebra refined by active fugacities.

        Returns:
            str: Canonical manifest Lie algebra string of rank equal to the
            number of active fugacities.
        """
        return self.get("manifest_algebra", self.get("config", self.algebra))

    @property
    def subalgebra(self) -> str:
        """Returns the branched subalgebra string in Depth 3/4 identifications.

        Returns:
            str: Canonical subalgebra string.
        """
        return self.get("subalgebra", self.manifest_algebra)

    @property
    def config(self) -> str:
        """Returns the matched configuration string.

        Returns:
            str: Canonical Lie algebra configuration string.
        """
        return self.get("config", "")

    @property
    def mapping(self) -> dict:
        """Returns the fugacity substitution mapping.

        Returns:
            dict: Forward monomial mapping dictionary.
        """
        return self.get("mapping", {})

    @property
    def forward_map(self) -> dict:
        """Returns the forward fugacity mapping.

        Returns:
            dict: Forward monomial mapping dictionary.
        """
        return self.get("forward_map", {})

    @property
    def inverse_map(self) -> dict:
        """Returns the inverse fugacity mapping.

        Returns:
            dict: Inverse monomial mapping dictionary.
        """
        return self.get("inverse_map", {})

    @property
    def source_fugacities(self) -> list:
        """Returns the source fugacity symbols.

        Returns:
            list: Ordered source fugacity symbols.
        """
        return self.get("source_fugacities", [])

    @property
    def target_fugacities(self) -> list:
        """Returns the target fugacity symbols.

        Returns:
            list: Ordered target fugacity symbols.
        """
        return self.get("target_fugacities", [])

    @property
    def depth(self) -> int:
        """Returns the identification depth (1 to 4).

        Returns:
            int: Search depth tier at which the match was found.
        """
        return int(self.get("depth", 1))

    @property
    def candidates(self) -> list:
        """Returns candidate algebra decompositions for Z_2-graded matches.

        Returns:
            list: Ranked candidate dictionaries containing `"algebra"` and
            `"manifest_algebra"`.
        """
        return self.get("candidates", [])

    @property
    def specialization_map(self) -> dict:
        """Returns the target-to-source specialization map when present.

        Returns:
            dict: Specialization mapping from target torus fugacities to
            source monomials (equals `inverse_map` on invertible matches).
        """
        return self.get("specialization_map", self.inverse_map)

    def _require_invertible_torus_map(self) -> None:
        """Validate that `self` carries an invertible continuous torus lift.

        Raises:
            ValueError: If `self` is a Z_2-graded orthosymplectic match or a
                partially unrefined Depth-4 match without an invertible
                source-to-target torus fugacity map.
        """
        if self.get("orthosymplectic", False):
            raise ValueError(
                f"Cannot rewrite or decompose a Z_2-graded orthosymplectic "
                f"series into full '{self.manifest_algebra}' torus "
                f"characters/HWGs: only a discrete Z_2 parity fugacity "
                f"(w^2 = 1) is present rather than continuous torus "
                f"fugacities (see match.inverse_map)."
            )
        if self.get("non_invertible_specialization", False) or (
            self.get("unrefinement", False) and not self.forward_map
        ):
            n_src = len(self.get("source_fugacities", []))
            r_man = rank_of(self.manifest_algebra)
            raise ValueError(
                f"Cannot uniquely lift partially unrefined Depth-4 series "
                f"({n_src} active fugacities) into full "
                f"'{self.manifest_algebra}' characters/HWGs (rank {r_man}): "
                f"the specialization map match.inverse_map is non-invertible."
            )

    def rewrite(
        self, series: object = None, *, slansky: bool = False
    ) -> object:
        """Rewrites `series` in terms of the identified root-space basis.

        Args:
            series (object, optional): Symbolic expression or `SeriesResult` to
                rewrite in the target fugacity basis. Defaults to the bound
                series when obtained from `SeriesResult.identify_algebra`.
            slansky (bool, optional): If `True`, permutes target
                fundamental-weight fugacities from Bourbaki into Slansky Dynkin
                node order for `self.manifest_algebra`. Defaults to `False`.

        Returns:
            object: Rewritten `SeriesResult` or symbolic expression.

        Raises:
            ValueError: If `series` is `None` and no series is bound to `self`,
                or if `self` is a non-invertible partial specialization or
                orthosymplectic Z_2 match.
        """
        from mqtools.hilbert_series.result import SeriesResult
        from mqtools.hilbert_series.utils.utils import rewrite_in_fugacities
        from mqtools.liealgebras.properties import get_slansky_permutation

        self._require_invertible_torus_map()
        tgt = self._series if series is None else series
        if tgt is None:
            raise ValueError(
                "Please pass 'series' to AlgebraMatch.rewrite(series)."
            )
        rew = rewrite_in_fugacities(tgt, self)
        if not slansky:
            return rew
        t_fugs = list(self.target_fugacities)
        perm = get_slansky_permutation(self.manifest_algebra)
        if len(t_fugs) != len(perm):
            return rew
        perm_sub = {t_fugs[perm[i]]: t_fugs[i] for i in range(len(perm))}
        if isinstance(rew, SeriesResult):
            return rew._clone(rew.expr.xreplace(perm_sub), slansky=True)
        if isinstance(rew, list):
            return [
                e.xreplace(perm_sub) if hasattr(e, "xreplace") else e
                for e in rew
            ]
        return rew.xreplace(perm_sub) if hasattr(rew, "xreplace") else rew

    rewrite_series = rewrite
    rewrite_in_fugacities = rewrite

    def decompose(self, series: object = None, **kwargs: object) -> object:
        """Rewrites `series` in the identified basis and decomposes characters.

        Args:
            series (object, optional): Symbolic expression or `SeriesResult` to
                rewrite and decompose into irreducible representations of
                `self.manifest_algebra`. Defaults to the bound series.
            **kwargs (object): Optional keyword arguments forwarded to
                `SeriesResult.decompose` (or `character_decomposition`).

        Returns:
            object: Decomposed `SeriesResult`, `RepSum`, or list of
            representation sums.
        """
        use_sl = bool(kwargs.get("slansky", False))
        rewritten = self.rewrite(series, slansky=use_sl)
        if hasattr(rewritten, "decompose"):
            return rewritten.decompose(self.manifest_algebra, **kwargs)
        return character_decomposition(
            rewritten,
            fugacities=list(self.target_fugacities),
            algebra=self.manifest_algebra,
            slansky=use_sl,
            max_iter=kwargs.get("max_iter"),  # type-checked inside
        )

    character_decomposition = decompose
    decompose_characters = decompose

    def to_hwg(self, series: object = None, **kwargs: object) -> object:
        """Rewrite `series` in the identified basis and compute its HWG.

        Args:
            series (object, optional): Symbolic expression or `SeriesResult` to
                convert into a Highest Weight Generating function under
                `self.manifest_algebra`. Defaults to the bound series.
            **kwargs (object): Optional keyword arguments forwarded to
                `SeriesResult.to_hwg`.

        Returns:
            object: Highest Weight Generating `SeriesResult`.
        """
        use_sl = bool(kwargs.get("slansky", False))
        rewritten = self.rewrite(series, slansky=use_sl)
        return rewritten.to_hwg(self.manifest_algebra, **kwargs)

    def _repr_latex_(self) -> str:
        """Returns LaTeX summary of the algebra identification.

        Returns:
            str: Inline LaTeX representation string.
        """
        disp_map = self.mapping if self.mapping else self.inverse_map
        map_items = ", ".join(
            f"{sp.latex(k)} \\mapsto {sp.latex(v)}" for k, v in disp_map.items()
        )
        map_lbl = (
            r"\text{specialization}: "
            if not self.mapping and self.inverse_map
            else ""
        )
        man_str = (
            rf",\; \mathfrak{{h}}_{{\text{{manifest}}}} = "
            rf"\text{{{self.manifest_algebra}}}"
            if self.manifest_algebra != self.algebra
            else ""
        )
        branch = (
            rf",\; \text{{branching}}: {self['branching']}"
            if "branching" in self
            else ""
        )
        return (
            rf"$\text{{AlgebraMatch}}(\mathfrak{{g}} = \text{{{self.algebra}}}"
            rf"{man_str}{branch},\; \text{{depth}} = {self.depth},\; "
            rf"{map_lbl}\{{ {map_items} \}})$"
        )

    def _repr_html_(self) -> str:
        """Returns HTML table summary for Jupyter notebooks.

        Returns:
            str: HTML representation string.
        """
        disp_map = self.mapping if self.mapping else self.inverse_map
        map_rows = "".join(
            f"<tr><td>${sp.latex(k)}$</td><td>$\\mapsto$</td>"
            f"<td>${sp.latex(v)}$</td></tr>"
            for k, v in disp_map.items()
        )
        extra = ""
        if self.manifest_algebra != self.algebra:
            extra += f" | Manifest: <code>{self.manifest_algebra}</code>"
        if "branching" in self:
            extra += f" | Branching: <code>{self['branching']}</code>"
        elif "parent" in self:
            extra += f" | Parent: <code>{self['parent']}</code>"
        if not self.mapping and self.inverse_map:
            extra += " | Specialization"
        return (
            "<div>"
            f"<strong>AlgebraMatch: {self.algebra}</strong> "
            f"(depth = {self.depth}{extra})"
            f"<table><tbody>{map_rows}</tbody></table>"
            "</div>"
        )

    def save(
        self,
        path: object,
        format: str | None = None,
        **kwargs: object,
    ) -> object:
        """Save this `AlgebraMatch` to disk in `.mqdb`, `.json`, or `.pkl`.

        Args:
            path (str | Path): Destination filesystem path.
            format (str | None, optional): Explicit format override (`"mqdb"`,
                `"json"`, or `"pickle"`). Defaults to `None`.
            **kwargs (object): Additional keyword arguments forwarded to
                `mqtools.io.save`.

        Returns:
            Path: Resolved output filesystem path.
        """
        from mqtools.io import save as _save_mqtools

        return _save_mqtools(self, path, format=format, **kwargs)


def _cartan_constant_term(
    poly_expr: sp.Expr, fugacities: list[sp.Symbol] | None = None
) -> int:
    """Extracts the scalar zero-weight Cartan constant term of a character.

    Args:
        poly_expr (sp.Expr): Laurent polynomial in fugacity variables.
        fugacities (list[sp.Symbol] | None, optional): Fugacity symbols to
            treat as weight variables. If `None`, uses all non-`t` symbols.

    Returns:
        int: Integer zero-weight multiplicity, or `0` if non-numeric.
    """
    exp_p = sp.expand(sp.sympify(poly_expr))
    if exp_p == 0:
        return 0
    fugs_set = (
        set(fugacities)
        if fugacities is not None
        else {s for s in getattr(exp_p, "free_symbols", set()) if s.name != "t"}
    )
    terms = exp_p.args if exp_p.is_Add else [exp_p]
    c0_val = sum(
        (t_item for t_item in terms if not (t_item.free_symbols & fugs_set)),
        sp.Integer(0),
    )
    try:
        return int(round(float(c0_val)))
    except (TypeError, ValueError):
        return 0


def _orthogonalize_u1_mapping(
    series_expr: sp.Expr,
    g_var: sp.Symbol,
    adj_deg: int | float | sp.Rational,
    algebra: str,
    raw_map: dict,
    target_syms: list[sp.Symbol],
) -> dict:
    """Orthogonalizes `u(1)` fugacity mappings using higher-order series terms.

    When `algebra` is a composite direct sum `g_ss + u(1)^m`, any `u(1)`
    fugacity `y_u` absent from the spin-1 adjoint character is shifted by
    `y_u -> y_u * prod_j y_j**(-s_j)` so that higher-order representations
    charged under `y_u` have zero average Cartan weight under the semisimple
    fundamental-weight fugacities `y_j`.

    Args:
        series_expr (sp.Expr): Full graded Hilbert series or PL in `g_var`.
        g_var (sp.Symbol): Grading variable `t`.
        adj_deg (int | float | sp.Rational): Spin-1 degree in `g_var`.
        algebra (str): Canonical composite Lie algebra identifier.
        raw_map (dict): Forward fugacity substitution dictionary.
        target_syms (list[sp.Symbol]): Ordered target fundamental-weight and
            `u(1)` fugacities.

    Returns:
        dict: Updated forward fugacity substitution dictionary.
    """
    if (
        series_expr is None
        or not hasattr(series_expr, "free_symbols")
        or g_var not in series_expr.free_symbols
    ):
        return raw_map
    canon_alg = canonicalize_algebra(algebra)
    comps = [c.strip() for c in canon_alg.split("+") if c.strip()]
    if "U1" not in comps or all(c == "U1" for c in comps):
        return raw_map

    ss_vars: list[sp.Symbol] = []
    u1_vars: list[sp.Symbol] = []
    ss_factor_slices: list[list[int]] = []
    idx = 0
    for comp in comps:
        r_c = 1 if comp == "U1" else rank_of(comp)
        if idx + r_c <= len(target_syms):
            if comp == "U1":
                u1_vars.extend(target_syms[idx : idx + r_c])
            else:
                start_ss = len(ss_vars)
                ss_vars.extend(target_syms[idx : idx + r_c])
                ss_factor_slices.append(list(range(start_ss, start_ss + r_c)))
        idx += r_c
    if not ss_vars or not u1_vars:
        return raw_map

    import math

    from mqtools.hilbert_series.result import _extract_ascending_terms

    asc = _extract_ascending_terms(series_expr, g_var)
    if not asc:
        asc = _extract_ascending_terms(sp.expand(series_expr), g_var)
    if not asc:
        return raw_map

    free_by_name = {s.name: s for s in series_expr.free_symbols}
    updated_map = dict(raw_map)
    adj_deg_rat = sp.nsimplify(adj_deg, rational=True)
    all_tgt_set = set(ss_vars) | set(u1_vars)

    def _extract_sectors(
        coeff_expr: sp.Expr,
        cur_map: dict,
        u_idx: int,
    ) -> dict[tuple[sp.Rational, ...], list[tuple[float, list[float]]]]:
        """Extract `u(1)` charge sectors from `coeff_expr` via exponent lookup.

        Args:
            coeff_expr (sp.Expr): Coefficient polynomial at a single t-degree.
            cur_map (dict): Current forward fugacity substitution map.
            u_idx (int): Active `u(1)` variable index in `u1_vars`.

        Returns:
            dict[tuple[sp.Rational, ...], list[tuple[float, list[float]]]]:
                Mapping from `u(1)` charge tuple to `(coeff, ss_exps)` pairs.
        """
        src_powers: dict[sp.Basic, dict[sp.Basic, sp.Expr]] = {}
        for k_src, v_expr in cur_map.items():
            k_sym = (
                free_by_name.get(k_src.name, k_src)
                if isinstance(k_src, sp.Symbol)
                else k_src
            )
            src_powers[k_sym] = sp.sympify(v_expr).as_powers_dict()

        raw_buckets: dict[
            tuple[tuple[sp.Rational, ...], tuple[float, ...]], float
        ] = {}
        for term in sp.Add.make_args(coeff_expr):
            coeff_s, rest = term.as_coeff_Mul()
            try:
                c_val = float(coeff_s)
            except (TypeError, ValueError):
                c_val = 1.0
            tgt_exps: dict[sp.Basic, sp.Expr] = {}
            for fac in sp.Mul.make_args(rest):
                if fac == 1:
                    continue
                if fac.is_Symbol and fac in src_powers:
                    for tv, te in src_powers[fac].items():
                        tgt_exps[tv] = tgt_exps.get(tv, 0) + te
                elif isinstance(fac, sp.Pow) and fac.base in src_powers:
                    f_exp = fac.exp
                    for tv, te in src_powers[fac.base].items():
                        tgt_exps[tv] = tgt_exps.get(tv, 0) + f_exp * te
                elif fac.is_Symbol and fac in all_tgt_set:
                    tgt_exps[fac] = tgt_exps.get(fac, 0) + 1
                elif isinstance(fac, sp.Pow) and fac.base in all_tgt_set:
                    tgt_exps[fac.base] = tgt_exps.get(fac.base, 0) + fac.exp

            q_tuple = tuple(
                sp.nsimplify(tgt_exps.get(yv, 0), rational=True)
                for yv in u1_vars
            )
            if q_tuple[u_idx] == 0:
                continue
            ss_exps = tuple(
                round(float(tgt_exps.get(yv, 0)), 6) for yv in ss_vars
            )
            key = (q_tuple, ss_exps)
            raw_buckets[key] = raw_buckets.get(key, 0.0) + c_val

        sectors: dict[
            tuple[sp.Rational, ...], list[tuple[float, list[float]]]
        ] = {}
        for (q_tuple, ss_exps), tot_c in raw_buckets.items():
            if abs(tot_c) > 1e-9:
                sectors.setdefault(q_tuple, []).append((tot_c, list(ss_exps)))
        return sectors

    for u_idx, y_u in enumerate(u1_vars):
        factor_shifts: dict[int, sp.Expr] = {}
        for deg_val, coeff_expr in asc:
            if deg_val <= 0 or deg_val == adj_deg_rat:
                continue
            sectors = _extract_sectors(coeff_expr, updated_map, u_idx)
            if not sectors:
                continue

            sorted_q_tuples = sorted(
                sectors.keys(),
                key=lambda qt: (
                    sum(1 for i, qv in enumerate(qt) if i != u_idx and qv != 0),
                    0 if qt[u_idx] > 0 else 1,
                    abs(float(qt[u_idx])),
                ),
            )
            for qt in sorted_q_tuples:
                q_val = qt[u_idx]
                sector_terms = sectors[qt]
                total_w = sum(c_val for c_val, _ in sector_terms)
                if abs(total_w) < 1e-9:
                    continue

                for f_idx, j_slice in enumerate(ss_factor_slices):
                    if f_idx in factor_shifts:
                        continue
                    if not any(
                        abs(exps[j]) > 1e-9
                        for _, exps in sector_terms
                        for j in j_slice
                    ):
                        continue
                    f_shift = sp.Integer(1)
                    valid_f = True
                    for j in j_slice:
                        w_exp = sum(
                            c_val * exps[j] for c_val, exps in sector_terms
                        )
                        s_rat = sp.Rational(
                            str(round(w_exp / (float(q_val) * total_w), 6))
                        ).limit_denominator(12)
                        if (
                            abs(float(s_rat) - w_exp / (float(q_val) * total_w))
                            > 1e-4
                        ):
                            valid_f = False
                            break
                        if s_rat != 0:
                            f_shift *= ss_vars[j] ** (-s_rat)
                    if valid_f:
                        factor_shifts[f_idx] = f_shift

                if len(factor_shifts) == len(ss_factor_slices):
                    break
            if len(factor_shifts) == len(ss_factor_slices):
                break

        shift_factor = (
            sp.Mul(*factor_shifts.values()) if factor_shifts else sp.Integer(1)
        )
        if shift_factor != 1:
            for k_src, v_expr in list(updated_map.items()):
                if hasattr(v_expr, "subs") and y_u in v_expr.free_symbols:
                    new_v = v_expr.subs(y_u, y_u * shift_factor)
                    pos_v, reps_v = sp.posify(new_v)
                    updated_map[k_src] = sp.powsimp(pos_v).subs(reps_v)

    for u_idx, y_u in enumerate(u1_vars):
        rat_exps: list[sp.Rational] = []
        for deg_val, coeff_expr in asc:
            if deg_val <= 0 or deg_val == adj_deg_rat:
                continue
            sectors = _extract_sectors(coeff_expr, updated_map, u_idx)
            for qt in sectors:
                qv = qt[u_idx]
                if qv != 0 and isinstance(qv, (int, sp.Integer, sp.Rational)):
                    rat_exps.append(sp.Rational(qv))
        if rat_exps:
            lcm_q = math.lcm(*(int(r.q) for r in rat_exps))
            if lcm_q > 1:
                gcd_p = math.gcd(
                    *(abs(int(r.p) * (lcm_q // int(r.q))) for r in rat_exps)
                )
                scale_pow = sp.Rational(lcm_q, gcd_p)
                if scale_pow != 1:
                    for k_src, v_expr in list(updated_map.items()):
                        if (
                            hasattr(v_expr, "subs")
                            and y_u in v_expr.free_symbols
                        ):
                            new_v = v_expr.subs(y_u, y_u**scale_pow)
                            pos_v, reps_v = sp.posify(new_v)
                            updated_map[k_src] = sp.powsimp(pos_v).subs(reps_v)

    return updated_map


def _identify_simple_cartan(cm: np.ndarray) -> str:
    """Identify a connected simple Lie algebra from its Cartan matrix.

    Args:
        cm (np.ndarray): Square integer Cartan matrix of a connected simple
            root system.

    Returns:
        str: Canonical simple Lie algebra identifier (`A_r`..`G_2`).
    """
    r = int(cm.shape[0])
    if r == 0:
        return ""
    if r == 1:
        return "A1"
    if np.any(cm == -3):
        return "G2"
    if np.any(cm == -2):
        if r == 2:
            return "B2"
        if r == 4:
            deg1 = [i for i in range(r) if np.sum(cm[i] < 0) == 1]
            if all(
                not np.any(cm[i] == -2) and not np.any(cm[:, i] == -2)
                for i in deg1
            ):
                return "F4"
        for i in range(r):
            for j in range(r):
                if cm[i, j] == -2:
                    return f"B{r}" if np.sum(cm[j] < 0) == 1 else f"C{r}"
    max_deg = max(int(np.sum(cm[i] < 0)) for i in range(r))
    if max_deg <= 2:
        return f"A{r}"
    det = int(round(float(np.linalg.det(cm))))
    if det == 4:
        return f"D{r}"
    if r in (6, 7, 8) and det == 9 - r:
        return f"E{r}"
    return f"A{r}"


def _get_simple_z2_gradings(
    alg: str,
) -> list[tuple[int, int, str, tuple[int, ...] | None, str]]:
    """Enumerate Z_2 involutions of a simple Lie algebra `alg`.

    Computes all inner Z_2 gradings obtained by marking at most one simple root
    of `alg` (which exhausts all inner involutions up to Weyl conjugacy) along
    with the outer Z_2 involutions of `A_r` (`r >= 2`), `D_r` (`r >= 4`), and
    `E_6`.

    Args:
        alg (str): Simple or abelian Lie algebra identifier.

    Returns:
        list[tuple[int, int, str, tuple[int, ...] | None, str]]: Tuples
        `(d_plus, d_minus, manifest_algebra, z2_grading_tuple, kind)` where
        `d_plus = dim(g_+)`, `d_minus = dim(g_-)`, `manifest_algebra` is the
        canonical Z_2-even subalgebra `g_+`, `z2_grading_tuple` is the binary
        simple-root grading vector (or `None` for outer involutions), and
        `kind` is `"trivial"`, `"inner"`, or `"outer"`.
    """
    import networkx as nx

    alg = canonicalize_algebra(alg)
    if alg in _SIMPLE_Z2_GRADINGS_CACHE:
        return _SIMPLE_Z2_GRADINGS_CACHE[alg]
    if alg == "U1":
        res_u1: list[tuple[int, int, str, tuple[int, ...] | None, str]] = [
            (1, 0, "U1", (0,), "trivial")
        ]
        _SIMPLE_Z2_GRADINGS_CACHE[alg] = res_u1
        return res_u1

    rs = RootSpace(alg)
    r = rs.rank
    pos_alpha = rs.get_positive_roots_simple()
    sym_cm = rs.cartan_matrix @ np.diag(rs.D_int)
    d = dim_of(alg)
    results: list[tuple[int, int, str, tuple[int, ...] | None, str]] = [
        (d, 0, alg, (0,) * r, "trivial")
    ]
    seen = {(d, 0, alg)}

    for idx in range(r):
        even_pos = [rt for rt in pos_alpha if int(rt[idx]) % 2 == 0]
        n_odd = len(pos_alpha) - len(even_pos)
        d_minus = 2 * n_odd
        d_plus = d - d_minus
        even_set = set(even_pos)
        simple_even = [
            np.array(rt, dtype=int)
            for rt in even_pos
            if not any(
                tuple(rt[k] - r1[k] for k in range(r)) in even_set
                for r1 in even_pos
            )
        ]
        m = len(simple_even)
        n_u1 = r - m
        if m == 0:
            sub_str = " + ".join(["U1"] * n_u1)
        else:
            sub_cm = np.zeros((m, m), dtype=int)
            for a in range(m):
                for b in range(m):
                    num = 2 * int(simple_even[a] @ sym_cm @ simple_even[b])
                    den = int(simple_even[b] @ sym_cm @ simple_even[b])
                    sub_cm[a, b] = num // den
            graph = nx.Graph()
            graph.add_nodes_from(range(m))
            for a in range(m):
                for b in range(a + 1, m):
                    if sub_cm[a, b] != 0:
                        graph.add_edge(a, b)
            factors = sorted(
                canonicalize_algebra(
                    _identify_simple_cartan(
                        sub_cm[np.ix_(sorted(comp), sorted(comp))]
                    )
                )
                for comp in nx.connected_components(graph)
            )
            factors.extend(["U1"] * n_u1)
            sub_str = " + ".join(factors)
        key = (d_plus, d_minus, sub_str)
        if key not in seen:
            seen.add(key)
            s_vec = tuple(1 if k == idx else 0 for k in range(r))
            results.append((d_plus, d_minus, sub_str, s_vec, "inner"))

    fam = alg[0]
    if fam == "A" and r >= 2:
        if r % 2 == 0:
            k = r // 2
            sub_alg = "A1" if k == 1 else ("B2" if k == 2 else f"B{k}")
            dp = k * (2 * k + 1)
            dm = d - dp
        else:
            k = (r + 1) // 2
            sub_alg = "A1 + A1" if k == 2 else ("A3" if k == 3 else f"D{k}")
            dp = k * (2 * k - 1)
            dm = d - dp
        sub_str = " + ".join(sorted(canonicalize_algebra(sub_alg).split(" + ")))
        if (dp, dm, sub_str) not in seen:
            seen.add((dp, dm, sub_str))
            results.append((dp, dm, sub_str, None, "outer"))
        if r % 2 == 1 and r >= 3:
            k = (r + 1) // 2
            sub_alg = "B2" if k == 2 else f"C{k}"
            dp = k * (2 * k + 1)
            dm = d - dp
            sub_str = canonicalize_algebra(sub_alg)
            if (dp, dm, sub_str) not in seen:
                seen.add((dp, dm, sub_str))
                results.append((dp, dm, sub_str, None, "outer"))
    elif fam == "D" and r >= 4:
        for q in range((r - 1) // 2 + 1):
            p = r - 1 - q
            facs = []
            for val in (p, q):
                if val == 1:
                    facs.append("A1")
                elif val == 2:
                    facs.append("B2")
                elif val >= 3:
                    facs.append(f"B{val}")
            sub_str = " + ".join(sorted(facs))
            dp = p * (2 * p + 1) + q * (2 * q + 1)
            dm = (2 * p + 1) * (2 * q + 1)
            if (dp, dm, sub_str) not in seen:
                seen.add((dp, dm, sub_str))
                results.append((dp, dm, sub_str, None, "outer"))
    elif alg == "E6":
        for sub_alg, dp, dm in [("F4", 52, 26), ("C4", 36, 42)]:
            if (dp, dm, sub_alg) not in seen:
                seen.add((dp, dm, sub_alg))
                results.append((dp, dm, sub_alg, None, "outer"))

    _SIMPLE_Z2_GRADINGS_CACHE[alg] = results
    return results


_SIMPLE_Z2_GRADINGS_CACHE: dict[
    str, list[tuple[int, int, str, tuple[int, ...] | None, str]]
] = {}


def _is_orthosymplectic_quiver(nodes: Any) -> bool:
    """Return True if `nodes` is a Quiver containing SO or USp nodes.

    Args:
        nodes (Any): Quiver object, node count, or None.

    Returns:
        bool: True if at least one node has algebra `"SO"` or `"USp"`.
    """
    if nodes is not None and hasattr(nodes, "nodes"):
        return any(
            getattr(nd, "algebra", "U") in ("SO", "USp") for nd in nodes.nodes
        )
    return False


def _iso_normalize_algebra(alg_str: str) -> str:
    """Normalize an algebra label up to low-rank isomorphisms and factor order.

    Canonicalizes `alg_str`, expands `D2 -> A1 + A1`, identifies `C2 -> B2`
    and `D3 -> A3`, and sorts semisimple factors alphabetically followed by
    `U1` factors.

    Args:
        alg_str (str): Lie algebra identifier string.

    Returns:
        str: Normalized canonical Lie algebra string.
    """
    canon = canonicalize_algebra(alg_str)
    if canon == "A0":
        return "A0"
    ss_parts: list[str] = []
    u1_count = 0
    for raw_part in canon.split(" + "):
        part = raw_part.strip()
        if not part or part == "A0":
            continue
        if part == "U1":
            u1_count += 1
        elif part == "D2":
            ss_parts.extend(["A1", "A1"])
        elif part == "C2":
            ss_parts.append("B2")
        elif part == "D3":
            ss_parts.append("A3")
        else:
            ss_parts.append(part)
    ss_parts.sort()
    all_parts = ss_parts + ["U1"] * u1_count
    return " + ".join(all_parts) if all_parts else "A0"


def _quiver_max_rank_bound(nodes: Any) -> int | None:
    """Compute the physical upper bound on global symmetry rank from `nodes`.

    Preserves the loop-free unitary bound (`n_count` when framed, else
    `max(1, n_count - 1)`) while raising the bound to at least `nodes.dim_cb`
    on orthosymplectic quivers or quivers containing self-loop edges.

    Args:
        nodes (Any): Quiver object, integer node count, or `None`.

    Returns:
        int | None: Upper bound on candidate Lie algebra rank, or `None` if
        unconstrained.
    """
    if nodes is not None and hasattr(nodes, "nodes"):
        q_nodes = nodes.nodes
        has_flavor = any(getattr(nd, "is_flavor", False) for nd in q_nodes)
        n_count = len(q_nodes)
        max_rank = n_count if has_flavor else max(1, n_count - 1)
        q_graph = getattr(nodes, "graph", None)
        has_loops = bool(getattr(nodes, "has_self_loops", False)) or (
            q_graph is not None
            and hasattr(q_graph, "edges")
            and any(u == v for u, v in q_graph.edges())
        )
        if _is_orthosymplectic_quiver(nodes) or has_loops:
            try:
                cb_raw = getattr(nodes, "dim_cb", None)
            except (AttributeError, TypeError, ValueError):
                cb_raw = None
            cb_dim = (
                int(cb_raw)
                if isinstance(cb_raw, (int, np.integer))
                and not isinstance(cb_raw, bool)
                and int(cb_raw) > 0
                else 0
            )
            max_rank = max(max_rank, cb_dim)
        return max_rank
    if isinstance(nodes, (int, np.integer)) and not isinstance(nodes, bool):
        return max(1, int(nodes) - 1)
    return None


def _has_negative_power(poly_expr: Any, sym: sp.Symbol) -> bool:
    """Return True if `poly_expr` contains negative powers of `sym`.

    Args:
        poly_expr (Any): Symbolic expression to inspect.
        sym (sp.Symbol): Candidate discrete Z_2 fugacity symbol.

    Returns:
        bool: True if any `Pow` atom has base `sym` and negative numeric
        exponent.
    """
    if not hasattr(poly_expr, "atoms"):
        return False
    return any(
        isinstance(a, sp.Pow)
        and a.base == sym
        and a.exp.is_Number
        and a.exp < 0
        for a in poly_expr.atoms(sp.Pow)
    )


def _detect_z2_omega_symbol(
    expr: sp.Expr,
    vars_source_found: list[sp.Symbol],
    is_osp: bool,
    full_series: tuple | None = None,
) -> sp.Symbol | None:
    """Detect a discrete Z_2 fugacity (`w` or `omega`) in `expr` or series.

    Args:
        expr (sp.Expr): Spin-1 character expression.
        vars_source_found (list[sp.Symbol]): Extracted source fugacity symbols.
        is_osp (bool): Whether orthosymplectic mode is explicitly active.
        full_series (tuple | None, optional): Optional `(series_expr, g_var,
            adj_deg)` tuple. Defaults to `None`.

    Returns:
        sp.Symbol | None: Detected Z_2 fugacity symbol, or `None` if absent.
    """
    expr_syms = getattr(expr, "free_symbols", set())
    full_expr = full_series[0] if full_series is not None else None
    g_var = full_series[1] if full_series is not None else None
    full_syms = (
        getattr(full_expr, "free_symbols", set())
        if full_expr is not None
        else set()
    )
    pool = set(vars_source_found) | expr_syms | full_syms
    cands = [
        s
        for s in pool
        if isinstance(s, sp.Symbol)
        and s != g_var
        and s.name in ("w", "omega")
        and not _has_negative_power(expr, s)
        and (full_expr is None or not _has_negative_power(full_expr, s))
        and (is_osp or s in expr_syms or s in full_syms)
    ]
    if not cands:
        return None
    return sorted(cands, key=lambda s: (s.name != "w", s.name))[0]


_OSP_NOT_APPLICABLE = object()


def _enumerate_z2_graded_candidates(
    d_plus: int,
    d_minus: int,
    nodes: Any = None,
    min_factors: int = 4,
    max_rank_cap: int | None = None,
) -> list[
    tuple[
        tuple,
        str,
        str,
        list[tuple[str, int, int, str, tuple[int, ...] | None, str]],
        int,
    ]
]:
    """Enumerate and rank Z_2-graded Lie algebra candidates for `(d_+, d_-)`.

    Args:
        d_plus (int): Dimension of the Z_2-even subalgebra `g_+`.
        d_minus (int): Dimension of the Z_2-odd subspace `g_-`.
        nodes (Any, optional): Optional `Quiver` or node count bounding rank.
            Defaults to `None`.
        min_factors (int, optional): Minimum cap on semisimple and `U1`
            factors. Defaults to `4`.
        max_rank_cap (int | None, optional): Exact upper bound on candidate
            Lie algebra rank (for example from zero-weight Cartan multiplicity
            at `w = 1`). Defaults to `None`.

    Returns:
        list[tuple]: Ranked tuples `(sort_key, g_str, man_str, chosen, r0)`.
    """
    d = d_plus + d_minus
    prefer_simply_laced = True
    has_u1_nodes = True
    max_rank = _quiver_max_rank_bound(nodes)
    if max_rank_cap is not None:
        max_rank = (
            min(max_rank, max_rank_cap)
            if max_rank is not None
            else max_rank_cap
        )
    if nodes is not None and hasattr(nodes, "nodes"):
        q_nodes = nodes.nodes
        has_so_odd = any(
            getattr(nd, "algebra", "U") == "SO"
            and getattr(nd, "N", 2 * getattr(nd, "rank", 0)) % 2 == 1
            and getattr(nd, "rank", 0) >= 1
            for nd in q_nodes
        )
        has_u1_nodes = any(
            not getattr(nd, "is_flavor", False)
            and (
                getattr(nd, "algebra", "U") == "U"
                or (
                    getattr(nd, "algebra", "U") == "SO"
                    and getattr(nd, "rank", 0) == 1
                    and getattr(nd, "epsilon", 0) == 0
                )
            )
            for nd in q_nodes
        )
        if has_so_odd and d_minus == 0:
            prefer_simply_laced = False

    valid_simple: list[str] = []
    for n in range(1, math.floor(math.sqrt(d + 1)) + 1):
        if n * (n + 2) <= d:
            valid_simple.append(f"A{n}")
    for n in range(2, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n + 1) <= d:
            valid_simple.append(f"B{n}")
    for n in range(3, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n + 1) <= d:
            valid_simple.append(f"C{n}")
    for n in range(4, math.floor(math.sqrt(d / 2) + 1) + 1):
        if n * (2 * n - 1) <= d:
            valid_simple.append(f"D{n}")
    for exc in ["G2", "F4", "E6", "E7", "E8"]:
        if dim_of(exc) <= d:
            valid_simple.append(exc)

    if max_rank is not None:
        valid_simple = [a for a in valid_simple if rank_of(a) <= max_rank]

    blocks: list[tuple[str, int, int, str, tuple[int, ...] | None, str]] = []
    for alg in valid_simple:
        for dp, dm, sub_str, s_vec, g_type in _get_simple_z2_gradings(alg):
            if dp <= d_plus and dm <= d_minus:
                blocks.append((alg, dp, dm, sub_str, s_vec, g_type))
    blocks.sort(key=lambda b: (-(b[1] + b[2]), -b[1], b[0]))
    block_ranks = [rank_of(b[0]) for b in blocks]

    matches: list[
        tuple[list[tuple[str, int, int, str, tuple[int, ...] | None, str]], int]
    ] = []
    base_u1 = 4 if d > 4 else d
    max_u1 = min(max(base_u1, min_factors), d)
    if max_rank is not None:
        max_u1 = min(max_u1, max_rank)
    max_ss_factors = max(4, min_factors)

    def _backtrack(
        idx: int,
        cur_dp: int,
        cur_dm: int,
        cur_rank: int,
        chosen: list[tuple[str, int, int, str, tuple[int, ...] | None, str]],
    ) -> None:
        """Backtrack over Z_2-graded blocks summing to `(d_plus, d_minus)`.

        Args:
            idx (int): Starting index in `blocks`.
            cur_dp (int): Accumulated Z_2-even dimension.
            cur_dm (int): Accumulated Z_2-odd dimension.
            cur_rank (int): Accumulated Lie algebra rank.
            chosen (list): Currently selected simple blocks.
        """
        if cur_dm == d_minus and d_plus - cur_dp <= max_u1:
            r0 = d_plus - cur_dp
            if (chosen or r0 > 0) and (
                max_rank is None or cur_rank + r0 <= max_rank
            ):
                matches.append((list(chosen), r0))
        if len(chosen) >= max_ss_factors or idx >= len(blocks):
            return
        for i in range(idx, len(blocks)):
            b = blocks[i]
            r_b = block_ranks[i]
            if (
                cur_dp + b[1] <= d_plus
                and cur_dm + b[2] <= d_minus
                and (max_rank is None or cur_rank + r_b <= max_rank)
            ):
                if (
                    d_minus > 0
                    and b[2] == 0
                    and sum(1 for x in chosen if x[2] == 0) >= 1
                ):
                    continue
                chosen.append(b)
                _backtrack(
                    i, cur_dp + b[1], cur_dm + b[2], cur_rank + r_b, chosen
                )
                chosen.pop()

    _backtrack(0, 0, 0, 0, [])
    if not matches:
        return []

    ranked: list[
        tuple[
            tuple,
            str,
            str,
            list[tuple[str, int, int, str, tuple[int, ...] | None, str]],
            int,
        ]
    ] = []
    seen_pairs: set[tuple[str, str]] = set()
    for chosen, r0 in matches:
        chosen_sorted = sorted(chosen, key=lambda x: x[0])
        g_factors = [b[0] for b in chosen_sorted] + ["U1"] * r0
        g_str = " + ".join(g_factors)
        man_factors: list[str] = []
        for b in chosen_sorted:
            man_factors.extend(b[3].split(" + "))
        man_ss = sorted(f for f in man_factors if f != "U1")
        man_u1 = man_factors.count("U1") + r0
        man_str = " + ".join(man_ss + ["U1"] * man_u1)
        if (g_str, man_str) in seen_pairs:
            continue
        seen_pairs.add((g_str, man_str))

        has_outer = any(b[5] == "outer" for b in chosen_sorted)
        has_ungraded_ss = d_minus > 0 and any(b[2] == 0 for b in chosen_sorted)
        all_ade_g = all(f[0] in ("A", "D", "E") or f == "U1" for f in g_factors)
        all_ade_man = all(f[0] in ("A", "D", "E") or f == "U1" for f in man_ss)
        n_total = len(chosen_sorted) + r0
        n_man_total = len(man_ss) + man_u1
        ade_score = (
            0
            if (all_ade_g and all_ade_man)
            else (1 if all_ade_g else 2)
            if prefer_simply_laced
            else 0
        )
        u1_penalty = (
            (1 if r0 > 0 else 0) if (d_minus == 0 and not has_u1_nodes) else 0
        )
        sort_key = (
            1 if has_outer else 0,
            1 if has_ungraded_ss else 0,
            u1_penalty,
            0 if n_total <= 2 else 1,
            ade_score,
            n_total,
            n_man_total,
            r0,
            -rank_of(g_str),
            g_str,
            man_str,
        )
        ranked.append((sort_key, g_str, man_str, chosen_sorted, r0))

    ranked.sort(key=lambda x: x[0])
    return ranked


def _identify_algebra_orthosymplectic(
    expr: sp.Expr,
    vars_source_found: list[sp.Symbol],
    target_fugacities: Any = None,
    nodes: Any = None,
    return_all: bool = False,
    verbose: bool = False,
) -> Any:
    """Identify global and Z_2-even manifest Lie algebras from `d_+ + d_- * w`.

    Decomposes a Z_2-graded spin-1 adjoint character `chi(w) = d_+ + d_- * w`
    (with `w^2 = 1`) into a reductive Lie algebra `g = (+)_a g_a (+) u(1)^{r_0}`
    and its Z_2-even fixed subalgebra `g_+ = (+)_a g_{a,+} (+) u(1)^{r_0}` such
    that `dim(g_+) = d_+` and `dim(g_-) = d_-`.

    Args:
        expr (sp.Expr): Spin-1 coefficient expression (constant or linear in
            the Z_2 fugacity `w` after reducing `w^2 |-> 1`).
        vars_source_found (list[sp.Symbol]): Extracted source fugacity symbols.
        target_fugacities (Any, optional): Target fundamental-weight
            fugacities. Defaults to `None`.
        nodes (Any, optional): Optional `Quiver` instance used to detect odd
            orthogonal gauge nodes. Defaults to `None`.
        return_all (bool, optional): If `True`, returns all matching
            `AlgebraMatch` decompositions. Defaults to `False`.
        verbose (bool, optional): If `True`, prints candidate diagnostics.
            Defaults to `False`.

    Returns:
        AlgebraMatch | list[AlgebraMatch] | object | None: Primary
        `AlgebraMatch` (with `.candidates` populated), list of `AlgebraMatch`
        instances if `return_all=True`, `None` (or `[]`) if no Z_2-graded
        decomposition exists, or `_OSP_NOT_APPLICABLE` if `expr` is not a
        Z_2-graded linear polynomial.
    """
    from mqtools.hilbert_series.utils.utils import omega_z2_replace

    if len(vars_source_found) > 1:
        return _OSP_NOT_APPLICABLE

    w_sym = vars_source_found[0] if vars_source_found else sp.Symbol("w")
    z2_res = omega_z2_replace(expr, w_sym)
    reduced = sp.expand(z2_res.expr if hasattr(z2_res, "expr") else z2_res)
    other_syms = getattr(reduced, "free_symbols", set()) - {w_sym}
    if other_syms:
        return _OSP_NOT_APPLICABLE

    c0_expr = reduced.subs(w_sym, 0)
    c1_expr = sp.expand(reduced - c0_expr).coeff(w_sym, 1)
    if sp.expand(c0_expr + c1_expr * w_sym - reduced) != 0:
        return _OSP_NOT_APPLICABLE

    try:
        d_plus = int(round(float(c0_expr)))
        d_minus = int(round(float(c1_expr)))
    except (TypeError, ValueError):
        return _OSP_NOT_APPLICABLE

    if (
        abs(float(c0_expr) - d_plus) > 1e-9
        or abs(float(c1_expr) - d_minus) > 1e-9
    ):
        return _OSP_NOT_APPLICABLE

    d = d_plus + d_minus
    if d <= 0 or d_plus <= 0 or d_minus < 0:
        return [] if return_all else None

    ranked = _enumerate_z2_graded_candidates(d_plus, d_minus, nodes=nodes)
    if not ranked:
        return [] if return_all else None

    candidate_summaries = [
        {
            "algebra": g_s,
            "manifest_algebra": m_s,
            "d_plus": d_plus,
            "d_minus": d_minus,
        }
        for _, g_s, m_s, _, _ in ranked
    ]

    match_objects: list[AlgebraMatch] = []
    src_list = [w_sym] if d_minus > 0 or vars_source_found else []
    for _, g_str, man_str, chosen_sorted, r0 in ranked:
        has_outer = any(b[5] == "outer" for b in chosen_sorted)
        if not has_outer:
            s_full: list[int] = []
            for b in chosen_sorted:
                if b[4] is not None:
                    s_full.extend(b[4])
            s_full.extend([0] * r0)
            r_tot = len(s_full)
            if target_fugacities and len(target_fugacities) >= r_tot:
                t_vars = [
                    sp.Symbol(v) if isinstance(v, str) else v
                    for v in target_fugacities[:r_tot]
                ]
            else:
                t_vars = [sp.Symbol(f"y{i + 1}") for i in range(r_tot)]
            spec_map = {
                t_vars[i]: (w_sym if s_full[i] else sp.Integer(1))
                for i in range(r_tot)
            }
            z2_grad: tuple[int, ...] | None = tuple(s_full)
        else:
            t_vars = [w_sym]
            spec_map = {}
            z2_grad = None

        branch_str = f"{g_str} -> {man_str}" if man_str != g_str else g_str
        m_obj = AlgebraMatch(
            {
                "config": man_str,
                "subalgebra": man_str,
                "manifest_algebra": man_str,
                "parent": g_str,
                "branching": branch_str,
                "mapping": {},
                "inverse_map": spec_map,
                "specialization_map": spec_map,
                "non_invertible_specialization": True,
                "depth": 4 if man_str != g_str else 1,
                "unrefinement": True,
                "orthosymplectic": True,
                "d_plus": d_plus,
                "d_minus": d_minus,
                "z2_grading": z2_grad,
                "candidates": candidate_summaries,
            },
            source_fugacities=src_list,
            target_fugacities=t_vars,
        )
        match_objects.append(m_obj)
        if not return_all:
            break

    if verbose and match_objects:
        top_m = match_objects[0]
        print(
            f"Orthosymplectic Match Found: {top_m.algebra} "
            f"(manifest: {top_m.manifest_algebra}) "
            f"from {d_plus} + {d_minus}*w"
        )

    return match_objects if return_all else match_objects[0]


def _identify_algebra_hybrid_orthosymplectic(
    chi_plus: sp.Expr,
    chi_minus: sp.Expr,
    w_sym: sp.Symbol,
    cont_vars: list[sp.Symbol],
    target_fugacities: Any = None,
    depth: int = 3,
    nodes: Any = None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
    full_series: tuple | None = None,
) -> Any:
    """Identify global and manifest algebras from `chi_+(x) + w * chi_-(x)`.

    Combines continuous Cartan character matching on `chi_tot = chi_+ + chi_-`
    and `chi_+` with the Z_2-graded involution decomposition of `(d_+, d_-)`
    and representation consistency of `chi_-` under the manifest subalgebra.

    Args:
        chi_plus (sp.Expr): Z_2-even spin-1 character in `cont_vars`.
        chi_minus (sp.Expr): Z_2-odd spin-1 character in `cont_vars`.
        w_sym (sp.Symbol): Discrete Z_2 fugacity symbol (`w^2 = 1`).
        cont_vars (list[sp.Symbol]): Continuous Cartan fugacity symbols.
        target_fugacities (Any, optional): Target fundamental-weight
            fugacities. Defaults to `None`.
        depth (int, optional): Continuous search depth cutoff. Defaults to `3`.
        nodes (Any, optional): Optional `Quiver` or node count. Defaults to
            `None`.
        allow_inverses (bool, optional): Whether Depth 4 admits inverse
            monomials. Defaults to `False`.
        return_all (bool, optional): Whether to return all verified
            `AlgebraMatch` objects. Defaults to `False`.
        verbose (bool, optional): Whether to print search diagnostics.
            Defaults to `False`.
        full_series (tuple | None, optional): Optional `(series_expr, g_var,
            adj_deg)` tuple for higher-order character validation. Defaults to
            `None`.

    Returns:
        AlgebraMatch | list[AlgebraMatch] | object | None: Verified
        orthosymplectic `AlgebraMatch` (or list when `return_all=True`),
        `None` (or `[]`) if unmatched, or `_OSP_NOT_APPLICABLE` if `chi_plus`
        or `chi_minus` contains unresolved symbolic parameters.
    """
    from mqtools.hilbert_series.utils.utils import (
        omega_z2_replace,
        rewrite_in_fugacities,
    )

    cont_set = set(cont_vars)
    extra_syms = (
        getattr(chi_plus, "free_symbols", set())
        | getattr(chi_minus, "free_symbols", set())
    ) - cont_set
    if extra_syms:
        return _OSP_NOT_APPLICABLE

    ones_map = dict.fromkeys(cont_vars, 1)
    try:
        dp_val = chi_plus.subs(ones_map)
        dm_val = chi_minus.subs(ones_map)
        d_plus = int(round(float(dp_val)))
        d_minus = int(round(float(dm_val)))
    except (TypeError, ValueError, ZeroDivisionError):
        return _OSP_NOT_APPLICABLE

    if (
        abs(float(dp_val) - d_plus) > 1e-9
        or abs(float(dm_val) - d_minus) > 1e-9
    ):
        return _OSP_NOT_APPLICABLE

    d = d_plus + d_minus
    if d <= 0 or d_plus <= 0 or d_minus <= 0:
        return [] if return_all else None

    for poly_chk in (sp.expand(chi_plus), sp.expand(chi_minus)):
        for term in sp.Add.make_args(poly_chk):
            coeff, _ = term.as_coeff_Mul()
            if not coeff.is_Integer or int(coeff) <= 0:
                return [] if return_all else None

    const_plus = _cartan_constant_term(chi_plus, cont_vars)
    const_minus = _cartan_constant_term(chi_minus, cont_vars)
    const_tot = const_plus + const_minus
    if const_tot <= 0:
        return [] if return_all else None

    ranked_base = _enumerate_z2_graded_candidates(
        d_plus,
        d_minus,
        nodes=nodes,
        min_factors=min(max(4, len(cont_vars)), const_tot),
        max_rank_cap=const_tot,
    )
    if not ranked_base:
        return [] if return_all else None

    chi_tot = sp.expand(chi_plus + chi_minus)
    plus_active_vars = [
        v for v in cont_vars if v in getattr(chi_plus, "free_symbols", set())
    ]

    full_series_w1: tuple | None = None
    higher_z2_terms: list[tuple[sp.Expr, sp.Expr]] = []
    is_hs_z2 = False
    if full_series is not None:
        from mqtools.hilbert_series.result import _extract_ascending_terms

        full_e, g_v, adj_d = full_series
        full_z2 = omega_z2_replace(full_e, w_sym).expr
        full_series_w1 = (sp.expand(full_z2.subs(w_sym, 1)), g_v, adj_d)
        asc_z2 = _extract_ascending_terms(full_z2, g_v)
        if asc_z2:
            adj_rat = sp.nsimplify(adj_d, rational=True)
            is_hs_z2 = any(dk == 0 and ck == 1 for dk, ck in asc_z2)
            for dk, ck in asc_z2:
                if dk > adj_rat and ck != 0:
                    ck_exp = sp.expand(ck)
                    ck_p = sp.expand(ck_exp.subs(w_sym, 0))
                    ck_m = sp.expand(sp.expand(ck_exp - ck_p).coeff(w_sym, 1))
                    higher_z2_terms.append((ck_p, ck_m))

    def _extract_laurent_exponents(
        poly_expr: sp.Expr,
        sym_list: list[sp.Symbol],
    ) -> dict[tuple[sp.Rational, ...], sp.Rational] | None:
        """Extract exact rational exponent vectors from `poly_expr`.

        Args:
            poly_expr (sp.Expr): Expanded Laurent polynomial in `sym_list`.
            sym_list (list[sp.Symbol]): Ordered coordinate symbols.

        Returns:
            dict[tuple[sp.Rational, ...], sp.Rational] | None: Mapping from
            exponent tuple to exact rational coefficient, or `None` if
            `poly_expr` is not a Laurent polynomial in `sym_list`.
        """
        exp_poly = sp.expand(poly_expr)
        if exp_poly == 0:
            return {}
        sym_idx = {s: idx for idx, s in enumerate(sym_list)}
        n_sym = len(sym_list)
        out_map: dict[tuple[sp.Rational, ...], sp.Rational] = {}

        def _accum(
            fac: sp.Basic, mult_e: sp.Rational, dst: list[sp.Rational]
        ) -> bool:
            """Accumulate rational Laurent exponents of `fac` into `dst`.

            Args:
                fac (sp.Basic): Multiplicative factor to decompose.
                mult_e (sp.Rational): Outer exponent multiplier.
                dst (list[sp.Rational]): Mutable exponent accumulator per
                    symbol in `sym_list`.

            Returns:
                bool: `True` if `fac` decomposes into rational powers of
                symbols in `sym_list`, and `False` otherwise.
            """
            if fac == 1:
                return True
            if fac.is_Symbol and fac in sym_idx:
                dst[sym_idx[fac]] += mult_e
                return True
            if isinstance(fac, sp.Pow):
                e_val = sp.nsimplify(fac.exp, rational=True)
                if not isinstance(e_val, (int, sp.Integer, sp.Rational)):
                    return False
                return _accum(fac.base, mult_e * sp.Rational(e_val), dst)
            if isinstance(fac, sp.Mul):
                return all(
                    _accum(sub_f, mult_e, dst)
                    for sub_f in sp.Mul.make_args(fac)
                )
            return False

        for term in sp.Add.make_args(exp_poly):
            coeff, rest = term.as_coeff_Mul()
            c_rat = sp.nsimplify(coeff, rational=True)
            if not isinstance(c_rat, (int, sp.Integer, sp.Rational)):
                return None
            exps: list[sp.Rational] = [sp.Rational(0)] * n_sym
            if not _accum(rest, sp.Rational(1), exps):
                return None
            k_tup = tuple(sp.Rational(v) for v in exps)
            out_map[k_tup] = out_map.get(k_tup, sp.Rational(0)) + sp.Rational(
                c_rat
            )
        return {k_t: v_c for k_t, v_c in out_map.items() if v_c != 0}

    def _valid_poly_list_under_match(
        m_match: AlgebraMatch,
        act_vars: list[sp.Symbol],
        poly_checks: list[tuple[sp.Expr, bool, bool]],
    ) -> bool:
        """Verify polynomials decompose under `m_match` up to `U(1)` shear.

        Resolves any global `(K_ss x U(1)^m) / Z` center shear between HNF
        `U(1)` coordinates and `K_ss` fundamental-weight coordinates by solving
        for the rational shift matrix centering `K_ss` weights across all
        `U(1)` charge sectors simultaneously.

        Args:
            m_match (AlgebraMatch): Continuous match on active variables.
            act_vars (list[sp.Symbol]): Active source variables of `m_match`.
            poly_checks (list[tuple[sp.Expr, bool, bool]]): Tuples
                `(poly_expr, require_nonneg, require_int)` to validate.

        Returns:
            bool: True if all polynomials decompose validly under
            `m_match.manifest_algebra`.
        """
        if m_match.get("unrefinement", False) or not m_match.mapping:
            return True
        man_sub = canonicalize_algebra(m_match.manifest_algebra)
        tgt_f = list(m_match.target_fugacities)
        if rank_of(man_sub) != len(tgt_f):
            return True
        f_map = m_match.mapping
        spec_vars = [v for v in cont_vars if v not in act_vars]

        comps = [c.strip() for c in man_sub.split("+") if c.strip()]
        ss_comps: list[str] = []
        ss_vars: list[sp.Symbol] = []
        u1_vars: list[sp.Symbol] = []
        idx_t = 0
        for comp in comps:
            r_c = 1 if comp == "U1" else rank_of(comp)
            if comp == "U1":
                u1_vars.extend(tgt_f[idx_t : idx_t + r_c])
            else:
                ss_comps.append(comp)
                ss_vars.extend(tgt_f[idx_t : idx_t + r_c])
            idx_t += r_c

        all_u1_vars = u1_vars + spec_vars
        all_syms = ss_vars + all_u1_vars
        r_ss = len(ss_vars)
        n_u1 = len(all_u1_vars)

        parsed_checks: list[
            tuple[
                dict[
                    tuple[sp.Rational, ...],
                    list[tuple[sp.Rational, tuple[sp.Rational, ...]]],
                ],
                bool,
                bool,
            ]
        ] = []
        q_to_rhs: dict[tuple[sp.Rational, ...], tuple[sp.Rational, ...]] = {}
        zero_q = (sp.Rational(0),) * n_u1

        for p_expr, req_nonneg, req_int in poly_checks:
            if p_expr == 0:
                continue
            try:
                rew_p = rewrite_in_fugacities(p_expr, f_map)
                rew_pe = sp.expand(
                    rew_p.expr if hasattr(rew_p, "expr") else sp.sympify(rew_p)
                )
            except (ValueError, ZeroDivisionError):
                return False
            e_dict = _extract_laurent_exponents(rew_pe, all_syms)
            if e_dict is None:
                return False
            if r_ss == 0:
                for c_val in e_dict.values():
                    if req_nonneg and c_val < 0:
                        return False
                    if req_int and not c_val.is_Integer:
                        return False
                continue

            sectors: dict[
                tuple[sp.Rational, ...],
                list[tuple[sp.Rational, tuple[sp.Rational, ...]]],
            ] = {}
            for full_w, c_val in e_dict.items():
                sectors.setdefault(full_w[r_ss:], []).append(
                    (c_val, full_w[:r_ss])
                )
            for q_vec, s_terms in sectors.items():
                tot_c = sum((c_v for c_v, _ in s_terms), sp.Rational(0))
                w_sums = [
                    sum((c_v * w_s[j] for c_v, w_s in s_terms), sp.Rational(0))
                    for j in range(r_ss)
                ]
                if tot_c == 0 or q_vec == zero_q:
                    if any(ws != 0 for ws in w_sums):
                        return False
                    continue
                rhs_vec = tuple(-ws / tot_c for ws in w_sums)
                prev_rhs = q_to_rhs.get(q_vec)
                if prev_rhs is not None and prev_rhs != rhs_vec:
                    return False
                q_to_rhs[q_vec] = rhs_vec
            parsed_checks.append((sectors, req_nonneg, req_int))

        if r_ss == 0 or not parsed_checks:
            return True

        s_mat = sp.zeros(n_u1, r_ss)
        if n_u1 > 0 and q_to_rhs:
            q_rows = [list(qv) for qv in q_to_rhs]
            b_rows = [list(rv) for rv in q_to_rhs.values()]
            aug = sp.Matrix(q_rows).row_join(sp.Matrix(b_rows))
            rref_m, pivots = aug.rref()
            if any(p_col >= n_u1 for p_col in pivots):
                return False
            for row_i, col_p in enumerate(pivots):
                for j_ss in range(r_ss):
                    s_mat[col_p, j_ss] = rref_m[row_i, n_u1 + j_ss]

        ss_alg = " + ".join(ss_comps)
        for sectors, req_nonneg, req_int in parsed_checks:
            for q_vec, s_terms in sectors.items():
                delta = [
                    sum(
                        (q_vec[u_i] * s_mat[u_i, j_ss] for u_i in range(n_u1)),
                        sp.Rational(0),
                    )
                    for j_ss in range(r_ss)
                ]
                sec_terms_expr: list[sp.Expr] = []
                for c_val, w_ss in s_terms:
                    mon = sp.Integer(1)
                    for j_ss in range(r_ss):
                        sh_w = w_ss[j_ss] + delta[j_ss]
                        if not sh_w.is_Integer:
                            return False
                        if sh_w != 0:
                            mon *= ss_vars[j_ss] ** int(sh_w)
                    sec_terms_expr.append(c_val * mon)
                poly_sec = sp.expand(sp.Add(*sec_terms_expr))
                if poly_sec == 0:
                    continue
                if not (
                    getattr(poly_sec, "free_symbols", set()) & set(ss_vars)
                ):
                    c_num = sp.nsimplify(poly_sec, rational=True)
                    if req_nonneg and c_num < 0:
                        return False
                    if req_int and not c_num.is_Integer:
                        return False
                    continue
                try:
                    rep_q = character_decomposition(poly_sec, ss_vars, ss_alg)
                except (ValueError, ZeroDivisionError):
                    return False
                for mv in rep_q.values():
                    if not isinstance(
                        mv, (int, float, sp.Integer, sp.Rational)
                    ):
                        return False
                    if req_nonneg and mv < 0:
                        return False
                    if req_int and int(mv) != mv:
                        return False
        return True

    def _valid_full_rank_z2_split(
        m_tot: AlgebraMatch,
        act_v_tot: list[sp.Symbol],
        c_plus_sub: int,
        c_minus_sub: int,
        has_outer_rem: bool,
    ) -> bool:
        """Verify Chevalley Z_2 root-lattice grading on full-rank `m_tot`.

        Args:
            m_tot (AlgebraMatch): Match on `chi_tot - (c_plus_sub +
                c_minus_sub)`.
            act_v_tot (list[sp.Symbol]): Active source variables of `m_tot`.
            c_plus_sub (int): Subtracted unrefined Z_2-even dimension.
            c_minus_sub (int): Subtracted unrefined Z_2-odd dimension.
            has_outer_rem (bool): Whether remaining blocks include an outer
                involution.

        Returns:
            bool: True if `(chi_+ - c_plus_sub, chi_- - c_minus_sub)` partitions
            the roots of `m_tot.algebra` into a closed subalgebra `k` and
            `k`-module `p` (`[k, k] <= k` and `[k, p] <= p`).
        """
        if (
            has_outer_rem
            or m_tot.get("unrefinement", False)
            or not m_tot.mapping
            or _iso_normalize_algebra(m_tot.algebra)
            != _iso_normalize_algebra(m_tot.manifest_algebra)
        ):
            return True
        cp_rem = sp.expand(chi_plus - c_plus_sub)
        cm_rem = sp.expand(chi_minus - c_minus_sub)
        p_dict = _extract_laurent_exponents(cp_rem, act_v_tot)
        m_dict = _extract_laurent_exponents(cm_rem, act_v_tot)
        if p_dict is None or m_dict is None:
            return False
        zero_w = (sp.Rational(0),) * len(act_v_tot)
        if (
            p_dict.get(zero_w, sp.Rational(0)) != rank_of(m_tot.algebra)
            or m_dict.get(zero_w, sp.Rational(0)) != 0
        ):
            return False
        all_roots: dict[tuple[sp.Rational, ...], int] = {}
        for w_k, c_v in p_dict.items():
            if w_k == zero_w:
                continue
            if c_v != 1:
                return False
            all_roots[w_k] = 1
        for w_k, c_v in m_dict.items():
            if c_v != 1 or w_k in all_roots:
                return False
            all_roots[w_k] = -1
        for r_a, e_a in all_roots.items():
            r_neg = tuple(-a for a in r_a)
            if all_roots.get(r_neg) != e_a:
                return False
            if e_a != 1:
                continue
            for r_b, e_b in all_roots.items():
                r_sum = tuple(a + b for a, b in zip(r_a, r_b, strict=True))
                if r_sum in all_roots and all_roots[r_sum] != e_b:
                    return False
        return True

    def _enumerate_block_peels(
        g_str: str,
        man_str: str,
        chosen_sorted: list[
            tuple[str, int, int, str, tuple[int, ...] | None, str]
        ],
        r0: int,
    ) -> list[tuple[int, str, int, int, str, bool]]:
        """Enumerate correlated unrefined Z_2-graded block peels.

        Args:
            g_str (str): Full candidate global algebra string.
            man_str (str): Full candidate Z_2-even manifest algebra string.
            chosen_sorted (list): Selected simple Z_2-graded blocks.
            r0 (int): Number of ungraded abelian `U1` blocks.

        Returns:
            list[tuple[int, str, int, int, str, bool]]: Ordered tuples
            `(c_tot, g_rem_norm, c_plus, c_minus, man_rem_str, has_outer_rem)`.
        """
        has_outer_0 = any(b[5] == "outer" for b in chosen_sorted)
        peels: list[tuple[int, str, int, int, str, bool]] = [
            (0, _iso_normalize_algebra(g_str), 0, 0, man_str, has_outer_0)
        ]
        n_ss = len(chosen_sorted)
        if n_ss + r0 <= 1:
            return peels
        seen_sigs: set[
            tuple[int, tuple[tuple[str, int, int, str, str], ...]]
        ] = set()
        for r_drop in range(0, n_ss):
            for u0 in range(0, r0 + 1):
                if r_drop == 0 and u0 == 0:
                    continue
                for comb in itertools.combinations(range(n_ss), r_drop):
                    sig = (
                        u0,
                        tuple(
                            sorted(
                                (
                                    chosen_sorted[i][0],
                                    chosen_sorted[i][1],
                                    chosen_sorted[i][2],
                                    chosen_sorted[i][3],
                                    chosen_sorted[i][5],
                                )
                                for i in comb
                            )
                        ),
                    )
                    if sig in seen_sigs:
                        continue
                    seen_sigs.add(sig)
                    c_p = sum(chosen_sorted[i][1] for i in comb) + u0
                    c_m = sum(chosen_sorted[i][2] for i in comb)
                    c_t = c_p + c_m
                    if (
                        c_p > const_plus
                        or c_m > const_minus
                        or const_tot - c_t <= 0
                        or d_plus - c_p <= 0
                        or d - c_t <= 0
                    ):
                        continue
                    drop_set = set(comb)
                    rem_b = [
                        chosen_sorted[i]
                        for i in range(n_ss)
                        if i not in drop_set
                    ]
                    rem_r0 = r0 - u0
                    g_rem = " + ".join(
                        [b[0] for b in rem_b] + ["U1"] * rem_r0
                    )
                    m_facs: list[str] = []
                    for b in rem_b:
                        m_facs.extend(b[3].split(" + "))
                    m_ss = sorted(f for f in m_facs if f != "U1")
                    m_u1 = m_facs.count("U1") + rem_r0
                    man_rem = " + ".join(m_ss + ["U1"] * m_u1)
                    has_out = any(b[5] == "outer" for b in rem_b)
                    peels.append(
                        (
                            c_t,
                            _iso_normalize_algebra(g_rem),
                            c_p,
                            c_m,
                            man_rem,
                            has_out,
                        )
                    )
        return peels

    plus_comps: list[tuple[list[sp.Symbol], sp.Expr, int]] = []
    if len(plus_active_vars) >= 2 and len(plus_active_vars) == len(cont_vars):
        p_exp_all = _extract_laurent_exponents(chi_plus, plus_active_vars)
        if p_exp_all is not None:
            n_pv = len(plus_active_vars)
            uf_p = list(range(n_pv))

            def _uf_find(idx: int) -> int:
                """Return union-find representative index for `idx`.

                Args:
                    idx (int): Variable index in `plus_active_vars`.

                Returns:
                    int: Root representative index.
                """
                while uf_p[idx] != idx:
                    uf_p[idx] = uf_p[uf_p[idx]]
                    idx = uf_p[idx]
                return idx

            nz_entries: list[
                tuple[int, tuple[sp.Rational, ...], sp.Rational]
            ] = []
            for w_tup, c_val in p_exp_all.items():
                nz_i = [i for i, e_v in enumerate(w_tup) if e_v != 0]
                if not nz_i:
                    continue
                r_0 = _uf_find(nz_i[0])
                for o_i in nz_i[1:]:
                    r_o = _uf_find(o_i)
                    if r_o != r_0:
                        uf_p[r_o] = r_0
                nz_entries.append((nz_i[0], w_tup, c_val))

            groups_idx: dict[int, list[int]] = {}
            for i_v in range(n_pv):
                groups_idx.setdefault(_uf_find(i_v), []).append(i_v)
            if len(groups_idx) >= 2:
                terms_by_r: dict[
                    int, list[tuple[tuple[sp.Rational, ...], sp.Rational]]
                ] = {r_k: [] for r_k in groups_idx}
                for first_i, w_tup, c_val in nz_entries:
                    terms_by_r[_uf_find(first_i)].append((w_tup, c_val))
                valid_c = True
                built_c: list[tuple[list[sp.Symbol], sp.Expr, int]] = []
                for r_k, idxs in groups_idx.items():
                    t_list = terms_by_r[r_k]
                    s_rat = sum((c_v for _, c_v in t_list), sp.Rational(0))
                    if not t_list or not s_rat.is_Integer or int(s_rat) <= 0:
                        valid_c = False
                        break
                    m_terms: list[sp.Expr] = []
                    for w_tup, c_v in t_list:
                        mon = sp.Integer(1)
                        for i_v in idxs:
                            if w_tup[i_v] != 0:
                                mon *= plus_active_vars[i_v] ** w_tup[i_v]
                        m_terms.append(c_v * mon)
                    built_c.append(
                        (
                            [plus_active_vars[i_v] for i_v in idxs],
                            sp.expand(sp.Add(*m_terms)),
                            int(s_rat),
                        )
                    )
                if valid_c:
                    plus_comps = built_c

    def _evaluate_at_depth(
        use_depth: int,
    ) -> list[
        tuple[
            tuple,
            str,
            str,
            list[tuple[str, int, int, str, tuple[int, ...] | None, str]],
            int,
        ]
    ]:
        """Filter and re-rank `(d_+, d_-)` candidates at `use_depth`.

        Args:
            use_depth (int): Continuous `identify_algebra` search depth.

        Returns:
            list[tuple]: Verified and re-ranked candidate tuples.
        """
        tot_raw_cache: dict[
            int, tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]
        ] = {}
        plus_raw_cache: dict[
            int, tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]
        ] = {}
        plus_ver_cache: dict[tuple[int, int, str], bool] = {}

        h_tot_checks: list[tuple[sp.Expr, bool, bool]] = []
        for ck_p, ck_m in higher_z2_terms:
            ck_tot = sp.expand(ck_p + ck_m)
            if ck_tot != 0:
                h_tot_checks.append((ck_tot, is_hs_z2, False))

        def _get_tot_raw(
            c_sub: int,
        ) -> tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]:
            """Identify candidate algebras for `chi_tot - c_sub`.

            Args:
                c_sub (int): Integer Cartan constant subtracted from
                    `chi_tot`.

            Returns:
                tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]: Active
                continuous fugacities and candidate matches grouped by
                isomorphism-normalized algebra string.
            """
            if c_sub in tot_raw_cache:
                return tot_raw_cache[c_sub]
            poly_s = sp.expand(chi_tot - c_sub)
            act_v = [
                v
                for v in cont_vars
                if v in getattr(poly_s, "free_symbols", set())
            ]
            if (
                not act_v
                or d - c_sub <= 0
                or _cartan_constant_term(poly_s, act_v) <= 0
            ):
                tot_raw_cache[c_sub] = (act_v, {})
                return (act_v, {})
            res_l = identify_algebra(
                poly_s,
                source_fugacities=act_v,
                depth=use_depth,
                nodes=nodes if c_sub == 0 else None,
                allow_inverses=allow_inverses,
                orthosymplectic=False,
                return_all=True,
                _full_series=full_series_w1 if c_sub == 0 else None,
                warn=False,
            )
            by_norm: dict[str, list[AlgebraMatch]] = {}
            for m_item in res_l or []:
                by_norm.setdefault(
                    _iso_normalize_algebra(m_item.algebra), []
                ).append(m_item)
            tot_raw_cache[c_sub] = (act_v, by_norm)
            return (act_v, by_norm)

        def _get_plus_raw(
            c_sub: int,
        ) -> tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]:
            """Identify candidate algebras for `chi_plus - c_sub`.

            Args:
                c_sub (int): Integer Cartan constant subtracted from
                    `chi_plus`.

            Returns:
                tuple[list[sp.Symbol], dict[str, list[AlgebraMatch]]]: Active
                continuous fugacities and candidate matches grouped by
                isomorphism-normalized algebra string.
            """
            if c_sub in plus_raw_cache:
                return plus_raw_cache[c_sub]
            poly_s = sp.expand(chi_plus - c_sub)
            act_v = [
                v
                for v in cont_vars
                if v in getattr(poly_s, "free_symbols", set())
            ]
            if (
                not act_v
                or d_plus - c_sub <= 0
                or _cartan_constant_term(poly_s, act_v) <= 0
            ):
                plus_raw_cache[c_sub] = (act_v, {})
                return (act_v, {})
            res_l = identify_algebra(
                poly_s,
                source_fugacities=act_v,
                depth=max(use_depth, 2),
                nodes=None,
                allow_inverses=allow_inverses,
                orthosymplectic=False,
                return_all=True,
                _full_series=None,
                warn=False,
            )
            by_norm: dict[str, list[AlgebraMatch]] = {}
            for m_item in res_l or []:
                by_norm.setdefault(
                    _iso_normalize_algebra(m_item.algebra), []
                ).append(m_item)
            plus_raw_cache[c_sub] = (act_v, by_norm)
            return (act_v, by_norm)

        def _check_tot_match(
            c_tot: int,
            g_rem_norm: str,
            c_plus: int,
            c_minus: int,
            has_outer_rem: bool,
        ) -> bool:
            """Check whether `chi_tot - c_tot` matches `g_rem_norm`.

            Args:
                c_tot (int): Total Cartan constant subtracted from `chi_tot`.
                g_rem_norm (str): Expected isomorphism-normalized remainder
                    algebra label.
                c_plus (int): Constant subtracted from the `Z_2`-even sector.
                c_minus (int): Constant subtracted from the `Z_2`-odd sector.
                has_outer_rem (bool): Whether the remainder includes an outer
                    automorphism contribution.

            Returns:
                bool: `True` if at least one candidate match passes the `Z_2`
                split and higher-order character checks, and `False`
                otherwise.
            """
            act_v_t, by_norm_t = _get_tot_raw(c_tot)
            m_list = by_norm_t.get(g_rem_norm)
            if not m_list:
                return False
            for m_t in m_list:
                if not _valid_full_rank_z2_split(
                    m_t, act_v_t, c_plus, c_minus, has_outer_rem
                ):
                    continue
                if (
                    c_tot > 0
                    and h_tot_checks
                    and not _valid_poly_list_under_match(
                        m_t, act_v_t, h_tot_checks
                    )
                ):
                    continue
                return True
            return False

        def _check_plus_match(
            c_plus: int,
            c_minus: int,
            man_rem_str: str,
        ) -> int:
            """Score consistency of `chi_plus - c_plus` with `man_rem_str`.

            Args:
                c_plus (int): Constant subtracted from `chi_plus`.
                c_minus (int): Constant subtracted from `chi_minus`.
                man_rem_str (str): Expected manifest remainder algebra label.

            Returns:
                int: Match tier `2` for an unpeeled match (`c_plus == 0` and
                `c_minus == 0`), `1` for a peeled or rank-reduced match, or
                `0` if incompatible.
            """
            if d_plus - c_plus <= 0 or d_minus - c_minus < 0:
                return 0
            poly_p = sp.expand(chi_plus - c_plus)
            act_v_p = [
                v
                for v in cont_vars
                if v in getattr(poly_p, "free_symbols", set())
            ]
            man_facs = [
                f.strip() for f in man_rem_str.split("+") if f.strip()
            ]
            man_ss_list = [f for f in man_facs if f != "U1"]
            m_u1 = len(man_facs) - len(man_ss_list)
            is_unpeeled = c_plus == 0 and c_minus == 0

            if not act_v_p:
                if not man_ss_list:
                    return 2 if is_unpeeled else 1
                if not plus_active_vars or use_depth >= 4:
                    return 1
                return 0

            if not man_ss_list:
                return 0
            r_ss = sum(rank_of(f) for f in man_ss_list)
            m_keep = max(0, min(m_u1, len(act_v_p) - r_ss))
            m_drop = m_u1 - m_keep
            c_query = c_plus + m_drop
            target_norm = _iso_normalize_algebra(
                " + ".join(man_ss_list + ["U1"] * m_keep)
            )
            cache_k = (c_query, c_minus, target_norm)
            if cache_k not in plus_ver_cache:
                act_v_q, by_norm_p = _get_plus_raw(c_query)
                m_list = by_norm_p.get(target_norm, [])
                if not m_list:
                    plus_ver_cache[cache_k] = False
                else:
                    non_ab = [
                        m_i
                        for m_i in m_list
                        if any(
                            p.strip() != "U1"
                            for p in m_i.manifest_algebra.split("+")
                            if p.strip()
                        )
                    ]
                    check_pool = non_ab if non_ab else m_list
                    p_checks: list[tuple[sp.Expr, bool, bool]] = [
                        (sp.expand(chi_minus - c_minus), True, True)
                    ]
                    for ck_p, ck_m in higher_z2_terms:
                        if ck_p != 0:
                            p_checks.append((ck_p, is_hs_z2, False))
                        if ck_m != 0:
                            p_checks.append((ck_m, is_hs_z2, False))
                    plus_ver_cache[cache_k] = any(
                        _valid_poly_list_under_match(m_i, act_v_q, p_checks)
                        for m_i in check_pool
                    )
            if not plus_ver_cache[cache_k]:
                return 0
            return 2 if is_unpeeled else 1

        comp_first_cache: dict[tuple[int, int, str], list[AlgebraMatch]] = {}
        comp_all_cache: dict[tuple[int, int, str], list[AlgebraMatch]] = {}
        g_pm_cache: dict[tuple[str, str], list[np.ndarray] | None] = {}
        adj_rep_cache: dict[str, Representation] = {}

        def _flatten_rep_sum(
            rep_map: Any,
        ) -> dict[tuple[int, ...], int] | None:
            """Convert a `RepSum` mapping to flat Dynkin-label multiplicities.

            Args:
                rep_map (Any): Representation multiplicity mapping.

            Returns:
                dict[tuple[int, ...], int] | None: Non-zero multiplicity map
                keyed by flat integer Dynkin tuples, or `None` if invalid.
            """
            out: dict[tuple[int, ...], int] = {}
            for hw_k, mult_v in rep_map.items():
                if not isinstance(
                    mult_v, (int, float, sp.Integer, sp.Rational)
                ):
                    return None
                if mult_v < 0 or int(mult_v) != mult_v:
                    return None
                m_int = int(mult_v)
                if m_int == 0:
                    continue
                flat_hw = (
                    tuple(int(x) for part in hw_k for x in part)
                    if hw_k and isinstance(hw_k[0], tuple)
                    else tuple(int(x) for x in hw_k)
                )
                out[flat_hw] = out.get(flat_hw, 0) + m_int
            return out

        def _get_comp_matches(
            j_idx: int,
            c_j: int,
            target_j: str,
            full: bool,
        ) -> list[AlgebraMatch]:
            """Identify `target_j` on disconnected `chi_plus` component `j_idx`.

            Args:
                j_idx (int): Component index in `plus_comps`.
                c_j (int): Cartan constant assigned to component `j_idx`.
                target_j (str): Normalized semisimple algebra string.
                full (bool): Whether to request all subalgebra embeddings.

            Returns:
                list[AlgebraMatch]: Matching `AlgebraMatch` instances.
            """
            ck = (j_idx, c_j, target_j)
            comp_d = 2 if (use_depth == 1 and "+" in target_j) else use_depth
            if not full:
                if ck not in comp_first_cache:
                    v_c, p_nc, _ = plus_comps[j_idx]
                    m_one = identify_algebra(
                        sp.expand(p_nc + c_j),
                        source_fugacities=v_c,
                        depth=comp_d,
                        nodes=[target_j],
                        allow_inverses=allow_inverses,
                        orthosymplectic=False,
                        return_all=False,
                        _full_series=None,
                        warn=False,
                    )
                    comp_first_cache[ck] = (
                        [m_one]
                        if (
                            m_one is not None
                            and _iso_normalize_algebra(m_one.algebra)
                            == target_j
                        )
                        else []
                    )
                return comp_first_cache[ck]
            if ck not in comp_all_cache:
                if not _get_comp_matches(j_idx, c_j, target_j, False):
                    comp_all_cache[ck] = []
                else:
                    v_c, p_nc, _ = plus_comps[j_idx]
                    res_all = identify_algebra(
                        sp.expand(p_nc + c_j),
                        source_fugacities=v_c,
                        depth=comp_d,
                        nodes=[target_j],
                        allow_inverses=allow_inverses,
                        orthosymplectic=False,
                        return_all=True,
                        _full_series=None,
                        warn=False,
                    )
                    comp_all_cache[ck] = [
                        m_i
                        for m_i in (res_all or [])
                        if _iso_normalize_algebra(m_i.algebra) == target_j
                    ]
            return comp_all_cache[ck]

        def _verify_multicomp_unpeeled(
            chosen_sorted: list[
                tuple[str, int, int, str, tuple[int, ...] | None, str]
            ],
            r0: int,
        ) -> bool | None:
            """Verify unpeeled candidate via composed component projections.

            Args:
                chosen_sorted (list): Selected simple `Z_2`-graded blocks.
                r0 (int): Count of ungraded abelian `U1` factors.

            Returns:
                bool | None: `True` if verified, `False` if incompatible, or
                `None` if ineligible for multi-component projection checks.
            """
            if not plus_comps:
                return None
            block_ss: list[list[str]] = []
            m_u1_b = 0
            for blk in chosen_sorted:
                b_norm = _iso_normalize_algebra(blk[3])
                b_parts = [f.strip() for f in b_norm.split("+") if f.strip()]
                b_s = [f for f in b_parts if f != "U1"]
                if not b_s:
                    return None
                block_ss.append(b_s)
                m_u1_b += len(b_parts) - len(b_s)
            man_ss_ord = [f for b_s in block_ss for f in b_s]
            blk_of_fac = [
                b_i for b_i, b_s in enumerate(block_ss) for _ in b_s
            ]
            m_u1_tot = m_u1_b + r0
            r_ss_tot = sum(rank_of(f) for f in man_ss_ord)
            full_cartan = (
                m_u1_tot == 0
                and r_ss_tot == len(plus_active_vars)
                and sum(rank_of(blk[0]) for blk in chosen_sorted) + r0
                == len(cont_vars)
            )
            if use_depth < 3 and not full_cartan:
                return None
            if max(0, min(m_u1_tot, len(plus_active_vars) - r_ss_tot)) > 0:
                return None
            c_rem = const_plus - m_u1_tot
            if r_ss_tot > c_rem or d_plus - m_u1_tot <= 0:
                return False

            k_comp = len(plus_comps)
            n_fac = len(man_ss_ord)
            f_dims = [dim_of(f) for f in man_ss_ord]
            f_ranks = [rank_of(f) for f in man_ss_ord]
            fac_col_off: list[int] = []
            acc_r = 0
            for rk_f in f_ranks:
                fac_col_off.append(acc_r)
                acc_r += rk_f

            valid_assigns: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
            cur_asg = [0] * n_fac

            def _enum_assign(idx_f: int) -> None:
                """Backtrack factor-to-component assignments at `idx_f`.

                Args:
                    idx_f (int): Current factor index in `man_ss_ord`.
                """
                if idx_f == n_fac:
                    c_vec: list[int] = []
                    c_sum = sum(
                        f_dims[i] for i in range(n_fac) if cur_asg[i] == 0
                    )
                    for j_c in range(k_comp):
                        d_j = sum(
                            f_dims[i]
                            for i in range(n_fac)
                            if cur_asg[i] == j_c + 1
                        )
                        r_j = sum(
                            f_ranks[i]
                            for i in range(n_fac)
                            if cur_asg[i] == j_c + 1
                        )
                        if r_j == 0:
                            return
                        c_j = d_j - plus_comps[j_c][2]
                        if c_j < r_j:
                            return
                        c_vec.append(c_j)
                        c_sum += c_j
                    if c_sum == c_rem:
                        valid_assigns.append((tuple(cur_asg), tuple(c_vec)))
                    return
                lo_b = 0 if c_rem > r_ss_tot else 1
                if (
                    idx_f > 0
                    and blk_of_fac[idx_f] == blk_of_fac[idx_f - 1]
                    and man_ss_ord[idx_f] == man_ss_ord[idx_f - 1]
                ):
                    lo_b = max(lo_b, cur_asg[idx_f - 1])
                for b_id in range(lo_b, k_comp + 1):
                    cur_asg[idx_f] = b_id
                    _enum_assign(idx_f + 1)

            _enum_assign(0)
            if not valid_assigns:
                return False

            p_checks_mc: list[tuple[sp.Expr, bool, bool]] = [
                (chi_minus, True, True)
            ]
            for ck_p, ck_m in higher_z2_terms:
                if ck_p != 0:
                    p_checks_mc.append((ck_p, is_hs_z2, False))
                if ck_m != 0:
                    p_checks_mc.append((ck_m, is_hs_z2, False))

            block_pms_list: list[tuple[str, int, int, list[np.ndarray]]] = []
            b_col = 0
            for blk, b_s in zip(chosen_sorted, block_ss, strict=True):
                g_b = canonicalize_algebra(blk[0])
                k_b = " + ".join(b_s)
                r_kb = sum(rank_of(f) for f in b_s)
                pm_key = (g_b, k_b)
                if pm_key not in g_pm_cache:
                    try:
                        p_raw = projection_matrix(g_b, k_b, return_all=True)
                        g_pm_cache[pm_key] = [
                            np.asarray(m_p, dtype=int) for m_p in p_raw
                        ]
                    except ValueError:
                        g_pm_cache[pm_key] = None
                pms_b = g_pm_cache[pm_key]
                if not pms_b:
                    return None
                block_pms_list.append((g_b, b_col, r_kb, pms_b))
                b_col += r_kb

            def _test_match_tuple(
                asg: tuple[int, ...],
                m_tup: tuple[AlgebraMatch, ...],
            ) -> bool | None:
                """Verify composed `G -> K -> H` projection on `m_tup`.

                Args:
                    asg (tuple[int, ...]): Factor-to-component bucket tuple.
                    m_tup (tuple[AlgebraMatch, ...]): Component matches.

                Returns:
                    bool | None: `True` if verified, `False` if rejected, or
                    `None` if fallback is required.
                """
                h_parts: list[str] = []
                h_ranks: list[int] = []
                for m_j in m_tup:
                    h_j = canonicalize_algebra(m_j.manifest_algebra)
                    if any(
                        p.strip() == "U1" for p in h_j.split("+") if p.strip()
                    ):
                        return None
                    h_parts.append(h_j)
                    h_ranks.append(rank_of(h_j))
                h_str = " + ".join(h_parts)
                r_h_tot = sum(h_ranks)
                y_all = [
                    sp.Symbol(f"y{idx + 1}", positive=True)
                    for idx in range(r_h_tot)
                ]
                p_k2h = np.zeros((r_h_tot, r_ss_tot), dtype=int)
                comb_map: dict[sp.Symbol, sp.Expr] = {}
                y_off = 0
                for j_c, m_j in enumerate(m_tup):
                    r_hj = h_ranks[j_c]
                    y_sl = y_all[y_off : y_off + r_hj]
                    n2y = {
                        t_s.name: y_n
                        for t_s, y_n in zip(
                            m_j.target_fugacities, y_sl, strict=True
                        )
                    }
                    for s_v, e_v in m_j.mapping.items():
                        sub_y = {
                            s_f: n2y[s_f.name]
                            for s_f in getattr(e_v, "free_symbols", set())
                            if s_f.name in n2y
                        }
                        comb_map[s_v] = e_v.subs(sub_y)
                    if (
                        "projection_matrix" in m_j
                        and m_j["projection_matrix"] is not None
                    ):
                        p_j = np.asarray(m_j["projection_matrix"], dtype=int)
                    else:
                        try:
                            p_j = np.asarray(
                                projection_matrix(m_j.algebra, h_parts[j_c]),
                                dtype=int,
                            )
                        except ValueError:
                            return None
                    pairs_j = sorted(
                        [
                            (i_f, man_ss_ord[i_f])
                            for i_f in range(n_fac)
                            if asg[i_f] == j_c + 1
                        ],
                        key=lambda pr: pr[1],
                    )
                    loc_c = 0
                    for orig_i, _ in pairs_j:
                        w_f = f_ranks[orig_i]
                        g_c = fac_col_off[orig_i]
                        p_k2h[y_off : y_off + r_hj, g_c : g_c + w_f] = p_j[
                            :, loc_c : loc_c + w_f
                        ]
                        loc_c += w_f
                    y_off += r_hj

                m_comb = AlgebraMatch(
                    {
                        "algebra": _iso_normalize_algebra(
                            " + ".join(man_ss_ord)
                        ),
                        "manifest_algebra": h_str,
                        "mapping": comb_map,
                    },
                    source_fugacities=plus_active_vars,
                    target_fugacities=y_all,
                )
                if not _valid_poly_list_under_match(
                    m_comb, plus_active_vars, p_checks_mc
                ):
                    return False

                try:
                    tot_y = sp.expand(chi_tot.subs(comb_map))
                    tot_rep = character_decomposition(tot_y, y_all, h_str)
                except (ValueError, ZeroDivisionError):
                    return False
                tot_flat = _flatten_rep_sum(tot_rep)
                if tot_flat is None:
                    return False

                rs_h = RootSpace(h_str)
                per_blk_opts: list[list[dict[tuple[int, ...], int]]] = []
                for g_b, b_c, r_kb, pms_b in block_pms_list:
                    if g_b not in adj_rep_cache:
                        adj_rep_cache[g_b] = irrep(
                            g_b, adjoint_highest_weight(g_b)
                        )
                    p_kb_h = p_k2h[:, b_c : b_c + r_kb]
                    seen_d: list[dict[tuple[int, ...], int]] = []
                    for pm_b in pms_b:
                        dec_b = decompose_irrep_by_projection(
                            adj_rep_cache[g_b], rs_h, p_kb_h @ pm_b
                        )
                        fl_b = _flatten_rep_sum(dec_b)
                        if fl_b is not None and fl_b not in seen_d:
                            seen_d.append(fl_b)
                    if not seen_d:
                        return False
                    per_blk_opts.append(seen_d)

                zero_hw = (0,) * r_h_tot
                for opt_comb in itertools.product(*per_blk_opts):
                    merged: dict[tuple[int, ...], int] = {}
                    if r0 > 0:
                        merged[zero_hw] = r0
                    for d_part in opt_comb:
                        for hw_k, m_v in d_part.items():
                            merged[hw_k] = merged.get(hw_k, 0) + m_v
                    if merged == tot_flat:
                        return True
                return False

            for asg, c_vec in valid_assigns:
                t_norms = [
                    _iso_normalize_algebra(
                        " + ".join(
                            man_ss_ord[i]
                            for i in range(n_fac)
                            if asg[i] == j_c + 1
                        )
                    )
                    for j_c in range(k_comp)
                ]
                first_lists = [
                    _get_comp_matches(j_c, c_vec[j_c], t_norms[j_c], False)
                    for j_c in range(k_comp)
                ]
                if any(not fl for fl in first_lists):
                    continue
                first_tup = tuple(fl[0] for fl in first_lists)
                res_1 = _test_match_tuple(asg, first_tup)
                if res_1 is None:
                    return None
                if res_1:
                    return True
                full_lists = [
                    _get_comp_matches(j_c, c_vec[j_c], t_norms[j_c], True)
                    for j_c in range(k_comp)
                ]
                for m_tup in itertools.product(*full_lists):
                    if m_tup == first_tup:
                        continue
                    res_k = _test_match_tuple(asg, m_tup)
                    if res_k is None:
                        return None
                    if res_k:
                        return True
            return False

        verified: list[
            tuple[
                tuple,
                str,
                str,
                list[tuple[str, int, int, str, tuple[int, ...] | None, str]],
                int,
            ]
        ] = []
        matched_unpeeled: set[int] = set()
        for c_idx, (
            base_key,
            g_str,
            man_str,
            chosen_sorted,
            r0,
        ) in enumerate(ranked_base):
            mc_ok = _verify_multicomp_unpeeled(chosen_sorted, r0)
            if mc_ok is False:
                continue
            if mc_ok is True:
                m_tier_0 = 2
            else:
                has_outer_0 = any(b[5] == "outer" for b in chosen_sorted)
                g_norm_0 = _iso_normalize_algebra(g_str)
                if not _check_tot_match(0, g_norm_0, 0, 0, has_outer_0):
                    continue
                m_tier_0 = _check_plus_match(0, 0, man_str)
                if m_tier_0 == 0:
                    continue
            matched_unpeeled.add(c_idx)
            comb_key = (-2, -m_tier_0, *base_key)
            verified.append((comb_key, g_str, man_str, chosen_sorted, r0))
            if m_tier_0 == 2 and not return_all:
                break

        allow_peels = use_depth <= 2 or len(cont_vars) <= 2
        if allow_peels and (return_all or not verified):
            for c_idx, (
                base_key,
                g_str,
                man_str,
                chosen_sorted,
                r0,
            ) in enumerate(ranked_base):
                if c_idx in matched_unpeeled:
                    continue
                best_m = 0
                for (
                    c_tot,
                    g_rem_norm,
                    c_plus,
                    c_minus,
                    man_rem_str,
                    has_outer_rem,
                ) in _enumerate_block_peels(
                    g_str, man_str, chosen_sorted, r0
                )[1:]:
                    if not _check_tot_match(
                        c_tot, g_rem_norm, c_plus, c_minus, has_outer_rem
                    ):
                        continue
                    m_tier = _check_plus_match(c_plus, c_minus, man_rem_str)
                    if m_tier == 0:
                        continue
                    best_m = m_tier
                    break
                if best_m == 0:
                    continue
                comb_key = (-1, -best_m, *base_key)
                verified.append((comb_key, g_str, man_str, chosen_sorted, r0))

        verified.sort(key=lambda x: x[0])
        return verified

    max_depth = max(1, int(depth))
    first_depth = min(max_depth, 2)
    ranked = _evaluate_at_depth(first_depth)
    if not ranked and max_depth >= 3:
        ranked = _evaluate_at_depth(3)
    if not ranked and max_depth >= 3:
        ranked = _evaluate_at_depth(4)
    if not ranked:
        return [] if return_all else None

    candidate_summaries = [
        {
            "algebra": g_s,
            "manifest_algebra": m_s,
            "d_plus": d_plus,
            "d_minus": d_minus,
        }
        for _, g_s, m_s, _, _ in ranked
    ]

    src_list = list(cont_vars) + [w_sym]
    match_objects: list[AlgebraMatch] = []
    for _, g_str, man_str, chosen_sorted, r0 in ranked:
        has_outer = any(b[5] == "outer" for b in chosen_sorted)
        if not has_outer:
            s_full: list[int] = []
            for b in chosen_sorted:
                if b[4] is not None:
                    s_full.extend(b[4])
            s_full.extend([0] * r0)
            r_tot = len(s_full)
            if target_fugacities and len(target_fugacities) >= r_tot:
                t_vars = [
                    sp.Symbol(v) if isinstance(v, str) else v
                    for v in target_fugacities[:r_tot]
                ]
            else:
                t_vars = [sp.Symbol(f"y{i + 1}") for i in range(r_tot)]
            spec_map = {
                t_vars[i]: (w_sym if s_full[i] else sp.Integer(1))
                for i in range(r_tot)
            }
            z2_grad: tuple[int, ...] | None = tuple(s_full)
        else:
            t_vars = [w_sym]
            spec_map = {}
            z2_grad = None

        branch_str = f"{g_str} -> {man_str}" if man_str != g_str else g_str
        m_obj = AlgebraMatch(
            {
                "config": man_str,
                "subalgebra": man_str,
                "manifest_algebra": man_str,
                "parent": g_str,
                "branching": branch_str,
                "mapping": {},
                "inverse_map": spec_map,
                "specialization_map": spec_map,
                "non_invertible_specialization": True,
                "depth": 4 if man_str != g_str else 1,
                "unrefinement": True,
                "orthosymplectic": True,
                "d_plus": d_plus,
                "d_minus": d_minus,
                "z2_grading": z2_grad,
                "candidates": candidate_summaries,
            },
            source_fugacities=src_list,
            target_fugacities=t_vars,
        )
        match_objects.append(m_obj)
        if not return_all:
            break

    if verbose and match_objects:
        top_m = match_objects[0]
        print(
            f"Hybrid Orthosymplectic Match Found: {top_m.algebra} "
            f"(manifest: {top_m.manifest_algebra}) "
            f"from ({d_plus}, {d_minus})"
        )

    return match_objects if return_all else match_objects[0]


# Default candidate parent rank slack (k + 4), minimum floor (8, covering E_8),
# and abelian U(1) cap when `nodes` is omitted in `identify_algebra`.
_IDENTIFY_RANK_SLACK: int = 4
_IDENTIFY_MIN_MAX_RANK: int = 8
_IDENTIFY_DEFAULT_MAX_U1: int = 4

# Maximum visited `(subalgebra, projection)` states expanded per parent algebra
# during Depth-3 branching BFS, bounding multi-factor branching blow-up while
# covering ADE and exceptional chains up to 4 steps (`len(path) <= 5`).
_IDENTIFY_DEPTH3_MAX_BFS_STATES: int = 64

# Maximum Cartesian specialization tuples `|pool|^r_active` evaluated per
# candidate in Depth-4 unrefinement search to keep prime pre-filtering fast.
_IDENTIFY_DEPTH4_MAX_POOL_COMBINATIONS: int = 2_000_000


def identify_algebra(
    expr,
    source_fugacities=None,
    target_fugacities=None,
    depth: int = 3,
    nodes=None,
    allow_inverses: bool = False,
    return_all: bool = False,
    verbose: bool = False,
    power: int | float | None = None,
    use_pl: bool = False,
    orthosymplectic: bool = False,
    _full_series: tuple | None = None,
    warn: bool = True,
):
    """Identify Lie algebra and evaluate fugacity isomorphism map.

    Identifies the Lie algebra `g` associated with a character
    polynomial `chi(z)` (or a full Hilbert series, from which the `t` or
    `t^2` adjoint coefficient is extracted) and evaluates the isomorphism
    mapping from source fugacities `z_i` to fundamental-weight target
    fugacities `y_j`.

    The algorithm evaluates the adjoint dimension `d = chi(1, ..., 1)`
    and traverses up to four computational depths:
    - Depth 1: Simple Lie algebra isomorphisms where `rank(g) = k`.
    - Depth 2: Semisimple direct sum isomorphisms with `sum_i rank(g_i) = k`.
    - Depth 3: Subalgebra branching embeddings `H <= G` where
      `rank(G) > k` and `rank(H) = k`, discovered via
      breadth-first search of projection matrices without representation
      peeling.
    - Depth 4: Partial unrefinements mapping higher-rank representations to
      `k` fugacities via combinatorial assignment over
      `{z_i} union {1} union {z_i**(-1)}`.

    When `orthosymplectic=True` (or when `nodes` is an orthosymplectic
    `Quiver`, or `expr` is a linear Z_2-graded character `d_+ + d_- * w`
    or hybrid character `chi_+(z) + w * chi_-(z)` in the Z_2 fugacity `w`
    satisfying `w^2 = 1`), the algorithm decomposes `(d_+, d_-)` across
    all inner and outer Z_2 involutions of reductive Lie algebras
    `g = g_+ (+) g_-` and cross-verifies any continuous Cartan characters
    to identify both the full global symmetry algebra `algebra` (`g`) and
    the Z_2-even subalgebra `manifest_algebra` (`g_+`).

    Args:
        expr (sympy.Expr | SeriesResult): Character polynomial expanded in
            source fugacities, or a full Hilbert series.
        source_fugacities (list | str | None, optional): Sequence of symbolic or
            string variables defining the source fugacity basis. If `None`,
            auto-detected from `expr`.
        target_fugacities (list | str, optional): Sequence of target symbolic or
            string variables (or a prefix such as `"y"`) to receive the mapped
            fundamental-weight coordinates. Defaults to `[y_1, ..., y_k]`.
        depth (int, optional): Search depth cutoff (1 to 4). Defaults to 3.
        nodes (int or Quiver, optional): Quiver node count or Quiver instance
            used to physically bound maximal flavor rank and `U(1)`
            multiplicity.
        allow_inverses (bool, optional): If True, admits inverse monomials
            `z_i**(-1)` into Depth 4 unrefinement pools. Defaults to False.
        return_all (bool, optional): If True, returns a list of all matching
            configurations rather than the singular primary match. Defaults
            to False.
        verbose (bool, optional): If True, prints execution diagnostics across
            search depths. Defaults to False.
        power (int | float | None, optional): Explicit `t`-degree from which to
            extract the adjoint character when `expr` is a graded series.
            Defaults to `None`.
        use_pl (bool, optional): If `True` and `expr` is a Hilbert series,
            extracts the spin-1 generator character from the Plethystic
            Logarithm `PL[HS]` to remove symmetric products of lower-degree
            free hypermultiplets. Defaults to `False`.
        orthosymplectic (bool, optional): If `True`, treats the input as a
            Z_2-graded orthosymplectic spin-1 character `d_+ + d_- * w`
            (`w^2 = 1`) and identifies `algebra` and `manifest_algebra` via
            Z_2 root-system involutions. Auto-enabled when `nodes` contains
            `SO` or `USp` nodes or when the character is linear in `w`.
            Defaults to `False`.
        _full_series (tuple | None, optional): Internal tuple
            `(series_expr, g_var, adj_deg)` used to orthogonalize `u(1)`
            fugacities against higher-order series terms. Defaults to `None`.
        warn (bool, optional): Whether to emit an `MqtoolsWarning` when
            returning a Depth 4 unrefined match without higher-order
            character validation. Defaults to `True`.

    Returns:
        AlgebraMatch | list[AlgebraMatch] | None: `AlgebraMatch` dictionary
        containing algebra classification, target coordinate mapping, and
        branching metadata, or a list of `AlgebraMatch` dictionaries if
        `return_all=True`. Returns `None` (or `[]` when `return_all=True`) if
        unmatched.

    Raises:
        TypeError: If `expr` is a dictionary, sequence, or unsupported type.
        ValueError: If `expr` is an empty or invalid symbolic string.
    """
    from mqtools.hilbert_series.result import SeriesResult

    if isinstance(expr, SeriesResult) and expr.expr.has(expr.grading_var):
        return expr.identify_algebra(
            source_fugacities=source_fugacities,
            target_fugacities=target_fugacities,
            depth=depth,
            nodes=nodes,
            allow_inverses=allow_inverses,
            return_all=return_all,
            verbose=verbose,
            power=power,
            use_pl=use_pl,
            orthosymplectic=orthosymplectic,
            warn=warn,
        )

    is_osp = bool(orthosymplectic) or _is_orthosymplectic_quiver(nodes)
    raw_expr = expr.expr if isinstance(expr, SeriesResult) else expr

    if isinstance(raw_expr, (dict, sp.Dict, list, tuple, set)):
        raise TypeError(
            f"identify_algebra expects a SymPy expression or SeriesResult, "
            f"got {type(raw_expr).__name__}."
        )
    if isinstance(raw_expr, str):
        s_expr = raw_expr.strip()
        if not s_expr:
            raise ValueError(
                "Empty expression string passed to identify_algebra."
            )
        try:
            raw_expr = sp.sympify(s_expr)
        except (sp.SympifyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid symbolic expression passed to identify_algebra: "
                f"{raw_expr!r}"
            ) from exc
    elif not isinstance(raw_expr, (sp.Expr, int, float, np.number)):
        raise TypeError(
            f"identify_algebra expects a SymPy expression or SeriesResult, "
            f"got {type(raw_expr).__name__}."
        )

    t_syms = [
        s for s in getattr(raw_expr, "free_symbols", set()) if s.name == "t"
    ]
    if t_syms:
        return SeriesResult(raw_expr, grading_var=t_syms[0]).identify_algebra(
            source_fugacities=source_fugacities,
            target_fugacities=target_fugacities,
            depth=depth,
            nodes=nodes,
            allow_inverses=allow_inverses,
            return_all=return_all,
            verbose=verbose,
            power=power,
            use_pl=use_pl,
            orthosymplectic=orthosymplectic,
            warn=warn,
        )

    expr = raw_expr

    # 0. Input sanitization & variable extraction
    if source_fugacities is None:
        vars_source_found = _coerce_character_fugacities(None, 0, expr=expr)
    elif isinstance(source_fugacities, str):
        vars_source_found = _coerce_character_fugacities(
            source_fugacities, 0, expr=expr
        )
    else:
        free_by_name = {s.name: s for s in getattr(expr, "free_symbols", set())}
        vars_source_found = [
            free_by_name.get(v, sp.Symbol(v))
            if isinstance(v, str)
            else free_by_name.get(v.name, v)
            if isinstance(v, sp.Symbol)
            else v
            for v in source_fugacities
            if str(v) != "t"
        ]
    vars_source_found = sorted(vars_source_found, key=lambda x: str(x))
    k = len(vars_source_found)

    # Filter auxiliary series parameter t if present
    for t_s in [
        s for s in getattr(expr, "free_symbols", set()) if s.name == "t"
    ]:
        if "t" not in [str(v) for v in vars_source_found]:
            expr = expr.subs(t_s, 1)

    expr = sp.expand(expr)
    expr = expr.xreplace(
        {
            c: int(round(float(c)))
            for c in expr.atoms(sp.Float)
            if abs(c - round(float(c))) < 1e-9
        }
    )

    w_sym = _detect_z2_omega_symbol(
        expr, vars_source_found, is_osp, _full_series
    )
    if w_sym is not None:
        from mqtools.hilbert_series.utils.utils import omega_z2_replace

        cont_vars = [v for v in vars_source_found if v != w_sym]
        z2_res = omega_z2_replace(expr, w_sym)
        reduced = sp.expand(z2_res.expr if hasattr(z2_res, "expr") else z2_res)
        chi_plus = sp.expand(reduced.subs(w_sym, 0))
        chi_minus = sp.expand(sp.expand(reduced - chi_plus).coeff(w_sym, 1))
        if sp.expand(chi_plus + w_sym * chi_minus - reduced) == 0:
            active_cont = (
                getattr(chi_plus, "free_symbols", set())
                | getattr(chi_minus, "free_symbols", set())
            ) & set(cont_vars)
            if not active_cont:
                if chi_minus != 0 or is_osp:
                    w_only = [w_sym] if w_sym in vars_source_found else []
                    osp_res = _identify_algebra_orthosymplectic(
                        reduced,
                        w_only,
                        target_fugacities=target_fugacities,
                        nodes=nodes,
                        return_all=return_all,
                        verbose=verbose,
                    )
                    if osp_res is not _OSP_NOT_APPLICABLE:
                        return osp_res
                else:
                    expr = chi_plus
                    vars_source_found = cont_vars
                    k = len(vars_source_found)
                    if _full_series is not None:
                        full_e, g_v, adj_d = _full_series
                        full_z2 = omega_z2_replace(full_e, w_sym).expr
                        _full_series = (
                            sp.expand(full_z2.subs(w_sym, 1)),
                            g_v,
                            adj_d,
                        )
            elif chi_minus == 0:
                expr = chi_plus
                vars_source_found = cont_vars
                k = len(vars_source_found)
                is_osp = False
                if _full_series is not None:
                    full_e, g_v, adj_d = _full_series
                    full_z2 = omega_z2_replace(full_e, w_sym).expr
                    _full_series = (
                        sp.expand(full_z2.subs(w_sym, 1)),
                        g_v,
                        adj_d,
                    )
            else:
                hyb_res = _identify_algebra_hybrid_orthosymplectic(
                    chi_plus,
                    chi_minus,
                    w_sym,
                    cont_vars,
                    target_fugacities=target_fugacities,
                    depth=depth,
                    nodes=nodes,
                    allow_inverses=allow_inverses,
                    return_all=return_all,
                    verbose=verbose,
                    full_series=_full_series,
                )
                if hyb_res is not _OSP_NOT_APPLICABLE:
                    return hyb_res
    elif is_osp:
        osp_res = _identify_algebra_orthosymplectic(
            expr,
            vars_source_found,
            target_fugacities=target_fugacities,
            nodes=nodes,
            return_all=return_all,
            verbose=verbose,
        )
        if osp_res is not _OSP_NOT_APPLICABLE:
            return osp_res
        if k >= 1:
            is_osp = False

    # Dimension evaluation: d = chi(1, ..., 1)
    try:
        d_val = expr.subs(dict.fromkeys(vars_source_found, 1))
        if not d_val.is_number or d_val.has(sp.Symbol):
            from sympy import limit

            for v in vars_source_found:
                d_val = limit(d_val, v, 1)
        d = int(round(float(d_val)))
    except (TypeError, ValueError, ZeroDivisionError):
        # Unresolved extra symbolic parameters or pole at fugacities -> 1.
        d = 0

    if d <= 0:
        if verbose:
            print(f"Error: Evaluated dimension is non-positive (d={d}).")
        return [] if return_all else None

    if verbose:
        print(f"Input Source Rank (found): {k} | Dimension: {d}")

    # Physical rank and U(1) multiplicity bounds from quiver topology
    q_max_rank = _quiver_max_rank_bound(nodes)
    if q_max_rank is not None:
        max_rank = q_max_rank
        max_u1 = max_rank
    elif nodes is not None:
        max_rank = None
        max_u1 = None
    else:
        max_rank = max(k + _IDENTIFY_RANK_SLACK, _IDENTIFY_MIN_MAX_RANK)
        max_u1 = _IDENTIFY_DEFAULT_MAX_U1

    if k == 0:
        series_active_k0: list[sp.Symbol] = []
        if _full_series is not None and not is_osp:
            full_expr_0, g_var_0, _ = _full_series
            series_active_k0 = sorted(
                [
                    s
                    for s in getattr(full_expr_0, "free_symbols", set())
                    if s != g_var_0 and s.name != "t"
                ],
                key=lambda x: str(x),
            )
        if series_active_k0 and len(series_active_k0) >= d and not is_osp:
            vars_source_found = series_active_k0
            k = len(vars_source_found)

    if (
        not is_osp
        and not getattr(expr, "free_symbols", set())
        and expr == sp.Integer(d)
    ):
        cand_fugs_u1 = list(vars_source_found)
        series_active_u1: list[sp.Symbol] = []
        if _full_series is not None:
            full_expr_u1, g_var_u1, _ = _full_series
            series_active_u1 = sorted(
                [
                    s
                    for s in getattr(full_expr_u1, "free_symbols", set())
                    if s != g_var_u1 and s.name != "t"
                ],
                key=lambda x: str(x),
            )
            for sym_a in series_active_u1:
                if sym_a not in cand_fugs_u1:
                    cand_fugs_u1.append(sym_a)

        def _resolve_u1_targets(rank_d: int) -> list[sp.Symbol]:
            """Resolve `rank_d` target fugacity symbols for pure `U1^d`.

            Args:
                rank_d (int): Number of abelian `U1` factors.

            Returns:
                list[sp.Symbol]: Ordered target fugacity symbols of length
                `rank_d`.
            """
            if target_fugacities is None or (
                isinstance(target_fugacities, (list, tuple))
                and len(target_fugacities) == 0
            ):
                return [sp.Symbol(f"y{i + 1}") for i in range(rank_d)]
            if isinstance(target_fugacities, str):
                return _coerce_character_fugacities(target_fugacities, rank_d)
            out_t = [
                sp.Symbol(v) if isinstance(v, str) else v
                for v in target_fugacities
            ]
            if len(out_t) < rank_d:
                out_t = out_t + [
                    sp.Symbol(f"y{i + 1}")
                    for i in range(len(out_t), rank_d)
                ]
            return out_t[:rank_d]

        if len(cand_fugs_u1) == 0 and d in (1, 2):
            req_depth = 1 if d == 1 else 2
            if depth < req_depth:
                return [] if return_all else None
            alg_u1 = "U1" if d == 1 else "U1 + U1"
            t_vars_u1 = _resolve_u1_targets(d)
            m_u1_unrefined = AlgebraMatch(
                {
                    "config": alg_u1,
                    "manifest_algebra": alg_u1,
                    "mapping": {},
                    "depth": req_depth,
                },
                source_fugacities=[],
                target_fugacities=t_vars_u1,
            )
            return [m_u1_unrefined] if return_all else m_u1_unrefined

        if len(cand_fugs_u1) >= d:
            req_depth = 1 if d == 1 else 2
            if depth < req_depth:
                return [] if return_all else None
            alg_u1 = " + ".join(["U1"] * d)
            t_vars_u1 = _resolve_u1_targets(d)
            if len(cand_fugs_u1) == d:
                u1_map: dict[sp.Symbol, sp.Expr] = {
                    cand_fugs_u1[i]: t_vars_u1[i] for i in range(d)
                }
            else:
                exp_rows: list[list[Any]] = []
                seen_rows: set[tuple[Any, ...]] = set()
                if _full_series is not None:
                    from mqtools.hilbert_series.result import (
                        _extract_ascending_terms,
                    )

                    full_expr_u1, g_var_u1, _ = _full_series
                    asc_u1 = _extract_ascending_terms(full_expr_u1, g_var_u1)
                    if not asc_u1:
                        asc_u1 = _extract_ascending_terms(
                            sp.expand(full_expr_u1), g_var_u1
                        )
                    for _, coeff_u1 in asc_u1:
                        c_exp = sp.expand(coeff_u1)
                        for term_u1 in sp.Add.make_args(c_exp):
                            p_dict = term_u1.as_powers_dict()
                            row = tuple(
                                sp.nsimplify(p_dict.get(v, 0), rational=True)
                                for v in cand_fugs_u1
                            )
                            if any(val != 0 for val in row) and (
                                row not in seen_rows
                            ):
                                seen_rows.add(row)
                                exp_rows.append(list(row))
                chosen_idxs: list[int] = []
                if exp_rows:
                    _, piv_cols = sp.Matrix(exp_rows).rref()
                    chosen_idxs = [int(c_idx) for c_idx in piv_cols[:d]]
                if len(chosen_idxs) < d:
                    active_set_u1 = set(series_active_u1)
                    for idx_c, sym_c in enumerate(cand_fugs_u1):
                        if sym_c in active_set_u1 and idx_c not in chosen_idxs:
                            chosen_idxs.append(idx_c)
                            if len(chosen_idxs) == d:
                                break
                if len(chosen_idxs) < d:
                    for idx_c in range(len(cand_fugs_u1)):
                        if idx_c not in chosen_idxs:
                            chosen_idxs.append(idx_c)
                            if len(chosen_idxs) == d:
                                break
                chosen_idxs.sort()
                chosen_map = {
                    idx_c: t_vars_u1[pos]
                    for pos, idx_c in enumerate(chosen_idxs)
                }
                u1_map = {
                    sym_c: chosen_map.get(idx_c, sp.Integer(1))
                    for idx_c, sym_c in enumerate(cand_fugs_u1)
                }

            m_u1_refined = AlgebraMatch(
                {
                    "config": alg_u1,
                    "manifest_algebra": alg_u1,
                    "mapping": u1_map,
                    "depth": req_depth,
                },
                source_fugacities=cand_fugs_u1,
                target_fugacities=t_vars_u1,
            )
            valid_u1 = True
            if _full_series is not None:
                from mqtools.hilbert_series.result import (
                    _extract_ascending_terms,
                )
                from mqtools.hilbert_series.utils.utils import (
                    rewrite_in_fugacities,
                )

                full_e, g_v, adj_d = _full_series
                asc_chk = _extract_ascending_terms(full_e, g_v)
                adj_rat = sp.nsimplify(adj_d, rational=True)
                is_hs_chk = any(d_k == 0 and c_k == 1 for d_k, c_k in asc_chk)
                for d_k, c_k in asc_chk:
                    if d_k <= adj_rat or c_k == 0:
                        continue
                    try:
                        rew_k = rewrite_in_fugacities(c_k, u1_map)
                        rew_e = (
                            rew_k.expr
                            if hasattr(rew_k, "expr")
                            else sp.sympify(rew_k)
                        )
                        if rew_e == 0:
                            continue
                        rs_chk = character_decomposition(
                            rew_e, t_vars_u1, alg_u1
                        )
                        if is_hs_chk and any(
                            isinstance(
                                mv, (int, float, sp.Integer, sp.Rational)
                            )
                            and mv < 0
                            for mv in rs_chk.values()
                        ):
                            valid_u1 = False
                            break
                    except (ValueError, ZeroDivisionError):
                        valid_u1 = False
                        break
            if valid_u1:
                return [m_u1_refined] if return_all else m_u1_refined

    if k == 0:
        if depth < 4:
            return [] if return_all else None
        unrefined_cands = find_lie_algebras_by_dimension(
            d,
            include_u1=True,
            allow_combinations=True,
            max_rank=max_rank,
            max_u1=max_u1,
        )
        if not unrefined_cands:
            return [] if return_all else None

        def _unrefined_sort_key(alg_s: str) -> tuple[int, int, int, str]:
            """Sort unrefined `k == 0` candidates by minimal factor count.

            Args:
                alg_s (str): Candidate reductive Lie algebra string.

            Returns:
                tuple[int, int, int, str]: `(n_factors, u1_count, -rank, alg)`.
            """
            parts = [p.strip() for p in alg_s.split("+") if p.strip()]
            return (
                len(parts),
                parts.count("U1"),
                -rank_of(alg_s),
                alg_s,
            )

        unrefined_cands.sort(key=_unrefined_sort_key)
        cand_summaries_k0 = [
            {"algebra": c_s, "manifest_algebra": c_s, "dimension": d}
            for c_s in unrefined_cands
        ]
        k0_matches: list[AlgebraMatch] = []
        for c_s in unrefined_cands:
            r_tot = rank_of(c_s)
            if target_fugacities and len(target_fugacities) >= r_tot:
                t_vars_k0 = [
                    sp.Symbol(v) if isinstance(v, str) else v
                    for v in target_fugacities[:r_tot]
                ]
            else:
                t_vars_k0 = [sp.Symbol(f"y{i + 1}") for i in range(r_tot)]
            spec_k0 = dict.fromkeys(t_vars_k0, sp.Integer(1))
            k0_matches.append(
                AlgebraMatch(
                    {
                        "config": c_s,
                        "subalgebra": c_s,
                        "manifest_algebra": c_s,
                        "parent": c_s,
                        "mapping": {},
                        "inverse_map": spec_k0,
                        "specialization_map": spec_k0,
                        "non_invertible_specialization": True,
                        "depth": 4,
                        "unrefinement": True,
                        "candidates": cand_summaries_k0,
                    },
                    source_fugacities=[],
                    target_fugacities=t_vars_k0,
                )
            )
            if not return_all:
                break
        from mqtools.utils import _emit_user_warning

        _emit_user_warning(
            f"identify_algebra Depth 4 matched unrefined dimension d={d} "
            f"(`unrefinement=True`) across {len(unrefined_cands)} candidate "
            "algebra(s); pass refined Cartan fugacities or return_all=True "
            "to disambiguate.",
            warn=warn,
            stacklevel=2,
        )
        return k0_matches if return_all else k0_matches[0]

    # Target variable normalization
    if target_fugacities is None or (
        isinstance(target_fugacities, (list, tuple))
        and len(target_fugacities) == 0
    ):
        target_syms = [sp.Symbol(f"y{i + 1}") for i in range(k)]
    elif isinstance(target_fugacities, str):
        target_syms = _coerce_character_fugacities(target_fugacities, k)
    else:
        target_syms = [
            sp.Symbol(v) if isinstance(v, str) else v for v in target_fugacities
        ]
        if len(target_syms) < k:
            target_syms = target_syms + [
                sp.Symbol(f"y{i + 1}") for i in range(len(target_syms), k)
            ]

    def _format_mapping(
        mapping_dict: dict,
        source_fugacities: list[sp.Symbol],
        target_fugacities: list[sp.Symbol],
    ) -> dict:
        """Substitutes temporary target symbols with user target fugacities.

        Args:
            mapping_dict (dict): Raw monomial mapping dictionary.
            source_fugacities (list[sp.Symbol]): Temporary target symbols.
            target_fugacities (list[sp.Symbol]): Final user target symbols.

        Returns:
            dict: Formatted fugacity substitution dictionary.
        """
        sub_map = {
            source_fugacities[j]: target_fugacities[j]
            for j in range(len(source_fugacities))
        }
        return {
            src_var: (
                val_expr.subs(sub_map)
                if hasattr(val_expr, "subs")
                else val_expr
            )
            for src_var, val_expr in mapping_dict.items()
        }

    def _match_sort_key(m: dict) -> tuple[int, int, int, int, int, int, str]:
        """Computes the priority sorting key for an identification match.

        Args:
            m (dict): Candidate `AlgebraMatch` dictionary.

        Returns:
            tuple[int, int, int, int, int, int, str]: Sorting tuple ordering
                matches by tier, negative rank, factor count, branching step
                count, negative dimension, depth, and name.
        """
        d_m = m.get("depth", 4)
        cfg = m.get("config", "")
        r = rank_of(cfg)
        dm = dim_of(cfg)
        branch_str = m.get("branching")
        branch_len = len(branch_str.split(" -> ")) if branch_str else 0
        is_direct_parent = m.get("unrefinement", False) and (
            cfg == m.get("parent")
        )
        if d_m in (1, 2):
            tier = 0
        elif d_m == 3:
            tier = 1
        elif is_direct_parent:
            tier = 2
        else:
            tier = 3
        return (
            tier,
            -r,
            len(cfg.split(" + ")),
            branch_len,
            -dm,
            d_m,
            cfg,
        )

    higher_terms: list[tuple[Any, sp.Expr]] = []
    is_hs_series = False
    if _full_series is not None and not is_osp:
        from mqtools.hilbert_series.result import _extract_ascending_terms

        full_expr_v, g_var_v, adj_deg_v = _full_series
        asc_v = _extract_ascending_terms(full_expr_v, g_var_v)
        if asc_v:
            adj_deg_rat_v = sp.nsimplify(adj_deg_v, rational=True)
            is_hs_series = any(d_k == 0 and c_k == 1 for d_k, c_k in asc_v)
            higher_terms = [
                (d_k, c_k)
                for d_k, c_k in asc_v
                if d_k > adj_deg_rat_v and c_k != 0
            ]

    def _validate_higher_orders(match_res: AlgebraMatch) -> bool:
        """Verify higher-order series coefficients decompose under `match_res`.

        Args:
            match_res (AlgebraMatch): Candidate algebra match dictionary.

        Returns:
            bool: `True` if all higher-order coefficients decompose into valid
                representations (with non-negative multiplicities for Hilbert
                series), `False` otherwise.
        """
        if not higher_terms or match_res.get("unrefinement", False):
            return True
        from mqtools.hilbert_series.utils.utils import rewrite_in_fugacities

        man_alg = match_res.manifest_algebra
        tgt_f = match_res.target_fugacities
        f_map = match_res.mapping
        for _, c_k in higher_terms:
            try:
                rew_k = rewrite_in_fugacities(c_k, f_map)
                rew_expr = (
                    rew_k.expr if hasattr(rew_k, "expr") else sp.sympify(rew_k)
                )
                if rew_expr == 0 or (
                    isinstance(rew_expr, (int, float, sp.Integer, sp.Rational))
                    and not getattr(rew_expr, "free_symbols", set())
                ):
                    if is_hs_series and float(rew_expr) < 0:
                        return False
                    continue
                rep_sum = character_decomposition(rew_expr, tgt_f, man_alg)
                if is_hs_series and any(
                    isinstance(mv, (int, float, sp.Integer, sp.Rational))
                    and mv < 0
                    for mv in rep_sum.values()
                ):
                    return False
            except (ValueError, ZeroDivisionError):
                # Candidate fugacity map fails higher-order Weyl character
                # integrality/positivity or hits a substitution pole.
                return False
        return True

    successful_matches = []
    c0_cartan = _cartan_constant_term(expr, vars_source_found)
    candidate_ranks = [k, c0_cartan] if 0 < c0_cartan < k else [k]

    # Depth 1: Simple Lie algebra isomorphisms
    if depth >= 1:
        for rk in candidate_ranks:
            if verbose:
                print(
                    f"--- Depth 1: Testing simple algebras for "
                    f"rank {rk}, dim {d} ---"
                )
            candidates_d1 = find_lie_algebras_by_dimension(
                d,
                target_rank=rk,
                include_u1=True,
                allow_combinations=False,
            )

            y_vars_k = [sp.Symbol(f"y{i + 1}") for i in range(rk)]
            t_syms_rk = target_syms[:rk]
            for cand in candidates_d1:
                if verbose:
                    print(f"  -> Testing config: {cand}")
                try:
                    tgt_chars = [adjoint_character(cand, y_vars_k).expr]
                    if tgt_chars:
                        mapping = find_fugacity_mapping(
                            expr, vars_source_found, tgt_chars[0], y_vars_k
                        )
                        if mapping is not None:
                            formatted_map = _format_mapping(
                                mapping, y_vars_k, t_syms_rk
                            )
                            match_res = AlgebraMatch(
                                {
                                    "config": cand,
                                    "mapping": formatted_map,
                                    "depth": 1,
                                },
                                source_fugacities=vars_source_found,
                                target_fugacities=t_syms_rk,
                            )
                            if not _validate_higher_orders(match_res):
                                if verbose:
                                    print(
                                        f"    Rejected {cand}: higher-order "
                                        "terms failed character decomposition."
                                    )
                                continue
                            if verbose:
                                print(
                                    f"Match Found with {cand}! "
                                    f"Mapping: {formatted_map}"
                                )
                            successful_matches.append(match_res)
                            if not return_all:
                                return match_res
                except (ValueError, ZeroDivisionError) as e:
                    # Incompatible root-lattice rank or singular monomial map.
                    if verbose:
                        print(f"    Error testing {cand}: {e}")

    # Depth 2: Semisimple direct sum isomorphisms
    if depth >= 2 and (return_all or not successful_matches):
        for rk in candidate_ranks:
            if verbose:
                print(
                    f"--- Depth 2: Testing direct product sums for "
                    f"rank {rk}, dim {d} ---"
                )
            candidates_d2 = [
                c
                for c in find_lie_algebras_by_dimension(
                    d,
                    target_rank=rk,
                    include_u1=True,
                    max_u1=max_u1,
                )
                if " + " in c
            ]

            y_vars_k = [sp.Symbol(f"y{i + 1}") for i in range(rk)]
            t_syms_rk = target_syms[:rk]
            for cand in candidates_d2:
                if verbose:
                    print(f"  -> Testing config: {cand}")
                try:
                    tgt_chars = [adjoint_character(cand, y_vars_k).expr]
                    if tgt_chars:
                        mapping = find_fugacity_mapping(
                            expr, vars_source_found, tgt_chars[0], y_vars_k
                        )
                        if mapping is not None:
                            formatted_map = _format_mapping(
                                mapping, y_vars_k, t_syms_rk
                            )
                            if _full_series is not None and "U1" in cand:
                                formatted_map = _orthogonalize_u1_mapping(
                                    _full_series[0],
                                    _full_series[1],
                                    _full_series[2],
                                    cand,
                                    formatted_map,
                                    t_syms_rk,
                                )
                            match_res = AlgebraMatch(
                                {
                                    "config": cand,
                                    "mapping": formatted_map,
                                    "depth": 2,
                                },
                                source_fugacities=vars_source_found,
                                target_fugacities=t_syms_rk,
                            )
                            if not _validate_higher_orders(match_res):
                                if verbose:
                                    print(
                                        f"    Rejected {cand}: higher-order "
                                        "terms failed character decomposition."
                                    )
                                continue
                            if verbose:
                                print(
                                    f"Match Found with {cand}! "
                                    f"Mapping: {formatted_map}"
                                )
                            successful_matches.append(match_res)
                            if not return_all:
                                return match_res
                except (ValueError, ZeroDivisionError) as e:
                    # Incompatible root-lattice rank or singular monomial map.
                    if verbose:
                        print(f"    Error testing {cand}: {e}")

    # Depth 3: Subalgebra branching isomorphisms
    depth4_queue = []
    parents = []
    if depth >= 3 and (return_all or not successful_matches):
        all_parents = find_lie_algebras_by_dimension(
            d,
            target_rank=None,
            include_u1=True,
            max_rank=max_rank,
            max_u1=max_u1,
            max_factors=5,
        )
        for p in all_parents:
            r_p = rank_of(p)
            if r_p <= k:
                continue
            if max_rank is not None and r_p > max_rank:
                continue
            if max_u1 is not None and p.count("U1") > max_u1:
                continue
            p_comps = p.split(" + ")
            ss_comps = [c for c in p_comps if c != "U1"]
            has_repeated_ss = len(set(ss_comps)) < len(ss_comps)
            if len(p_comps) > 3 and not (has_repeated_ss and len(p_comps) <= 5):
                continue
            parents.append(p)

        def _parent_sort_key(p: str) -> tuple[int, int, int, str]:
            """Computes the traversal priority key for a parent algebra string.

            Args:
                p (str): Canonical parent algebra specification.

            Returns:
                tuple[int, int, int, str]: Sorting tuple prioritizing
                    exceptional and simple algebras by component count and
                    rank.
            """
            comps = p.split(" + ")
            num_comps = len(comps)
            is_exc = num_comps == 1 and p[0] in "EFG"
            return (
                0 if is_exc else (1 if num_comps == 1 else 2),
                num_comps,
                rank_of(p),
                p,
            )

        parents.sort(key=_parent_sort_key)

    if depth >= 3 and (return_all or not successful_matches):
        if verbose:
            print(
                f"--- Depth 3: Testing branching subalgebras for parent "
                f"dimension {d} ---"
            )

        for g_alg in parents:
            g_comps = g_alg.split(" + ")
            g_ss = [c for c in g_comps if c != "U1"]
            if len(g_ss) > 1 and len(set(g_ss)) == len(g_ss):
                continue
            if verbose:
                print(
                    f"  -> Tracing branching tree from parent {g_alg} "
                    f"(rank {rank_of(g_alg)})..."
                )
            r_g = rank_of(g_alg)
            x_vars_g = [sp.Symbol(f"x{i + 1}") for i in range(r_g)]
            try:
                c_g = adjoint_character(g_alg, x_vars_g).expr
            except ValueError as exc:
                # Degenerate or unsupported candidate parent specification.
                if verbose:
                    print(f"    Skipping parent {g_alg}: {exc}")
                continue

            bfs_queue = deque([(g_alg, np.eye(r_g, dtype=int), [g_alg])])
            visited = set()

            bfs_count = 0
            while bfs_queue and bfs_count < _IDENTIFY_DEPTH3_MAX_BFS_STATES:
                curr_alg, p_acc, path = bfs_queue.popleft()
                canon_rows = []
                for row in p_acc.tolist():
                    nz = next((v for v in row if v != 0), 0)
                    canon_rows.append(
                        tuple(-v for v in row) if nz < 0 else tuple(row)
                    )
                visit_sig = (curr_alg, tuple(canon_rows))
                if visit_sig in visited or len(path) > 5:
                    continue
                visited.add(visit_sig)
                bfs_count += 1

                r_h = rank_of(curr_alg)
                u1_h = curr_alg.split(" + ").count("U1")
                if k == r_h or (k < r_h and k >= r_h - u1_h):
                    y_vars_h = [sp.Symbol(f"y{j + 1}") for j in range(r_h)]
                    rules = {}
                    for i in range(r_g):
                        term = 1
                        for j in range(r_h):
                            p_val = p_acc[j, i]
                            if abs(p_val) > 1e-6:
                                if abs(p_val - round(p_val)) < 1e-6:
                                    p_power = int(round(p_val))
                                else:
                                    p_power = sp.Rational(str(round(p_val, 6)))
                                term *= y_vars_h[j] ** p_power
                        rules[x_vars_g[i]] = term

                    try:
                        c_h = sp.expand(c_g.subs(rules))
                    except (ValueError, ZeroDivisionError) as exc:
                        # Singular monomial specialization along projection.
                        if verbose:
                            print(
                                f"    Skipping singular projection to "
                                f"{curr_alg}: {exc}"
                            )
                        continue

                    active_y = [v for v in y_vars_h if v in c_h.free_symbols]
                    if len(active_y) == k:
                        # Pre-check term count: projected monomials may merge or
                        # cancel, but cannot exceed the active character terms.
                        n_terms_poly = len(expr.args) if expr.is_Add else 1
                        n_terms_ch = len(c_h.args) if c_h.is_Add else 1
                        if n_terms_poly <= n_terms_ch:
                            try:
                                mapping = find_fugacity_mapping(
                                    expr, vars_source_found, c_h, active_y
                                )
                                if mapping is not None:
                                    formatted_map = _format_mapping(
                                        mapping, active_y, target_syms[:k]
                                    )
                                    branch_str = " -> ".join(path)
                                    manifest_alg = (
                                        " + ".join(
                                            c
                                            for c in curr_alg.split(" + ")
                                            if c != "U1"
                                        )
                                        if len(active_y) < r_h
                                        else curr_alg
                                    )
                                    if not manifest_alg:
                                        manifest_alg = curr_alg
                                    match_res = AlgebraMatch(
                                        {
                                            "config": manifest_alg,
                                            "subalgebra": curr_alg,
                                            "manifest_algebra": manifest_alg,
                                            "parent": g_alg,
                                            "branching": branch_str,
                                            "projection_matrix": p_acc.tolist(),
                                            "mapping": formatted_map,
                                            "depth": 3,
                                        },
                                        source_fugacities=vars_source_found,
                                        target_fugacities=target_syms[:k],
                                    )
                                    if not _validate_higher_orders(match_res):
                                        if verbose:
                                            print(
                                                f"    Rejected {branch_str}: "
                                                "higher-order terms failed "
                                                "character decomposition."
                                            )
                                        continue
                                    if verbose:
                                        print(
                                            "Branch Match Found: "
                                            f"{branch_str}! "
                                            f"Mapping: {formatted_map}"
                                        )
                                    if not any(
                                        m["config"] == manifest_alg
                                        and m.get("parent") == g_alg
                                        for m in successful_matches
                                    ):
                                        successful_matches.append(match_res)
                                    if not return_all and depth <= 3:
                                        return match_res
                            except (ValueError, ZeroDivisionError) as exc:
                                # Incompatible root-lattice rank or singular
                                # monomial map on this branch node.
                                if verbose:
                                    print(
                                        f"    Skipping branch {curr_alg}: {exc}"
                                    )

                if k < r_h:
                    if depth >= 4 and len(path) <= 3:
                        depth4_queue.append((g_alg, curr_alg, p_acc, path))
                    try:
                        branchings = BranchingEngine.get_subalgebras_composite(
                            curr_alg
                        )
                        curr_ss_comps = [
                            c for c in curr_alg.split(" + ") if c != "U1"
                        ]
                        for child_alg, p_step, emb_type in branchings:
                            if (
                                len(curr_ss_comps) > 2 or len(path) >= 3
                            ) and emb_type != "D":
                                continue
                            child_ss_comps = [
                                c for c in child_alg.split(" + ") if c != "U1"
                            ]
                            if len(child_ss_comps) <= 4:
                                p_new = p_step @ p_acc
                                bfs_queue.append(
                                    (child_alg, p_new, path + [child_alg])
                                )
                    except ValueError as exc:
                        # Degenerate or unsupported subalgebra factor rank;
                        # skip expanding children of this BFS node.
                        if verbose:
                            print(
                                f"    Skipping children of {curr_alg}: {exc}"
                            )

    # Depth 4: Partial unrefinements / fugacity identifications
    if depth >= 4 and (return_all or not successful_matches):
        if verbose:
            print(
                f"--- Depth 4: Testing partial unrefinements down to "
                f"{k} fugacities ---"
            )
        pool_simple = [1] + list(vars_source_found)
        if allow_inverses:
            pool_simple += [1 / v for v in vars_source_found]

        pool_ext = list(pool_simple)
        for v in vars_source_found:
            pool_ext.extend([sp.sqrt(v), v**2])
        if allow_inverses:
            for v in vars_source_found:
                pool_ext.extend([1 / sp.sqrt(v), v ** (-2)])
            for i in range(k):
                for j in range(k):
                    if i != j:
                        r = vars_source_found[i] / vars_source_found[j]
                        pool_ext.extend(
                            [
                                r,
                                sp.sqrt(r),
                                vars_source_found[i] * vars_source_found[j],
                            ]
                        )

        has_thirds = any(
            abs(float(p.q)) == 3
            for atom in expr.atoms(sp.Pow)
            if (p := getattr(atom, "exp", None)) is not None and hasattr(p, "q")
        )
        if has_thirds:
            for v in vars_source_found:
                pool_ext.append(v ** sp.Rational(1, 3))
                if allow_inverses:
                    pool_ext.append(v ** sp.Rational(-1, 3))

        pool_ext_unique = []
        pool_seen = set()
        for p in pool_ext:
            p_s = sp.simplify(p)
            if p_s not in pool_seen:
                pool_seen.add(p_s)
                pool_ext_unique.append(p_s)
        pool_ext = pool_ext_unique

        primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        prime_map = {
            vars_source_found[i]: primes[i % len(primes)] for i in range(k)
        }
        try:
            n_poly = float(expr.subs(prime_map))
        except (TypeError, ValueError, ZeroDivisionError, OverflowError):
            # Extra symbolic parameters or poles prevent scalar float64 check.
            n_poly = None

        pool_simple_num = [
            float(p.subs(prime_map)) if hasattr(p, "subs") else float(p)
            for p in pool_simple
        ]
        pool_simple_items = list(zip(pool_simple, pool_simple_num, strict=True))

        pool_ext_num = [
            float(p.subs(prime_map)) if hasattr(p, "subs") else float(p)
            for p in pool_ext
        ]
        pool_ext_items = list(zip(pool_ext, pool_ext_num, strict=True))

        depth4_candidates = []
        for g_alg in parents:
            r_g = rank_of(g_alg)
            if k < r_g:
                y_vars_g = [sp.Symbol(f"y{j + 1}") for j in range(r_g)]
                try:
                    c_g = adjoint_character(g_alg, y_vars_g).expr
                    depth4_candidates.append((c_g, y_vars_g, g_alg, g_alg))
                except ValueError as exc:
                    # Degenerate or unsupported candidate parent specification.
                    if verbose:
                        print(f"    Skipping Depth 4 parent {g_alg}: {exc}")
                    continue

        for g_alg, curr_alg, p_acc, _path in depth4_queue:
            r_h = rank_of(curr_alg)
            y_vars_h = [sp.Symbol(f"y{j + 1}") for j in range(r_h)]
            r_g = rank_of(g_alg)
            x_vars_g = [sp.Symbol(f"x{i + 1}") for i in range(r_g)]
            try:
                c_g = adjoint_character(g_alg, x_vars_g).expr
                rules = {}
                for i in range(r_g):
                    term = 1
                    for j in range(r_h):
                        p_val = p_acc[j, i]
                        if abs(p_val) > 1e-6:
                            if abs(p_val - round(p_val)) < 1e-6:
                                p_power = int(round(p_val))
                            else:
                                p_power = sp.Rational(str(round(p_val, 6)))
                            term *= y_vars_h[j] ** p_power
                    rules[x_vars_g[i]] = term
                c_h = sp.expand(c_g.subs(rules))
                depth4_candidates.append((c_h, y_vars_h, curr_alg, g_alg))
            except (ValueError, ZeroDivisionError) as exc:
                # Singular monomial projection or invalid parent rank.
                if verbose:
                    print(
                        f"    Skipping Depth 4 branch {curr_alg} from "
                        f"{g_alg}: {exc}"
                    )
                continue

        depth4_candidates.sort(
            key=lambda item: (0 if item[2] == item[3] else 1, -len(item[1]))
        )
        source_set = set(vars_source_found)

        for c_cand, y_vars_cand, cand_name, parent_name in depth4_candidates:
            if any(m["config"] == cand_name for m in successful_matches):
                continue
            cand_syms = c_cand.free_symbols
            active_y = [v for v in y_vars_cand if v in cand_syms]
            inactive_y = [v for v in y_vars_cand if v not in cand_syms]
            r_active = len(active_y)
            if r_active == 0:
                continue

            tested_pools = []
            if (
                len(pool_simple) ** r_active
                <= _IDENTIFY_DEPTH4_MAX_POOL_COMBINATIONS
            ):
                tested_pools.append(pool_simple_items)
            if (
                len(pool_ext) ** r_active
                <= _IDENTIFY_DEPTH4_MAX_POOL_COMBINATIONS
                and len(pool_ext) > len(pool_simple)
            ):
                tested_pools.append(pool_ext_items)
            if not tested_pools:
                continue

            try:
                f_num = sp.lambdify(active_y, c_cand, "math")
            except (TypeError, ValueError, NameError, SyntaxError):
                # Non-lambdifiable symbolic atoms; fall back to SymPy check.
                f_num = None

            matched_this_cand = False
            for pool_items in tested_pools:
                if matched_this_cand:
                    break
                for p_items in itertools.product(pool_items, repeat=r_active):
                    if f_num is not None and n_poly is not None:
                        num_vals = [it[1] for it in p_items]
                        try:
                            f_val = float(f_num(*num_vals))
                            if math.isfinite(f_val) and not math.isclose(
                                f_val, n_poly, rel_tol=1e-9, abs_tol=1e-4
                            ):
                                continue
                        except (
                            TypeError,
                            ValueError,
                            ZeroDivisionError,
                            OverflowError,
                        ):
                            # Fast numeric filter overflowed; fall back to SymPy
                            num_vals = []

                    sym_vals = [it[0] for it in p_items]
                    map_symbols = set().union(
                        *[getattr(p, "free_symbols", set()) for p in sym_vals]
                    )
                    if not source_set.issubset(map_symbols):
                        continue

                    sub_map = {
                        active_y[i]: sym_vals[i] for i in range(r_active)
                    }
                    for inact in inactive_y:
                        sub_map[inact] = sp.Integer(1)

                    try:
                        diff = sp.expand(c_cand.subs(sub_map) - expr)
                        if diff == 0 or sp.expand(sp.posify(diff)[0]) == 0:
                            r_tot = len(y_vars_cand)
                            if (
                                target_fugacities
                                and len(target_fugacities) >= r_tot
                            ):
                                target_vars_r = [
                                    sp.Symbol(v) if isinstance(v, str) else v
                                    for v in target_fugacities[:r_tot]
                                ]
                            else:
                                target_vars_r = list(y_vars_cand)

                            spec_map = {
                                target_vars_r[i]: sub_map[y_vars_cand[i]]
                                for i in range(r_tot)
                            }
                            active_target_vars = [
                                target_vars_r[i]
                                for i in range(r_tot)
                                if y_vars_cand[i] in cand_syms
                            ]
                            active_spec_map = {
                                v_t: spec_map[v_t] for v_t in active_target_vars
                            }
                            fwd_map: dict = {}
                            if len(vars_source_found) == r_active:
                                fwd_map = _compute_inverse_monomial_map(
                                    active_spec_map,
                                    active_target_vars,
                                    vars_source_found,
                                )

                            manifest_alg_d4 = (
                                " + ".join(
                                    c
                                    for c in cand_name.split(" + ")
                                    if c != "U1"
                                )
                                if r_active < r_tot
                                else cand_name
                            )
                            if not manifest_alg_d4:
                                manifest_alg_d4 = cand_name

                            is_non_invertible = not bool(fwd_map) or (
                                r_active != rank_of(manifest_alg_d4)
                            )
                            match_res = AlgebraMatch(
                                {
                                    "config": (
                                        cand_name
                                        if is_non_invertible
                                        else manifest_alg_d4
                                    ),
                                    "subalgebra": cand_name,
                                    "manifest_algebra": (
                                        cand_name
                                        if is_non_invertible
                                        else manifest_alg_d4
                                    ),
                                    "parent": parent_name,
                                    "mapping": (
                                        {} if is_non_invertible else fwd_map
                                    ),
                                    "inverse_map": spec_map,
                                    "specialization_map": spec_map,
                                    "non_invertible_specialization": (
                                        is_non_invertible
                                    ),
                                    "depth": 4,
                                    "unrefinement": True,
                                },
                                source_fugacities=vars_source_found,
                                target_fugacities=(
                                    target_vars_r
                                    if is_non_invertible
                                    else active_target_vars
                                ),
                            )
                            if verbose:
                                print(
                                    f"Unrefinement Match Found with "
                                    f"{cand_name}!\nSpecialization: {spec_map}"
                                )
                            successful_matches.append(match_res)
                            matched_this_cand = True
                            break
                    except (ValueError, ZeroDivisionError) as exc:
                        # Singular monomial specialization at 0; skip tuple.
                        if verbose:
                            print(
                                f"    Skipping singular specialization on "
                                f"{cand_name}: {exc}"
                            )
                        continue
            if (
                not return_all
                and matched_this_cand
                and cand_name == parent_name
            ):
                break

    if successful_matches:
        successful_matches.sort(key=_match_sort_key)
        selected = successful_matches if return_all else [successful_matches[0]]
        if any(m.get("unrefinement", False) for m in selected):
            from mqtools.utils import _emit_user_warning

            _emit_user_warning(
                "identify_algebra Depth 4 matched via partial fugacity "
                "unrefinement (`unrefinement=True`); higher-order t^k "
                "character decomposition validation is skipped for "
                "partially unrefined matches.",
                warn=warn,
                stacklevel=2,
            )
        return successful_matches if return_all else successful_matches[0]

    return [] if return_all else None
