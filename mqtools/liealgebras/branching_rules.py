"""Branching rules and subalgebra embeddings for Lie algebras.

This module provides data structures and algorithms for maximal regular
and special subalgebra embeddings, projection matrices, and branching rule
decompositions of irreducible representations (the peeling algorithm).
"""

import collections
import json
import math
import numbers
import os
from collections.abc import Sequence
from typing import Any

import numpy as np
import scipy.linalg
import sympy as sp

from .properties import (
    canonicalize_algebra,
    dim_of,
    dynkin_bourbaki_to_slansky,
    dynkin_slansky_to_bourbaki,
    get_slansky_permutation,
    rank_of,
)
from .representations import (
    Representation,
    _validate_dominant_dynkin_tuple,
    adjoint_highest_weight,
)
from .root_space import RootSpace
from .tensor_products import RepSum


def decompose_irrep_by_projection(
    irrep: Representation,
    target_root_space: RootSpace,
    projection_matrix: np.ndarray,
    slansky: bool | None = None,
) -> RepSum:
    """Branch an irreducible representation using a projection matrix.

    Projects the full weight system of the representation using the specified
    projection matrix. Iteratively identifies the highest weight in the
    projected system and subtracts the full weight system of the corresponding
    subalgebra representation.

    Args:
        irrep (Representation): Irreducible representation of the parent
            algebra.
        target_root_space (RootSpace): Root space of the target subalgebra.
        projection_matrix (np.ndarray): Linear projection matrix mapping parent
            weights to target subalgebra weights.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `irrep.root_space` or `target_root_space`.
            Defaults to None.

    Returns:
        RepSum: Formal direct sum of target subalgebra irreducible
            representations.

    Raises:
        ValueError: If `irrep.highest_weight` is non-dominant or
            `projection_matrix` has an incompatible shape.
    """
    use_slansky = (
        (irrep.root_space.slansky or target_root_space.slansky)
        if slansky is None
        else bool(slansky)
    )
    if target_root_space.slansky != use_slansky:
        target_root_space = RootSpace(
            target_root_space.algebra, slansky=use_slansky
        )
    _validate_dominant_dynkin_tuple(
        irrep.highest_weight,
        irrep.root_space,
        context="decompose_irrep_by_projection",
    )
    proj_arr = np.asarray(projection_matrix)
    expected_shape = (target_root_space.rank, irrep.root_space.rank)
    if proj_arr.ndim != 2 or proj_arr.shape != expected_shape:
        raise ValueError(
            f"Expected projection_matrix of shape {expected_shape} for "
            f"'{irrep.root_space.algebra}' -> '{target_root_space.algebra}', "
            f"got {proj_arr.shape}."
        )
    projection_matrix = proj_arr
    hw_in = (
        tuple(irrep.highest_weight)
        if irrep.root_space.slansky == use_slansky
        else (
            dynkin_bourbaki_to_slansky(
                irrep.root_space.algebra, tuple(irrep.highest_weight)
            )
            if use_slansky
            else dynkin_slansky_to_bourbaki(
                irrep.root_space.algebra, tuple(irrep.highest_weight)
            )
        )
    )

    mapped_hw = tuple(round(x) for x in np.dot(projection_matrix, hw_in))
    weyl_mat = np.eye(target_root_space.rank, dtype=int)
    curr = list(mapped_hw)
    while True:
        changed = False
        for i in range(target_root_space.rank):
            if curr[i] < 0 and target_root_space.cartan_matrix[i, i] > 0:
                refl_mat = np.eye(target_root_space.rank, dtype=int)
                refl_mat[:, i] -= target_root_space.cartan_matrix[i, :]
                weyl_mat = np.dot(refl_mat, weyl_mat)
                curr = target_root_space.weyl_reflect(
                    curr, i, slansky=use_slansky
                )
                changed = True
        if not changed:
            break

    projection_matrix = np.dot(weyl_mat, projection_matrix)

    system = irrep.generate_full_weight_system(slansky=use_slansky)
    projected_counts = collections.Counter()

    for w, m in system:
        w_proj = tuple(round(x) for x in np.dot(projection_matrix, w))
        projected_counts[w_proj] += m

    result = RepSum(target_root_space)

    while projected_counts:
        dominant_weights = [
            w
            for w, count in projected_counts.items()
            if count > 0
            and all(
                w[i] >= 0
                for i in range(len(w))
                if target_root_space.cartan_matrix[i, i] > 0
            )
        ]
        if not dominant_weights:
            break

        def level(weight: tuple[int, ...]) -> float:
            """Computes the root-height level sorting key for a weight vector.

            Args:
                weight (tuple[int, ...]): Projected Dynkin label tuple.

            Returns:
                float: Scalar root-height level sorting key.
            """
            return float(
                sum(np.dot(weight, target_root_space.cartan_matrix_inv))
            )

        dominant_weights.sort(key=level, reverse=True)
        hw = dominant_weights[0]
        mult = projected_counts[hw]

        result[hw] = result.get(hw, 0) + mult

        sub_rep = Representation(target_root_space, hw, slansky=use_slansky)
        sub_system = sub_rep.generate_full_weight_system(slansky=use_slansky)

        for sw, sm in sub_system:
            projected_counts[sw] -= sm * mult
            if projected_counts[sw] == 0:
                del projected_counts[sw]

    return result


def _require_non_bool_int(value: Any, name: str) -> int:
    """Validate that `value` is an integer and not a boolean.

    Args:
        value (Any): Candidate integer value.
        name (str): Parameter name for error diagnostics.

    Returns:
        int: Coerced Python `int`.

    Raises:
        TypeError: If `value` is a `bool` or non-integral object.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError(
            f"{name} must be an integer, got {type(value).__name__}: {value!r}."
        )
    return int(value)


def _normalize_chain_step_options(
    n_steps: int,
    embedding_type: str | Sequence[str | None] | None,
    embedding_index: int | Sequence[int],
) -> tuple[list[str | None], list[int]]:
    """Expand scalar or per-step embedding filters across `n_steps` stages.

    Args:
        n_steps (int): Number of branching chain steps (`>= 1`).
        embedding_type (str | Sequence[str | None] | None): Scalar filter or
            per-step sequence of embedding types.
        embedding_index (int | Sequence[int]): Scalar index or per-step
            sequence of embedding indices.

    Returns:
        tuple[list[str | None], list[int]]: Per-step `(types, indices)` lists.

    Raises:
        TypeError: If an `embedding_index` entry is not an integer.
        ValueError: If a sequence option length does not equal `n_steps`.
    """
    if isinstance(embedding_type, Sequence) and not isinstance(
        embedding_type, (str, bytes)
    ):
        if len(embedding_type) != n_steps:
            raise ValueError(
                f"embedding_type sequence length ({len(embedding_type)}) "
                f"must match chain length ({n_steps})."
            )
        emb_types: list[str | None] = [
            None if x is None else str(x) for x in embedding_type
        ]
    else:
        scalar_et: str | None = (
            None if embedding_type is None else str(embedding_type)
        )
        emb_types = [scalar_et] * n_steps

    if isinstance(embedding_index, Sequence) and not isinstance(
        embedding_index, (str, bytes)
    ):
        if len(embedding_index) != n_steps:
            raise ValueError(
                f"embedding_index sequence length ({len(embedding_index)}) "
                f"must match chain length ({n_steps})."
            )
        emb_indices = [
            _require_non_bool_int(x, "embedding_index") for x in embedding_index
        ]
    else:
        emb_indices = [
            _require_non_bool_int(embedding_index, "embedding_index")
        ] * n_steps
    return emb_types, emb_indices


def _branch_single_factor_in_repsum(
    comps: list[str],
    f_idx: int,
    in_sum: RepSum,
    target_algebra: Any,
    *,
    use_slansky: bool,
    embedding_type: str | Sequence[str | None] | None,
    embedding_index: int | Sequence[int],
    chain: bool | None,
) -> RepSum:
    """Branch factor `f_idx` of a multi-factor `RepSum`, preserving spectators.

    Args:
        comps (list[str]): Component factor labels of the source algebra.
        f_idx (int): Validated 0-based factor index (`0 <= f_idx < len(comps)`).
        in_sum (RepSum): Source representation sum in `use_slansky` ordering.
        target_algebra (Any): Target subalgebra or chain for `comps[f_idx]`.
        use_slansky (bool): Output numbering convention.
        embedding_type (str | Sequence[str | None] | None): Embedding filter.
        embedding_index (int | Sequence[int]): Embedding index.
        chain (bool | None): Explicit chain vs direct-sum flag.

    Returns:
        RepSum: Composite representation sum with factor `f_idx` replaced.
    """
    src_factor_alg = comps[f_idx]
    factor_cache: dict[tuple[int, ...], RepSum] = {}
    sub_target_alg: str | None = None

    if not in_sum:
        triv_hw = (0,) * rank_of(src_factor_alg)
        probe = decompose_irrep(
            src_factor_alg,
            target_algebra,
            triv_hw,
            slansky=use_slansky,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
            chain=chain,
            factor=None,
        )
        sub_target_alg = (
            probe.root_space.algebra if probe.root_space is not None else "A0"
        )
    else:
        for w in in_sum:
            hw_f = tuple(int(x) for x in w[f_idx])
            if hw_f not in factor_cache:
                branched_f = decompose_irrep(
                    src_factor_alg,
                    target_algebra,
                    hw_f,
                    slansky=use_slansky,
                    embedding_type=embedding_type,
                    embedding_index=embedding_index,
                    chain=chain,
                    factor=None,
                )
                factor_cache[hw_f] = branched_f
                if sub_target_alg is None and branched_f.root_space is not None:
                    sub_target_alg = branched_f.root_space.algebra

    assert sub_target_alg is not None
    sub_comps = (
        []
        if sub_target_alg == "A0"
        else [c.strip() for c in sub_target_alg.split("+") if c.strip()]
    )
    new_comps = comps[:f_idx] + sub_comps + comps[f_idx + 1 :]
    new_alg = " + ".join(new_comps) if new_comps else "A0"
    out_sum = RepSum(RootSpace(new_alg, slansky=use_slansky))

    for w, m in in_sum.items():
        if int(m) == 0:
            continue
        hw_f = tuple(int(x) for x in w[f_idx])
        sub_sum = factor_cache[hw_f]
        prefix = tuple(tuple(int(x) for x in ch) for ch in w[:f_idx])
        suffix = tuple(tuple(int(x) for x in ch) for ch in w[f_idx + 1 :])
        for sub_w, sub_m in sub_sum.items():
            if int(sub_m) == 0:
                continue
            if len(sub_comps) == 0:
                mid: tuple[tuple[int, ...], ...] = ()
            elif len(sub_comps) == 1:
                mid = (tuple(int(x) for x in sub_w),)
            else:
                mid = tuple(tuple(int(x) for x in ch) for ch in sub_w)
            spliced = prefix + mid + suffix
            spliced_key: Any = (
                ()
                if len(new_comps) == 0
                else (spliced[0] if len(new_comps) == 1 else spliced)
            )
            out_sum[spliced_key] = out_sum.get(spliced_key, 0) + int(m) * int(
                sub_m
            )

    for k_zero in [k for k, v in out_sum.items() if v == 0]:
        del out_sum[k_zero]
    return out_sum


def decompose_irrep(
    source_algebra: str | RootSpace | Representation | RepSum | Any,
    target_algebra: str | RootSpace | Sequence[str | RootSpace],
    highest_weight: tuple | list | str | int | RepSum | None = None,
    slansky: bool | None = None,
    embedding_type: str | Sequence[str | None] | None = None,
    embedding_index: int | Sequence[int] = 0,
    rule_index: int | Sequence[int] | None = None,
    *,
    chain: bool | None = None,
    factor: int | None = None,
) -> RepSum:
    """Computes the branching rule of an irrep or `RepSum` into a subalgebra.

    Decomposes representations of a Lie algebra `g` into a regular or special
    maximal or non-maximal subalgebra `h` (or sequential subalgebra chain
    `[h_1, ..., h_m]`) via the peeling algorithm. Also supports branching a
    single factor `factor` of a composite direct-sum source algebra
    `G_0 + G_1 + ...` while keeping spectator factors intact.

    Supports both `decompose_irrep(source_algebra, target_algebra, rep_spec)`
    and the 2-argument shorthand
    `decompose_irrep(rep_instance_or_sum, target_algebra)`.

    Args:
        source_algebra (str | RootSpace | Representation | RepSum | Any):
            Parent Lie algebra identifier, `RootSpace`, `Representation`, bound
            `HighestWeight`, or `RepSum` instance.
        target_algebra (str | RootSpace | Sequence[str | RootSpace]):
            Subalgebra identifier, `RootSpace`, sequential branching chain
            `[H_1, ..., H_m]`, or direct-sum component list.
        highest_weight (tuple | list | str | int | RepSum | None): Highest
            weight Dynkin coefficients, representation spec (e.g., `"27"`,
            `"adjoint"`), or `RepSum`. Optional when `source_algebra` is a
            `Representation`, bound `HighestWeight`, or `RepSum`.
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from bound `source_algebra`, `highest_weight`, or
            `target_algebra`, else defaults to `False`. Defaults to None.
        embedding_type (str | Sequence[str | None] | None, optional): Optional
            filter (`"R"`, `"S"`, `"D"`, `"regular"`, `"special"`,
            `"diagonal"`), scalar or per-step sequence along a chain. Defaults
            to None.
        embedding_index (int | Sequence[int], optional): Index among distinct
            embeddings, scalar or per-step sequence along a chain. Defaults to
            0.
        rule_index (int | Sequence[int] | None, optional): Legacy alias for
            `embedding_index`. Defaults to None.
        chain (bool | None, optional): When `target_algebra` is a sequence,
            `True` forces sequential chain branching `G -> H_1 -> ... -> H_m`,
            `False` joins components into a single direct-sum target
            `"H_1 + ... + H_m"`, and `None` auto-detects via rank/dimension
            bounds and strictly decreasing dimension monotonicity. Defaults to
            None.
        factor (int | None, optional): Zero-based (or negative) factor index in
            a product source algebra `G_0 + G_1 + ...` to branch while keeping
            all other factors intact. Defaults to None.

    Returns:
        RepSum: Formal direct sum of subalgebra irreducible representations.

    Raises:
        TypeError: If `chain` is not a `bool` or `None`, or if `factor` or
            `embedding_index` is not an integer.
        IndexError: If `factor` is out of range for `source_algebra`, or if
            `embedding_index` exceeds the number of embeddings.
        ValueError: If `highest_weight` is omitted when `source_algebra` is
            unbound, or if a chain/target specification is invalid or
            topologically unreachable.
    """
    from .representations import HighestWeight

    if chain is not None and not isinstance(chain, bool):
        raise TypeError(
            f"chain must be a bool or None, got {type(chain).__name__}: "
            f"{chain!r}."
        )
    if rule_index is not None:
        embedding_index = rule_index

    is_target_seq = isinstance(target_algebra, Sequence) and not isinstance(
        target_algebra, (str, bytes)
    )
    tgt_sl: bool | None = None
    if isinstance(target_algebra, RootSpace):
        tgt_sl = target_algebra.slansky
    elif is_target_seq and any(
        isinstance(x, RootSpace) for x in target_algebra
    ):
        tgt_sl = any(
            x.slansky for x in target_algebra if isinstance(x, RootSpace)
        )

    orig_rep: Representation | None = None
    in_sum: RepSum | None = None

    if isinstance(source_algebra, RepSum) and highest_weight is None:
        if source_algebra.root_space is None:
            raise ValueError(
                "RepSum passed to decompose_irrep must have a root_space."
            )
        source_alg_str = source_algebra.root_space.algebra
        use_slansky = (
            bool(slansky)
            if slansky is not None
            else (
                source_algebra.root_space.slansky
                or bool(tgt_sl if tgt_sl is not None else False)
            )
        )
        in_sum = source_algebra
    elif isinstance(highest_weight, RepSum):
        source_alg_str = canonicalize_algebra(source_algebra)
        if slansky is not None:
            use_slansky = bool(slansky)
        elif isinstance(source_algebra, RootSpace):
            use_slansky = source_algebra.slansky
        elif highest_weight.root_space is not None:
            use_slansky = highest_weight.root_space.slansky
        elif tgt_sl is not None:
            use_slansky = tgt_sl
        else:
            use_slansky = False
        in_sum = highest_weight
    elif isinstance(source_algebra, Representation) and highest_weight is None:
        source_alg_str = source_algebra.root_space.algebra
        use_slansky = (
            bool(slansky)
            if slansky is not None
            else source_algebra.root_space.slansky
        )
        orig_rep = (
            source_algebra
            if source_algebra.root_space.slansky == use_slansky
            else Representation(
                source_alg_str, source_algebra, slansky=use_slansky
            )
        )
    elif (
        isinstance(source_algebra, HighestWeight)
        and highest_weight is None
        and source_algebra.algebra
    ):
        source_alg_str = source_algebra.algebra
        use_slansky = (
            bool(slansky) if slansky is not None else source_algebra._slansky
        )
        orig_rep = Representation(
            source_alg_str, source_algebra, slansky=use_slansky
        )
    else:
        if highest_weight is None:
            raise ValueError(
                "highest_weight specification must be provided when "
                "source_algebra is not a Representation."
            )
        if slansky is not None:
            use_slansky = bool(slansky)
        elif isinstance(source_algebra, RootSpace):
            use_slansky = source_algebra.slansky
        elif isinstance(highest_weight, Representation):
            use_slansky = highest_weight.root_space.slansky
        elif (
            isinstance(highest_weight, HighestWeight) and highest_weight.algebra
        ):
            use_slansky = highest_weight._slansky
        elif tgt_sl is not None:
            use_slansky = tgt_sl
        else:
            use_slansky = False
        source_alg_str = canonicalize_algebra(source_algebra)
        orig_rs = RootSpace(source_alg_str, slansky=use_slansky)
        if isinstance(highest_weight, (tuple, list, np.ndarray)) and not (
            isinstance(highest_weight, HighestWeight) and highest_weight.algebra
        ):
            highest_weight = _validate_dominant_dynkin_tuple(
                highest_weight, orig_rs, context="decompose_irrep"
            )
        orig_rep = Representation(orig_rs, highest_weight, slansky=use_slansky)

    # Per-factor branching in a composite source algebra G_0 + G_1 + ...
    if factor is not None:
        f_idx = _require_non_bool_int(factor, "factor")
        comps = [c.strip() for c in source_alg_str.split("+") if c.strip()]
        n_factors = len(comps)
        if f_idx < 0:
            f_idx += n_factors
        if f_idx < 0 or f_idx >= n_factors:
            raise IndexError(
                f"factor index {factor} out of range for {source_alg_str!r} "
                f"with {n_factors} factor(s)."
            )
        if n_factors > 1:
            src_rs = RootSpace(source_alg_str, slansky=use_slansky)
            if orig_rep is not None:
                work_sum = RepSum(src_rs)
                work_sum[tuple(orig_rep.highest_weight)] = 1
            else:
                assert in_sum is not None
                in_sl = (
                    in_sum.root_space.slansky
                    if in_sum.root_space is not None
                    else use_slansky
                )
                if in_sum.root_space is not None and in_sl == use_slansky:
                    work_sum = in_sum
                else:
                    work_sum = RepSum(src_rs)
                    for w_item, m_item in in_sum.items():
                        w_rep = Representation(
                            source_alg_str, w_item, slansky=in_sl
                        )
                        w_aligned = Representation(
                            src_rs, w_rep, slansky=use_slansky
                        )
                        work_sum[tuple(w_aligned.highest_weight)] = int(m_item)
            return _branch_single_factor_in_repsum(
                comps,
                f_idx,
                work_sum,
                target_algebra,
                use_slansky=use_slansky,
                embedding_type=embedding_type,
                embedding_index=embedding_index,
                chain=chain,
            )

    has_seq_emb_type = isinstance(embedding_type, Sequence) and not isinstance(
        embedding_type, (str, bytes)
    )
    has_seq_emb_idx = isinstance(embedding_index, Sequence) and not isinstance(
        embedding_index, (str, bytes)
    )

    # Sequence target: sequential chain [H_1, ..., H_m] vs direct sum
    if isinstance(target_algebra, Sequence) and not isinstance(
        target_algebra, (str, bytes)
    ):
        seq_raw = list(target_algebra)
        if not seq_raw:
            if chain is False:
                target_algebra = "A0"
            else:
                raise ValueError("Target subalgebra chain cannot be empty.")
        else:
            seq_canons = [canonicalize_algebra(x) for x in seq_raw]
            allow_direct_fallback = False
            if chain is True:
                is_chain = True
            elif chain is False:
                if has_seq_emb_type or has_seq_emb_idx:
                    raise ValueError(
                        "Sequence embedding_type or embedding_index requires "
                        "sequential chain branching (chain=True)."
                    )
                is_chain = False
            elif (
                len(seq_canons) == 1
                or has_seq_emb_type
                or has_seq_emb_idx
            ):
                is_chain = True
            else:
                d_src = dim_of(source_alg_str)
                r_src = rank_of(source_alg_str)
                dims = [dim_of(c) for c in seq_canons]
                ranks = [rank_of(c) for c in seq_canons]
                if sum(dims) > d_src or sum(ranks) > r_src:
                    is_chain = True
                elif d_src >= dims[0] and all(
                    dims[i] > dims[i + 1] for i in range(len(dims) - 1)
                ):
                    is_chain = True
                    allow_direct_fallback = True
                else:
                    is_chain = False

            if is_chain:
                emb_types, emb_indices = _normalize_chain_step_options(
                    len(seq_canons), embedding_type, embedding_index
                )
                curr_source: Any = (
                    orig_rep if orig_rep is not None else in_sum
                )
                curr_alg = source_alg_str
                try:
                    for step_alg, step_et, step_ei in zip(
                        seq_canons, emb_types, emb_indices, strict=True
                    ):
                        curr_source = decompose_irrep(
                            curr_alg,
                            step_alg,
                            curr_source,
                            slansky=use_slansky,
                            embedding_type=step_et,
                            embedding_index=step_ei,
                        )
                        curr_alg = step_alg
                    assert isinstance(curr_source, RepSum)
                    return curr_source
                except ValueError as chain_err:
                    if not allow_direct_fallback:
                        raise
                    direct_target = canonicalize_algebra(seq_canons)
                    try:
                        return decompose_irrep(
                            source_alg_str,
                            direct_target,
                            orig_rep if orig_rep is not None else in_sum,
                            slansky=use_slansky,
                            embedding_type=embedding_type,
                            embedding_index=embedding_index,
                            chain=False,
                        )
                    except ValueError:
                        raise chain_err from None

            target_algebra = canonicalize_algebra(seq_canons)

    if has_seq_emb_type or has_seq_emb_idx:
        raise ValueError(
            "Sequence embedding_type or embedding_index is only valid when "
            "target_algebra is a branching chain sequence."
        )
    emb_idx_scalar = _require_non_bool_int(embedding_index, "embedding_index")
    emb_type_scalar: str | None = (
        None if embedding_type is None else str(embedding_type)
    )

    target_alg_str = canonicalize_algebra(target_algebra)
    targ_rs = RootSpace(target_alg_str, slansky=use_slansky)
    proj_mat = projection_matrix(
        source_alg_str,
        target_alg_str,
        slansky=use_slansky,
        embedding_type=emb_type_scalar,
        embedding_index=emb_idx_scalar,
    )

    if in_sum is not None:
        in_sl = (
            in_sum.root_space.slansky
            if in_sum.root_space is not None
            else use_slansky
        )
        total = RepSum(targ_rs)
        for w, m in in_sum.items():
            if int(m) == 0:
                continue
            w_rep = Representation(source_alg_str, w, slansky=in_sl)
            if w_rep.root_space.slansky != use_slansky:
                w_rep = Representation(
                    source_alg_str, w_rep, slansky=use_slansky
                )
            sub_res = decompose_irrep_by_projection(
                w_rep, targ_rs, proj_mat, slansky=use_slansky
            )
            total = total + (int(m) * sub_res)
        return total

    assert orig_rep is not None
    return decompose_irrep_by_projection(
        orig_rep, targ_rs, proj_mat, slansky=use_slansky
    )


class _ParametrizedSpecialEmbeddings:
    """Encodes infinite parameterized families of maximal special embeddings.

    Encodes S-subalgebras for classical Lie algebras. It generates topological
    mapping matrices across families such as `A_{2k} supset B_k` and
    `C_t supset C_m + D_s`.
    """

    @staticmethod
    def _to_dynkin_b(weight: np.ndarray, rank: int) -> np.ndarray:
        """Converts orthogonal weight to `B_rank` Dynkin labels.

        Args:
            weight (np.ndarray): Weight vector in the orthogonal basis.
            rank (int): Rank of the `B_rank` algebra.

        Returns:
            np.ndarray: Integer array of `B_rank` Dynkin labels.
        """
        d = np.zeros(rank, dtype=int)
        if rank > 0:
            for idx in range(rank - 1):
                d[idx] = weight[idx] - weight[idx + 1]
            d[rank - 1] = 2 * weight[rank - 1]
        return d

    @staticmethod
    def _to_dynkin_d(weight: np.ndarray, rank: int) -> np.ndarray:
        """Converts orthogonal weight to `D_rank` Dynkin labels.

        Args:
            weight (np.ndarray): Weight vector in the orthogonal basis.
            rank (int): Rank of the `D_rank` algebra.

        Returns:
            np.ndarray: Integer array of `D_rank` Dynkin labels.
        """
        d = np.zeros(rank, dtype=int)
        if rank > 1:
            for idx in range(rank - 1):
                d[idx] = weight[idx] - weight[idx + 1]
            d[rank - 1] = weight[rank - 2] + weight[rank - 1]
        if rank == 3:
            d[0], d[1] = d[1], d[0]
        return d

    @staticmethod
    def generate(algebra: str) -> list[tuple[str, np.ndarray]]:
        """Generates special embeddings for infinite parametrized families.

        Evaluates the origin classical Lie algebra against mathematical rules
        for infinite parametrized families of special embeddings. Synthesizes
        a list of target representations and their Slansky projection
        matrices, computing symmetric and antisymmetric tensor product
        decompositions natively.

        Args:
            algebra (str): Canonical origin Lie algebra identifier
                (e.g., `"A5"`).

        Returns:
            list[tuple[str, np.ndarray]]: List of
                `(target_algebra, matrix_slansky)` pairs.
        """
        import re

        import numpy as np

        match = re.match(r"^([A-G])(\d+)$", algebra)
        if not match:
            return []
        family = match.group(1)
        rank = int(match.group(2))

        results: list[tuple[str, list | np.ndarray]] = []

        if family == "A":
            # A_{n(n+3)/2} -> A_n (symmetric) and
            # A_{(n-1)(n+2)/2} -> A_n (antisymmetric)
            # Parametrized sequence generated algebraically
            for type_ in ["sym", "alt"]:
                N = rank
                if type_ == "sym":
                    n = int((-3 + np.sqrt(9 + 8 * N)) / 2)
                    if n < 1 or n * (n + 3) // 2 != N:
                        continue
                else:
                    n = int((-1 + np.sqrt(1 + 8 * (N + 1))) / 2)
                    if n < 3 or (n - 1) * (n + 2) // 2 != N:
                        continue

                dim = n + 1
                weights = []
                for i in range(dim):
                    start_j = i if type_ == "sym" else i + 1
                    for j in range(start_j, dim):
                        w = np.zeros(dim)
                        w[i] += 1
                        w[j] += 1
                        weights.append(w)

                delta = np.arange(dim, 0, -1)
                weights.sort(
                    key=lambda x: (np.dot(x, delta), tuple(x)), reverse=True
                )

                cols = []
                current_sum = np.zeros(dim)
                for k in range(1, N + 1):
                    current_sum += weights[k - 1]
                    cols.append(
                        [
                            int(current_sum[idx] - current_sum[idx + 1])
                            for idx in range(dim - 1)
                        ]
                    )

                # Output matrix reversed rows to match standard conventions
                mat = np.array(cols).T[::-1].tolist()
                results.append((f"A{n}", mat))

            # A_{2k} -> B_k (and C_2 for k=2 since B_2 = C_2, A1 for k=1
            # since B_1 = A_1)
            if rank % 2 == 0:
                k = rank // 2
                if k >= 2:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.extend([0, 0])
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 1) + [2, 2] + [0] * (k - 1))

                    if k == 2:
                        # B2 is isomorphic to C2, but the paper lists it as C2.
                        # The Dynkin labels for C2 are swapped relative to
                        # B2: (spinor, vector) instead of (vector, spinor).
                        # We swap the rows of the projection matrix to yield
                        # C2 labels directly.
                        p = [p[1], p[0]]
                        results.append(("C2", p))
                    else:
                        results.append((f"B{k}", p))
            # A_{2k-1} -> C_k and D_k
            if rank % 2 == 1:
                k = (rank + 1) // 2
                if k >= 2:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.append(0)
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 1) + [1] + [0] * (k - 1))
                    results.append((f"C{k}", p))
                if k >= 4:
                    p = np.eye(k - 1, dtype=int).tolist()
                    for row in p:
                        row.append(0)
                    rev_id = np.fliplr(np.eye(k - 1, dtype=int)).tolist()
                    for i, row in enumerate(p):
                        row.extend(rev_id[i])
                    p.append([0] * (k - 2) + [1, 2, 1] + [0] * (k - 2))
                    results.append((f"D{k}", p))
            # A_{st+s+t} -> A_s + A_t
            for s in range(1, rank):
                for t in range(1, s + 1):
                    if rank == s * t + s + t:
                        mat = np.eye(s, dtype=int).tolist()
                        for _ in range(2, t + 2):
                            for row in mat:
                                row.append(0)
                            id_s = np.eye(s, dtype=int).tolist()
                            for j, row in enumerate(mat):
                                row.extend(id_s[j])
                        for i in range(1, t + 1):
                            row = [0] * ((i - 1) * (s + 1))
                            row.extend(list(range(1, s + 2)))
                            row.extend(list(range(s, 0, -1)))
                            row.extend(
                                [0]
                                * (
                                    s * t
                                    + s
                                    + t
                                    - (2 * s + 1)
                                    - (i - 1) * (s + 1)
                                )
                            )
                            mat.append(row)
                        results.append((f"A{s} + A{t}", mat))

        elif family == "B":
            # B_n -> A_1
            if rank >= 4:
                mat = [k * (2 * rank - k + 1) for k in range(1, rank)]
                mat.append(rank * (rank + 1) // 2)
                results.append(("A1", [mat]))
            # B_{5s+2} -> B_s + C_2 (and C_2 + B_s)
            if (rank - 2) % 5 == 0:
                s = (rank - 2) // 5
                if s >= 3:
                    m, n = 2 * s + 1, 5
                    n_3_2 = (n - 3) // 2
                    q = np.eye(n_3_2, dtype=int).tolist()
                    for row in q:
                        row.extend([0, 0])
                    rev_id = np.fliplr(np.eye(n_3_2, dtype=int)).tolist()
                    for i, row in enumerate(q):
                        row.extend(rev_id[i])
                    q.append([0] * n_3_2 + [2, 2] + [0] * n_3_2)
                    for row in q:
                        row.append(0)

                    b = np.eye(n_3_2, dtype=int).tolist()
                    for row in b:
                        row.append(0)
                    b.append([0] * n_3_2 + [1])

                    bottom = [list(row) for row in q]
                    for _ in range(2, (m - 1) // 2 + 1):
                        for i in range(len(bottom)):
                            bottom[i].extend(q[i])
                    for i in range(len(bottom)):
                        bottom[i].extend(b[i])
                    bottom = [bottom[1], bottom[0]]

                    mat = []
                    for row_idx in range(1, (m - 1) // 2):
                        r = (
                            [0] * (n * (row_idx - 1))
                            + list(range(1, n + 1))
                            + list(range(n - 1, 0, -1))
                        )
                        r.extend(
                            [0]
                            * (
                                (m * n - 1) // 2
                                - n * (row_idx - 1)
                                - (2 * n - 1)
                            )
                        )
                        mat.append(r)

                    last_row = [0] * ((m * n - 1) // 2 - n - (n - 1) // 2)
                    last_row.extend(list(range(2, 2 * n - 1, 2)))
                    last_row.extend([2 * n] * ((n - 1) // 2))
                    last_row.append(n)
                    mat.append(last_row)
                    mat.extend(bottom)
                    results.append((f"B{s} + C2", mat))

            # B_{2st+s+t} -> B_s + B_t
            for s in range(3, rank):
                for t in range(3, s + 1):
                    if rank == 2 * s * t + s + t:
                        m, n = 2 * s + 1, 2 * t + 1
                        n_3_2 = (n - 3) // 2
                        q = np.eye(n_3_2, dtype=int).tolist()
                        for row in q:
                            row.extend([0, 0])
                        rev_id = np.fliplr(np.eye(n_3_2, dtype=int)).tolist()
                        for i, row in enumerate(q):
                            row.extend(rev_id[i])
                        q.append([0] * n_3_2 + [2, 2] + [0] * n_3_2)
                        for row in q:
                            row.append(0)

                        b = np.eye(n_3_2, dtype=int).tolist()
                        for row in b:
                            row.append(0)
                        b.append([0] * n_3_2 + [1])

                        bottom = [list(row) for row in q]
                        for _ in range(2, (m - 1) // 2 + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(q[i])
                        for i in range(len(bottom)):
                            bottom[i].extend(b[i])

                        mat = []
                        for row_idx in range(1, (m - 1) // 2):
                            r = (
                                [0] * (n * (row_idx - 1))
                                + list(range(1, n + 1))
                                + list(range(n - 1, 0, -1))
                            )
                            r.extend(
                                [0]
                                * (
                                    (m * n - 1) // 2
                                    - n * (row_idx - 1)
                                    - (2 * n - 1)
                                )
                            )
                            mat.append(r)

                        last_row = [0] * ((m * n - 1) // 2 - n - (n - 1) // 2)
                        last_row.extend(list(range(2, 2 * n - 1, 2)))
                        last_row.extend([2 * n] * ((n - 1) // 2))
                        last_row.append(n)
                        mat.append(last_row)
                        mat.extend(bottom)
                        results.append((f"B{s} + B{t}", mat))

        elif family == "C":
            if rank % 2 == 0:
                # C_{2k} -> D_k + A_1
                k = rank // 2
                if k >= 4:
                    mat = np.zeros((k + 1, rank), dtype=int)
                    for i in range(k - 1):
                        mat[i, i] = 1
                        mat[i, i + k] = 1
                    mat[k - 1, k - 2] = 1
                    mat[k - 1, k - 1 : rank - 2] = 2
                    mat[k - 1, rank - 2] = 3
                    mat[k - 1, rank - 1] = 4
                    mat[k, :k] = np.arange(1, k + 1)
                    mat[k, k : rank - 1] = np.arange(k - 1, 0, -1)
                    mat[k, rank - 1] = 0
                    results.append((f"D{k} + A1", mat))
            else:
                # C_{2k+1} -> B_k + A_1
                k = (rank - 1) // 2
                if k >= 3:
                    mat = np.zeros((k + 1, rank), dtype=int)
                    mat[0, :] = np.arange(1, rank + 1)
                    for i in range(1, k):
                        mat[i, i - 1] = 1
                        mat[i, rank - i - 1] = 1
                    mat[k, k - 1] = 2
                    mat[k, k] = 2
                    results.append((f"A1 + B{k}", mat))
            # C_t -> C_m + D_s (expanding D2 -> A1 + A1 at s=2)
            for m in range(3, rank):
                for s in range(2, m + 1):
                    if rank == 2 * s * m:
                        n = 2 * s
                        f = np.eye((n - 2) // 2, dtype=int).tolist()
                        for row in f:
                            row.append(0)
                        rev_id = np.fliplr(
                            np.eye((n - 2) // 2, dtype=int)
                        ).tolist()
                        for i, row in enumerate(f):
                            row.extend(rev_id[i])
                        f.append(
                            [0] * ((n // 2) - 2)
                            + [1, 2, 1]
                            + [0] * ((n // 2) - 2)
                        )
                        d = []
                        for row_idx in range(1, m - 1):
                            r = (
                                [0] * (n * (row_idx - 1))
                                + list(range(1, n + 1))
                                + list(range(n - 1, 0, -1))
                            )
                            r.extend(
                                [0] * (m * n - n * (row_idx - 1) - (2 * n - 1))
                            )
                            d.append(r)
                        e1 = list(range(1, n)) + list(range(n, -1, -1))
                        e2 = [0] * n + list(range(1, n + 1))
                        mid = [
                            [0] * (m * n - 2 * n) + e1,
                            [0] * (m * n - 2 * n) + e2,
                        ]
                        bottom = [list(row) for row in f]
                        for i in range(len(bottom)):
                            bottom[i].append(0)
                        for _ in range(2, m + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(f[i])
                                bottom[i].append(0)
                        mat = d + mid + bottom
                        d_name = "A1 + A1" if s == 2 else f"D{s}"
                        results.append((f"C{m} + {d_name}", mat))
            # C_n -> A_1 (Principal embedding)
            results.append(
                ("A1", [[k * (2 * rank - k) for k in range(1, rank + 1)]])
            )

            # C_t -> B_s + C_m
            for m in range(2, rank):
                for s in range(2, rank):
                    if rank == m * (2 * s + 1):
                        n = m
                        m_var = 2 * s + 1
                        d = []
                        for row in range(1, s):
                            r = (
                                [0] * (2 * n * (row - 1))
                                + list(range(1, 2 * n + 1))
                                + list(range(2 * n - 1, 0, -1))
                            )
                            r.extend(
                                [0]
                                * (m_var * n - 2 * n * (row - 1) - (4 * n - 1))
                            )
                            d.append(r)

                        p = np.eye(n - 1, dtype=int).tolist()
                        for row in p:
                            row.append(0)
                        rev_id = np.fliplr(np.eye(n - 1, dtype=int)).tolist()
                        for i, row in enumerate(p):
                            row.extend(rev_id[i])
                        p.append([0] * (n - 1) + [1] + [0] * (n - 1))
                        for row in p:
                            row.append(0)

                        t_mat = np.eye(n - 1, dtype=int).tolist()
                        for row in t_mat:
                            row.append(0)
                        t_mat.append([0] * (n - 1) + [1])

                        bottom = [list(x) for x in p]
                        for _ in range(2, s + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(p[i])
                        for i in range(len(bottom)):
                            bottom[i].extend(t_mat[i])

                        mat_d = list(d)
                        mid_row = (
                            [0] * (m_var * n - 3 * n)
                            + list(range(2, 4 * n + 1, 2))
                            + [4 * n] * n
                        )
                        mat_d.append(mid_row)
                        mat_d.extend(bottom)
                        results.append((f"B{s} + C{m}", mat_d))

        elif family == "D":
            to_dynkin_d = _ParametrizedSpecialEmbeddings._to_dynkin_d
            to_dynkin_b = _ParametrizedSpecialEmbeddings._to_dynkin_b

            # D_{2st} -> D_s + D_t (expanding D2 -> A1 + A1)
            for s in range(2, rank):
                for t in range(s, rank):
                    if rank == 2 * s * t:
                        weights = []
                        for i in range(s):
                            for j in range(t):
                                w1 = np.zeros(s + t, dtype=int)
                                w1[i] = 1
                                w1[s + j] = 1
                                weights.append(w1)
                                w2 = np.zeros(s + t, dtype=int)
                                w2[i] = 1
                                w2[s + j] = -1
                                weights.append(w2)
                        weights.sort(key=lambda x: tuple(x), reverse=True)

                        cols = []
                        current_sum = np.zeros(s + t, dtype=int)

                        for a in range(1, rank - 1):
                            current_sum += weights[a - 1]
                            d_s = to_dynkin_d(current_sum[:s], s)
                            d_t = to_dynkin_d(current_sum[s:], t)
                            cols.append(np.concatenate([d_s, d_t]).tolist())

                        sum_k_minus_1 = (
                            np.sum(weights[:-1], axis=0) - weights[-1]
                        )
                        d_s_k1 = to_dynkin_d(sum_k_minus_1[:s], s) // 2
                        d_t_k1 = to_dynkin_d(sum_k_minus_1[s:], t) // 2
                        cols.append(np.concatenate([d_s_k1, d_t_k1]).tolist())

                        sum_k = np.sum(weights, axis=0)
                        d_s_k = to_dynkin_d(sum_k[:s], s) // 2
                        d_t_k = to_dynkin_d(sum_k[s:], t) // 2
                        cols.append(np.concatenate([d_s_k, d_t_k]).tolist())

                        mat = np.array(cols).T.tolist()
                        name_s = (
                            "A1 + A1"
                            if s == 2
                            else ("A3" if s == 3 else f"D{s}")
                        )
                        name_t = (
                            "A1 + A1"
                            if t == 2
                            else ("A3" if t == 3 else f"D{t}")
                        )
                        results.append((f"{name_s} + {name_t}", mat))

            # D_{t(2s+1)} -> B_s + D_t (expanding D2 -> A1 + A1)
            for s in range(1, rank):
                for t in range(2, rank):
                    if rank == (2 * s + 1) * t:
                        weights = []
                        for i in range(s):
                            for j in range(t):
                                w1 = np.zeros(s + t, dtype=int)
                                w1[i] = 1
                                w1[s + j] = 1
                                weights.append(w1)
                                w2 = np.zeros(s + t, dtype=int)
                                w2[i] = 1
                                w2[s + j] = -1
                                weights.append(w2)
                        for j in range(t):
                            w = np.zeros(s + t, dtype=int)
                            w[s + j] = 1
                            weights.append(w)

                        weights.sort(key=lambda x: tuple(x), reverse=True)

                        cols = []
                        current_sum = np.zeros(s + t, dtype=int)
                        for a in range(1, rank - 1):
                            current_sum += weights[a - 1]
                            d_s = (
                                to_dynkin_b(current_sum[:s], s) if s > 0 else []
                            )
                            d_t = to_dynkin_d(current_sum[s:], t)
                            cols.append(np.concatenate([d_s, d_t]).tolist())

                        sum_k_minus_1 = (
                            np.sum(weights[:-1], axis=0) - weights[-1]
                        )
                        d_s_k1 = (
                            to_dynkin_b(sum_k_minus_1[:s], s) // 2
                            if s > 0
                            else []
                        )
                        d_t_k1 = to_dynkin_d(sum_k_minus_1[s:], t) // 2
                        cols.append(np.concatenate([d_s_k1, d_t_k1]).tolist())

                        sum_k = np.sum(weights, axis=0)
                        d_s_k = to_dynkin_b(sum_k[:s], s) // 2 if s > 0 else []
                        d_t_k = to_dynkin_d(sum_k[s:], t) // 2
                        cols.append(np.concatenate([d_s_k, d_t_k]).tolist())

                        mat = np.array(cols).T.tolist()
                        name_s = "A1" if s == 1 else f"B{s}"
                        name_t = (
                            "A1 + A1"
                            if t == 2
                            else ("A3" if t == 3 else f"D{t}")
                        )

                        results.append((f"{name_s} + {name_t}", mat))

            # D_{m+1} -> B_m
            m = rank - 1
            if rank >= 3 and m >= 2:
                mat = []
                if rank > 2:
                    mat = np.eye(rank - 2, dtype=int).tolist()
                mat.append([0] * (rank - 2))
                mat.append([0] * (rank - 2))
                right_side = [0] * (rank - 2) + [1, 1]
                for i, row in enumerate(mat):
                    row.append(right_side[i])
                results.append((f"B{m}", np.array(mat).T))
                if rank == 4:
                    results.append(
                        (
                            "B3",
                            np.array(
                                [[0, 0, 1, 0], [0, 1, 0, 0], [1, 0, 0, 1]],
                                dtype=int,
                            ),
                        )
                    )
                    results.append(
                        (
                            "B3",
                            np.array(
                                [[0, 0, 0, 1], [0, 1, 0, 0], [1, 0, 1, 0]],
                                dtype=int,
                            ),
                        )
                    )
            # D_{m+2} -> A_1 + B_m
            m = rank - 2
            if rank >= 5:
                mat = np.zeros((m + 1, rank), dtype=int)
                mat[0, :-2] = 2
                mat[0, -2:] = 1
                mat[1:m, 1:m] = np.eye(m - 1, dtype=int)
                mat[m, -2:] = 1
                results.append((f"A1 + B{m}", mat))
            # D_{m+3} -> C_2 + B_m
            m = rank - 3
            if rank >= 6:
                mat = np.zeros((rank - 1, rank), dtype=int)
                mat[0, 1 : rank - 2] = 2
                mat[0, rank - 2 :] = 1
                mat[1, 0] = 1
                if m > 1:
                    mat[2 : rank - 2, 3 : rank - 1] = np.eye(
                        rank - 4, dtype=int
                    )
                mat[-1, -2:] = [-1, 1]
                results.append((f"C2 + B{m}", mat))
            # D_{m} -> C_n + A_1 (m = 2n)
            if rank % 2 == 0:
                n = rank // 2
                if n >= 2:
                    mat = np.zeros((n + 1, rank), dtype=int)
                    for i in range(n - 1):
                        mat[i, i] = 1
                        mat[i, rank - i - 2] = 1
                    mat[n - 1, n - 1] = 1
                    mat[n, : rank - 2] = np.arange(1, rank - 1)
                    mat[n, rank - 2] = n - 1
                    mat[n, rank - 1] = n
                    results.append((f"C{n} + A1", mat))
            # D_{st} -> C_s + C_t
            for m in range(3, rank):
                for n_c in range(2, m + 1):
                    if m % 2 == 0 and n_c % 2 == 0 and rank == 2 * m * n_c:
                        d = []
                        for row_idx in range(1, m - 1):
                            r = (
                                [0] * (2 * n_c * (row_idx - 1))
                                + list(range(1, 2 * n_c + 1))
                                + list(range(2 * n_c - 1, 0, -1))
                            )
                            r.extend(
                                [0]
                                * (
                                    2 * m * n_c
                                    - 2 * n_c * (row_idx - 1)
                                    - (4 * n_c - 1)
                                )
                            )
                            d.append(r)
                        j1 = (
                            list(range(2 * n_c + 1))
                            + list(range(2 * n_c - 1, 0, -1))
                            + [0]
                        )
                        j2 = (
                            [0] * (2 * n_c + 1)
                            + list(range(1, 2 * n_c - 1))
                            + [n_c - 1, n_c]
                        )
                        mid = [
                            [0] * (2 * m * n_c - 4 * n_c - 1) + j1,
                            [0] * (2 * m * n_c - 4 * n_c - 1) + j2,
                        ]
                        k = np.eye(n_c - 1, dtype=int).tolist()
                        for row in k:
                            row.append(0)
                        rev_id = np.fliplr(np.eye(n_c - 1, dtype=int)).tolist()
                        for i, row in enumerate(k):
                            row.extend(rev_id[i])
                        k.append([0] * (n_c - 1) + [1] + [0] * (n_c - 1))
                        for row in k:
                            row.append(0)
                        bottom = [list(row) for row in k]
                        for _ in range(2, m + 1):
                            for i in range(len(bottom)):
                                bottom[i].extend(k[i])
                        results.append((f"C{m} + C{n_c}", d + mid + bottom))
            # D_{r+s+1} -> B_r + B_s
            for r in range(3, rank - 1):
                s = rank - r - 1
                if s > 2:
                    mat_array = (
                        np.vstack(
                            [
                                np.eye(r - 1, dtype=int),
                                np.zeros((rank - r + 1, r - 1), dtype=int),
                            ]
                        )
                        if r > 1
                        else np.zeros((rank, 0), dtype=int)
                    )
                    mid = [0] * (r - 1) + [2] * (rank - r - 1) + [1, 1]
                    mat_array = np.hstack(
                        [mat_array, np.array(mid).reshape(-1, 1)]
                    )
                    if rank - r - 1 != 0:
                        right = np.vstack(
                            [
                                np.zeros((r, rank - r - 1), dtype=int),
                                np.eye(rank - r - 1, dtype=int),
                                np.zeros((1, rank - r - 1), dtype=int),
                            ]
                        )
                        right[-1, -1] = 1
                        mat_array = np.hstack([mat_array, right])
                    results.append((f"B{r} + B{s}", mat_array.T))

        return [(name, np.asarray(mat, dtype=int)) for name, mat in results]


class BranchingEngine:
    """Computes maximal subalgebras and corresponding projection matrices.

    Evaluates maximal regular and special subalgebras `h subset g` and their
    projection matrices `P`. The projection matrix `P` maps every weight `mu_g`
    in the full weight system `Omega_g(Lambda_g)` of a parent representation
    `R_g` onto `P * mu_g` in the weight lattice of `h`, and the branching
    multiplicities `R_g = sum(m_h * R_h)` are obtained by iteratively peeling
    full subalgebra weight systems `Omega_h(Lambda_h)` from the projected
    weight multiset.

    This class supports exhaustive classification of both regular maximal
    subalgebras (via extended Dynkin diagram folding and node deletion) and
    special maximal embeddings (S-subalgebras) parametrized across infinite
    classical families and sporadic exceptional embeddings, mapping LieART
    algorithms strictly into the Bourbaki basis.
    """

    _dict_specials_cache = None
    _branching_cache = None

    @staticmethod
    def _get_bourbaki_to_slansky_matrix(algebra: str) -> np.ndarray:
        """Constructs matrix mapping Bourbaki roots to Slansky convention.

        Constructs the block-diagonal permutation matrix mapping the simple
        root basis from the Bourbaki convention to the Slansky convention.
        Essential for recovering proper target alignments after evaluating
        legacy branching rules.

        Args:
            algebra (str): Simple or direct-sum Lie algebra identifier.

        Returns:
            np.ndarray: Block-diagonal integer permutation matrix mapping
                Bourbaki labels to Slansky labels.
        """
        algebras = [a.strip() for a in algebra.split("+")]
        matrices = []

        for alg in algebras:
            r = rank_of(alg)
            if alg == "U1":
                matrices.append(np.eye(1, dtype=int))
                continue

            mat = np.zeros((r, r), dtype=int)
            for i in range(r):
                v = [0] * r
                v[i] = 1
                v_s = dynkin_bourbaki_to_slansky(alg, tuple(v))
                for j in range(r):
                    mat[j, i] = v_s[j]
            matrices.append(mat)
        return scipy.linalg.block_diag(*matrices)

    @staticmethod
    def _slansky_to_bourbaki(
        source_algebra: str, target_algebra: str, matrix_slansky: np.ndarray
    ) -> np.ndarray:
        """Translates projection matrix from Slansky to Bourbaki basis.

        Args:
            source_algebra (str): Parent Lie algebra identifier.
            target_algebra (str): Subalgebra identifier.
            matrix_slansky (np.ndarray): Projection matrix in the Slansky
                convention.

        Returns:
            np.ndarray: Projection matrix transformed into the Bourbaki
                convention.
        """
        p_orig = BranchingEngine._get_bourbaki_to_slansky_matrix(source_algebra)
        p_targ = BranchingEngine._get_bourbaki_to_slansky_matrix(target_algebra)
        p_targ_inv = p_targ.T
        return p_targ_inv @ matrix_slansky @ p_orig

    @staticmethod
    def _canonicalize_target_blocks(
        target_algebra: str, matrix_bourbaki: np.ndarray
    ) -> tuple[str, np.ndarray]:
        """Sorts composite target components and aligns projection row blocks.

        Expands any non-simple `D2` component into `A1 + A1`, sorts component
        identifiers alphabetically (breaking ties on identical components by
        row-block entries), and permutes the corresponding row blocks of
        `matrix_bourbaki` in lockstep.

        Args:
            target_algebra (str): Target subalgebra specification.
            matrix_bourbaki (np.ndarray): Projection matrix in Bourbaki basis.

        Returns:
            tuple[str, np.ndarray]: Canonicalized `(target_str, matrix)`.
        """
        raw_comps = [
            canonicalize_algebra(c.strip())
            for c in target_algebra.split("+")
            if c.strip()
        ]
        comps: list[str] = []
        for comp in raw_comps:
            if comp == "D2":
                comps.extend(["A1", "A1"])
            elif " + " in comp:
                for sub_c in comp.split("+"):
                    sc = sub_c.strip()
                    if sc == "D2":
                        comps.extend(["A1", "A1"])
                    elif sc:
                        comps.append(sc)
            else:
                comps.append(comp)

        if len(comps) <= 1:
            return comps[0] if comps else target_algebra, matrix_bourbaki

        blocks: list[tuple[str, np.ndarray]] = []
        row_idx = 0
        for comp in comps:
            r_c = 1 if comp == "U1" else rank_of(comp)
            blocks.append((comp, matrix_bourbaki[row_idx : row_idx + r_c, :]))
            row_idx += r_c

        blocks.sort(
            key=lambda item: (item[0], tuple(map(tuple, item[1].tolist())))
        )
        canon_str = " + ".join(b[0] for b in blocks)
        canon_mat = np.vstack([b[1] for b in blocks])
        return canon_str, canon_mat

    @staticmethod
    def _discover_special_subalgebras(algebra: str) -> list:
        """Extracts maximal special embeddings (S-subalgebras).

        Evaluates the origin algebra against hardcoded sporadic exceptional
        embeddings and parameterized infinite classical families.
        Translates all extracted Slansky projection matrices natively into
        the Bourbaki convention.

        Args:
            algebra (str): Canonical origin Lie algebra identifier.

        Returns:
            list: List of `(target_algebra, matrix_bourbaki)` tuples for
                maximal special embeddings.
        """
        special_branchings = []
        seen_specials = set()

        if BranchingEngine._dict_specials_cache is None:
            import json
            import os

            from ..utils import _emit_user_warning

            cache_path = os.path.join(
                os.path.dirname(__file__), "special_embeddings.json"
            )
            err_detail: str | None = None
            try:
                with open(cache_path, encoding="utf-8") as f:
                    loaded_specials = json.load(f)
                if isinstance(loaded_specials, dict):
                    BranchingEngine._dict_specials_cache = loaded_specials
                else:
                    err_detail = "expected JSON object"
            except (OSError, ValueError) as exc:
                err_detail = str(exc)
            if err_detail is not None:
                _emit_user_warning(
                    (
                        f"Unable to read special_embeddings.json at "
                        f"{cache_path} ({err_detail}). Special embeddings "
                        "will not be available."
                    ),
                    stacklevel=2,
                )
                BranchingEngine._dict_specials_cache = {}

        dict_specials = BranchingEngine._dict_specials_cache
        if algebra in dict_specials:
            for target_alg, matrix in dict_specials[algebra]:
                canon_t, matrix_bourbaki = (
                    BranchingEngine._canonicalize_target_blocks(
                        target_alg, np.array(matrix, dtype=int)
                    )
                )
                sig = (canon_t, tuple(map(tuple, matrix_bourbaki)))
                if sig not in seen_specials:
                    seen_specials.add(sig)
                    special_branchings.append((canon_t, matrix_bourbaki))

        # Parametrized Infinite Classical Families
        for target_alg, matrix in _ParametrizedSpecialEmbeddings.generate(
            algebra
        ):
            try:
                matrix_slansky = np.array(matrix, dtype=int)
                matrix_bourbaki = BranchingEngine._slansky_to_bourbaki(
                    algebra, target_alg, matrix_slansky
                )
                canon_t, matrix_bourbaki = (
                    BranchingEngine._canonicalize_target_blocks(
                        target_alg, matrix_bourbaki
                    )
                )
                sig = (canon_t, tuple(map(tuple, matrix_bourbaki)))
                if sig not in seen_specials:
                    seen_specials.add(sig)
                    special_branchings.append((canon_t, matrix_bourbaki))
            except ValueError:
                # Parameterized classical subalgebra rank falls below the
                # valid Cartan rank threshold (e.g., B_r with r < 2 or D_r
                # with r < 2); skip that specialization.
                continue

        return special_branchings

    @staticmethod
    def _get_standard_cartan(algebra: str) -> np.ndarray:
        """Retrieves exact integer Cartan matrix for a simple Lie algebra.

        Args:
            algebra (str): Simple Lie algebra identifier.

        Returns:
            np.ndarray: Two-dimensional integer Cartan matrix.
        """
        return RootSpace(algebra).cartan_matrix

    @staticmethod
    def _cartan_to_digraph(cartan_matrix: np.ndarray):
        """Maps a Cartan matrix to a directed graph.

        Simple roots map to nodes, and non-zero Cartan matrix elements
        dictate integer weights of the directed edges connecting them.

        Args:
            cartan_matrix (np.ndarray): Integer Cartan matrix.

        Returns:
            nx.DiGraph: Directed graph with root indices as nodes and
                off-diagonal Cartan entries as edge weights.
        """
        import networkx as nx

        graph = nx.DiGraph()
        n = cartan_matrix.shape[0]
        for i in range(n):
            graph.add_node(i)
        for i in range(n):
            for j in range(n):
                if i != j and cartan_matrix[i, j] != 0:
                    graph.add_edge(i, j, weight=cartan_matrix[i, j])
        return graph

    @staticmethod
    def _identify_component(
        cartan_sub: np.ndarray,
    ) -> tuple[str | None, list[int] | None]:
        """Topologically matches unknown Cartan sub-matrix to a Lie algebra.

        Performs a directed graph isomorphism search to recognize the simple
        algebra identifier and the precise node permutation required to align
        their simple roots.

        Args:
            cartan_sub (np.ndarray): Connected Cartan sub-matrix.

        Returns:
            tuple[str | None, list[int] | None]: Matched canonical algebra
                identifier and node permutation list, or `(None, None)` if
                no match is found.
        """
        import networkx as nx

        g_sub = BranchingEngine._cartan_to_digraph(cartan_sub)

        # Build Standard Digraphs dynamically up to max target rank
        standard_digraphs = {}
        r_target = cartan_sub.shape[0]
        for fam in ["A", "B", "C", "D"]:
            if fam == "D" and r_target < 4:
                continue
            if fam == "B" and r_target < 3:
                continue
            if fam == "C" and r_target < 2:
                continue
            alg = f"{fam}{r_target}"
            standard_digraphs[alg] = BranchingEngine._cartan_to_digraph(
                BranchingEngine._get_standard_cartan(alg)
            )
        if r_target in [2, 4, 6, 7, 8]:
            for alg in ["G2", "F4", "E6", "E7", "E8"]:
                if int(alg[1]) == r_target:
                    standard_digraphs[alg] = BranchingEngine._cartan_to_digraph(
                        BranchingEngine._get_standard_cartan(alg)
                    )

        def edge_match(e1: dict, e2: dict) -> bool:
            """Checks whether two directed graph edges carry equal weights.

            Args:
                e1 (dict): Edge attribute dictionary of the first graph.
                e2 (dict): Edge attribute dictionary of the second graph.

            Returns:
                bool: True if the edge weights are equal.
            """
            return bool(e1["weight"] == e2["weight"])

        for alg, g_std in standard_digraphs.items():
            matcher = nx.algorithms.isomorphism.DiGraphMatcher(
                g_sub, g_std, edge_match=edge_match
            )
            if matcher.is_isomorphic():
                mapping = matcher.mapping
                inv_map = {v: k for k, v in mapping.items()}
                perm = [inv_map[i] for i in range(len(g_std.nodes))]
                return canonicalize_algebra(alg), perm
        return None, None

    @staticmethod
    def _get_extended_cartan_and_projection(
        algebra: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Constructs the extended Cartan matrix `A^(1)` for a Lie algebra.

        Adjoins the affine node associated with the adjoint representation's
        highest weight. Simultaneously computes the canonical projection matrix
        `P` that maps the extended root system back to the finite algebra.

        Args:
            algebra (str): Simple Lie algebra identifier.

        Returns:
            tuple[np.ndarray, np.ndarray]: Extended Cartan matrix `A^(1)`
                of shape `(n + 1, n + 1)` and full `(n + 1, n)` root
                projection matrix.
        """
        rs = RootSpace(algebra)
        cartan = rs.cartan_matrix
        n = rs.rank

        from fractions import Fraction

        d_diag = [Fraction(1, 1)] * n
        queue = [0]
        visited = {0}
        while queue:
            i = queue.pop(0)
            for j in range(n):
                if cartan[i, j] != 0 and j not in visited:
                    d_diag[j] = d_diag[i] * Fraction(
                        int(cartan[j, i]), int(cartan[i, j])
                    )
                    visited.add(j)
                    queue.append(j)
        lcm = np.lcm.reduce([x.denominator for x in d_diag])
        d_int = np.array([int(x * lcm) for x in d_diag], dtype=int)
        max_d = np.max(d_int)

        hw = np.array(adjoint_highest_weight(algebra), dtype=int)
        c = np.linalg.solve(cartan.T, hw)
        c = np.round(c).astype(int)

        a_ext = np.zeros((n + 1, n + 1), dtype=int)
        a_ext[1:, 1:] = cartan
        a_ext[0, 0] = 2
        for i in range(n):
            a_ext[0, i + 1] = -hw[i]
            a_ext[i + 1, 0] = round(-hw[i] * d_int[i] / max_d)

        m_full = np.zeros((n + 1, n), dtype=int)
        m_full[1:, :] = np.eye(n, dtype=int)
        for j in range(n):
            m_full[0, j] = round(-c[j] * d_int[j] / max_d)

        return a_ext, m_full

    @staticmethod
    def _discover_regular_subalgebras(algebra: str) -> list:
        """Extracts semisimple maximal regular and corank-1 Levi subalgebras.

        Deletes nodes from the extended Dynkin diagram with prime Kac marks
        `a_i` (Borel--de Siebenthal's criterion) to obtain maximal semisimple
        regular subalgebras, and deletes each finite node `i in {1, ..., r}`
        from the ordinary Dynkin diagram to catalog all corank-1 non-semisimple
        Levi subalgebras `h_ss + U(1)` (strictly maximal when `a_i = 1`, while
        nodes with `a_i >= 2` sit inside a semisimple Borel--de Siebenthal
        subalgebra). Resolves `U(1)` charge rows by enforcing Weyl invariance.

        Args:
            algebra (str): Simple Lie algebra identifier.

        Returns:
            list: List of unique `(target_algebra, proj_mat)` tuples for
            regular embeddings.
        """
        import networkx as nx

        a_ext, m_full = BranchingEngine._get_extended_cartan_and_projection(
            algebra
        )
        n = a_ext.shape[0] - 1
        branchings = []

        rs = RootSpace(algebra)
        hw = adjoint_highest_weight(algebra)
        c = np.linalg.solve(rs.cartan_matrix.T, hw)
        c_labels = [1] + [round(x) for x in c]

        def is_prime(num: int) -> bool:
            """Tests whether an integer is prime.

            Args:
                num (int): Integer to test.

            Returns:
                bool: True if `num` is a prime integer.
            """
            if num <= 1:
                return False
            return all(num % i != 0 for i in range(2, int(num**0.5) + 1))

        for drop_idx in range(n + 1):
            if not is_prime(c_labels[drop_idx]):
                continue

            keep_idxs = [i for i in range(n + 1) if i != drop_idx]
            a_sub = a_ext[np.ix_(keep_idxs, keep_idxs)]
            g_sub = BranchingEngine._cartan_to_digraph(a_sub)
            components = list(nx.weakly_connected_components(g_sub))

            comp_algs = []
            valid = True
            for comp in components:
                comp_nodes = sorted(comp)
                a_comp = a_sub[np.ix_(comp_nodes, comp_nodes)]
                if len(comp_nodes) == 1:
                    if a_comp[0, 0] == 2:
                        comp_algs.append(("A1", [keep_idxs[comp_nodes[0]]]))
                    continue

                alg_name, perm = BranchingEngine._identify_component(a_comp)
                if alg_name:
                    global_perm = [keep_idxs[comp_nodes[p]] for p in perm]
                    comp_algs.append((alg_name, global_perm))
                else:
                    valid = False
                    break

            if not valid:
                continue

            comp_algs.sort(key=lambda x: x[0])
            final_alg_name = " + ".join([x[0] for x in comp_algs])

            final_rows = []
            for _, p in comp_algs:
                final_rows.extend(p)

            proj_mat = m_full[final_rows, :]

            target_rs = RootSpace(final_alg_name)
            mapped_hw = np.dot(proj_mat, hw)

            weyl_mat = np.eye(target_rs.rank, dtype=int)
            curr = list(mapped_hw)
            while True:
                changed = False
                for i in range(target_rs.rank):
                    if curr[i] < 0 and target_rs.cartan_matrix[i, i] > 0:
                        refl_mat = np.eye(target_rs.rank, dtype=int)
                        refl_mat[:, i] -= target_rs.cartan_matrix[i, :]
                        weyl_mat = np.dot(refl_mat, weyl_mat)
                        curr = target_rs.weyl_reflect(curr, i)
                        changed = True
                if not changed:
                    break

            proj_mat = np.dot(weyl_mat, proj_mat)
            branchings.append((final_alg_name, proj_mat))

        def _levi_u1_row(drop_node_1b: int) -> np.ndarray:
            """Solve `A * v = e_{drop}` in exact rationals and scale coprime.

            Args:
                drop_node_1b (int): 1-based deleted finite Dynkin node index.

            Returns:
                np.ndarray: Primitive integer Levi `U(1)` charge row of length
                    `n`.
            """
            e_col = sp.zeros(n, 1)
            e_col[drop_node_1b - 1, 0] = 1
            # Solve A * v = e_{drop_idx - 1} in exact rationals via SymPy LU
            # without floating-point inversion or denominator cutoffs.
            u1_col = sp.Matrix(rs.cartan_matrix).LUsolve(e_col)
            rats = [sp.Rational(u1_col[idx, 0]) for idx in range(n)]
            lcm_den = math.lcm(*(int(r_val.q) for r_val in rats))
            ints = [int(r_val * lcm_den) for r_val in rats]
            gcd_val = math.gcd(*ints)
            if gcd_val > 0:
                ints = [val // gcd_val for val in ints]
            return np.array(ints, dtype=int)

        for drop_idx in range(1, n + 1):
            keep_idxs = [i for i in range(1, n + 1) if i != drop_idx]
            if len(keep_idxs) == 0:
                # The U(1) charge vector must be invariant under the Weyl
                # group of the regular subalgebra (A * v proportional to
                # e_{drop_idx - 1}).
                u1_int = _levi_u1_row(drop_idx)
                branchings.append(("U1", u1_int.reshape(1, n)))
                continue

            a_sub = rs.cartan_matrix[
                np.ix_([k - 1 for k in keep_idxs], [k - 1 for k in keep_idxs])
            ]
            g_sub = BranchingEngine._cartan_to_digraph(a_sub)
            components = list(nx.weakly_connected_components(g_sub))

            comp_algs = []
            valid = True
            for comp in components:
                comp_nodes = sorted(comp)
                a_comp = a_sub[np.ix_(comp_nodes, comp_nodes)]
                if len(comp_nodes) == 1:
                    if a_comp[0, 0] == 2:
                        comp_algs.append(("A1", [keep_idxs[comp_nodes[0]]]))
                    continue

                alg_name, perm = BranchingEngine._identify_component(a_comp)
                if alg_name:
                    global_perm = [keep_idxs[comp_nodes[p]] for p in perm]
                    comp_algs.append((alg_name, global_perm))
                else:
                    valid = False
                    break

            if not valid:
                continue

            comp_algs.sort(key=lambda x: x[0])
            final_alg_name = " + ".join([x[0] for x in comp_algs]) + " + U1"

            final_rows = []
            for _, p in comp_algs:
                final_rows.extend(p)

            proj_mat = m_full[final_rows, :]

            # The U(1) charge vector must be invariant under the Weyl group
            # of the regular subalgebra.
            u1_int = _levi_u1_row(drop_idx)

            proj_mat = np.vstack([proj_mat, u1_int])

            target_rs = RootSpace(final_alg_name)
            mapped_hw = np.dot(proj_mat, hw)

            weyl_mat = np.eye(target_rs.rank, dtype=int)
            curr = list(mapped_hw)
            while True:
                changed = False
                for i in range(target_rs.rank):
                    if curr[i] < 0 and target_rs.cartan_matrix[i, i] > 0:
                        refl_mat = np.eye(target_rs.rank, dtype=int)
                        refl_mat[:, i] -= target_rs.cartan_matrix[i, :]
                        weyl_mat = np.dot(refl_mat, weyl_mat)
                        curr = target_rs.weyl_reflect(curr, i)
                        changed = True
                if not changed:
                    break

            proj_mat = np.dot(weyl_mat, proj_mat)
            branchings.append((final_alg_name, proj_mat))

        unique_branchings = []
        seen = set()
        for target, proj in branchings:
            # Canonicalize row ordering for topological uniqueness
            sort_idx = np.lexsort(proj.T[::-1])
            canonical_proj = proj[sort_idx]
            sig = (target, tuple(map(tuple, canonical_proj)))
            if sig not in seen:
                seen.add(sig)
                unique_branchings.append((target, proj))

        return unique_branchings

    @staticmethod
    def get_subalgebras(
        algebra: str | RootSpace,
        include_types: Sequence[str] | set[str] | str | None = None,
    ) -> list:
        """Extracts maximal subalgebras `h subset g`.

        Extracts the complete set of maximal subalgebras for a given simple
        (or composite) Lie algebra `g`. This includes both regular subalgebras
        obtained via node deletion of the extended Dynkin diagram and special
        S-subalgebras. Yields the projection matrix `P` in the Bourbaki
        convention, mapping the weight space of `g` to that of `h`.

        Args:
            algebra (str | RootSpace): Lie algebra identifier or `RootSpace`.
            include_types (Sequence[str] | set[str] | str | None, optional):
                Optional filter for embedding types (`"R"`, `"S"`, `"D"`,
                `"RS"`, `"RSD"`, `"regular"`, `"special"`, `"diagonal"`,
                `"non-semisimple"`). Defaults to None.

        Returns:
            list: List of `(target_algebra, projection_matrix, type)` tuples.
        """
        import numpy as np

        algebra = canonicalize_algebra(algebra)
        if algebra == "D2" or " + " in algebra:
            comp_res = BranchingEngine.get_subalgebras_composite(algebra)
            return _filter_subalgebra_entries(comp_res, include_types)
        if BranchingEngine._branching_cache is None:
            cache_file = os.path.join(
                os.path.dirname(__file__), "branching_cache.json"
            )
            if os.path.exists(cache_file):
                err_detail: str | None = None
                try:
                    with open(cache_file, encoding="utf-8") as f:
                        loaded_cache = json.load(f)
                    if isinstance(loaded_cache, dict):
                        BranchingEngine._branching_cache = loaded_cache
                    else:
                        err_detail = "expected JSON object"
                except (OSError, ValueError) as exc:
                    err_detail = str(exc)
                if err_detail is not None:
                    from ..utils import _emit_user_warning

                    # Corrupt or unreadable cache file: warn and fall back to
                    # dynamic Borel-de Siebenthal / special subalgebra search.
                    _emit_user_warning(
                        f"Corrupt or unreadable branching_cache.json at "
                        f"{cache_file} ({err_detail}); falling back to "
                        "dynamic subalgebra discovery.",
                        stacklevel=2,
                    )
                    BranchingEngine._branching_cache = {}
            else:
                BranchingEngine._branching_cache = {}

        cache = BranchingEngine._branching_cache
        if cache:
            raw_entries = None
            col_perm = None
            if algebra in cache:
                raw_entries = cache[algebra]
            elif algebra == "C2" and "B2" in cache:
                raw_entries = cache["B2"]
                col_perm = [1, 0]
            elif algebra == "D3" and "A3" in cache:
                raw_entries = cache["A3"]
                col_perm = [1, 0, 2]

            if raw_entries is not None:
                deduped = []
                seen = set()
                for entry in raw_entries:
                    target = entry["target"]
                    mat = np.array(entry["projection_matrix"], dtype=int)
                    if col_perm is not None:
                        mat = mat[:, col_perm]
                    emb_type = entry.get("type", "R")
                    sort_idx = np.lexsort(mat.T[::-1])
                    canonical_proj = mat[sort_idx]
                    sig = (
                        target,
                        tuple(map(tuple, canonical_proj)),
                        emb_type,
                    )
                    if sig not in seen:
                        seen.add(sig)
                        deduped.append((target, mat, emb_type))
                return _filter_subalgebra_entries(deduped, include_types)

        regular = BranchingEngine._discover_regular_subalgebras(algebra)
        special = BranchingEngine._discover_special_subalgebras(algebra)

        all_branchings = []
        seen = set()
        for name, mat in regular:
            sort_idx = np.lexsort(mat.T[::-1])
            sig = (name, tuple(map(tuple, mat[sort_idx])), "R")
            if sig not in seen:
                seen.add(sig)
                all_branchings.append((name, mat, "R"))
        for name, mat in special:
            sort_idx = np.lexsort(mat.T[::-1])
            sig = (name, tuple(map(tuple, mat[sort_idx])), "S")
            if sig not in seen:
                seen.add(sig)
                all_branchings.append((name, mat, "S"))

        return _filter_subalgebra_entries(all_branchings, include_types)

    @classmethod
    def get_subalgebras_composite(cls, algebra: str) -> list:
        """Compute single-step maximal embeddings for a composite algebra.

        Decomposes a direct sum `g = sum_i g_i` into single-step maximal
        subalgebras. The procedure evaluates factor-wise branchings (maximal
        regular and special subalgebras of each factor) and diagonal
        contractions `h subset h + h` for identical components. Projection
        matrices are formed via block-diagonal embedding with identity
        spectator blocks, followed by canonical component sorting and
        row-permutation synchronization.

        Args:
            algebra (str): Direct-sum Lie algebra specification
                (e.g., `"A1 + A2"`).

        Returns:
            list: List of tuples `(canonical_str, P_step, emb_type)` where
                `canonical_str` is the sorted direct-sum string,
                `P_step` is the integer projection matrix in Bourbaki
                convention, and `emb_type` designates regular (`"R"`),
                special (`"S"`), or diagonal (`"D"`) embeddings.
        """
        import numpy as np

        algebra = canonicalize_algebra(algebra)
        if algebra == "D2":
            return cls.get_subalgebras_composite("A1 + A1")
        comps = [s.strip() for s in algebra.split("+") if s.strip()]
        single_step_branchings = []
        seen_hashes = set()

        def get_rank(c: str) -> int:
            """Returns the Cartan rank of a simple or U(1) algebra component.

            Args:
                c (str): Component algebra identifier.

            Returns:
                int: Rank of the component algebra (1 for `"U1"`).
            """
            if c == "U1":
                return 1
            return rank_of(c)

        ranks = [get_rank(c) for c in comps]

        # 3. Iterative Factor Branching (Maximal Embeddings)
        for i, comp_i in enumerate(comps):
            if comp_i == "U1":
                continue

            subalgebras = cls.get_subalgebras(comp_i)
            for target_sub_str, proj_sub_matrix, emb_type in subalgebras:
                rank_left = sum(ranks[:i])
                rank_right = sum(ranks[i + 1 :])

                i_left = (
                    np.eye(rank_left, dtype=int)
                    if rank_left > 0
                    else np.zeros((0, 0), dtype=int)
                )
                i_right = (
                    np.eye(rank_right, dtype=int)
                    if rank_right > 0
                    else np.zeros((0, 0), dtype=int)
                )

                if rank_left > 0 and rank_right > 0:
                    p_raw = scipy.linalg.block_diag(
                        i_left, proj_sub_matrix, i_right
                    )
                elif rank_left > 0:
                    p_raw = scipy.linalg.block_diag(i_left, proj_sub_matrix)
                elif rank_right > 0:
                    p_raw = scipy.linalg.block_diag(proj_sub_matrix, i_right)
                else:
                    p_raw = proj_sub_matrix

                raw_new_comps = comps[:i]
                if " + " in target_sub_str:
                    raw_new_comps.extend(
                        [
                            s.strip()
                            for s in target_sub_str.split("+")
                            if s.strip()
                        ]
                    )
                else:
                    raw_new_comps.append(target_sub_str)
                raw_new_comps.extend(comps[i + 1 :])

                # 4. Canonical Sorting & Row Permutation Sync
                sorted_indices = sorted(
                    range(len(raw_new_comps)), key=lambda k: raw_new_comps[k]
                )

                row_perm = []
                curr_row = 0
                block_indices = []
                for comp in raw_new_comps:
                    r = get_rank(comp)
                    block_indices.append(list(range(curr_row, curr_row + r)))
                    curr_row += r

                for idx in sorted_indices:
                    row_perm.extend(block_indices[idx])

                p_step = p_raw[row_perm, :]
                canonical_str = " + ".join(
                    [raw_new_comps[idx] for idx in sorted_indices]
                )

                sig = (canonical_str, tuple(map(tuple, np.round(p_step, 8))))
                if sig not in seen_hashes:
                    seen_hashes.add(sig)
                    single_step_branchings.append(
                        (canonical_str, p_step, emb_type)
                    )

        # 5. Diagonal Embeddings (Identity Contraction across identical pairs)
        for i in range(len(comps)):
            if comps[i] == "U1":
                continue
            for j in range(i + 1, len(comps)):
                if comps[i] != comps[j]:
                    continue

                r_total = sum(ranks)
                r = ranks[i]

                p_diag = np.zeros((r_total - r, r_total), dtype=int)

                target_row = 0
                origin_col = 0

                for k, _comp in enumerate(comps):
                    comp_r = ranks[k]
                    if k not in (i, j):
                        p_diag[
                            target_row : target_row + comp_r,
                            origin_col : origin_col + comp_r,
                        ] = np.eye(comp_r, dtype=int)
                        target_row += comp_r
                    elif k == i:
                        p_diag[
                            target_row : target_row + comp_r,
                            origin_col : origin_col + comp_r,
                        ] = np.eye(comp_r, dtype=int)
                        col_j = sum(ranks[:j])
                        p_diag[
                            target_row : target_row + comp_r,
                            col_j : col_j + comp_r,
                        ] = np.eye(comp_r, dtype=int)
                        target_row += comp_r

                    origin_col += comp_r

                raw_new_comps = [c for idx, c in enumerate(comps) if idx != j]

                sorted_indices = sorted(
                    range(len(raw_new_comps)), key=lambda k: raw_new_comps[k]
                )

                row_perm = []
                curr_row = 0
                block_indices = []
                for comp in raw_new_comps:
                    comp_r = get_rank(comp)
                    block_indices.append(
                        list(range(curr_row, curr_row + comp_r))
                    )
                    curr_row += comp_r

                for idx in sorted_indices:
                    row_perm.extend(block_indices[idx])

                p_step = p_diag[row_perm, :]
                canonical_str = " + ".join(
                    [raw_new_comps[idx] for idx in sorted_indices]
                )

                sig = (canonical_str, tuple(map(tuple, np.round(p_step, 8))))
                if sig not in seen_hashes:
                    seen_hashes.add(sig)
                    single_step_branchings.append((canonical_str, p_step, "D"))

        # 6. Deduplication & Deterministic Return
        single_step_branchings.sort(key=lambda x: (x[0], np.sum(x[1])))
        return single_step_branchings


def _normalize_embedding_type(emb_type: str | None) -> str | None:
    """Normalizes user-facing embedding type labels to canonical codes.

    Args:
        emb_type (str | None): Embedding type string (`"R"`, `"regular"`,
            `"S"`, `"special"`, `"D"`, `"diagonal"`, `"non-semisimple"`).

    Returns:
        str | None: Normalized code (`"R"`, `"S"`, `"D"`, `"non-semisimple"`,
            or `None`).

    Raises:
        TypeError: If `emb_type` is neither `None` nor a `str`.
        ValueError: If `emb_type` is not a recognized embedding type code.
    """
    if emb_type is None:
        return None
    if not isinstance(emb_type, str):
        raise TypeError(
            f"embedding_type must be a string or None, got {emb_type!r}."
        )
    t = emb_type.strip().lower()
    if t in ("r", "regular"):
        return "R"
    if t in ("s", "special"):
        return "S"
    if t in ("d", "diagonal"):
        return "D"
    if t in ("non-semisimple", "non_semisimple", "nonsemisimple"):
        return "non-semisimple"
    raise ValueError(
        f"Unrecognized embedding_type {emb_type!r}; expected 'R' ('regular'), "
        "'S' ('special'), 'D' ('diagonal'), or 'non-semisimple'."
    )


def _expand_include_types(
    include_types: Sequence[str] | set[str] | str | None,
) -> set[str] | None:
    """Validate and expand `include_types` (including `'RS'` / `'RSD'`).

    Args:
        include_types (Sequence[str] | set[str] | str | None): Optional
            embedding type filter specification.

    Returns:
        set[str] | None: Set of canonical embedding type codes, or `None`.

    Raises:
        TypeError: If `include_types` or an item has an invalid type.
        ValueError: If an embedding type token is unrecognized or empty.
    """
    if include_types is None:
        return None
    if isinstance(include_types, str):
        s_clean = include_types.strip()
        if not s_clean:
            raise ValueError("include_types string cannot be empty.")
        if len(s_clean) > 1 and set(s_clean.upper()) <= {"R", "S", "D"}:
            return {ch.upper() for ch in s_clean}
        norm = _normalize_embedding_type(s_clean)
        assert norm is not None
        return {norm}
    if not isinstance(include_types, (Sequence, set)):
        raise TypeError(
            f"include_types must be a string or collection, got "
            f"{include_types!r}."
        )
    out: set[str] = set()
    for item in include_types:
        if isinstance(item, str):
            s_it = item.strip()
            if len(s_it) > 1 and set(s_it.upper()) <= {"R", "S", "D"}:
                out.update(ch.upper() for ch in s_it)
                continue
        norm = _normalize_embedding_type(item)
        if norm is not None:
            out.add(norm)
    return out


def _filter_subalgebra_entries(
    entries: list[tuple[str, np.ndarray, str]],
    include_types: Sequence[str] | set[str] | str | None,
) -> list[tuple[str, np.ndarray, str]]:
    """Filter `(target, projection_matrix, type)` entries by `include_types`.

    Args:
        entries (list[tuple[str, np.ndarray, str]]): Raw subalgebra triples.
        include_types (Sequence[str] | set[str] | str | None): Optional
            embedding type filter.

    Returns:
        list[tuple[str, np.ndarray, str]]: Filtered subalgebra triples.
    """
    norm_types = _expand_include_types(include_types)
    if norm_types is None:
        return entries
    filtered: list[tuple[str, np.ndarray, str]] = []
    for target, proj, emb in entries:
        if emb in norm_types or (
            "non-semisimple" in norm_types and emb == "R" and "U1" in target
        ):
            filtered.append((target, proj, emb))
    return filtered


def _weyl_canonicalize_projection(
    rs_target: RootSpace,
    comps_target: list[str],
    p_mat: np.ndarray,
    *,
    sort_identical_blocks: bool = False,
) -> np.ndarray:
    """Canonicalize `p_mat` in the lexicographic dominant chamber of `target`.

    Applies simple Weyl reflections of `rs_target` until `[p_mat @ 1, p_mat]`
    has lexicographically non-negative rows on every semisimple simple root,
    normalizes `U1` rows to have positive leading non-zero entry, and
    optionally sorts row blocks of identical components in `comps_target`.

    Args:
        rs_target (RootSpace): Bourbaki `RootSpace` of the target subalgebra.
        comps_target (list[str]): Component list aligned with rows of `p_mat`.
        p_mat (np.ndarray): Integer projection matrix `(r_target, r_source)`.
        sort_identical_blocks (bool, optional): Sort row blocks belonging to
            identical adjacent/grouped target components. Defaults to False.

    Returns:
        np.ndarray: Canonicalized integer projection matrix.
    """
    mat = np.asarray(p_mat, dtype=int).copy()
    r_tgt, r_src = mat.shape
    if r_tgt == 0 or r_src == 0:
        return mat
    ones = np.ones((r_src, 1), dtype=int)
    cm = rs_target.cartan_matrix
    ss_rows = [i for i in range(r_tgt) if cm[i, i] > 0]
    if ss_rows:
        aug = np.hstack([mat @ ones, mat])
        while True:
            changed = False
            for i in ss_rows:
                row_i = aug[i]
                nz = np.flatnonzero(row_i)
                if nz.size > 0 and int(row_i[nz[0]]) < 0:
                    # Reflect row j -> row_j - cm[i, j] * row_i (Wait: weight
                    # reflection w' = w - w_i * cm[i, :], so w'_j = w_j -
                    # cm[i, j] * w_i!)
                    col_ci = cm[i, :].reshape(-1, 1)
                    aug = aug - col_ci * row_i.reshape(1, -1)
                    changed = True
                    break
            if not changed:
                break
        mat = aug[:, 1:]

    row_off = 0
    blocks_by_comp: list[tuple[str, list[int]]] = []
    for comp in comps_target:
        rk_c = 1 if comp == "U1" else rank_of(comp)
        if comp == "U1":
            nz = np.flatnonzero(mat[row_off])
            if nz.size > 0 and int(mat[row_off, nz[0]]) < 0:
                mat[row_off] = -mat[row_off]
        blocks_by_comp.append((comp, list(range(row_off, row_off + rk_c))))
        row_off += rk_c

    if sort_identical_blocks and len(blocks_by_comp) > 1:
        idx_pos = 0
        new_order: list[int] = []
        while idx_pos < len(blocks_by_comp):
            c_name = blocks_by_comp[idx_pos][0]
            end_pos = idx_pos + 1
            while (
                end_pos < len(blocks_by_comp)
                and blocks_by_comp[end_pos][0] == c_name
            ):
                end_pos += 1
            if end_pos - idx_pos > 1:
                grp = blocks_by_comp[idx_pos:end_pos]
                grp.sort(
                    key=lambda item: tuple(
                        int(x) for r_i in item[1] for x in mat[r_i]
                    ),
                    reverse=True,
                )
                for _, r_idxs in grp:
                    new_order.extend(r_idxs)
            else:
                new_order.extend(blocks_by_comp[idx_pos][1])
            idx_pos = end_pos
        mat = mat[new_order, :]
    return mat


def _build_source_probe_orbits(
    origin_comps: list[str],
) -> list[np.ndarray]:
    """Construct compact `W(g)`-invariant weight-orbit matrices per component.

    For each component of `origin_comps`, builds full-rank padded arrays of
    all roots (`Phi`) and minimal fundamental/conjugate/spinor Weyl orbits so
    two projection matrices have identical projected dominant multisets if and
    only if they induce equivalent branching maps on `g`.

    Args:
        origin_comps (list[str]): Canonical component list of `source_algebra`.

    Returns:
        list[np.ndarray]: Sequence of integer probe matrices `(n_weights, r_g)`.
    """
    from .representations import get_conjugate_weight
    from .root_space import lowest_orbit, orbit

    ranks = [1 if c == "U1" else rank_of(c) for c in origin_comps]
    r_tot = sum(ranks)
    probes: list[np.ndarray] = []
    offset = 0
    for comp, rk in zip(origin_comps, ranks, strict=True):
        if comp == "A0" or rk == 0:
            continue
        if comp == "U1":
            vec = np.zeros((1, r_tot), dtype=int)
            vec[0, offset] = 1
            probes.append(vec)
            offset += 1
            continue
        rs_c = RootSpace(comp, slansky=False)
        pos_d = rs_c.get_positive_roots_dynkin()
        if pos_d:
            pos_arr = np.array(pos_d, dtype=int)
            all_roots = np.vstack([pos_arr, -pos_arr])
            pad_r = np.zeros((all_roots.shape[0], r_tot), dtype=int)
            pad_r[:, offset : offset + rk] = all_roots
            probes.append(pad_r)
        sub_algs = ["A1", "A1"] if comp == "D2" else [comp]
        sub_off = offset
        for s_alg in sub_algs:
            s_rk = rank_of(s_alg)
            low_orb = lowest_orbit(s_alg, slansky=False)
            if low_orb:
                arr_l = np.array(low_orb, dtype=int)
                pad_l = np.zeros((arr_l.shape[0], r_tot), dtype=int)
                pad_l[:, sub_off : sub_off + s_rk] = arr_l
                probes.append(pad_l)
                hw_l = next(w for w in low_orb if all(x >= 0 for x in w))
                cw_l = get_conjugate_weight(s_alg, hw_l, slansky=False)
                if cw_l != hw_l:
                    c_orb = orbit(s_alg, cw_l, slansky=False)
                    arr_c = np.array(c_orb, dtype=int)
                    pad_c = np.zeros((arr_c.shape[0], r_tot), dtype=int)
                    pad_c[:, sub_off : sub_off + s_rk] = arr_c
                    probes.append(pad_c)
            if s_alg.startswith("D") and 4 <= s_rk <= 8:
                for sp_hw in (
                    tuple([0] * (s_rk - 2) + [1, 0]),
                    tuple([0] * (s_rk - 1) + [1]),
                ):
                    sp_orb = orbit(s_alg, sp_hw, slansky=False)
                    arr_s = np.array(sp_orb, dtype=int)
                    pad_s = np.zeros((arr_s.shape[0], r_tot), dtype=int)
                    pad_s[:, sub_off : sub_off + s_rk] = arr_s
                    probes.append(pad_s)
            sub_off += s_rk
        offset += rk
    return probes


def _reflect_rows_to_dominant(
    rs_target: RootSpace,
    mat_weights: np.ndarray,
) -> np.ndarray:
    """Reflect an `(N, r_h)` batch of target Dynkin weights into dominant form.

    Args:
        rs_target (RootSpace): Bourbaki `RootSpace` of the target subalgebra.
        mat_weights (np.ndarray): Array of shape `(N, r_h)` of projected Dynkin
            weights.

    Returns:
        np.ndarray: Dominant representative for each row in `(N, r_h)`.
    """
    w = np.asarray(mat_weights, dtype=int).copy()
    if w.size == 0:
        return w
    cm = rs_target.cartan_matrix
    ss_cols = [i for i in range(rs_target.rank) if cm[i, i] > 0]
    if not ss_cols:
        return w
    while True:
        changed = False
        for i in ss_cols:
            neg_mask = w[:, i] < 0
            if np.any(neg_mask):
                w[neg_mask] -= np.outer(w[neg_mask, i], cm[i, :])
                changed = True
        if not changed:
            break
    return w


def _projection_branching_signature(
    rs_target: RootSpace,
    comps_target: list[str],
    p_mat: np.ndarray,
    probes: list[np.ndarray],
    *,
    unordered_identical_target_blocks: bool = False,
) -> tuple[Any, ...]:
    """Compute a `W(g) x W(h)`-invariant branching signature for `p_mat`.

    Args:
        rs_target (RootSpace): Bourbaki `RootSpace` of the target algebra.
        comps_target (list[str]): Component list aligned with rows of `p_mat`.
        p_mat (np.ndarray): Projection matrix `(r_target, r_source)`.
        probes (list[np.ndarray]): Source `W(g)`-invariant weight-orbit arrays.
        unordered_identical_target_blocks (bool, optional): Canonicalize across
            permutations of identical target components and `U1` sign flips
            (used for intermediate BFS states). Defaults to False.

    Returns:
        tuple[Any, ...]: Hashable signature of sorted dominant weight multisets.
    """
    mat = (
        _weyl_canonicalize_projection(
            rs_target, comps_target, p_mat, sort_identical_blocks=True
        )
        if unordered_identical_target_blocks
        else p_mat
    )
    sig_parts: list[tuple[tuple[int, ...], ...]] = []
    for pr in probes:
        proj_w = pr @ mat.T
        dom_w = _reflect_rows_to_dominant(rs_target, proj_w)
        rows_sorted = sorted(tuple(int(x) for x in row) for row in dom_w)
        sig_parts.append(tuple(rows_sorted))
    return tuple(sig_parts)


def projection_matrix(
    source_algebra: str | RootSpace,
    target_algebra: str | list | RootSpace,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    slansky: bool | None = None,
    return_all: bool = False,
) -> np.ndarray | list[np.ndarray]:
    """Computes or retrieves projection matrix `P` mapping weight spaces.

    Maps weight space of origin `g` to subalgebra `h`. The returned projection
    matrix is expressed in the Bourbaki convention unless `slansky=True` (or
    inherited from a Slansky `RootSpace` when `slansky is None`). Evaluates
    branchings via `BranchingEngine.get_subalgebras()`, querying the
    precomputed cache or dynamically generating maximal regular and special
    subalgebras, and discovers multi-step chains via breadth-first search.

    Args:
        source_algebra (str | RootSpace): Origin Lie algebra `g` (e.g., `"E6"`).
        target_algebra (str | list | RootSpace): Target subalgebra `h`
            (e.g., `"A1 + A5"` or `["A5", "A1"]`).
        embedding_type (str | None, optional): `'R'` (`'regular'`), `'S'`
            (`'special'`), `'D'` (`'diagonal'`), or `'non-semisimple'`.
        embedding_index (int, optional): When multiple embeddings exist to the
            same target algebra, specifies which one to select (0-indexed).
        slansky (bool | None, optional): Numbering convention override. When
            `None`, inherits from `source_algebra` or `target_algebra` if
            supplied as a `RootSpace`, else defaults to `False`. Defaults to
            None.
        return_all (bool, optional): If True, returns the list of all
            inequivalent projection matrices reaching `target_algebra`.
            Defaults to False.

    Returns:
        np.ndarray | list[np.ndarray]: Integer-valued projection matrix `P`
        mapping weights `w_h = P * w_g`, or a list of projection matrices
        when `return_all=True`.

    Raises:
        ValueError: If `embedding_type` is invalid or target `h` is
            topologically unreachable from `g`.
        IndexError: If `embedding_index` exceeds the number of discovered
            embeddings.
    """
    from .properties import dim_of

    if slansky is not None:
        use_slansky = bool(slansky)
    elif isinstance(source_algebra, RootSpace):
        use_slansky = source_algebra.slansky
    elif isinstance(target_algebra, RootSpace):
        use_slansky = target_algebra.slansky
    else:
        use_slansky = False

    def get_comps(t: str | list | RootSpace) -> list[str]:
        """Parses a target algebra specification into canonical components.

        Args:
            t (str | list | RootSpace): Target algebra string, `RootSpace`,
                or sequence of component strings.

        Returns:
            list[str]: Canonical component algebra identifiers.
        """
        if isinstance(t, RootSpace) or hasattr(t, "algebra_id"):
            c_str = canonicalize_algebra(t)
            return [s.strip() for s in c_str.split("+") if s.strip()]
        if isinstance(t, str):
            c_str = canonicalize_algebra(t)
            return [s.strip() for s in c_str.split("+") if s.strip()]

        comps = []
        for c in list(t):
            canon = canonicalize_algebra(c)
            if "+" in canon:
                comps.extend([x.strip() for x in canon.split("+") if x.strip()])
            else:
                comps.append(canon)
        return comps

    def _iso_norm(comp: str) -> str:
        """Normalizes low-rank classical algebra aliases (C2 -> B2, D3 -> A3).

        Args:
            comp (str): Canonical component algebra identifier.

        Returns:
            str: Isomorphism-normalized component identifier.
        """
        if comp == "C2":
            return "B2"
        if comp == "D3":
            return "A3"
        return comp

    norm_emb_type = _normalize_embedding_type(embedding_type)
    user_comps = get_comps(target_algebra)
    sorted_target_comps = sorted(_iso_norm(c) for c in user_comps)

    source_alg_str = canonicalize_algebra(source_algebra)

    if norm_emb_type == "non-semisimple" and "U1" not in user_comps:
        raise ValueError(
            f"Target '{target_algebra}' has no 'U1' factor for "
            "embedding_type='non-semisimple'."
        )

    def get_rank(c: str) -> int:
        """Returns the Cartan rank of a simple or U(1) algebra component.

        Args:
            c (str): Component algebra identifier.

        Returns:
            int: Rank of the component algebra (1 for `"U1"`).
        """
        if c == "U1":
            return 1
        if c == "A0":
            return 0
        return rank_of(c)

    origin_comps = [s.strip() for s in source_alg_str.split("+") if s.strip()]
    origin_rank = sum(get_rank(c) for c in origin_comps)

    target_u1_count = sum(1 for c in user_comps if c == "U1")
    target_ss_rank = sum(get_rank(c) for c in user_comps if c != "U1")
    target_total_dim = sum(dim_of(c) for c in user_comps)
    target_max_simple_dim = max(
        (dim_of(c) for c in user_comps if c != "U1"), default=0
    )

    probes = _build_source_probe_orbits(origin_comps)
    target_rs_b = RootSpace(" + ".join(user_comps), slansky=False)
    rs_cache: dict[str, RootSpace] = {source_alg_str: RootSpace(source_alg_str)}

    def _get_rs(alg_name: str) -> RootSpace:
        """Fetch or build a cached Bourbaki `RootSpace` for `alg_name`.

        Args:
            alg_name (str): Canonical algebra string.

        Returns:
            RootSpace: Cached Bourbaki `RootSpace`.
        """
        if alg_name not in rs_cache:
            rs_cache[alg_name] = RootSpace(alg_name, slansky=False)
        return rs_cache[alg_name]

    def _align_to_user(curr_comps: list[str], p_acc: np.ndarray) -> np.ndarray:
        """Permute rows of `p_acc` from `curr_comps` into `user_comps` order.

        Args:
            curr_comps (list[str]): Sorted canonical components of `curr_alg`.
            p_acc (np.ndarray): Accumulated Bourbaki projection matrix.

        Returns:
            np.ndarray: Row-aligned Bourbaki projection matrix.
        """
        row_perm: list[int] = []
        used_blocks: set[int] = set()
        curr_row = 0
        sorted_blocks = []
        for comp in curr_comps:
            r = get_rank(comp)
            sorted_blocks.append((comp, list(range(curr_row, curr_row + r))))
            curr_row += r

        for u_comp in user_comps:
            for idx, (c_comp, c_range) in enumerate(sorted_blocks):
                if idx not in used_blocks and _iso_norm(c_comp) == _iso_norm(
                    u_comp
                ):
                    used_blocks.add(idx)
                    if c_comp == u_comp:
                        row_perm.extend(c_range)
                    elif {c_comp, u_comp} == {"B2", "C2"}:
                        row_perm.extend([c_range[1], c_range[0]])
                    elif {c_comp, u_comp} == {"A3", "D3"}:
                        row_perm.extend([c_range[1], c_range[0], c_range[2]])
                    else:
                        row_perm.extend(c_range)
                    break
        return p_acc[row_perm, :]

    def _strip_excess_u1_if_semisimple_target(
        alg_s: str, mat_s: np.ndarray
    ) -> tuple[str, np.ndarray]:
        """Drop dead `U1` rows immediately when `target_u1_count == 0`.

        Args:
            alg_s (str): Candidate intermediate algebra string.
            mat_s (np.ndarray): Candidate projection matrix.

        Returns:
            tuple[str, np.ndarray]: Semisimple algebra string and row-filtered
            matrix when `target_u1_count == 0`, else `(alg_s, mat_s)`.
        """
        if target_u1_count > 0 or "U1" not in alg_s:
            return alg_s, mat_s
        parts = [s.strip() for s in alg_s.split("+") if s.strip()]
        ss_parts = [c for c in parts if c != "U1"]
        if not ss_parts:
            return alg_s, mat_s
        keep_idx: list[int] = []
        off = 0
        for c in parts:
            rk_c = get_rank(c)
            if c != "U1":
                keep_idx.extend(range(off, off + rk_c))
            off += rk_c
        return " + ".join(ss_parts), mat_s[keep_idx, :]

    comp_sub_cache: dict[str, list[tuple[str, np.ndarray, str]]] = {}

    def _get_composite_subs(
        alg_s: str,
    ) -> list[tuple[str, np.ndarray, str]]:
        """Cached wrapper around `BranchingEngine.get_subalgebras_composite`.

        Args:
            alg_s (str): Canonical composite or simple algebra string.

        Returns:
            list[tuple[str, np.ndarray, str]]: Maximal single-step branchings.
        """
        if alg_s not in comp_sub_cache:
            comp_sub_cache[alg_s] = list(
                BranchingEngine.get_subalgebras_composite(alg_s)
            )
        return comp_sub_cache[alg_s]

    queue = collections.deque(
        [(source_alg_str, np.eye(origin_rank, dtype=int), [source_alg_str])]
    )
    visited: set[Any] = set()
    discovered_matrices: list[np.ndarray] = []
    seen_discovered: set[Any] = set()

    while queue:
        curr_alg, p_acc, path = queue.popleft()
        curr_comps = [s.strip() for s in curr_alg.split("+") if s.strip()]
        curr_rs = _get_rs(curr_alg)
        p_acc = _weyl_canonicalize_projection(curr_rs, curr_comps, p_acc)

        if len(path) <= 2:
            visit_key: Any = (
                curr_alg,
                tuple(map(tuple, p_acc)),
            )
        else:
            visit_key = (
                curr_alg,
                _projection_branching_signature(
                    curr_rs,
                    curr_comps,
                    p_acc,
                    probes,
                    unordered_identical_target_blocks=True,
                ),
            )
        if visit_key in visited:
            continue
        visited.add(visit_key)

        if sorted(_iso_norm(c) for c in curr_comps) == sorted_target_comps:
            if len(path) == 1 and norm_emb_type in (
                "S",
                "D",
                "non-semisimple",
            ):
                continue

            p_aligned = _align_to_user(curr_comps, p_acc)
            if len(path) > 2 or norm_emb_type == "S":
                p_aligned = _weyl_canonicalize_projection(
                    target_rs_b, user_comps, p_aligned
                )
            if (
                norm_emb_type == "S"
                and len(path) > 2
                and "U1" not in origin_comps
            ):
                from .representations import adjoint_highest_weight

                zero_tgt = (0,) * target_rs_b.rank
                has_levi_centralizer = False
                col_off = 0
                for o_comp in origin_comps:
                    sub_algs = ["A1", "A1"] if o_comp == "D2" else [o_comp]
                    for s_alg in sub_algs:
                        s_rk = rank_of(s_alg)
                        if s_rk > 0:
                            adj_rep = Representation(
                                s_alg,
                                adjoint_highest_weight(s_alg, slansky=False),
                                slansky=False,
                            )
                            b_adj = decompose_irrep_by_projection(
                                adj_rep,
                                target_rs_b,
                                p_aligned[:, col_off : col_off + s_rk],
                                slansky=False,
                            )
                            if b_adj.get(zero_tgt, 0) > 0:
                                has_levi_centralizer = True
                                break
                        col_off += s_rk
                    if has_levi_centralizer:
                        break
                if has_levi_centralizer:
                    continue
            b_sig = _projection_branching_signature(
                target_rs_b, user_comps, p_aligned, probes
            )

            dedup_key: Any = (
                b_sig
                if (len(path) > 2 or norm_emb_type == "S")
                else tuple(map(tuple, p_aligned))
            )
            if dedup_key not in seen_discovered:
                seen_discovered.add(dedup_key)
                discovered_matrices.append(p_aligned)

            if not return_all and len(discovered_matrices) > embedding_index:
                break
            continue

        branchings = list(_get_composite_subs(curr_alg))

        # Allow dropping U1 factors when curr_alg has excess U1 factors
        curr_u1_count = sum(1 for c in curr_comps if c == "U1")
        if (
            norm_emb_type != "S"
            and curr_u1_count > target_u1_count
            and len(curr_comps) > 1
        ):
            curr_ranks = [get_rank(c) for c in curr_comps]
            for idx, comp in enumerate(curr_comps):
                if comp == "U1":
                    keep_rows = []
                    r_offset = 0
                    for k, r_k in enumerate(curr_ranks):
                        if k != idx:
                            keep_rows.extend(range(r_offset, r_offset + r_k))
                        r_offset += r_k
                    new_comps = [
                        c for k, c in enumerate(curr_comps) if k != idx
                    ]
                    new_alg = " + ".join(new_comps)
                    p_drop = np.eye(sum(curr_ranks), dtype=int)[keep_rows, :]
                    branchings.append((new_alg, p_drop, "R"))
                    if target_u1_count == 0:
                        break

        for child_alg, p_step, emb_type in branchings:
            if norm_emb_type == "R":
                if emb_type != "R":
                    continue
            elif norm_emb_type == "non-semisimple":
                if emb_type != "R":
                    continue
                if len(path) == 1 and "U1" not in child_alg:
                    continue
            elif norm_emb_type == "S":
                if len(path) == 1 and emb_type != "S":
                    continue
                if len(path) > 1 and emb_type not in ("S", "D"):
                    continue
            elif (
                norm_emb_type is not None
                and len(path) == 1
                and emb_type != norm_emb_type
            ):
                continue

            p_new = np.dot(p_step, p_acc)
            if norm_emb_type != "non-semisimple":
                child_alg, p_new = _strip_excess_u1_if_semisimple_target(
                    child_alg, p_new
                )
            child_comps = [s.strip() for s in child_alg.split("+") if s.strip()]
            child_ss_rank = sum(get_rank(c) for c in child_comps if c != "U1")
            if child_ss_rank < target_ss_rank:
                continue
            child_total_dim = sum(dim_of(c) for c in child_comps)
            if child_total_dim < target_total_dim:
                continue
            child_max_simple_dim = max(
                (dim_of(c) for c in child_comps if c != "U1"), default=0
            )
            if child_max_simple_dim < target_max_simple_dim:
                continue

            queue.append((child_alg, p_new, path + [child_alg]))

    if not discovered_matrices:
        raise ValueError(
            f"Target '{target_algebra}' is topologically unreachable "
            f"from '{source_alg_str}'."
        )

    if return_all:
        if use_slansky:
            b_orig = get_slansky_permutation(origin_comps)
            b_tgt = get_slansky_permutation(user_comps)
            return [m[np.ix_(b_tgt, b_orig)] for m in discovered_matrices]
        return discovered_matrices

    if embedding_index >= len(discovered_matrices):
        raise IndexError(
            f"Requested embedding_index {embedding_index}, but only "
            f"{len(discovered_matrices)} valid embeddings exist."
        )

    proj_mat = discovered_matrices[embedding_index]
    if use_slansky:
        b_orig = get_slansky_permutation(origin_comps)
        b_tgt = get_slansky_permutation(user_comps)
        proj_mat = proj_mat[np.ix_(b_tgt, b_orig)]
    return proj_mat


def get_subalgebras(
    algebra: str | RootSpace,
    include_details: bool = False,
    include_types: list[str] | tuple[str, ...] | set[str] | str | None = None,
    slansky: bool | None = None,
) -> list:
    """Returns available maximal subalgebras of `algebra`.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`.
        include_details (bool, optional): If True, returns full dictionaries
            containing `target`, `projection_matrix` (and alias `projection`),
            and `type` instead of unique target subalgebra strings. Defaults
            to False.
        include_types (list[str] | str | None, optional): Optional filter for
            embedding types (e.g., `["R", "S"]`, `"RS"`, `"S"`, `"regular"`,
            `"special"`, `"diagonal"`, `"non-semisimple"`). Defaults to None.
        slansky (bool | None, optional): Convention for rows and columns of
            `projection_matrix` when `include_details=True`. When `None`,
            inherits `algebra.slansky` if `algebra` is a `RootSpace`, else
            defaults to `False`. Defaults to None.

    Returns:
        list: Sorted list of maximal subalgebra names (or detailed
            dictionaries).

    Raises:
        ValueError: If `include_types` contains an unrecognized embedding type.
    """
    use_slansky = (
        algebra.slansky
        if slansky is None and isinstance(algebra, RootSpace)
        else (False if slansky is None else bool(slansky))
    )
    alg_str = canonicalize_algebra(algebra)
    entries = _filter_subalgebra_entries(
        BranchingEngine.get_subalgebras_composite(alg_str), include_types
    )

    if include_details:
        b_orig = get_slansky_permutation(alg_str) if use_slansky else None
        out_details = []
        for t, p, e in entries:
            if use_slansky:
                assert b_orig is not None
                b_tgt = get_slansky_permutation(t)
                p_out = p[np.ix_(b_tgt, b_orig)]
            else:
                p_out = p
            out_details.append(
                {
                    "target": t,
                    "projection_matrix": p_out,
                    "projection": p_out,
                    "type": e,
                }
            )
        return out_details
    seen = []
    for target, _, _ in entries:
        if target not in seen:
            seen.append(target)
    return sorted(seen)


__all__ = [
    "_ParametrizedSpecialEmbeddings",
    "BranchingEngine",
    "get_subalgebras",
    "projection_matrix",
    "decompose_irrep",
    "decompose_irrep_by_projection",
]
