"""Branching rules and subalgebra embeddings for Lie algebras.

This module provides data structures and algorithms for maximal regular
and special subalgebra embeddings, projection matrices, and branching rule
decompositions of irreducible representations (the peeling algorithm).
"""

import collections
import json
import os

import numpy as np
import scipy.linalg

from .properties import (
    canonicalize_algebra,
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
    slansky: bool = False,
) -> RepSum:
    """Branches an irreducible representation via a projection matrix.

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
        slansky (bool): If True, evaluates and formats weights in the Slansky
            convention.

    Returns:
        RepSum: Formal direct sum of target subalgebra irreducible
            representations.

    Raises:
        ValueError: If `irrep.highest_weight` is non-dominant or
            `projection_matrix` has an incompatible shape.
    """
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

    mapped_hw = tuple(
        round(x) for x in np.dot(projection_matrix, irrep.highest_weight)
    )
    weyl_mat = np.eye(target_root_space.rank, dtype=int)
    curr = list(mapped_hw)
    while True:
        changed = False
        for i in range(target_root_space.rank):
            if curr[i] < 0 and target_root_space.cartan_matrix[i, i] > 0:
                refl_mat = np.eye(target_root_space.rank, dtype=int)
                refl_mat[:, i] -= target_root_space.cartan_matrix[i, :]
                weyl_mat = np.dot(refl_mat, weyl_mat)
                curr = target_root_space.weyl_reflect(curr, i, slansky=slansky)
                changed = True
        if not changed:
            break

    projection_matrix = np.dot(weyl_mat, projection_matrix)

    system = irrep.generate_full_weight_system(slansky=slansky)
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

        sub_rep = Representation(target_root_space, hw, slansky=slansky)
        sub_system = sub_rep.generate_full_weight_system(slansky=slansky)

        for sw, sm in sub_system:
            projected_counts[sw] -= sm * mult
            if projected_counts[sw] == 0:
                del projected_counts[sw]

    if slansky != target_root_space.slansky:
        comps = [
            s.strip() for s in target_root_space.algebra.split("+") if s.strip()
        ]
        ranks = [1 if comp == "U1" else rank_of(comp) for comp in comps]

        new_result = RepSum(
            RootSpace(target_root_space.algebra, slansky=slansky)
        )
        for w, m in result.items():
            if (
                isinstance(w, tuple)
                and w
                and all(isinstance(x, tuple) for x in w)
            ):
                flat_w = tuple(v for chunk in w for v in chunk)
            else:
                flat_w = tuple(w)
            chunked_w = []
            curr = 0
            for comp, r in zip(comps, ranks, strict=False):
                chunk = flat_w[curr : curr + r]
                if comp != "U1":
                    if slansky:
                        chunk = dynkin_bourbaki_to_slansky(comp, chunk)
                    else:
                        chunk = dynkin_slansky_to_bourbaki(comp, chunk)
                chunked_w.append(tuple(int(x) for x in chunk))
                curr += r
            final_key = (
                chunked_w[0] if len(chunked_w) == 1 else tuple(chunked_w)
            )
            new_result[final_key] = m
        result = new_result

    return result


def decompose_irrep(
    source_algebra: str | RootSpace | Representation | RepSum,
    target_algebra: str | RootSpace,
    highest_weight: tuple | list | str | int | RepSum | None = None,
    slansky: bool = False,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    rule_index: int | None = None,
) -> RepSum:
    """Computes the branching rule of an irrep or `RepSum` into a subalgebra.

    Decomposes representations of a Lie algebra `g` into a regular or special
    maximal or non-maximal subalgebra `h` via the peeling algorithm. Supports
    maximal, non-maximal, and tensor-product diagonal embeddings through
    automated graph-traversal and composite projection matrix chains.

    Supports both `decompose_irrep(source_algebra, target_algebra, rep_spec)`
    and the 2-argument shorthand
    `decompose_irrep(rep_instance_or_sum, target_algebra)`.

    Args:
        source_algebra (str | RootSpace | Representation | RepSum): Parent Lie
            algebra identifier, `RootSpace`, `Representation`, bound
            `HighestWeight`, or `RepSum` instance.
        target_algebra (str | RootSpace): Subalgebra identifier or `RootSpace`.
        highest_weight (tuple | list | str | int | RepSum | None): Highest
            weight Dynkin coefficients, representation spec (e.g., `"27"`,
            `"adjoint"`), or `RepSum`. Optional when `source_algebra` is a
            `Representation`, bound `HighestWeight`, or `RepSum`.
        slansky (bool): If True, interprets input and formats output Dynkin
            labels according to the Slansky numbering convention.
        embedding_type (str | None): Optional filter (`"R"`, `"S"`, `"D"`,
            `"regular"`, `"special"`, `"diagonal"`).
        embedding_index (int): Index among distinct embeddings. Defaults to 0.
        rule_index (int | None): Alias for `embedding_index`.

    Returns:
        RepSum: Formal direct sum of subalgebra irreducible representations.

    Raises:
        ValueError: If `highest_weight` is omitted when `source_algebra` is
            not a `Representation`, bound `HighestWeight`, or `RepSum`.
    """
    from .representations import HighestWeight

    if rule_index is not None:
        embedding_index = rule_index

    if isinstance(source_algebra, RepSum) and highest_weight is None:
        if source_algebra.root_space is None:
            raise ValueError(
                "RepSum passed to decompose_irrep must have a root_space."
            )
        use_slansky = slansky or source_algebra.root_space.slansky
        return decompose_irrep(
            source_algebra.root_space.algebra,
            target_algebra,
            source_algebra,
            slansky=use_slansky,
            embedding_type=embedding_type,
            embedding_index=embedding_index,
        )

    if isinstance(highest_weight, RepSum):
        source_alg_str = canonicalize_algebra(source_algebra)
        target_alg_str = canonicalize_algebra(target_algebra)
        use_slansky = slansky or (
            highest_weight.root_space.slansky
            if highest_weight.root_space is not None
            else False
        )
        targ_rs = RootSpace(target_alg_str, slansky=use_slansky)
        total = RepSum(targ_rs)
        for w, m in highest_weight.items():
            sub_res = decompose_irrep(
                source_alg_str,
                target_alg_str,
                w,
                slansky=use_slansky,
                embedding_type=embedding_type,
                embedding_index=embedding_index,
            )
            total = total + (int(m) * sub_res)
        return total

    if isinstance(source_algebra, Representation) and highest_weight is None:
        orig_rep = source_algebra
        orig_rs = orig_rep.root_space
        source_alg_str = orig_rs.algebra
        slansky = slansky or orig_rs.slansky
    elif (
        isinstance(source_algebra, HighestWeight)
        and highest_weight is None
        and source_algebra.algebra
    ):
        orig_rep = source_algebra.to_representation()
        orig_rs = orig_rep.root_space
        source_alg_str = orig_rs.algebra
        slansky = slansky or orig_rs.slansky
    else:
        if highest_weight is None:
            raise ValueError(
                "highest_weight specification must be provided when "
                "source_algebra is not a Representation."
            )
        if isinstance(source_algebra, RootSpace) and not slansky:
            slansky = source_algebra.slansky
        source_alg_str = canonicalize_algebra(source_algebra)
        orig_rs = RootSpace(source_alg_str, slansky=slansky)
        if isinstance(highest_weight, (tuple, list, np.ndarray)) and not (
            isinstance(highest_weight, HighestWeight) and highest_weight.algebra
        ):
            highest_weight = _validate_dominant_dynkin_tuple(
                highest_weight, orig_rs, context="decompose_irrep"
            )
        orig_rep = Representation(orig_rs, highest_weight, slansky=slansky)

    target_alg_str = canonicalize_algebra(target_algebra)
    targ_rs = RootSpace(target_alg_str, slansky=slansky)
    proj_mat = projection_matrix(
        source_alg_str,
        target_alg_str,
        slansky=slansky,
        embedding_type=embedding_type,
        embedding_index=embedding_index,
    )

    return decompose_irrep_by_projection(
        orig_rep, targ_rs, proj_mat, slansky=slansky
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

        class SafeList(list):
            """List container converting appended matrices to NumPy arrays."""

            def append(self, item: tuple[str, list | np.ndarray]) -> None:
                """Validates and appends a `(name, matrix)` pair as an array.

                Args:
                    item (tuple[str, list | np.ndarray]): Target algebra name
                        and projection matrix.

                Raises:
                    Exception: If `item` cannot be unpacked or converted to a
                        NumPy array.
                """
                try:
                    name, mat = item
                    _ = np.array(mat)
                    super().append((name, np.array(mat)))
                except Exception as e:
                    print(f"FAILED {name}: {e}")
                    raise

        results = SafeList()

        if family == "A":
            # A_{n(n+3)/2} -> A_n (symmetric) and
            # A_{(n-1)(n+2)/2} -> A_n (antisymmetric)
            # Parametrized sequence generated algebraically
            import numpy as np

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

        return results


class BranchingEngine:
    """Computes maximal subalgebras and corresponding projection matrices.

    Evaluates maximal regular and special subalgebras `h subset g` and their
    projection matrices `P`. The projection matrix `P` maps the weight space of
    the origin algebra `g` to the target subalgebra `h`. For a given
    representation `R_g` with highest weight `Lambda_g`, the branching rule
    decomposes `R_g = sum(R_h)`, where the target highest weights `Lambda_h`
    are given by evaluating `Lambda_h = P * Lambda_g` and recursively
    subtracting simple roots of `h`.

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
            try:
                with open(cache_path) as f:
                    BranchingEngine._dict_specials_cache = json.load(f)
            except FileNotFoundError:
                _emit_user_warning(
                    (
                        f"special_embeddings.json not found at {cache_path}. "
                        "Special embeddings will not be available."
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
                # Skip invalid classical rank specializations
                pass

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
        """Extracts maximal regular subalgebras `h`.

        Systematically deletes nodes from the extended Dynkin diagram
        characterized by prime Dynkin labels. It yields the subalgebra
        identifier and the corresponding Bourbaki projection matrix `P`,
        resolving the U(1) charge vectors for non-semisimple targets by
        enforcing Weyl group invariance.

        Args:
            algebra (str): Simple Lie algebra identifier.

        Returns:
            list: List of unique `(target_algebra, proj_mat)` tuples for
                maximal regular embeddings.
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

        for drop_idx in range(1, n + 1):
            keep_idxs = [i for i in range(1, n + 1) if i != drop_idx]
            if len(keep_idxs) == 0:
                # The U(1) charge vector must be invariant under the Weyl
                # group of the regular subalgebra.
                # This requires A * v to be non-zero only at drop_idx.
                inv_a = np.linalg.inv(rs.cartan_matrix)
                u1_row = inv_a[:, drop_idx - 1]
                # Scale to coprime integers
                from fractions import Fraction

                fracs = [Fraction(x).limit_denominator(1000) for x in u1_row]
                lcm = np.lcm.reduce([f.denominator for f in fracs])
                u1_int = np.array([round(x * lcm) for x in u1_row], dtype=int)
                gcd = np.gcd.reduce(u1_int)
                if gcd > 0:
                    u1_int = u1_int // gcd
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
            inv_a = np.linalg.inv(rs.cartan_matrix)
            u1_row = inv_a[:, drop_idx - 1]
            from fractions import Fraction

            fracs = [Fraction(x).limit_denominator(1000) for x in u1_row]
            lcm = np.lcm.reduce([f.denominator for f in fracs])
            u1_int = np.array([round(x * lcm) for x in u1_row], dtype=int)
            gcd = np.gcd.reduce(u1_int)
            if gcd > 0:
                u1_int = u1_int // gcd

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
    def get_subalgebras(algebra: str) -> list:
        """Extracts maximal subalgebras `h subset g`.

        Extracts the complete set of maximal subalgebras for a given simple
        Lie algebra `g`. This includes both regular subalgebras obtained via
        node deletion of the extended Dynkin diagram and special
        S-subalgebras. The function yields the projection matrix `P` in the
        Bourbaki convention, mapping the weight space of `g` to that of `h`.

        Args:
            algebra (str): Simple Lie algebra identifier.

        Returns:
            list: List of `(target_algebra, projection_matrix, type)`
                tuples.
        """
        import numpy as np

        algebra = canonicalize_algebra(algebra)
        if algebra == "D2":
            return BranchingEngine.get_subalgebras_composite("A1 + A1")
        if BranchingEngine._branching_cache is None:
            cache_file = os.path.join(
                os.path.dirname(__file__), "branching_cache.json"
            )
            if os.path.exists(cache_file):
                try:
                    with open(cache_file) as f:
                        BranchingEngine._branching_cache = json.load(f)
                except (
                    OSError,
                    json.JSONDecodeError,
                    KeyError,
                    TypeError,
                    ValueError,
                ):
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
                return deduped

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

        return all_branchings

    @classmethod
    def get_subalgebras_composite(cls, algebra: str) -> list:
        """Evaluates single-step maximal embeddings for a composite algebra.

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
                    elif k == j:
                        pass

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
    """
    if emb_type is None:
        return None
    t = emb_type.strip().lower()
    if t in ("r", "regular"):
        return "R"
    if t in ("s", "special"):
        return "S"
    if t in ("d", "diagonal"):
        return "D"
    if t in ("non-semisimple", "non_semisimple", "nonsemisimple"):
        return "non-semisimple"
    return emb_type.strip().upper()


def projection_matrix(
    source_algebra: str | RootSpace,
    target_algebra: str | list | RootSpace,
    embedding_type: str | None = None,
    embedding_index: int = 0,
    slansky: bool = False,
    return_all: bool = False,
) -> np.ndarray | list[np.ndarray]:
    """Computes or retrieves projection matrix `P` mapping weight spaces.

    Maps weight space of origin `g` to subalgebra `h`. The returned projection
    matrix is strictly expressed in the Bourbaki convention unless
    `slansky=True`. It evaluates branchings via
    `BranchingEngine.get_subalgebras()`, which queries a precomputed cache
    for ranks `<= 30`. If the origin is uncached, it dynamically generates
    maximal embeddings by deleting nodes from the extended Dynkin diagram
    (regular subalgebras) or applying parameterized matrix rules (special
    S-subalgebras). Multi-step non-maximal chains and U(1) factor projections
    are discovered automatically via breadth-first search.

    The function acts invariantly under permutations of target direct product
    components. The target subalgebra may be provided either as a string sum
    (e.g., `"A1 + A5"`), a `RootSpace`, or a list of components (e.g.,
    `["A5", "A1"]`). The resulting matrix rows are permuted to match user
    component ordering.

    Args:
        source_algebra (str | RootSpace): Origin Lie algebra `g` (e.g., `"E6"`).
        target_algebra (str | list | RootSpace): Target subalgebra `h`
            (e.g., `"A1 + A5"` or `["A5", "A1"]`).
        embedding_type (str, optional): `'R'` (`'regular'`), `'S'`
            (`'special'`), `'D'` (`'diagonal'`), or `'non-semisimple'`.
        embedding_index (int, optional): When multiple embeddings exist to the
            same target algebra, specifies which one to select (0-indexed).
        slansky (bool, optional): If True, expresses the projection matrix
            under the Slansky Dynkin labeling convention instead of Bourbaki.
            Defaults to False.
        return_all (bool, optional): If True, returns the list of all
            inequivalent projection matrices reaching `target_algebra`.
            Defaults to False.

    Returns:
        np.ndarray | list[np.ndarray]: Integer-valued projection matrix `P`
            mapping weights `w_h = P * w_g`, or a list of projection matrices
            when `return_all=True`.

    Raises:
        ValueError: If target `h` is topologically unreachable from `g`.
        IndexError: If `embedding_index` exceeds the number of discovered
            embeddings.
    """
    import collections

    import numpy as np

    from .properties import dim_of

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

    source_algebra = canonicalize_algebra(source_algebra)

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

    origin_comps = [s.strip() for s in source_algebra.split("+") if s.strip()]
    origin_rank = sum(get_rank(c) for c in origin_comps)

    target_u1_count = sum(1 for c in user_comps if c == "U1")
    target_ss_rank = sum(get_rank(c) for c in user_comps if c != "U1")
    target_total_dim = sum(dim_of(c) for c in user_comps)
    target_max_simple_dim = max(
        (dim_of(c) for c in user_comps if c != "U1"), default=0
    )

    queue = collections.deque(
        [(source_algebra, np.eye(origin_rank, dtype=int), [source_algebra])]
    )
    visited = set()
    discovered_matrices = []
    seen_discovered = set()

    while queue:
        curr_alg, p_acc, path = queue.popleft()

        rounded_p = np.round(p_acc, 8)
        sig = (curr_alg, tuple(map(tuple, rounded_p)))
        if sig in visited:
            continue
        visited.add(sig)

        curr_comps = [s.strip() for s in curr_alg.split("+") if s.strip()]
        if sorted(_iso_norm(c) for c in curr_comps) == sorted_target_comps:
            row_perm = []
            used_blocks = set()

            curr_row = 0
            sorted_blocks = []
            for comp in curr_comps:
                r = get_rank(comp)
                sorted_blocks.append(
                    (comp, list(range(curr_row, curr_row + r)))
                )
                curr_row += r

            for u_comp in user_comps:
                for idx, (c_comp, c_range) in enumerate(sorted_blocks):
                    if idx not in used_blocks and _iso_norm(
                        c_comp
                    ) == _iso_norm(u_comp):
                        used_blocks.add(idx)
                        if c_comp == u_comp:
                            row_perm.extend(c_range)
                        elif {c_comp, u_comp} == {"B2", "C2"}:
                            row_perm.extend([c_range[1], c_range[0]])
                        elif {c_comp, u_comp} == {"A3", "D3"}:
                            row_perm.extend(
                                [c_range[1], c_range[0], c_range[2]]
                            )
                        else:
                            row_perm.extend(c_range)
                        break

            p_aligned = p_acc[row_perm, :]
            p_sig = tuple(map(tuple, np.round(p_aligned, 8)))
            if p_sig not in seen_discovered:
                seen_discovered.add(p_sig)
                discovered_matrices.append(p_aligned)

            if not return_all and len(discovered_matrices) > embedding_index:
                break
            continue

        branchings = list(BranchingEngine.get_subalgebras_composite(curr_alg))

        # Allow dropping U1 factors when curr_alg has excess U1 factors
        curr_u1_count = sum(1 for c in curr_comps if c == "U1")
        if curr_u1_count > target_u1_count and len(curr_comps) > 1:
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

        for child_alg, p_step, emb_type in branchings:
            if norm_emb_type is not None and len(path) == 1:
                if norm_emb_type == "non-semisimple":
                    if emb_type != "R" or "U1" not in child_alg:
                        continue
                elif emb_type != norm_emb_type:
                    continue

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

            p_new = np.dot(p_step, p_acc)
            queue.append((child_alg, p_new, path + [child_alg]))

    if not discovered_matrices:
        raise ValueError(
            f"Target '{target_algebra}' is topologically unreachable "
            f"from '{source_algebra}'."
        )

    if return_all:
        if slansky:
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
    if slansky:
        b_orig = get_slansky_permutation(origin_comps)
        b_tgt = get_slansky_permutation(user_comps)
        proj_mat = proj_mat[np.ix_(b_tgt, b_orig)]
    return proj_mat


def get_subalgebras(
    algebra: str | RootSpace,
    include_details: bool = False,
    include_types: list[str] | tuple[str, ...] | set[str] | str | None = None,
) -> list:
    """Returns available maximal subalgebras of `algebra`.

    Args:
        algebra (str | RootSpace): Lie algebra identifier or `RootSpace`.
        include_details (bool): If True, returns full dictionaries containing
            `target`, `projection_matrix` (and alias `projection`), and `type`
            instead of unique target subalgebra strings.
        include_types (list[str] | str | None, optional): Optional filter for
            embedding types (e.g., `["R", "S"]`, `"S"`, `"regular"`,
            `"special"`, `"diagonal"`, `"non-semisimple"`).

    Returns:
        list: Sorted list of maximal subalgebra names (or detailed
            dictionaries).
    """
    alg_str = canonicalize_algebra(algebra)
    entries = BranchingEngine.get_subalgebras_composite(alg_str)
    if include_types is not None:
        if isinstance(include_types, str):
            raw_types = [include_types]
        else:
            raw_types = list(include_types)
        norm_types = {_normalize_embedding_type(t) for t in raw_types}
        filtered = []
        for t, p, e in entries:
            matched = False
            if e in norm_types:
                matched = True
            if "non-semisimple" in norm_types and e == "R" and "U1" in t:
                matched = True
            if matched:
                filtered.append((t, p, e))
        entries = filtered

    if include_details:
        return [
            {
                "target": t,
                "projection_matrix": p,
                "projection": p,
                "type": e,
            }
            for t, p, e in entries
        ]
    seen = []
    for target, _, _ in entries:
        if target not in seen:
            seen.append(target)
    return seen


__all__ = [
    "_ParametrizedSpecialEmbeddings",
    "BranchingEngine",
    "get_subalgebras",
    "projection_matrix",
    "decompose_irrep",
    "decompose_irrep_by_projection",
]
