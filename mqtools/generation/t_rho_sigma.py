"""Topological construction of 3d N=4 T_rho^sigma[G] quiver gauge theories.

Implements Gaiotto--Witten boundary theories for unitary, orthogonal, and
symplectic gauge groups parametrized by pairs of dual partitions.
"""

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

from ..quiver import Quiver, QuiverNode
from ..utils import dual_partition


OrthoGlobalFormSpec = (
    str | Sequence[str | None] | Mapping[int, str | None] | None
)


def _validate_rank_shift_arg(a: int) -> int:
    """Validate integer input `a >= 0` for orthosymplectic rank-shift helpers.

    Args:
        a (int): Candidate non-negative integer rank parameter.

    Returns:
        int: Validated integer `a`.

    Raises:
        TypeError: If `a` is a boolean or not an integer.
        ValueError: If `a < 0`.
    """
    if isinstance(a, bool) or not isinstance(a, int):
        raise TypeError(
            f"Rank parameter must be an integer, got {type(a).__name__}: {a!r}."
        )
    if a < 0:
        raise ValueError(
            f"Rank parameter must be non-negative (>= 0), got {a}."
        )
    return a


def r_o_even(a: int) -> int:
    """Computes the rank shift for even orthogonal algebras.

    Returns the smallest even integer greater than or equal to the input value.

    Args:
        a (int): Input non-negative integer rank parameter.

    Returns:
        int: Smallest even integer greater than or equal to `a`.
    """
    val = _validate_rank_shift_arg(a)
    return val + 1 if val % 2 != 0 else val


def r_o_odd(a: int) -> int:
    """Computes the rank shift for odd orthogonal algebras.

    Returns the smallest odd integer greater than or equal to the input value.

    Args:
        a (int): Input non-negative integer rank parameter.

    Returns:
        int: Smallest odd integer greater than or equal to `a`.
    """
    val = _validate_rank_shift_arg(a)
    return val + 1 if val % 2 == 0 else val


def r_usp(a: int) -> int:
    """Computes the rank shift for unitary symplectic algebras.

    Returns the largest even integer less than or equal to the input value.

    Args:
        a (int): Input non-negative integer rank parameter.

    Returns:
        int: Largest even integer less than or equal to `a`.
    """
    val = _validate_rank_shift_arg(a)
    return val - 1 if val % 2 != 0 else val


def _normalize_partition_algebra(algebra: str, total: int | None = None) -> str:
    """Normalize algebra or group identifiers to Cartan family codes.

    Args:
        algebra (str): Classical Cartan type or physics group identifier.
        total (int | None, optional): Optional partition sum used to
            disambiguate bare `"SO"` into `"B"` (odd) or `"D"` (even).
            Defaults to `None`.

    Returns:
        str: Canonical family code (`"A"`, `"B"`, `"C"`, `"D"`, or
            `"C_PRIME"`).

    Raises:
        ValueError: If `algebra` cannot be mapped to a supported classical
            family.
    """
    raw = algebra.strip()
    upper = re.sub(r"\s+", "", raw.upper())
    if (
        upper in ("A", "SU", "U", "SL")
        or re.match(r"^A_?\d+$", upper)
        or re.match(r"^(?:SU|SL|U)\(\d+\)$", upper)
    ):
        return "A"
    if upper in ("B", "SO_ODD", "SO(2N+1)") or re.match(r"^B_?\d+$", upper):
        return "B"
    if upper in ("USP_PRIME", "C_PRIME", "USP'", "SP'") or re.match(
        r"^(?:USP_PRIME|C_PRIME|USP'|SP')\(\d+\)$", upper
    ):
        return "C_PRIME"
    if (
        upper in ("C", "USP", "SP", "USP(2N)", "SP(2N)")
        or re.match(r"^C_?\d+$", upper)
        or re.match(r"^(?:USP|SP)\(\d+\)$", upper)
    ):
        return "C"
    if upper in ("D", "SO_EVEN", "SO(2N)") or re.match(r"^D_?\d+$", upper):
        return "D"
    if upper in ("SO", "O") and total is not None:
        return "B" if total % 2 == 1 else "D"
    m_so = re.match(r"^O?SO\((\d+)\)$|^O\((\d+)\)$", upper)
    if m_so:
        dim_str = m_so.group(1) or m_so.group(2)
        dim_val = int(dim_str)
        return "B" if dim_val % 2 == 1 else "D"
    raise ValueError(
        f"Invalid algebra={algebra!r}. Expected one of 'A' ('SU'), "
        f"'B' ('SO_odd'), 'C' ('USp'), 'D' ('SO_even'), or 'USp_prime'."
    )


def _explain_partition_failure(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
    name: str = "partition",
) -> str | None:
    """Return an explanation if `partition` is invalid, else None.

    Args:
        partition (list[int]): Candidate integer partition.
        algebra (str, optional): Classical family identifier. Defaults to
            `"A"`.
        n (int | None, optional): Expected total sum of the partition. Defaults
            to `None`.
        dual (bool, optional): If `True`, validates the Young transpose of
            `partition`. Defaults to `False`.
        name (str, optional): Parameter label used in diagnostic messages.
            Defaults to `"partition"`.

    Returns:
        str | None: Diagnostic error string if validation fails, or `None` if
            valid.
    """
    if not isinstance(partition, (list, tuple)) or not partition:
        _normalize_partition_algebra(algebra, total=n)
        return (
            f"Invalid {name}={partition!r}: expected a non-empty list of "
            f"positive integers in non-increasing order."
        )
    if not all(
        isinstance(x, int) and not isinstance(x, bool) and x > 0
        for x in partition
    ):
        _normalize_partition_algebra(algebra, total=n)
        return (
            f"Invalid {name}={list(partition)}: all parts must be positive "
            f"integers (> 0)."
        )
    for idx in range(len(partition) - 1):
        if partition[idx] < partition[idx + 1]:
            _normalize_partition_algebra(algebra, total=sum(partition))
            return (
                f"Invalid {name}={list(partition)}: parts must be ordered "
                f"non-increasingly, but {name}[{idx}]={partition[idx]} < "
                f"{name}[{idx + 1}]={partition[idx + 1]}."
            )

    total = sum(partition)
    fam = _normalize_partition_algebra(
        algebra, total=n if n is not None else total
    )
    base_fam = "C" if fam == "C_PRIME" else fam
    type_label = (
        f"dual {base_fam}-partition" if dual else f"{base_fam}-partition"
    )

    if n is not None and total != n:
        return (
            f"Invalid {name}={list(partition)}: sum({name})={total}, but "
            f"expected a {type_label} of N={n}."
        )

    if base_fam == "B" and total % 2 != 1:
        exp_str = f"N={n}" if n is not None else "an odd integer 2N+1"
        return (
            f"Invalid {name}={list(partition)}: sum({name})={total} is even, "
            f"but expected a {type_label} of {exp_str} (for SO(2N+1), where "
            f"even parts have even multiplicity)."
        )
    if base_fam in ("C", "D") and total % 2 != 0:
        group_str = "USp(2N)" if base_fam == "C" else "SO(2N)"
        parity_rule = (
            "odd parts have even multiplicity"
            if base_fam == "C"
            else "even parts have even multiplicity"
        )
        exp_str = f"N={n}" if n is not None else "an even integer 2N"
        return (
            f"Invalid {name}={list(partition)}: sum({name})={total} is odd, "
            f"but expected a {type_label} of {exp_str} (for {group_str}, where "
            f"{parity_rule})."
        )

    target = dual_partition(list(partition)) if dual else list(partition)
    counts: dict[int, int] = {}
    for val in target:
        counts[val] = counts.get(val, 0) + 1

    if base_fam in ("B", "D"):
        bad_parts = sorted(
            [val for val, c in counts.items() if val % 2 == 0 and c % 2 != 0],
            reverse=True,
        )
        if bad_parts:
            group_str = "SO(2N+1)" if base_fam == "B" else "SO(2N)"
            if dual:
                return (
                    f"Invalid {name}={list(partition)}: not a valid "
                    f"dual {base_fam}-partition of {total} (for {group_str}). "
                    f"Its transpose {target} has even part(s) {bad_parts} with "
                    f"odd multiplicity; a {base_fam}-partition requires all "
                    f"even parts to appear with even multiplicity."
                )
            return (
                f"Invalid {name}={list(partition)}: not a valid "
                f"{base_fam}-partition of {total} (for {group_str}). "
                f"Even part(s) {bad_parts} appear with odd multiplicity, but "
                f"a {base_fam}-partition requires all even parts to have even "
                f"multiplicity."
            )
    elif base_fam == "C":
        bad_parts = sorted(
            [val for val, c in counts.items() if val % 2 != 0 and c % 2 != 0],
            reverse=True,
        )
        if bad_parts:
            if dual:
                return (
                    f"Invalid {name}={list(partition)}: not a valid "
                    f"dual C-partition of {total} (for USp(2N)). Its transpose "
                    f"{target} has odd part(s) {bad_parts} with odd "
                    f"multiplicity; a C-partition requires all odd parts to "
                    f"appear with even multiplicity."
                )
            return (
                f"Invalid {name}={list(partition)}: not a valid "
                f"C-partition of {total} (for USp(2N)). Odd part(s) "
                f"{bad_parts} appear with odd multiplicity, but a C-partition "
                f"requires all odd parts to have even multiplicity."
            )

    return None


def _validate_partition(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
    name: str = "partition",
) -> None:
    """Validate `partition` against classical nilpotent orbit parity rules.

    Args:
        partition (list[int]): Candidate integer partition.
        algebra (str, optional): Classical family identifier. Defaults to
            `"A"`.
        n (int | None, optional): Expected total sum of the partition. Defaults
            to `None`.
        dual (bool, optional): If `True`, validates the Young transpose of
            `partition`. Defaults to `False`.
        name (str, optional): Parameter label used in error messages. Defaults
            to `"partition"`.

    Raises:
        ValueError: If `partition` violates ordering, sum, or parity
            multiplicity rules.
    """
    err = _explain_partition_failure(
        partition, algebra=algebra, n=n, dual=dual, name=name
    )
    if err is not None:
        raise ValueError(err)


def is_partition(
    partition: list[int],
    algebra: str = "A",
    n: int | None = None,
    dual: bool = False,
) -> bool:
    """Check whether a sequence is a valid classical or dual partition.

    For a classical Lie group `G`, nilpotent orbits in `g` are
    labeled by integer partitions `lambda = (lambda_1 >= lambda_2 >= ...
    >= lambda_l > 0)` subject to Cartan-type multiplicity constraints:

    - **Type A** (`su(N)`): Any non-increasing partition of `N`.
    - **Type B** (`so(2N+1)`): Partition of `2N+1` in which every
      even part occurs with even multiplicity.
    - **Type C** (`usp(2N)`): Partition of `2N` in which every odd
      part occurs with even multiplicity.
    - **Type D** (`so(2N)`): Partition of `2N` in which every even
      part occurs with even multiplicity.

    When `dual=True`, the function checks whether the Young transpose
    `lambda_hat = lambda^T` (computed via `dual_partition`) is a valid
    partition of the specified `algebra`. Equivalently, in terms of row
    differences `M_j = lambda_j - lambda_{j+1}`, a dual C-partition satisfies
    `M_{2k-1} == 0 (mod 2)`, whereas a dual B- or D-partition satisfies
    `M_{2k} == 0 (mod 2)`.

    Args:
        partition (list[int]): Candidate non-increasing list of positive
            integers.
        algebra (str, optional): Classical family identifier (`"A"`, `"B"`,
            `"C"`, `"D"`, or group aliases `"SU"`, `"SO_odd"`, `"USp"`,
            `"SO_even"`, `"USp_prime"`). Defaults to `"A"`.
        n (int | None, optional): Expected total sum `sum_i lambda_i`. If
            `None`, only parity constraints on the sum are enforced. Defaults
            to `None`.
        dual (bool, optional): If `True`, validates that
            `dual_partition(partition)` is an admissible partition of
            `algebra`. Defaults to `False`.

    Returns:
        bool: `True` if `partition` satisfies all structural and parity
            constraints, `False` otherwise.
    """
    return (
        _explain_partition_failure(
            partition, algebra=algebra, n=n, dual=dual, name="partition"
        )
        is None
    )


def collapse_partition(partition: list[int], algebra: str = "A") -> list[int]:
    """Computes the maximal B-, C-, or D-partition dominated by `partition`.

    Given an arbitrary partition `lambda` of `M` (where `M = 2N+1` is odd for
    type B and `M = 2N` is even for types C and D), the collapse operation
    returns the unique partition `mu` of the specified Cartan type that is
    maximal with respect to the dominance partial order:

        mu <= lambda  <=>  sum_{i=1..k} mu_i <= sum_{i=1..k} lambda_i
        for all k >= 1,    sum_i mu_i = sum_i lambda_i

    Following Collingwood--McGovern (Lemma 6.3.3), while `lambda` contains
    parts of the forbidden parity (even parts for types B and D; odd parts for
    type C) with odd multiplicity, let `q` be the largest such part and `i` be
    the index of the last occurrence of `q` in `lambda`. The part
    `lambda_i = q` is decremented to `q - 1`, and the earliest subsequent
    entry `lambda_j` (`j > i`, with `lambda` padded by a trailing zero)
    satisfying `lambda_j <= q - 2` and `lambda_{j-1} > lambda_j` is
    incremented by `1`.

    Args:
        partition (list[int]): Non-increasing positive integer partition.
        algebra (str, optional): Target Cartan type (`"A"`, `"B"`, `"C"`, `"D"`,
            or group aliases). Defaults to `"A"`.

    Returns:
        list[int]: The collapsed partition `mu` of type `algebra`.

    Raises:
        ValueError: If `partition` is not a valid partition or its total sum
            has incompatible parity for `algebra`.
    """
    _validate_partition(partition, algebra="A", name="partition")
    total = sum(partition)
    fam = _normalize_partition_algebra(algebra, total=total)
    base_fam = "C" if fam == "C_PRIME" else fam

    if base_fam == "A":
        return list(partition)
    if base_fam == "B" and total % 2 != 1:
        raise ValueError(
            f"Cannot B-collapse partition={list(partition)}: sum is {total} "
            f"(even), but a B-partition requires an odd sum 2N+1."
        )
    if base_fam in ("C", "D") and total % 2 != 0:
        raise ValueError(
            f"Cannot {base_fam}-collapse partition={list(partition)}: sum is "
            f"{total} (odd), but a {base_fam}-partition requires an even "
            f"sum 2N."
        )

    p = list(partition)
    forbidden_mod = 0 if base_fam in ("B", "D") else 1
    while True:
        counts: dict[int, int] = {}
        for x in p:
            counts[x] = counts.get(x, 0) + 1
        bad = [
            x
            for x, c in counts.items()
            if x % 2 == forbidden_mod and c % 2 == 1
        ]
        if not bad:
            return [x for x in p if x > 0]
        q = max(bad)
        i = max(idx for idx, val in enumerate(p) if val == q)
        p_ext = p + [0]
        j = next(
            idx
            for idx in range(i + 1, len(p_ext))
            if p_ext[idx] <= q - 2 and p_ext[idx - 1] > p_ext[idx]
        )
        p_ext[i] -= 1
        p_ext[j] += 1
        p = [x for x in p_ext if x > 0]


def dominates_partition(
    partition_a: list[int] | tuple[int, ...],
    partition_b: list[int] | tuple[int, ...],
    *,
    strict: bool = False,
) -> bool:
    """Check whether `partition_a` dominates `partition_b`.

    For two non-increasing positive integer partitions `lambda` and `mu` of the
    same integer `N = sum_i lambda_i = sum_i mu_i`, the dominance partial order
    `lambda >= mu` holds if and only if

        sum_{i=1..k} lambda_i >= sum_{i=1..k} mu_i    for all k >= 1.

    In classical Lie algebras, `lambda >= mu` characterizes nilpotent orbit
    closure inclusion `O_mu subset bar(O_lambda)`, and controls whether the
    Slodowy slice intersection `bar(O_{sigma^v}) cap S_rho` is non-empty.

    Args:
        partition_a (list[int] | tuple[int, ...]): Candidate dominating
            partition `lambda`.
        partition_b (list[int] | tuple[int, ...]): Candidate dominated
            partition `mu`.
        strict (bool, optional): If `True`, tests strict dominance
            `lambda > mu` (`lambda >= mu` and `lambda != mu`). Defaults to
            `False`.

    Returns:
        bool: `True` if `partition_a` dominates `partition_b` (and differs from
            `partition_b` when `strict=True`), `False` otherwise.

    Raises:
        ValueError: If either input is not a valid non-increasing partition of
            positive integers.
    """
    _validate_partition(list(partition_a), algebra="A", name="partition_a")
    _validate_partition(list(partition_b), algebra="A", name="partition_b")
    pa = list(partition_a)
    pb = list(partition_b)
    if sum(pa) != sum(pb):
        return False
    max_len = max(len(pa), len(pb))
    pa_ext = pa + [0] * (max_len - len(pa))
    pb_ext = pb + [0] * (max_len - len(pb))
    acc_a = 0
    acc_b = 0
    for idx in range(max_len):
        acc_a += pa_ext[idx]
        acc_b += pb_ext[idx]
        if acc_a < acc_b:
            return False
    return not (strict and pa == pb)


def spaltenstein_dual(
    partition: list[int] | tuple[int, ...], algebra: str = "A"
) -> list[int]:
    """Computes the Barbasch--Vogan / Spaltenstein dual `sigma^v`.

    Maps a partition `sigma` of a classical group `G` to its dual partition
    `sigma^v` in the Langlands dual group `G^v` (together with the
    orientifold-shifted map `USp'(2N) -> USp(2N)`) following Section 7.1 and
    Appendix E.1 of Cremonesi, Ferlito, Hanany, and Zaffaroni
    (arXiv:1410.1548):

    - **Type A** (`SU(N) -> SU(N)`): Young transpose `sigma^v = sigma^T`.
    - **Type B** (`SO(2N+1) -> USp(2N)`): Transpose `sigma`, subtract `1`
      from the last entry of `sigma^T`, and C-collapse.
    - **Type C** (`USp(2N) -> SO(2N+1)`): Append a part `1` to `sigma`,
      transpose, and B-collapse.
    - **Type D** (`SO(2N) -> SO(2N)`): Transpose `sigma` and D-collapse.
    - **Type C'** (`USp'(2N) -> USp(2N)`): Map the C-partition `sigma` of `2N`
      to a B-partition `sigma_tilde = collapse_B(sigma union {1})`
      of `2N+1`, then apply the Type B Spaltenstein map to `sigma_tilde`.

    Args:
        partition (list[int] | tuple[int, ...]): Admissible partition `sigma`
            of `algebra`.
        algebra (str, optional): Classical family identifier (`"A"`, `"B"`,
            `"C"`, `"D"`, `"USp_prime"`, or group aliases). Defaults to `"A"`.

    Returns:
        list[int]: The Spaltenstein dual partition `sigma^v`.

    Raises:
        ValueError: If `partition` is not a valid partition of `algebra`.
    """
    part_list = (
        list(partition) if isinstance(partition, (list, tuple)) else partition
    )
    tot = (
        sum(part_list)
        if isinstance(part_list, list)
        and part_list
        and all(isinstance(x, int) for x in part_list)
        else None
    )
    fam = _normalize_partition_algebra(algebra, total=tot)
    _validate_partition(part_list, algebra=fam, name="partition")

    if fam == "A":
        return dual_partition(part_list)
    if fam == "B":
        transposed = dual_partition(part_list)
        transposed[-1] -= 1
        trimmed = [x for x in transposed if x > 0]
        return collapse_partition(trimmed, "C")
    if fam == "C":
        augmented = list(part_list) + [1]
        transposed = dual_partition(augmented)
        return collapse_partition(transposed, "B")
    if fam == "D":
        transposed = dual_partition(part_list)
        return collapse_partition(transposed, "D")
    if fam == "C_PRIME":
        tilde_sigma = collapse_partition(list(part_list) + [1], "B")
        return spaltenstein_dual(tilde_sigma, "B")
    raise ValueError(f"Unsupported algebra={algebra!r} for spaltenstein_dual.")


def _resolve_t_partitions(
    rho: list[int] | tuple[int, ...] | int | None,
    sigma: list[int] | tuple[int, ...] | None,
    sigma_legacy: list[int] | tuple[int, ...] | None,
    family: str,
    n: int | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve flexible `(rho, sigma)` / `(n)` / `(n, rho, sigma)` arguments.

    Args:
        rho (list[int] | tuple[int, ...] | int | None): Partition `rho` or
            integer rank parameter.
        sigma (list[int] | tuple[int, ...] | None): Partition `sigma` (or
            `rho` when the first positional argument is an integer).
        sigma_legacy (list[int] | tuple[int, ...] | None): Legacy third
            positional argument for `sigma`.
        family (str): Target theory family (`"SU"`, `"SO_even"`, `"USp"`,
            `"SO_odd"`, or `"USp_prime"`).
        n (int | None, optional): Explicit rank validation parameter. Defaults
            to `None`.

    Returns:
        tuple[list[int], list[int]]: Validated `(rho, sigma)` integer
            partitions.

    Raises:
        ValueError: If the partitions or rank arguments are invalid for
            `family`.
    """
    if isinstance(rho, int) and not isinstance(rho, bool):
        n_arg = rho
        if sigma is None:
            actual_rho = None
            actual_sigma = None
        else:
            actual_rho = list(sigma)
            actual_sigma = (
                list(sigma_legacy) if sigma_legacy is not None else None
            )
    else:
        n_arg = n
        actual_rho = list(rho) if rho is not None else None
        actual_sigma = list(sigma) if sigma is not None else None

    if family == "SU":
        if actual_rho is None:
            if n_arg is None or n_arg < 1:
                raise ValueError(
                    "For T[SU(N)] without explicit rho, an integer N >= 1 "
                    "must be provided."
                )
            actual_rho = [1] * n_arg
        _validate_partition(actual_rho, algebra="A", n=n_arg, name="rho")
        n_su = sum(actual_rho)
        if actual_sigma is None:
            actual_sigma = [1] * n_su
        else:
            _validate_partition(actual_sigma, algebra="A", n=n_su, name="sigma")
        return actual_rho, actual_sigma

    if family == "SO_even":
        if actual_rho is None:
            if n_arg is None or n_arg < 2 or n_arg % 2 != 0:
                raise ValueError(
                    f"For T[SO(2N)] without explicit rho, an even integer "
                    f"2N >= 2 must be provided, got {n_arg!r}."
                )
            actual_rho = [1] * n_arg
        _validate_partition(actual_rho, algebra="D", name="rho")
        n2 = sum(actual_rho)
        if n_arg is not None and n_arg not in (n2, n2 // 2):
            raise ValueError(
                f"Invalid rho={actual_rho}: sum(rho)={n2} does not match "
                f"n={n_arg} for SO(2N)."
            )
        if actual_sigma is None:
            actual_sigma = [1] * n2
        else:
            _validate_partition(actual_sigma, algebra="D", n=n2, name="sigma")
        return actual_rho, actual_sigma

    if family == "USp":
        if actual_rho is None:
            if n_arg is None or n_arg < 2:
                raise ValueError(
                    f"For T[USp(2N)] without explicit rho, 2N >= 2 (or B-rank "
                    f"2N+1 >= 3) must be provided, got {n_arg!r}."
                )
            n_b = n_arg + 1 if n_arg % 2 == 0 else n_arg
            actual_rho = [1] * n_b
        _validate_partition(actual_rho, algebra="B", name="rho")
        n2 = sum(actual_rho) - 1
        if n_arg is not None and n_arg not in (sum(actual_rho), n2, n2 // 2):
            raise ValueError(
                f"Invalid rho={actual_rho}: sum(rho)={sum(actual_rho)} does "
                f"not match n={n_arg} for USp(2N)."
            )
        if actual_sigma is None:
            actual_sigma = [1] * n2
        else:
            _validate_partition(actual_sigma, algebra="C", n=n2, name="sigma")
        return actual_rho, actual_sigma

    if family == "SO_odd":
        if actual_rho is None:
            if n_arg is None or n_arg < 2:
                raise ValueError(
                    f"For T[SO(2N+1)] without explicit rho, 2N+1 >= 3 (or "
                    f"C-rank 2N >= 2) must be provided, got {n_arg!r}."
                )
            n_c = n_arg - 1 if n_arg % 2 == 1 else n_arg
            actual_rho = [1] * n_c
        _validate_partition(actual_rho, algebra="C", name="rho")
        n_so = sum(actual_rho) + 1
        if n_arg is not None and n_arg not in (
            sum(actual_rho),
            n_so,
            sum(actual_rho) // 2,
        ):
            raise ValueError(
                f"Invalid rho={actual_rho}: sum(rho)={sum(actual_rho)} does "
                f"not match n={n_arg} for SO(2N+1)."
            )
        if actual_sigma is None:
            actual_sigma = [1] * n_so
        else:
            _validate_partition(actual_sigma, algebra="B", n=n_so, name="sigma")
        return actual_rho, actual_sigma

    if family == "USp_prime":
        if actual_rho is None:
            if n_arg is None or n_arg < 2 or n_arg % 2 != 0:
                raise ValueError(
                    f"For T[USp'(2N)] without explicit rho, an even integer "
                    f"2N >= 2 must be provided, got {n_arg!r}."
                )
            actual_rho = [1] * n_arg
        _validate_partition(actual_rho, algebra="C", name="rho")
        n2 = sum(actual_rho)
        if n_arg is not None and n_arg not in (n2, n2 // 2):
            raise ValueError(
                f"Invalid rho={actual_rho}: sum(rho)={n2} does not match "
                f"n={n_arg} for USp'(2N)."
            )
        if actual_sigma is None:
            actual_sigma = [1] * n2
        else:
            _validate_partition(actual_sigma, algebra="C", n=n2, name="sigma")
        return actual_rho, actual_sigma

    raise ValueError(f"Unsupported T_rho^sigma family {family!r}.")


def _t_su_full_chain(rho: list[int], sigma: list[int]) -> list[tuple[int, int]]:
    """Evaluate the tail-to-head unitary interval chain for `T_rho^sigma[SU]`.

    Enforces the Hanany--Witten s-rule (`N_j >= 0` across all NS5/D5 intervals)
    and retains zero-rank interior slots so disconnected product quivers do not
    receive spurious bifundamental edges across empty intervals.

    Args:
        rho (list[int]): Validated A-partition `rho` of `N`.
        sigma (list[int]): Validated A-partition `sigma` of `N`.

    Returns:
        list[tuple[int, int]]: Ordered `(gauge_rank, flavor_rank)` slots from
            tail to head, or `[]` if any interval violates `N_j >= 0`.
    """
    l_p = len(rho)
    sigt = dual_partition(sigma)
    l_sigt = len(sigt)
    l_max = l_p - 1
    l_check = max(l_max, l_sigt - 1)

    head_to_tail: list[tuple[int, int]] = []
    for j in range(1, l_check + 1):
        nj = sum(rho[j:]) - sum(sigt[j:])
        if nj < 0:
            return []
        if j <= l_max:
            s_prev = sigt[j - 1] if j - 1 < l_sigt else 0
            s_curr = sigt[j] if j < l_sigt else 0
            head_to_tail.append((nj, s_prev - s_curr))

    return list(reversed(head_to_tail))


def _t_orthosymplectic_full_chain(
    family: str, rho: list[int], sigma: list[int]
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Evaluate the tail-to-head orthosymplectic chain for `T_rho^sigma[G]`.

    Evaluates Section 2.2--2.5 of Cremonesi, Ferlito, Hanany, and Zaffaroni
    (arXiv:1410.1548) across all NS5/D5 intervals, enforcing `N_j >= 0` and
    replacing isolated trivial `SO(1)` slots (having zero flavor and no
    adjacent positive-rank gauge neighbors) with zero-rank separators.

    Args:
        family (str): Orthosymplectic family (`"SO_even"`, `"SO_odd"`, `"USp"`,
            or `"USp_prime"`).
        rho (list[int]): Validated partition `rho` of `G^v`.
        sigma (list[int]): Validated partition `sigma` of `G`.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: Tail-to-head interval
            chain (including zero-rank separators), or `[]` if `N_j < 0`.

    Raises:
        ValueError: If `family` is not a recognized orthosymplectic family.
    """
    l_p = len(rho)
    sigt = dual_partition(sigma)
    l_sigt = len(sigt)

    if family == "SO_even":
        l_max = max(0, 2 * (l_p // 2) - 1)
    elif family in ("SO_odd", "USp"):
        l_max = 2 * (l_p // 2)
    elif family == "USp_prime":
        l_max = (l_p - 1) if (l_p % 2 == 0) else l_p
    else:
        raise ValueError(f"Unsupported orthosymplectic family {family!r}.")

    l_check = max(l_max, l_sigt - 1)
    head_to_tail: list[tuple[tuple[str, int], tuple[str, int]]] = []

    for j in range(1, l_check + 1):
        sr = sum(rho[j:])
        ss = sum(sigt[j:])
        if family == "SO_even":
            g_alg, f_alg = ("USp", "SO") if j % 2 == 1 else ("SO", "USp")
            nj = (r_usp(sr) if j % 2 == 1 else r_o_even(sr)) - ss
        elif family == "SO_odd":
            g_alg, f_alg = ("USp", "SO") if j % 2 == 1 else ("SO", "USp")
            nj = (r_usp(1 + sr) if j % 2 == 1 else r_o_odd(1 + sr)) - ss
        elif family == "USp":
            g_alg, f_alg = ("SO", "USp") if j % 2 == 1 else ("USp", "SO")
            nj = (r_o_even(sr) if j % 2 == 1 else r_usp(sr)) - ss
        else:
            g_alg, f_alg = ("SO", "USp") if j % 2 == 1 else ("USp", "SO")
            if j % 2 == 1:
                nj = (r_o_odd(1 + sr) if l_p % 2 == 0 else r_o_odd(sr)) - ss
            else:
                nj = (r_usp(sr) if l_p % 2 == 0 else r_o_even(sr)) - ss

        if nj < 0:
            return []
        if j <= l_max:
            s_prev = sigt[j - 1] if j - 1 < l_sigt else 0
            s_curr = sigt[j] if j < l_sigt else 0
            head_to_tail.append(((g_alg, nj), (f_alg, s_prev - s_curr)))

    chain = list(reversed(head_to_tail))
    cleaned: list[tuple[tuple[str, int], tuple[str, int]]] = []
    for idx, ((g_alg, g_n), (f_alg, f_n)) in enumerate(chain):
        if g_alg == "SO" and g_n == 1 and f_n == 0:
            left_pos = idx > 0 and chain[idx - 1][0][1] > 0
            right_pos = idx + 1 < len(chain) and chain[idx + 1][0][1] > 0
            if not left_pos and not right_pos:
                cleaned.append((("SO", 0), (f_alg, 0)))
                continue
        cleaned.append(((g_alg, g_n), (f_alg, f_n)))
    return cleaned


def _t_su_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[int, int]]:
    """Compute the internal gauge and flavor ranks for `T_rho^sigma[SU(N)]`.

    Args:
        rho (list[int] | tuple[int, ...] | int): A-partition `rho` of `N`, or
            integer `N`.
        sigma (list[int] | tuple[int, ...] | None, optional): A-partition
            `sigma` of `N` (or `rho` when the first positional argument is
            `N`). Defaults to `[1]^N`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `N`.
        n (int | None, optional): Optional explicit `N` validation parameter.

    Returns:
        list[tuple[int, int]]: Ordered pairs `(gauge_rank, flavor_rank)` from
            tail to head for all positive-rank gauge nodes.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid A-partition of `N`.
    """
    res_rho, res_sigma = _resolve_t_partitions(rho, sigma, _sigma, "SU", n=n)
    chain = _t_su_full_chain(res_rho, res_sigma)
    return [(g_n, f_n) for g_n, f_n in chain if g_n > 0]


def _t_so_even_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Compute internal gauge and flavor ranks for `T_rho^sigma[SO(2N)]`.

    Args:
        rho (list[int] | tuple[int, ...] | int): D-partition `rho` of `2N`, or
            even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): D-partition
            `sigma` of `2N`. Defaults to `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit `2N` validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid D-partition of `2N`.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "SO_even", n=n
    )
    chain = _t_orthosymplectic_full_chain("SO_even", res_rho, res_sigma)
    return [item for item in chain if item[0][1] > 0]


def _t_usp_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Compute internal gauge and flavor ranks for `T_rho^sigma[USp(2N)]`.

    Args:
        rho (list[int] | tuple[int, ...] | int): B-partition `rho` of `2N+1`,
            or integer `2N` (or `2N+1`).
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N` (odd parts have even multiplicity). Defaults to
            `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` is not a valid B-partition of `2N+1` or `sigma` is
            not a valid C-partition of `2N`.
    """
    res_rho, res_sigma = _resolve_t_partitions(rho, sigma, _sigma, "USp", n=n)
    chain = _t_orthosymplectic_full_chain("USp", res_rho, res_sigma)
    return [item for item in chain if item[0][1] > 0]


def _t_so_odd_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Compute internal gauge and flavor ranks for `T_rho^sigma[SO(2N+1)]`.

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N`, or
            integer `2N+1` (or `2N`).
        sigma (list[int] | tuple[int, ...] | None, optional): B-partition
            `sigma` of `2N+1` (even parts have even multiplicity). Defaults to
            `[1]^(2N+1)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N+1`.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` is not a valid C-partition of `2N` or `sigma` is
            not a valid B-partition of `2N+1`.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "SO_odd", n=n
    )
    chain = _t_orthosymplectic_full_chain("SO_odd", res_rho, res_sigma)
    return [item for item in chain if item[0][1] > 0]


def _t_usp_prime_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Compute internal gauge and flavor ranks for `T_rho^sigma[USp'(2N)]`.

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N`, or
            even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N` (odd parts have even multiplicity). Defaults to
            `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit `2N` validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid C-partition of `2N`.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "USp_prime", n=n
    )
    chain = _t_orthosymplectic_full_chain("USp_prime", res_rho, res_sigma)
    return [item for item in chain if item[0][1] > 0]


def t_su_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[int, int]]:
    """Deprecated wrapper for `_t_su_ranks`; use `t_su(...)` instead.

    Args:
        rho (list[int] | tuple[int, ...] | int): A-partition `rho` of `N`, or
            integer `N`.
        sigma (list[int] | tuple[int, ...] | None, optional): A-partition
            `sigma` of `N`. Defaults to `[1]^N`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma`.
        n (int | None, optional): Optional explicit `N` validation parameter.

    Returns:
        list[tuple[int, int]]: Ordered pairs `(gauge_rank, flavor_rank)`.
    """
    warnings.warn(
        "t_su_ranks is deprecated for external use; construct the Quiver via "
        "t_su(...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _t_su_ranks(rho, sigma, _sigma, n=n)


def t_so_even_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Deprecated wrapper for `_t_so_even_ranks`; use `t_so_even(...)` instead.

    Args:
        rho (list[int] | tuple[int, ...] | int): D-partition `rho` of `2N`, or
            even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): D-partition
            `sigma` of `2N`. Defaults to `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma`.
        n (int | None, optional): Optional explicit `2N` validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.
    """
    warnings.warn(
        "t_so_even_ranks is deprecated for external use; construct the Quiver "
        "via t_so_even(...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _t_so_even_ranks(rho, sigma, _sigma, n=n)


def t_usp_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Deprecated wrapper for `_t_usp_ranks`; use `t_usp(...)` instead.

    Args:
        rho (list[int] | tuple[int, ...] | int): B-partition `rho` of `2N+1`,
            or integer `2N` (or `2N+1`).
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N`. Defaults to `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma`.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.
    """
    warnings.warn(
        "t_usp_ranks is deprecated for external use; construct the Quiver via "
        "t_usp(...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _t_usp_ranks(rho, sigma, _sigma, n=n)


def t_so_odd_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Deprecated wrapper for `_t_so_odd_ranks`; use `t_so_odd(...)` instead.

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N`, or
            integer `2N+1` (or `2N`).
        sigma (list[int] | tuple[int, ...] | None, optional): B-partition
            `sigma` of `2N+1`. Defaults to `[1]^(2N+1)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma`.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.
    """
    warnings.warn(
        "t_so_odd_ranks is deprecated for external use; construct the Quiver "
        "via t_so_odd(...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _t_so_odd_ranks(rho, sigma, _sigma, n=n)


def t_usp_prime_ranks(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Deprecated wrapper for `_t_usp_prime_ranks`; use `t_usp_prime(...)`.

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N`, or
            even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N`. Defaults to `[1]^(2N)`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma`.
        n (int | None, optional): Optional explicit `2N` validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.
    """
    warnings.warn(
        "t_usp_prime_ranks is deprecated for external use; construct the "
        "Quiver via t_usp_prime(...) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _t_usp_prime_ranks(rho, sigma, _sigma, n=n)


def _resolve_single_ortho_gf(raw: str | None, dim_n: int) -> str | None:
    """Resolve a single orthogonal global-form token for dimension `dim_n`.

    Args:
        raw (str | None): Raw orthogonal global-form token (`None`, `"SO"`,
            `"O"`, `"O+"`, `"O-"`, `"Spin"`, `"Pin"`, `"Pin+"`, `"Pin-"`, or
            parity-filtered shorthands `"odd_O+"`, `"odd_O-"`, `"even_O+"`,
            `"even_O-"`).
        dim_n (int): Defining orthogonal vector dimension `N`.

    Returns:
        str | None: Resolved `global_form` string for `QuiverNode`, or `None`
            for connected `SO(N)`.

    Raises:
        TypeError: If `raw` is neither `str` nor `None`.
        ValueError: If `raw` is not a recognized orthogonal global-form token.
    """
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise TypeError(
            f"Expected str or None for orthogonal global form, got {raw!r}."
        )
    s = raw.strip()
    su = s.upper()
    if su in ("", "NONE", "SO"):
        return None
    if su in ("O", "O+", "O-"):
        return su
    if su == "SPIN":
        return "Spin" if dim_n >= 2 else None
    if su == "PIN":
        return "Pin" if dim_n >= 2 else "O+"
    if su == "PIN+":
        return "Pin+" if dim_n >= 2 else "O+"
    if su == "PIN-":
        return "Pin-" if dim_n >= 2 else "O-"
    if su in ("ODD_O+", "ODD_O"):
        return "O+" if dim_n % 2 == 1 else None
    if su == "ODD_O-":
        return "O-" if dim_n % 2 == 1 else None
    if su in ("EVEN_O+", "EVEN_O"):
        return "O+" if dim_n % 2 == 0 else None
    if su == "EVEN_O-":
        return "O-" if dim_n % 2 == 0 else None
    raise ValueError(
        f"Unsupported orthogonal global form {raw!r}. Allowed values are "
        "'SO', 'Spin', 'O', 'O+', 'O-', 'Pin', 'Pin+', 'Pin-', "
        "'odd_O+', 'odd_O-', 'even_O+', 'even_O-', or None."
    )


def _expand_ortho_gf_schedule(
    spec: OrthoGlobalFormSpec,
    ortho_dims: list[int],
    param_name: str,
) -> list[str | None]:
    """Expand an orthogonal global-form specification across emitted nodes.

    Args:
        spec (OrthoGlobalFormSpec): Uniform token, tail-to-head sequence, or
            index-to-token mapping over emitted orthogonal nodes.
        ortho_dims (list[int]): Defining dimensions `N` of the emitted
            orthogonal nodes ordered from tail to head.
        param_name (str): Parameter name used in diagnostic messages.

    Returns:
        list[str | None]: Per-node `global_form` values aligned with
            `ortho_dims`.

    Raises:
        TypeError: If `spec` has an unsupported container or element type.
        ValueError: If `spec` contains an unrecognized global-form token, or if
            a sequence length or mapping index does not match
            `len(ortho_dims)`.
    """
    total = len(ortho_dims)
    if spec is None:
        return [None] * total
    if isinstance(spec, str):
        _resolve_single_ortho_gf(spec, 2)
        return [_resolve_single_ortho_gf(spec, d) for d in ortho_dims]
    if isinstance(spec, Mapping):
        for k in spec:
            if (
                not isinstance(k, int)
                or isinstance(k, bool)
                or k < 0
                or k >= total
            ):
                raise ValueError(
                    f"{param_name} index {k!r} is out of range for "
                    f"{total} orthogonal node(s)."
                )
        return [
            _resolve_single_ortho_gf(spec.get(idx), d)
            for idx, d in enumerate(ortho_dims)
        ]
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) != total:
            raise ValueError(
                f"{param_name} length ({len(spec)}) must match the number of "
                f"orthogonal nodes ({total})."
            )
        return [
            _resolve_single_ortho_gf(val, d)
            for val, d in zip(spec, ortho_dims, strict=True)
        ]
    raise TypeError(f"Unsupported {param_name} specification: {spec!r}.")


def _build_orthosymplectic_quiver(
    ranks: list[tuple[tuple[str, int], tuple[str, int]]],
    *,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Build linear quiver with alternating orthogonal and symplectic nodes.

    Zero-rank gauge slots (`gauge_N <= 0`) act as component separators so
    disconnected product theories do not receive edges across empty intervals.

    Args:
        ranks (list[tuple[tuple[str, int], tuple[str, int]]]): Sequence of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` pairs ordered from
            tail to head.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            applied to emitted orthogonal gauge nodes (`None` / `"SO"` for
            Variant (II) default, `"O+"` for Variant (I), `"O-"`, `"Spin"`,
            `"Pin+"`, `"Pin-"`, parity shorthands `"odd_O+"` / `"even_O+"`, or
            a tail-to-head sequence/mapping over orthogonal gauge nodes).
            Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            applied to emitted orthogonal flavor nodes. Defaults to `None`.

    Returns:
        Quiver: Linear orthosymplectic quiver with alternating orthogonal and
            symplectic gauge nodes.
    """
    ortho_g_dims = [
        g_n for (g_alg, g_n), _ in ranks if g_n > 0 and g_alg == "SO"
    ]
    ortho_f_dims = [
        f_n
        for (_, g_n), (f_alg, f_n) in ranks
        if g_n > 0 and f_n > 0 and f_alg == "SO"
    ]
    g_gf_schedule = _expand_ortho_gf_schedule(
        ortho_global_form, ortho_g_dims, "ortho_global_form"
    )
    f_gf_schedule = _expand_ortho_gf_schedule(
        flavor_global_form, ortho_f_dims, "flavor_global_form"
    )

    quiver_nodes = []
    quiver_edges = []
    prev_g_idx: int | None = None
    ortho_g_cursor = 0
    ortho_f_cursor = 0

    for (g_alg, g_n), (f_alg, f_n) in ranks:
        if g_n <= 0:
            prev_g_idx = None
            continue

        g_rank = g_n // 2 if g_alg in ["SO", "USp"] else g_n
        g_eps = g_n % 2 if g_alg == "SO" else 0
        g_gf: str | None = None
        if g_alg == "SO":
            g_gf = g_gf_schedule[ortho_g_cursor]
            ortho_g_cursor += 1
        node = QuiverNode(
            rank=g_rank, algebra=g_alg, epsilon=g_eps, global_form=g_gf
        )
        quiver_nodes.append(node)
        g_idx = len(quiver_nodes) - 1

        if prev_g_idx is not None:
            quiver_edges.append((prev_g_idx, g_idx, 1))
        prev_g_idx = g_idx

        if f_n > 0:
            f_rank = f_n // 2 if f_alg in ["SO", "USp"] else f_n
            f_eps = f_n % 2 if f_alg == "SO" else 0
            f_gf: str | None = None
            if f_alg == "SO":
                f_gf = f_gf_schedule[ortho_f_cursor]
                ortho_f_cursor += 1
            fnode = QuiverNode(
                rank=f_rank,
                is_flavor=True,
                algebra=f_alg,
                epsilon=f_eps,
                global_form=f_gf,
            )
            quiver_nodes.append(fnode)
            f_idx = len(quiver_nodes) - 1
            quiver_edges.append((g_idx, f_idx, 1))

    return Quiver(quiver_nodes, quiver_edges, graph_type="OS")


def t_su(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    """Generates the Quiver for the `T_rho^sigma[SU(N)]` theory.

    Supports `t_su(rho, sigma)`, `t_su(rho)`, `t_su(N)` (for
    `T[SU(N)]` with `rho = sigma = [1]^N`), and
    `t_su(N, rho, sigma)`.

    Args:
        rho (list[int] | tuple[int, ...] | int): A-partition `rho` of `N`, or
            integer `N`.
        sigma (list[int] | tuple[int, ...] | None, optional): A-partition
            `sigma` of `N` (or `rho` when the first positional argument is
            `N`). Defaults to `[1]^N`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `N`.
        n (int | None, optional): Optional explicit `N` validation parameter.

    Returns:
        Quiver: The constructed linear quiver for the `T_rho^sigma[SU(N)]`
            family.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid A-partition of `N`.
    """
    res_rho, res_sigma = _resolve_t_partitions(rho, sigma, _sigma, "SU", n=n)
    chain = _t_su_full_chain(res_rho, res_sigma)
    quiver_nodes = []
    quiver_edges = []
    prev_g_idx: int | None = None

    for g_rank, f_rank in chain:
        if g_rank <= 0:
            prev_g_idx = None
            continue
        node = QuiverNode(rank=g_rank, algebra="U")
        quiver_nodes.append(node)
        g_idx = len(quiver_nodes) - 1

        if prev_g_idx is not None:
            quiver_edges.append((prev_g_idx, g_idx, 1))
        prev_g_idx = g_idx

        if f_rank > 0:
            fnode = QuiverNode(rank=f_rank, is_flavor=True, algebra="U")
            quiver_nodes.append(fnode)
            f_idx = len(quiver_nodes) - 1
            quiver_edges.append((g_idx, f_idx, 1))

    return Quiver(quiver_nodes, quiver_edges)


def t_so_even(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Generates the Quiver for the `T_rho^sigma[SO(2N)]` theory.

    Args:
        rho (list[int] | tuple[int, ...] | int): D-partition `rho` of `2N`
            (even parts have even multiplicity), or even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): D-partition
            `sigma` of `2N`. Defaults to `[1]^(2N)` if `None`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit `2N` validation parameter.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal gauge nodes (`None` / `"SO"` default, `"O+"` for
            Variant (I), or a per-node sequence/mapping). Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal flavor nodes. Defaults to `None`.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid D-partition of `2N`, or
            if `ortho_global_form` / `flavor_global_form` is invalid.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "SO_even", n=n
    )
    chain = _t_orthosymplectic_full_chain("SO_even", res_rho, res_sigma)
    return _build_orthosymplectic_quiver(
        chain,
        ortho_global_form=ortho_global_form,
        flavor_global_form=flavor_global_form,
    )


def t_usp(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Generates the Quiver for the `T_rho^sigma[USp(2N)]` theory.

    Args:
        rho (list[int] | tuple[int, ...] | int): B-partition `rho` of `2N+1`
            (even parts have even multiplicity), or integer `2N` (or `2N+1`).
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N` (odd parts have even multiplicity). Defaults to
            `[1]^(2N)` if `None`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit rank validation parameter.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal gauge nodes (`None` / `"SO"` default, `"O+"` for
            Variant (I), or a per-node sequence/mapping). Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal flavor nodes. Defaults to `None`.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` is not a valid B-partition of `2N+1`, `sigma` is
            not a valid C-partition of `2N`, or `ortho_global_form` /
            `flavor_global_form` is invalid.
    """
    res_rho, res_sigma = _resolve_t_partitions(rho, sigma, _sigma, "USp", n=n)
    chain = _t_orthosymplectic_full_chain("USp", res_rho, res_sigma)
    return _build_orthosymplectic_quiver(
        chain,
        ortho_global_form=ortho_global_form,
        flavor_global_form=flavor_global_form,
    )


def t_so_odd(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Generates the Quiver for the `T_rho^sigma[SO(2N+1)]` theory.

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N` (odd
            parts have even multiplicity), or integer `2N+1` (or `2N`).
        sigma (list[int] | tuple[int, ...] | None, optional): B-partition
            `sigma` of `2N+1` (even parts have even multiplicity). Defaults to
            `[1]^(2N+1)` if `None`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N+1`.
        n (int | None, optional): Optional explicit rank validation parameter.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal gauge nodes (`None` / `"SO"` selects Variant (II),
            while `"O+"` selects Variant (I) of arXiv:1410.1548; 3d mirror
            symmetry with `T_sigma^rho[USp(2N)]` exchanges discrete electric
            `O/SO` projections with dual magnetic `Z_2` topological gaugings,
            Variant (I) <-> Variant (II), rather than setting `"O+"` on both
            quivers at once). Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal flavor nodes. Defaults to `None`.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` is not a valid C-partition of `2N`, `sigma` is
            not a valid B-partition of `2N+1`, or `ortho_global_form` /
            `flavor_global_form` is invalid.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "SO_odd", n=n
    )
    chain = _t_orthosymplectic_full_chain("SO_odd", res_rho, res_sigma)
    return _build_orthosymplectic_quiver(
        chain,
        ortho_global_form=ortho_global_form,
        flavor_global_form=flavor_global_form,
    )


def t_usp_prime(
    rho: list[int] | tuple[int, ...] | int,
    sigma: list[int] | tuple[int, ...] | None = None,
    _sigma: list[int] | tuple[int, ...] | None = None,
    *,
    n: int | None = None,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Generates the Quiver for the `T_rho^sigma[USp'(2N)]` theory.

    Note that for generic small or trivial partitions (such as
    `rho = sigma = [1]^(2N)`), the Gaiotto--Witten `T[USp'(2N)]` quiver is
    `"Bad"` (`e = -1`) and exhibits incomplete Higgsing (`higgs_hs` returns
    `None`). Under 3d S-duality, exchanging `(rho, sigma) <-> (sigma, rho)`
    also exchanges discrete electric `O/SO` projections with dual magnetic
    `Z_2` topological gaugings (Variant (I) <-> Variant (II) of
    arXiv:1410.1548).

    Args:
        rho (list[int] | tuple[int, ...] | int): C-partition `rho` of `2N` (odd
            parts have even multiplicity), or even integer `2N`.
        sigma (list[int] | tuple[int, ...] | None, optional): C-partition
            `sigma` of `2N` (odd parts have even multiplicity). Defaults to
            `[1]^(2N)` if `None`.
        _sigma (list[int] | tuple[int, ...] | None, optional): Legacy third
            positional argument for `sigma` when the first argument is `2N`.
        n (int | None, optional): Optional explicit `2N` validation parameter.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal gauge nodes (`None` / `"SO"` default, `"O+"` for
            Variant (I), or a per-node sequence/mapping). Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal flavor nodes. Defaults to `None`.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid C-partition of `2N`, or
            if `ortho_global_form` / `flavor_global_form` is invalid.
    """
    res_rho, res_sigma = _resolve_t_partitions(
        rho, sigma, _sigma, "USp_prime", n=n
    )
    chain = _t_orthosymplectic_full_chain("USp_prime", res_rho, res_sigma)
    return _build_orthosymplectic_quiver(
        chain,
        ortho_global_form=ortho_global_form,
        flavor_global_form=flavor_global_form,
    )


def _resolve_t_rho_sigma_algebra(
    algebra: str,
    rho: list[int] | int | None,
    sigma: list[int] | None,
    n: int | None,
) -> tuple[str, int | None]:
    """Resolve `algebra` into `(family_name, inferred_n)` for `t_rho_sigma`.

    Args:
        algebra (str): Classical Cartan or physics group string.
        rho (list[int] | int | None): Partition `rho` or integer dimension.
        sigma (list[int] | None): Partition `sigma`.
        n (int | None): Explicit dimension or rank override.

    Returns:
        tuple[str, int | None]: Normalized family identifier and inferred
            dimension parameter.

    Raises:
        ValueError: If `algebra` is empty or does not match a classical family.
    """
    if not isinstance(algebra, str) or not algebra.strip():
        raise ValueError(f"Invalid T_rho^sigma algebra {algebra!r}.")
    compact = re.sub(r"\s+", "", algebra.strip().upper())

    if compact in ("SU", "U", "A", "SL"):
        return "SU", n
    if compact in ("SO_EVEN", "D", "SO(2N)"):
        return "SO_even", n
    if compact in ("SO_ODD", "B", "SO(2N+1)"):
        return "SO_odd", n
    if compact in ("USP", "SP", "C", "USP(2N)", "SP(2N)"):
        return "USp", n
    if compact in ("USP_PRIME", "C_PRIME", "USP'", "SP'", "USP'(2N)"):
        return "USp_prime", n

    m_su = re.match(r"^(?:SU|SL|U)\((\d+)\)$", compact)
    if m_su:
        inferred = int(m_su.group(1))
        return "SU", inferred if n is None else n

    m_a = re.match(r"^A_?(\d+)$", compact)
    if m_a:
        inferred = int(m_a.group(1)) + 1
        return "SU", inferred if n is None else n

    m_d = re.match(r"^D_?(\d+)$", compact)
    if m_d:
        inferred = 2 * int(m_d.group(1))
        return "SO_even", inferred if n is None else n

    m_b = re.match(r"^B_?(\d+)$", compact)
    if m_b:
        inferred = 2 * int(m_b.group(1)) + 1
        return "SO_odd", inferred if n is None else n

    m_c = re.match(r"^C_?(\d+)$", compact)
    if m_c:
        inferred = 2 * int(m_c.group(1))
        return "USp", inferred if n is None else n

    m_usp_p = re.match(r"^(?:USP_PRIME|C_PRIME|USP'|SP')\((\d+)\)$", compact)
    if m_usp_p:
        inferred = int(m_usp_p.group(1))
        return "USp_prime", inferred if n is None else n

    m_usp = re.match(r"^(?:USP|SP)\((\d+)\)$", compact)
    if m_usp:
        inferred = int(m_usp.group(1))
        return "USp", inferred if n is None else n

    m_so = re.match(r"^SO\((\d+)\)$", compact)
    if m_so:
        inferred = int(m_so.group(1))
        fam = "SO_odd" if inferred % 2 == 1 else "SO_even"
        return fam, inferred if n is None else n

    if compact == "SO":
        is_int_rho = isinstance(rho, int) and not isinstance(rho, bool)
        eff_n = rho if is_int_rho else n
        if eff_n is not None:
            return ("SO_odd" if eff_n % 2 == 1 else "SO_even"), n
        if sigma is not None and isinstance(sigma, (list, tuple)) and sigma:
            return ("SO_odd" if sum(sigma) % 2 == 1 else "SO_even"), n
        if isinstance(rho, (list, tuple)) and rho:
            if is_partition(list(rho), "D"):
                return "SO_even", n
            if is_partition(list(rho), "C"):
                return "SO_odd", n
        return "SO_even", n

    raise ValueError(
        f"Unsupported T_rho^sigma algebra {algebra!r}. Expected 'SU' ('A'), "
        f"'SO_even' ('D', 'SO(2N)'), 'SO_odd' ('B', 'SO(2N+1)'), "
        f"'USp' ('C', 'USp(2N)'), or 'USp_prime'."
    )


def t_rho_sigma(
    rho: list[int] | tuple[int, ...] | int | None = None,
    sigma: list[int] | tuple[int, ...] | None = None,
    algebra: str = "SU",
    n: int | None = None,
    framed: bool = True,
    *,
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Construct the `T_rho^sigma[G]` magnetic quiver for classical `G`.

    Unifies `t_su`, `t_so_even`, `t_so_odd`, `t_usp`,
    and `t_usp_prime` behind a single functional entry point. Accepts
    both Cartan symbols (`"A"`, `"B"`, `"C"`, `"D"`, `"A3"`,
    `"D4"`) and physics group names (`"SU"`, `"SU(4)"`, `"SO_even"`,
    `"SO(8)"`, `"SO_odd"`, `"SO(7)"`, `"USp"`, `"USp(4)"`,
    `"USp_prime"`).

    Args:
        rho (list[int] | tuple[int, ...] | int | None, optional): Electric
            partition `rho` (or integer group parameter `N` for `T[G]` with
            trivial partitions). Defaults to `None` (inferred from `n` or
            `algebra`).
        sigma (list[int] | tuple[int, ...] | None, optional): Magnetic
            partition `sigma`. Defaults to the trivial `[1, ..., 1]` partition
            when `None`.
        algebra (str, optional): Classical group or Cartan family identifier.
            Defaults to `"SU"`.
        n (int | None, optional): Explicit group parameter `N` (or `2N` /
            `2N+1`). When `rho` is omitted, constructs `T[G]` with trivial
            partitions. Defaults to `None`.
        framed (bool, optional): If `True`, retains flavor framing nodes; if
            `False` (supported only for unitary `"SU"` quivers), returns the
            unframed quiver via `Quiver.unframe`. Defaults to `True`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal gauge nodes on orthosymplectic families (`None` /
            `"SO"` default, `"O+"` for Variant (I), or a per-node
            sequence/mapping). Defaults to `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Global group form
            for orthogonal flavor nodes on orthosymplectic families. Defaults
            to `None`.

    Returns:
        Quiver: The constructed `T_rho^sigma[G]` quiver.

    Raises:
        ValueError: If `algebra`, `rho`, `sigma`, `ortho_global_form`, or
            `flavor_global_form` is invalid.
    """
    family, eff_n = _resolve_t_rho_sigma_algebra(algebra, rho, sigma, n)
    arg_rho = eff_n if rho is None else rho
    eff_kw_n = eff_n if not isinstance(arg_rho, int) else None
    if family == "SU":
        if ortho_global_form is not None or flavor_global_form is not None:
            raise ValueError(
                "ortho_global_form and flavor_global_form are only supported "
                "for orthosymplectic T_rho^sigma families, not 'SU'."
            )
        q = t_su(arg_rho, sigma, n=eff_kw_n)
    else:
        if not framed:
            raise ValueError(
                "framed=False is only supported for unitary T_rho^sigma['SU'] "
                "quivers, since orthosymplectic flavor framing cannot be "
                "absorbed into an overall U(1)."
            )
        dispatch = {
            "SO_even": t_so_even,
            "USp": t_usp,
            "SO_odd": t_so_odd,
            "USp_prime": t_usp_prime,
        }
        q = dispatch[family](
            arg_rho,
            sigma,
            n=eff_kw_n,
            ortho_global_form=ortho_global_form,
            flavor_global_form=flavor_global_form,
        )
    return q if framed else q.unframe()


def _framed_simply_laced_dynkin_quiver(
    canon: str,
    gauge_ranks: Sequence[int],
    flavor_ranks: Sequence[int],
) -> Quiver:
    """Build a framed E6, E7, or E8 Dynkin quiver in Bourbaki order.

    Args:
        canon (str): Canonical exceptional Cartan label (`"E6"`, `"E7"`, or
            `"E8"`).
        gauge_ranks (Sequence[int]): Positive unitary gauge ranks ordered by
            1-based Bourbaki simple-root index.
        flavor_ranks (Sequence[int]): Non-negative unitary flavor ranks ordered
            by 1-based Bourbaki simple-root index.

    Returns:
        Quiver: Constructed framed unitary Dynkin quiver.
    """
    bourbaki_edges: dict[str, tuple[tuple[int, int], ...]] = {
        "E6": ((0, 2), (2, 3), (3, 1), (3, 4), (4, 5)),
        "E7": ((0, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6)),
        "E8": ((0, 2), (2, 3), (3, 1), (3, 4), (4, 5), (5, 6), (6, 7)),
    }
    nodes: list[QuiverNode] = [
        QuiverNode(rank=int(r), algebra="U") for r in gauge_ranks
    ]
    edges: list[tuple[int, int, int]] = [
        (u, v, 1) for u, v in bourbaki_edges[canon]
    ]
    for idx, f_rk in enumerate(flavor_ranks):
        if int(f_rk) > 0:
            f_idx = len(nodes)
            nodes.append(
                QuiverNode(rank=int(f_rk), is_flavor=True, algebra="U")
            )
            edges.append((idx, f_idx, 1))
    return Quiver(nodes, edges)


def _elementary_slice_magnetic_quiver(slice_label: str) -> Quiver | None:
    """Return a single-cone magnetic quiver for an elementary transverse slice.

    Supports normal Kleinian surface singularities `A_k` (`k >= 1`) and `D_k`
    (`k >= 3`), as well as minimal nilpotent orbit closures `a_k`, `b_k`,
    `c_k`, `d_k`, `e_6`, `e_7`, `e_8`, `f_4`, and `g_2`.

    Args:
        slice_label (str): Canonical slice label from a closure Hasse diagram
            covering edge.

    Returns:
        Quiver | None: Magnetic quiver whose Coulomb branch realizes the slice,
        or `None` if no single-cone Lagrangian/affine quiver applies.
    """
    from .dynkin import AffineDynkinQuivers

    s = slice_label.strip()
    if s == "A1^(1)":
        return Quiver(
            [QuiverNode(rank=1, algebra="U"), QuiverNode(2, is_flavor=True)],
            [(0, 1, 1)],
        )
    m_aff_a = re.match(r"^A(\d+)\^\(1\)$", s)
    if m_aff_a:
        rk = int(m_aff_a.group(1))
        return AffineDynkinQuivers.get(f"A{rk}")
    m_surf_a = re.match(r"^A(\d+)$", s)
    if m_surf_a:
        rk = int(m_surf_a.group(1))
        return Quiver(
            [
                QuiverNode(rank=1, algebra="U"),
                QuiverNode(rank=rk + 1, is_flavor=True, algebra="U"),
            ],
            [(0, 1, 1)],
        )
    m_surf_d = re.match(r"^D(\d+)$", s)
    if m_surf_d:
        rk = int(m_surf_d.group(1))
        if rk == 3:
            return Quiver(
                [
                    QuiverNode(rank=1, algebra="U"),
                    QuiverNode(rank=4, is_flavor=True, algebra="U"),
                ],
                [(0, 1, 1)],
            )
        if rk >= 4:
            return Quiver(
                [
                    QuiverNode(rank=1, algebra="USp"),
                    QuiverNode(rank=rk, is_flavor=True, algebra="SO"),
                ],
                [(0, 1, 1)],
                graph_type="OS",
            )
    m_min = re.match(r"^([a-g])(\d+)$", s)
    if m_min:
        fam_up = m_min.group(1).upper()
        rk = int(m_min.group(2))
        if (
            (fam_up == "A" and rk >= 1)
            or (fam_up in ("B", "C") and rk >= 2)
            or (fam_up == "D" and rk >= 3)
            or f"{fam_up}{rk}" in ("E6", "E7", "E8", "F4", "G2")
        ):
            return AffineDynkinQuivers.get(f"{fam_up}{rk}")
    return None


def _exceptional_orbit_magnetic_quiver(
    canon: str, orbit_label: str
) -> Quiver | None:
    """Return tabulated single-cone magnetic quivers for exceptional orbits.

    Covers minimal nilpotent orbits (`A1` via `AffineDynkinQuivers.get`),
    characteristic-height-2 simply-laced orbits (`E6: 2A1`, `E7: 2A1` and
    `(3A1)''`, `E8: 2A1`), `F4: ~A1`, and all `G2` nilpotent orbits
    (`A1`, normalization of `~A1`, `G2(a1)`, and `G2`).

    Args:
        canon (str): Canonical exceptional Lie algebra (`"G2"`, `"F4"`, `"E6"`,
            `"E7"`, or `"E8"`).
        orbit_label (str): Canonical Bala--Carter label in `canon`.

    Returns:
        Quiver | None: Verified magnetic `Quiver`, or `None` if untabulated.
    """
    from .dynkin import AffineDynkinQuivers

    if orbit_label == "A1":
        return AffineDynkinQuivers.get(canon)
    if canon == "G2":
        if orbit_label == "~A1":
            return Quiver(
                [1, 2, 1, 1],
                [(0, 1, 1), (1, 3, 1), (1, 2, (1, 2, 1))],
            )
        if orbit_label == "G2(a1)":
            return Quiver([1, 2, 3], [(0, 1, 1), (1, 2, 1), (2, 2, 1)])
        if orbit_label == "G2":
            return Quiver(
                [
                    QuiverNode(rank=2, algebra="U"),
                    QuiverNode(rank=4, algebra="U"),
                    QuiverNode(rank=2, is_flavor=True, algebra="U"),
                ],
                [(0, 1, (1, 3, 1)), (1, 2, 1)],
            )
    if canon == "F4" and orbit_label == "~A1":
        return Quiver(
            [1, 2, 3, 4, 2],
            [(0, 1, 1), (1, 2, 1), (2, 3, (1, 2, 1)), (3, 4, 1)],
        )
    if canon == "E6" and orbit_label == "2A1":
        return _framed_simply_laced_dynkin_quiver(
            "E6", (2, 2, 3, 4, 3, 2), (1, 0, 0, 0, 0, 1)
        )
    if canon == "E7":
        if orbit_label == "2A1":
            return _framed_simply_laced_dynkin_quiver(
                "E7", (2, 3, 4, 6, 5, 4, 2), (0, 0, 0, 0, 0, 1, 0)
            )
        if orbit_label == "(3A1)''":
            return _framed_simply_laced_dynkin_quiver(
                "E7", (2, 3, 4, 6, 5, 4, 3), (0, 0, 0, 0, 0, 0, 2)
            )
    if canon == "E8" and orbit_label == "2A1":
        return _framed_simply_laced_dynkin_quiver(
            "E8", (4, 5, 7, 10, 8, 6, 4, 2), (1, 0, 0, 0, 0, 0, 0, 0)
        )
    return None


def slodowy_quiver(
    algebra: Any,
    orbit_top: Any = None,
    orbit_bottom: Any = None,
    *,
    quiver_type: str = "magnetic",
    ortho_global_form: OrthoGlobalFormSpec = None,
    flavor_global_form: OrthoGlobalFormSpec = None,
) -> Quiver:
    """Construct a 3d N=4 quiver for a Slodowy intersection `S_{top, bottom}`.

    Builds a magnetic quiver (whose Coulomb branch realizes the Slodowy slice
    intersection `closure(O_top) cap S_{O_bottom}` of quaternionic dimension
    `(dim(O_top) - dim(O_bottom)) // 2`) or an electric quiver (whose Higgs
    branch realizes the intersection) when a single-quiver construction exists:

    - **Classical `A_r`**: Uses `T_rho^sigma[SU(r + 1)]` via Young-transpose
      duality for all dominating pairs `O_top >= O_bottom`.
    - **Classical `B_r`, `C_r`, `D_r`**: Maps special `O_top` pairs through
      Barbasch--Vogan / Spaltenstein duality into `t_usp`, `t_so_odd`, or
      `t_so_even` (Cabrera, Hanany, and Kalveks, arXiv:1807.02521; Hanany and
      Kalveks, arXiv:1909.12793), and handles non-special minimal nilpotent
      orbits and elementary Kraft--Procesi covering slices directly.
    - **Exceptional `G2`, `F4`, `E6`, `E7`, `E8`**: Returns `g^(1)` for minimal
      nilpotent orbit closures, characteristic-height-2 framed Dynkin magnetic
      quivers (arXiv:1709.05818), all `G2` nilpotent orbit magnetic quivers
      (arXiv:2603.22433), and single-cone elementary covering slices.

    Args:
        algebra (str | RootSpace): Classical or exceptional Lie algebra
            identifier (or unranked classical series `"SU"`, `"SO"`, `"USp"`
            when partition arguments determine the rank).
        orbit_top (str | Sequence[int] | NilpotentOrbit | None, optional):
            Superior nilpotent orbit `O_top`. Defaults to `None` (the
            principal / regular orbit of `algebra`).
        orbit_bottom (str | Sequence[int] | NilpotentOrbit | None, optional):
            Inferior nilpotent orbit `O_bottom` defining the transverse
            Slodowy slice. Defaults to `None` (the trivial zero orbit).
        quiver_type (str, optional): Target moduli-space realization mode:
            `"magnetic"` (aliases `"coulomb"`, `"cb"`) or `"electric"`
            (aliases `"higgs"`, `"hb"`). Defaults to `"magnetic"`.
        ortho_global_form (OrthoGlobalFormSpec, optional): Global group form
            forwarded to orthosymplectic `T_rho^sigma` builders. Defaults to
            `None`.
        flavor_global_form (OrthoGlobalFormSpec, optional): Orthogonal flavor
            global form forwarded to orthosymplectic `T_rho^sigma` builders.
            Defaults to `None`.

    Returns:
        Quiver: Constructed magnetic or electric `Quiver` realizing the
        Slodowy intersection (or its normalization when `O_top` is non-normal).

    Raises:
        ValueError: If `quiver_type` is unrecognized, `O_top` does not
            dominate `O_bottom`, or no single-quiver realization exists.
    """
    from ..liealgebras.nilpotent_orbits import (
        NilpotentOrbit,
        NilpotentOrbitCatalog,
        _resolve_classical_orbit_algebra,
    )
    from ..physics import dim_hb as _dim_hb
    from .dynkin import AffineDynkinQuivers

    qmode = quiver_type.strip().lower()
    if qmode in ("magnetic", "coulomb", "cb"):
        is_magnetic = True
    elif qmode in ("electric", "higgs", "hb"):
        is_magnetic = False
    else:
        raise ValueError(
            f"Unsupported quiver_type={quiver_type!r}; expected 'magnetic' "
            "or 'electric'."
        )

    inferred_tot: int | None = None
    for cand in (orbit_top, orbit_bottom):
        if isinstance(cand, NilpotentOrbit) and cand.partition is not None:
            inferred_tot = sum(cand.partition)
            break
        if (
            isinstance(cand, Sequence)
            and not isinstance(cand, (str, bytes))
            and cand
            and all(
                isinstance(x, int) and not isinstance(x, bool) for x in cand
            )
        ):
            inferred_tot = sum(cand)
            break

    canon = _resolve_classical_orbit_algebra(algebra, total=inferred_tot)
    orbs = NilpotentOrbitCatalog.get_orbits(canon)
    top = (
        orbs.principal
        if orbit_top is None
        else NilpotentOrbitCatalog.get_orbit(canon, orbit_top)
    )
    bot = (
        orbs.zero
        if orbit_bottom is None
        else NilpotentOrbitCatalog.get_orbit(canon, orbit_bottom)
    )

    if not top.dominates(bot):
        raise ValueError(
            f"Empty Slodowy intersection in {canon}: orbit_top={top.label!r} "
            f"(dim={top.dim}) does not dominate orbit_bottom={bot.label!r} "
            f"(dim={bot.dim})."
        )
    if top == bot:
        return Quiver([])

    target_dim_h = (top.dim - bot.dim) // 2
    fam = canon[0].upper()

    if fam == "A":
        if top.partition is None or bot.partition is None:
            raise ValueError(
                f"Classical orbits in {canon} require integer partitions."
            )
        if ortho_global_form is not None or flavor_global_form is not None:
            raise ValueError(
                "ortho_global_form and flavor_global_form are only supported "
                "for orthosymplectic Slodowy quivers, not type 'A'."
            )
        if is_magnetic:
            return t_su(bot.partition, dual_partition(top.partition))
        return t_su(dual_partition(top.partition), bot.partition)

    if fam in ("B", "C", "D"):
        if top.partition is None or bot.partition is None:
            raise ValueError(
                f"Classical orbits in {canon} require integer partitions."
            )
        if is_magnetic:
            if bot.dim == 0 and top == orbs.minimal and fam in ("B", "C"):
                aff_alg = "A1" if canon in ("B1", "C1") else canon
                return AffineDynkinQuivers.get(aff_alg)
            if top.is_special:
                dual_top = spaltenstein_dual(top.partition, fam)
                builder = {
                    "B": t_usp,
                    "C": t_so_odd,
                    "D": t_so_even,
                }[fam]
                q = builder(
                    bot.partition,
                    dual_top,
                    ortho_global_form=ortho_global_form,
                    flavor_global_form=flavor_global_form,
                )
                if int(q.dim_cb) == target_dim_h and len(q.nodes) > 0:
                    return q
            dag = NilpotentOrbitCatalog.closure_hasse_diagram(
                canon, root_orbit=top, min_dim=bot.dim
            )
            if dag.has_edge(top.label, bot.label):
                sl = dag.edges[top.label, bot.label].get("slice")
                if isinstance(sl, str):
                    q_sl = _elementary_slice_magnetic_quiver(sl)
                    if q_sl is not None and int(q_sl.dim_cb) == target_dim_h:
                        return q_sl
            raise ValueError(
                f"No single-cone magnetic quiver realization exists for "
                f"Slodowy intersection ({top.label!r}, {bot.label!r}) in "
                f"{canon} (target dim_H={target_dim_h})."
            )

        if top.is_special:
            dual_top = spaltenstein_dual(top.partition, fam)
            e_builder = {
                "B": t_so_odd,
                "C": t_usp,
                "D": t_so_even,
            }[fam]
            q_e = e_builder(
                dual_top,
                bot.partition,
                ortho_global_form=ortho_global_form,
                flavor_global_form=flavor_global_form,
            )
            hb_val = _dim_hb(q_e, warn=False)
            if hb_val == target_dim_h and len(q_e.nodes) > 0:
                return q_e
        raise ValueError(
            f"No single-quiver electric Higgs-branch realization exists via "
            f"T_rho^sigma for ({top.label!r}, {bot.label!r}) in {canon}."
        )

    if is_magnetic:
        if bot.dim == 0:
            q_exc = _exceptional_orbit_magnetic_quiver(canon, top.label)
            if q_exc is not None and int(q_exc.dim_cb) == target_dim_h:
                return q_exc
        dag_exc = NilpotentOrbitCatalog.closure_hasse_diagram(
            canon, root_orbit=top, min_dim=bot.dim
        )
        if dag_exc.has_edge(top.label, bot.label):
            sl_exc = dag_exc.edges[top.label, bot.label].get("slice")
            if isinstance(sl_exc, str):
                q_sl = _elementary_slice_magnetic_quiver(sl_exc)
                if q_sl is not None and int(q_sl.dim_cb) == target_dim_h:
                    return q_sl
        raise ValueError(
            f"No single-cone magnetic quiver realization is tabulated for "
            f"exceptional Slodowy intersection ({top.label!r}, {bot.label!r}) "
            f"in {canon} (target dim_H={target_dim_h})."
        )

    if (
        canon in ("E6", "E7", "E8")
        and top == orbs.principal
        and bot == orbs.subregular
    ):
        return AffineDynkinQuivers.get(canon)
    raise ValueError(
        f"No single-quiver electric Higgs-branch realization is tabulated for "
        f"exceptional Slodowy intersection ({top.label!r}, {bot.label!r}) in "
        f"{canon}."
    )
