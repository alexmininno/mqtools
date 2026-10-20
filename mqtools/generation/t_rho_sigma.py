r"""Topological construction of 3d N=4 T^\sigma_\rho[G] quiver gauge theories.

Implements Gaiotto--Witten boundary theories for unitary, orthogonal, and
symplectic gauge groups parametrized by pairs of dual partitions.
"""

import re

from ..quiver import Quiver, QuiverNode
from ..utils import dual_partition


def r_o_even(a: int) -> int:
    """Computes the rank shift for even orthogonal algebras.

    Returns the smallest even integer greater than or equal to the input value.

    Args:
        a (int): Input integer rank parameter.

    Returns:
        int: Smallest even integer greater than or equal to `a`.
    """
    return a + 1 if a % 2 != 0 else a


def r_o_odd(a: int) -> int:
    """Computes the rank shift for odd orthogonal algebras.

    Returns the smallest odd integer greater than or equal to the input value.

    Args:
        a (int): Input integer rank parameter.

    Returns:
        int: Smallest odd integer greater than or equal to `a`.
    """
    return a + 1 if a % 2 == 0 else a


def r_usp(a: int) -> int:
    """Computes the rank shift for unitary symplectic algebras.

    Returns the largest even integer less than or equal to the input value.

    Args:
        a (int): Input integer rank parameter.

    Returns:
        int: Largest even integer less than or equal to `a`.
    """
    return a - 1 if a % 2 != 0 else a


def _normalize_partition_algebra(algebra: str) -> str:
    """Normalize algebra or group identifiers to Cartan family codes.

    Args:
        algebra (str): Classical Cartan type or physics group identifier.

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
    if (
        upper in ("B", "SO_ODD", "SO(2N+1)")
        or re.match(r"^B_?\d+$", upper)
    ):
        return "B"
    if (
        upper in ("USP_PRIME", "C_PRIME", "USP'", "SP'")
        or re.match(r"^(?:USP_PRIME|C_PRIME|USP'|SP')\(\d+\)$", upper)
    ):
        return "C_PRIME"
    if (
        upper in ("C", "USP", "SP", "USP(2N)", "SP(2N)")
        or re.match(r"^C_?\d+$", upper)
        or re.match(r"^(?:USP|SP)\(\d+\)$", upper)
    ):
        return "C"
    if (
        upper in ("D", "SO_EVEN", "SO(2N)")
        or re.match(r"^D_?\d+$", upper)
    ):
        return "D"
    m_so = re.match(r"^SO\((\d+)\)$", upper)
    if m_so:
        dim_val = int(m_so.group(1))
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
    fam = _normalize_partition_algebra(algebra)
    base_fam = "C" if fam == "C_PRIME" else fam

    if not isinstance(partition, (list, tuple)) or not partition:
        return (
            f"Invalid {name}={partition!r}: expected a non-empty list of "
            f"positive integers in non-increasing order."
        )
    if not all(
        isinstance(x, int) and not isinstance(x, bool) and x > 0
        for x in partition
    ):
        return (
            f"Invalid {name}={list(partition)}: all parts must be positive "
            f"integers (> 0)."
        )
    for idx in range(len(partition) - 1):
        if partition[idx] < partition[idx + 1]:
            return (
                f"Invalid {name}={list(partition)}: parts must be ordered "
                f"non-increasingly, but {name}[{idx}]={partition[idx]} < "
                f"{name}[{idx + 1}]={partition[idx + 1]}."
            )

    total = sum(partition)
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
    r"""Evaluates if a sequence is a valid classical or dual partition.

    For a classical Lie group $G$, nilpotent orbits in $\mathfrak{g}$ are
    labeled by integer partitions $\lambda = (\lambda_1 \ge \lambda_2 \ge \dots
    \ge \lambda_\ell > 0)$ subject to Cartan-type multiplicity constraints:

    - **Type A** ($\mathfrak{su}(N)$): Any non-increasing partition of $N$.
    - **Type B** ($\mathfrak{so}(2N+1)$): Partition of $2N+1$ in which every
      even part occurs with even multiplicity.
    - **Type C** ($\mathfrak{usp}(2N)$): Partition of $2N$ in which every odd
      part occurs with even multiplicity.
    - **Type D** ($\mathfrak{so}(2N)$): Partition of $2N$ in which every even
      part occurs with even multiplicity.

    When `dual=True`, the function checks whether the Young transpose
    $\hat{\lambda} = \lambda^T$ (computed via `dual_partition`) is a valid
    partition of the specified `algebra`. Equivalently, in terms of row
    differences $M_j = \lambda_j - \lambda_{j+1}$, a dual C-partition satisfies
    $M_{2k-1} \equiv 0 \pmod 2$, whereas a dual B- or D-partition satisfies
    $M_{2k} \equiv 0 \pmod 2$.

    Args:
        partition (list[int]): Candidate non-increasing list of positive
            integers.
        algebra (str, optional): Classical family identifier (`"A"`, `"B"`,
            `"C"`, `"D"`, or group aliases `"SU"`, `"SO_odd"`, `"USp"`,
            `"SO_even"`, `"USp_prime"`). Defaults to `"A"`.
        n (int | None, optional): Expected total sum $\sum_i \lambda_i$. If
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
    r"""Computes the maximal B-, C-, or D-partition dominated by `partition`.

    Given an arbitrary partition $\lambda$ of $M$ (where $M = 2N+1$ is odd for
    type B and $M = 2N$ is even for types C and D), the collapse operation
    returns the unique partition $\mu$ of the specified Cartan type that is
    maximal with respect to the dominance partial order:
    $$\mu \le \lambda \iff \sum_{i=1}^k \mu_i \le \sum_{i=1}^k \lambda_i
    \quad \forall k \ge 1, \qquad \sum_i \mu_i = \sum_i \lambda_i.$$

    Following Collingwood--McGovern (Lemma 6.3.3), while $\lambda$ contains
    parts of the forbidden parity (even parts for types B and D; odd parts for
    type C) with odd multiplicity, let $q$ be the largest such part and $i$ be
    the index of the last occurrence of $q$ in $\lambda$. The part
    $\lambda_i = q$ is decremented to $q - 1$, and the earliest subsequent
    entry $\lambda_j$ ($j > i$, with $\lambda$ padded by a trailing zero)
    satisfying $\lambda_j \le q - 2$ and $\lambda_{j-1} > \lambda_j$ is
    incremented by $1$.

    Args:
        partition (list[int]): Non-increasing positive integer partition.
        algebra (str, optional): Target Cartan type (`"A"`, `"B"`, `"C"`, `"D"`,
            or group aliases). Defaults to `"A"`.

    Returns:
        list[int]: The collapsed partition $\mu$ of type `algebra`.

    Raises:
        ValueError: If `partition` is not a valid partition or its total sum
            has incompatible parity for `algebra`.
    """
    fam = _normalize_partition_algebra(algebra)
    base_fam = "C" if fam == "C_PRIME" else fam
    _validate_partition(partition, algebra="A", name="partition")

    total = sum(partition)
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


def spaltenstein_dual(partition: list[int], algebra: str = "A") -> list[int]:
    r"""Computes the Barbasch--Vogan / Spaltenstein dual $\sigma^\vee$.

    Maps a partition $\sigma$ of a classical group $G$ to its dual partition
    $\sigma^\vee$ in the Langlands dual group $G^\vee$ (or self-dual $USp'(2N)$)
    following Section 7.1 and Appendix E.1 of Cremonesi, Ferlito, Hanany, and
    Zaffaroni (arXiv:1410.1548):

    - **Type A** ($SU(N) \to SU(N)$): Young transpose $\sigma^\vee = \sigma^T$.
    - **Type B** ($SO(2N+1) \to USp(2N)$): Transpose $\sigma$, subtract $1$
      from the last entry of $\sigma^T$, and C-collapse.
    - **Type C** ($USp(2N) \to SO(2N+1)$): Append a part $1$ to $\sigma$,
      transpose, and B-collapse.
    - **Type D** ($SO(2N) \to SO(2N)$): Transpose $\sigma$ and D-collapse.
    - **Type C'** ($USp'(2N) \to USp(2N)$): Map the C-partition $\sigma$ of $2N$
      to a B-partition $\tilde{\sigma} = \mathrm{collapse}_B(\sigma \cup \{1\})$
      of $2N+1$, then apply the Type B Spaltenstein map to $\tilde{\sigma}$.

    Args:
        partition (list[int]): Admissible partition $\sigma$ of `algebra`.
        algebra (str, optional): Classical family identifier (`"A"`, `"B"`,
            `"C"`, `"D"`, `"USp_prime"`, or group aliases). Defaults to `"A"`.

    Returns:
        list[int]: The Spaltenstein dual partition $\sigma^\vee$.

    Raises:
        ValueError: If `partition` is not a valid partition of `algebra`.
    """
    fam = _normalize_partition_algebra(algebra)
    _validate_partition(partition, algebra=fam, name="partition")

    if fam == "A":
        return dual_partition(partition)
    if fam == "B":
        transposed = dual_partition(partition)
        transposed[-1] -= 1
        trimmed = [x for x in transposed if x > 0]
        return collapse_partition(trimmed, "C")
    if fam == "C":
        augmented = list(partition) + [1]
        transposed = dual_partition(augmented)
        return collapse_partition(transposed, "B")
    if fam == "D":
        transposed = dual_partition(partition)
        return collapse_partition(transposed, "D")
    if fam == "C_PRIME":
        tilde_sigma = collapse_partition(list(partition) + [1], "B")
        return spaltenstein_dual(tilde_sigma, "B")
    raise ValueError(f"Unsupported algebra={algebra!r} for spaltenstein_dual.")


def _resolve_t_partitions(
    rho: list[int] | int | None,
    sigma: list[int] | None,
    sigma_legacy: list[int] | None,
    family: str,
    n: int | None = None,
) -> tuple[list[int], list[int]]:
    """Resolve flexible `(rho, sigma)` / `(n)` / `(n, rho, sigma)` arguments.

    Args:
        rho (list[int] | int | None): Partition `rho` or integer rank
            parameter.
        sigma (list[int] | None): Partition `sigma` (or `rho` when the first
            positional argument is an integer).
        sigma_legacy (list[int] | None): Legacy third positional argument for
            `sigma`.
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
            _validate_partition(
                actual_sigma, algebra="A", n=n_su, name="sigma"
            )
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
            _validate_partition(
                actual_sigma, algebra="B", n=n_so, name="sigma"
            )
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


def t_su_ranks(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[int, int]]:
    r"""Computes the gauge and flavor ranks for $T^\sigma_\rho[SU(N)]$.

    In $T^\sigma_\rho[SU(N)]$, both $\rho$ and $\sigma$ are A-partitions of $N$.
    With $\hat{\sigma} = \sigma^T$, the flavor ranks are $M_j = \hat{\sigma}_j
    - \hat{\sigma}_{j+1}$ and the unitary gauge ranks are
    $N_j = \sum_{k=j+1}^{\ell'} \rho_k - \sum_{i=j+1}^{\hat{\ell}}
    \hat{\sigma}_i$.

    Supports calling as ``t_su_ranks(rho, sigma)``, ``t_su_ranks(rho)``,
    ``t_su_ranks(N)``, or ``t_su_ranks(N, rho, sigma)``.

    Args:
        rho (list[int] | int): A-partition $\rho$ of $N$, or integer $N$.
        sigma (list[int] | None, optional): A-partition $\sigma$ of $N$ (or
            $\rho$ when the first positional argument is $N$). Defaults to
            $[1]^N$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $N$.
        n (int | None, optional): Optional explicit $N$ validation parameter.

    Returns:
        list[tuple[int, int]]: Ordered pairs `(gauge_rank, flavor_rank)` from
            tail to head.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid A-partition of $N$.
    """
    rho, sigma = _resolve_t_partitions(rho, sigma, _sigma, "SU", n=n)

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt)

    rhop = rho + [0] * (max_len - lrho)
    sigtp = sigt + [0] * (max_len - lsigt)

    lsflv = []
    for j in range(lrho - 1):
        lsflv.append(sigtp[j] - sigtp[j + 1])

    lsgauge = []
    for j in range(lrho - 1):
        s = sum(sigtp[i] - rhop[i] for i in range(1, j + 1))
        gauge_val = lsig - rho[0] + s
        lsgauge.append(gauge_val)

    result = []
    for i in range(lrho - 1):
        if lsgauge[i] > 0:
            result.append((lsgauge[i], lsflv[i]))
        else:
            break

    return list(reversed(result))


def t_so_even_ranks(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes gauge and flavor ranks for $T^\sigma_\rho[SO(2N)]$.

    Following Section 2.2 of arXiv:1410.1548, both $\rho$ and $\sigma$ are
    D-partitions of $2N$ (even parts occur with even multiplicity). The quiver
    alternates between $USp(N_{2k-1})$ and $SO(N_{2k})$ gauge nodes with
    $SO(M_{2k-1})$ and $USp(M_{2k})$ flavor nodes where
    $M_j = \hat{\sigma}_j - \hat{\sigma}_{j+1}$.

    Args:
        rho (list[int] | int): D-partition $\rho$ of $2N$, or even integer $2N$.
        sigma (list[int] | None, optional): D-partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit $2N$ validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid D-partition of $2N$.
    """
    rho, sigma = _resolve_t_partitions(rho, sigma, _sigma, "SO_even", n=n)

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt) + 4

    sigtp = sigt + [0] * (max_len - lsigt)
    diff = [sigtp[j] - sigtp[j + 1] for j in range(max_len - 1)]

    limit = lrho // 2
    lsflv = []
    for j in range(1, limit + 1):
        lsflv.append(("SO", diff[2 * j - 2]))
        lsflv.append(("USp", diff[2 * j - 1]))

    def usig1(j_idx: int) -> int:
        """Compute the tail sum of partition parts from `j_idx` onward.

        Args:
            j_idx (int): Zero-based starting index in `rho`.

        Returns:
            int: Partial sum of `rho[b]` for `b >= j_idx`.
        """
        return sum(rho[b] for b in range(j_idx, lrho))

    uo_sig1 = []
    for j in range(1, limit + 1):
        uo_sig1.append(r_usp(usig1(2 * j - 1)))
        uo_sig1.append(r_o_even(usig1(2 * j)))

    lsgauge = []
    for j in range(len(uo_sig1)):
        s = sum(sigt[i] for i in range(j + 1, lsigt))
        gauge_val = uo_sig1[j] - s
        alg = "USp" if j % 2 == 0 else "SO"
        lsgauge.append((alg, gauge_val))

    result = []
    for i in range(len(lsflv) - 1):
        g_alg, g_n = lsgauge[i]
        f_alg, f_n = lsflv[i]
        if g_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_usp_ranks(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes gauge and flavor ranks for $T^\sigma_\rho[USp(2N)]$.

    Following Section 2.4 of arXiv:1410.1548, $\rho$ is a B-partition of
    $2N+1$ (parametrizing the Langlands dual $SO(2N+1)$) and $\sigma$ is a
    C-partition of $2N$ (parametrizing $USp(2N)$). Because odd parts of $\sigma$
    appear with even multiplicity, its transpose $\hat{\sigma} = \sigma^T$
    satisfies $M_{2k-1} = \hat{\sigma}_{2k-1} - \hat{\sigma}_{2k} \equiv 0
    \pmod 2$, ensuring well-defined $USp(M_{2k-1})$ flavor nodes on the odd
    $SO(N_{2k-1})$ gauge nodes.

    Args:
        rho (list[int] | int): B-partition $\rho$ of $2N+1$, or integer $2N$
            (or $2N+1$).
        sigma (list[int] | None, optional): C-partition $\sigma$ of $2N$ (odd
            parts have even multiplicity). Defaults to $[1]^{2N}$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` is not a valid B-partition of $2N+1$ or `sigma` is
            not a valid C-partition of $2N$.
    """
    rho, sigma = _resolve_t_partitions(rho, sigma, _sigma, "USp", n=n)

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt)

    sigtp = sigt + [0] * (max_len - lsigt + 1)
    diff = [sigtp[j] - sigtp[j + 1] for j in range(max_len)]

    limit = lrho // 2
    lsflv = []
    for j in range(1, limit + 1):
        lsflv.append(("USp", diff[2 * j - 2]))
        lsflv.append(("SO", diff[2 * j - 1]))

    def usig1(j_idx: int) -> int:
        """Compute the tail sum of partition parts from `j_idx` onward.

        Args:
            j_idx (int): Zero-based starting index in `rho`.

        Returns:
            int: Partial sum of `rho[b]` for `b >= j_idx`.
        """
        return sum(rho[b] for b in range(j_idx, lrho))

    usp_sig1 = []
    for j in range(1, limit + 1):
        usp_sig1.append(r_o_even(usig1(2 * j - 1)))
        usp_sig1.append(r_usp(usig1(2 * j)))

    lsgauge = []
    for j in range(len(usp_sig1)):
        s = sum(sigt[i] for i in range(j + 1, lsigt))
        gauge_val = usp_sig1[j] - s
        alg = "SO" if j % 2 == 0 else "USp"
        lsgauge.append((alg, gauge_val))

    result = []
    for i in range(len(lsflv)):
        g_alg, g_n = lsgauge[i]
        f_alg, f_n = lsflv[i]
        if g_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_so_odd_ranks(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes gauge and flavor ranks for $T^\sigma_\rho[SO(2N+1)]$.

    Following Section 2.3 of arXiv:1410.1548, $\rho$ is a C-partition of $2N$
    (parametrizing the Langlands dual $USp(2N)$) and $\sigma$ is a B-partition
    of $2N+1$ (parametrizing $SO(2N+1)$). Because even parts of $\sigma$ appear
    with even multiplicity, its transpose $\hat{\sigma} = \sigma^T$ satisfies
    $M_{2k} = \hat{\sigma}_{2k} - \hat{\sigma}_{2k+1} \equiv 0 \pmod 2$,
    ensuring well-defined $USp(M_{2k})$ flavor nodes on the even $SO(N_{2k})$
    gauge nodes.

    Args:
        rho (list[int] | int): C-partition $\rho$ of $2N$, or integer $2N+1$
            (or $2N$).
        sigma (list[int] | None, optional): B-partition $\sigma$ of $2N+1$
            (even parts have even multiplicity). Defaults to $[1]^{2N+1}$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N+1$.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` is not a valid C-partition of $2N$ or `sigma` is
            not a valid B-partition of $2N+1$.
    """
    rho, sigma = _resolve_t_partitions(rho, sigma, _sigma, "SO_odd", n=n)

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt) + 4

    sigtp = sigt + [0] * (max_len - lsigt)
    diff = [sigtp[j] - sigtp[j + 1] for j in range(max_len - 1)]

    limit = lrho // 2
    lsflv = []
    for j in range(1, limit + 1):
        lsflv.append(("SO", diff[2 * j - 2]))
        lsflv.append(("USp", diff[2 * j - 1]))

    def usig1(j_idx: int) -> int:
        """Compute one plus the tail sum of partition parts from `j_idx`.

        Args:
            j_idx (int): Zero-based starting index in `rho`.

        Returns:
            int: Shifted partial sum `1 + sum(rho[b] for b >= j_idx)`.
        """
        return 1 + sum(rho[b] for b in range(j_idx, lrho))

    uo_sig1 = []
    for j in range(1, limit + 1):
        uo_sig1.append(r_usp(usig1(2 * j - 1)))
        uo_sig1.append(r_o_odd(usig1(2 * j)))

    lsgauge = []
    for j in range(len(uo_sig1)):
        s = sum(sigt[i] for i in range(j + 1, lsigt))
        gauge_val = uo_sig1[j] - s
        alg = "USp" if j % 2 == 0 else "SO"
        lsgauge.append((alg, gauge_val))

    result = []
    for i in range(len(lsflv)):
        g_alg, g_n = lsgauge[i]
        f_alg, f_n = lsflv[i]
        if g_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_usp_prime_ranks(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes gauge and flavor ranks for $T^\sigma_\rho[USp'(2N)]$.

    Following Section 2.5 and Appendix E of arXiv:1410.1548, both $\rho$ and
    $\sigma$ are C-partitions of $2N$ (odd parts appear with even multiplicity).
    The quiver has length $L = \ell' - 1$ for even $\ell'$ and $L = \ell'$ for
    odd $\ell'$ (where $\ell' = \mathrm{len}(\rho)$), alternating between
    $SO(N_{2k-1})$ and $USp(N_{2k})$ gauge nodes.

    Args:
        rho (list[int] | int): C-partition $\rho$ of $2N$, or even integer $2N$.
        sigma (list[int] | None, optional): C-partition $\sigma$ of $2N$ (odd
            parts have even multiplicity). Defaults to $[1]^{2N}$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit $2N$ validation parameter.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` from tail to head.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid C-partition of $2N$.
    """
    rho, sigma = _resolve_t_partitions(rho, sigma, _sigma, "USp_prime", n=n)

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt) + 4

    sigtp = sigt + [0] * (max_len - lsigt)
    diff = [sigtp[j] - sigtp[j + 1] for j in range(max_len - 1)]

    limit_len = lrho - 1 if lrho % 2 == 0 else lrho

    lsflv = []
    for j in range(1, limit_len + 1):
        if j % 2 != 0:
            lsflv.append(("USp", diff[j - 1]))
        else:
            lsflv.append(("SO", diff[j - 1]))

    def usig1(j_idx: int) -> int:
        """Compute the tail sum of partition parts from `j_idx` onward.

        Args:
            j_idx (int): Zero-based starting index in `rho`.

        Returns:
            int: Partial sum of `rho[b]` for `b >= j_idx`.
        """
        return sum(rho[b] for b in range(j_idx, lrho))

    uo_sig1 = []
    for j in range(1, limit_len + 1):
        if lrho % 2 == 0:
            if j % 2 != 0:
                uo_sig1.append(r_o_odd(1 + usig1(j)))
            else:
                uo_sig1.append(r_usp(usig1(j)))
        else:
            if j % 2 != 0:
                uo_sig1.append(r_o_odd(usig1(j)))
            else:
                uo_sig1.append(r_o_even(usig1(j)))

    lsgauge = []
    for j in range(limit_len):
        s = sum(sigt[i] for i in range(j + 1, lsigt))
        gauge_val = uo_sig1[j] - s
        alg = "SO" if (j + 1) % 2 != 0 else "USp"
        lsgauge.append((alg, gauge_val))

    result = []
    for i in range(limit_len):
        g_alg, g_n = lsgauge[i]
        f_alg, f_n = lsflv[i]
        if g_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def _build_orthosymplectic_quiver(
    ranks: list[tuple[tuple[str, int], tuple[str, int]]],
) -> Quiver:
    """Build linear quiver with alternating orthogonal and symplectic nodes.

    Args:
        ranks (list[tuple[tuple[str, int], tuple[str, int]]]): Sequence of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))` pairs ordered from
            tail to head.

    Returns:
        Quiver: Linear orthosymplectic quiver with alternating `SO` and `USp`
            gauge nodes.
    """
    quiver_nodes = []
    quiver_edges = []
    gauge_indices = []

    for (g_alg, g_n), (f_alg, f_n) in ranks:
        # Gauge Node
        g_rank = g_n // 2 if g_alg in ["SO", "USp"] else g_n
        g_eps = g_n % 2 if g_alg == "SO" else 0
        node = QuiverNode(rank=g_rank, algebra=g_alg, epsilon=g_eps)
        quiver_nodes.append(node)
        g_idx = len(quiver_nodes) - 1
        gauge_indices.append(g_idx)

        # Flavor Node
        if f_n > 0:
            f_rank = f_n // 2 if f_alg in ["SO", "USp"] else f_n
            f_eps = f_n % 2 if f_alg == "SO" else 0
            fnode = QuiverNode(
                rank=f_rank, is_flavor=True, algebra=f_alg, epsilon=f_eps
            )
            quiver_nodes.append(fnode)
            f_idx = len(quiver_nodes) - 1
            quiver_edges.append((g_idx, f_idx, 1))

    # Connect gauge nodes linearly
    for k in range(len(gauge_indices) - 1):
        u = gauge_indices[k]
        v = gauge_indices[k + 1]
        quiver_edges.append((u, v, 1))

    return Quiver(quiver_nodes, quiver_edges)


def t_su(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SU(N)]$ theory.

    Supports ``t_su(rho, sigma)``, ``t_su(rho)``, ``t_su(N)`` (for
    $T[\mathrm{SU}(N)]$ with $\rho = \sigma = [1]^N$), and
    ``t_su(N, rho, sigma)``.

    Args:
        rho (list[int] | int): A-partition $\rho$ of $N$, or integer $N$.
        sigma (list[int] | None, optional): A-partition $\sigma$ of $N$ (or
            $\rho$ when the first positional argument is $N$). Defaults to
            $[1]^N$.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $N$.
        n (int | None, optional): Optional explicit $N$ validation parameter.

    Returns:
        Quiver: The constructed linear quiver for the $T^\sigma_\rho[SU(N)]$
            family.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid A-partition of $N$.
    """
    ranks = t_su_ranks(rho, sigma, _sigma, n=n)
    quiver_nodes = []
    quiver_edges = []
    gauge_indices = []

    for g_rank, f_rank in ranks:
        node = QuiverNode(rank=g_rank, algebra="U")
        quiver_nodes.append(node)
        g_idx = len(quiver_nodes) - 1
        gauge_indices.append(g_idx)

        if f_rank > 0:
            fnode = QuiverNode(rank=f_rank, is_flavor=True, algebra="U")
            quiver_nodes.append(fnode)
            f_idx = len(quiver_nodes) - 1
            quiver_edges.append((g_idx, f_idx, 1))

    for k in range(len(gauge_indices) - 1):
        u = gauge_indices[k]
        v = gauge_indices[k + 1]
        quiver_edges.append((u, v, 1))

    return Quiver(quiver_nodes, quiver_edges)


def t_so_even(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SO(2N)]$ theory.

    Args:
        rho (list[int] | int): D-partition $\rho$ of $2N$ (even parts have even
            multiplicity), or even integer $2N$.
        sigma (list[int] | None, optional): D-partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$ if `None`.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit $2N$ validation parameter.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid D-partition of $2N$.
    """
    ranks = t_so_even_ranks(rho, sigma, _sigma, n=n)
    return _build_orthosymplectic_quiver(ranks)


def t_usp(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[USp(2N)]$ theory.

    Args:
        rho (list[int] | int): B-partition $\rho$ of $2N+1$ (even parts have
            even multiplicity), or integer $2N$ (or $2N+1$).
        sigma (list[int] | None, optional): C-partition $\sigma$ of $2N$ (odd
            parts have even multiplicity). Defaults to $[1]^{2N}$ if `None`.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` is not a valid B-partition of $2N+1$ or `sigma` is
            not a valid C-partition of $2N$.
    """
    ranks = t_usp_ranks(rho, sigma, _sigma, n=n)
    return _build_orthosymplectic_quiver(ranks)


def t_so_odd(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SO(2N+1)]$ theory.

    Args:
        rho (list[int] | int): C-partition $\rho$ of $2N$ (odd parts have even
            multiplicity), or integer $2N+1$ (or $2N$).
        sigma (list[int] | None, optional): B-partition $\sigma$ of $2N+1$
            (even parts have even multiplicity). Defaults to $[1]^{2N+1}$ if
            `None`.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N+1$.
        n (int | None, optional): Optional explicit rank validation parameter.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` is not a valid C-partition of $2N$ or `sigma` is
            not a valid B-partition of $2N+1$.
    """
    ranks = t_so_odd_ranks(rho, sigma, _sigma, n=n)
    return _build_orthosymplectic_quiver(ranks)


def t_usp_prime(
    rho: list[int] | int,
    sigma: list[int] | None = None,
    _sigma: list[int] | None = None,
    *,
    n: int | None = None,
) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[USp'(2N)]$ theory.

    Args:
        rho (list[int] | int): C-partition $\rho$ of $2N$ (odd parts have even
            multiplicity), or even integer $2N$.
        sigma (list[int] | None, optional): C-partition $\sigma$ of $2N$ (odd
            parts have even multiplicity). Defaults to $[1]^{2N}$ if `None`.
        _sigma (list[int] | None, optional): Legacy third positional argument
            for $\sigma$ when the first argument is $2N$.
        n (int | None, optional): Optional explicit $2N$ validation parameter.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.

    Raises:
        ValueError: If `rho` or `sigma` is not a valid C-partition of $2N$.
    """
    ranks = t_usp_prime_ranks(rho, sigma, _sigma, n=n)
    return _build_orthosymplectic_quiver(ranks)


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
    rho: list[int] | int | None = None,
    sigma: list[int] | None = None,
    algebra: str = "SU",
    n: int | None = None,
    framed: bool = True,
) -> Quiver:
    r"""Construct the $T^\sigma_\rho[G]$ magnetic quiver for classical $G$.

    Unifies :func:`t_su`, :func:`t_so_even`, :func:`t_so_odd`, :func:`t_usp`,
    and :func:`t_usp_prime` behind a single functional entry point. Accepts
    both Cartan symbols (``"A"``, ``"B"``, ``"C"``, ``"D"``, ``"A3"``,
    ``"D4"``) and physics group names (``"SU"``, ``"SU(4)"``, ``"SO_even"``,
    ``"SO(8)"``, ``"SO_odd"``, ``"SO(7)"``, ``"USp"``, ``"USp(4)"``,
    ``"USp_prime"``).

    Args:
        rho (list[int] | int | None, optional): Electric partition $\rho$ (or
            integer group parameter $N$ for $T[G]$ with trivial partitions).
            Defaults to `None` (inferred from `n` or `algebra`).
        sigma (list[int] | None, optional): Magnetic partition $\sigma$.
            Defaults to the trivial $[1, \dots, 1]$ partition when `None`.
        algebra (str, optional): Classical group or Cartan family identifier.
            Defaults to ``"SU"``.
        n (int | None, optional): Explicit group parameter $N$ (or $2N$ /
            $2N+1$). When `rho` is omitted, constructs $T[G]$ with trivial
            partitions. Defaults to `None`.
        framed (bool, optional): If `True`, retains flavor framing nodes; if
            `False`, returns the unframed quiver via :meth:`Quiver.unframe`.
            Defaults to `True`.

    Returns:
        Quiver: The constructed $T^\sigma_\rho[G]$ quiver.

    Raises:
        ValueError: If `algebra`, `rho`, or `sigma` is invalid.
    """
    family, eff_n = _resolve_t_rho_sigma_algebra(algebra, rho, sigma, n)
    arg_rho = eff_n if rho is None else rho
    dispatch = {
        "SU": t_su,
        "SO_even": t_so_even,
        "USp": t_usp,
        "SO_odd": t_so_odd,
        "USp_prime": t_usp_prime,
    }
    q = dispatch[family](
        arg_rho, sigma, n=eff_n if not isinstance(arg_rho, int) else None
    )
    return q if framed else q.unframe()

