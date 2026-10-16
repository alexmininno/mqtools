r"""Topological construction of 3d N=4 T^\sigma_\rho[G] quiver gauge theories.

Implements Gaiotto--Witten boundary theories for unitary, orthogonal, and
symplectic gauge groups parametrized by pairs of dual partitions.
"""

from ..quiver import Quiver, QuiverNode
from ..utils import dual_partition as dual_partition


def r_o_even(a: int) -> int:
    """Computes the rank shift for even orthogonal algebras.

    Returns the smallest even integer greater than or equal to the input value.
    """
    return a + 1 if a % 2 != 0 else a


def r_o_odd(a: int) -> int:
    """Computes the rank shift for odd orthogonal algebras.

    Returns the smallest odd integer greater than or equal to the input value.
    """
    return a + 1 if a % 2 == 0 else a


def r_usp(a: int) -> int:
    """Computes the rank shift for unitary symplectic algebras.

    Returns the largest even integer less than or equal to the input value.
    """
    return a - 1 if a % 2 != 0 else a


def t_su_ranks(
    rho: list[int], sigma: list[int] | None = None
) -> list[tuple[int, int]]:
    r"""Computes the gauge and flavor ranks for $T^\sigma_\rho[SU(N)]$.

    Args:
        rho (list[int]): Partition $\rho$ of $N$.
        sigma (list[int] | None, optional): Dual partition $\sigma$ of $N$.
            Defaults to $[1]^N$.

    Returns:
        list[tuple[int, int]]: Ordered pairs `(gauge_rank, flavor_rank)` from
            tail to head.
    """
    n = sum(rho)
    if sigma is None:
        sigma = [1] * n

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt)

    sigma + [0] * (max_len - lsig)
    rhop = rho + [0] * (max_len - lrho)
    sigtp = sigt + [0] * (max_len - lsigt)

    lsflv = []
    for j in range(lrho - 1):
        lsflv.append(sigtp[j] - sigtp[j + 1])

    lsgauge = []
    for j in range(lrho - 1):
        # gauge[j_] := lsig - rho[[1]]
        #              + Sum[sigtp[[i + 1]] - rhop[[i + 1]], {i, 1, j - 1}];
        s = sum(sigtp[i] - rhop[i] for i in range(1, j + 1))
        gauge_val = lsig - rho[0] + s
        lsgauge.append(gauge_val)

    # Note: the Mathematica code returns a Table of {gauge[i], flavor[i]}
    # for i=1 to lrho-1
    result = []
    for i in range(lrho - 1):
        if lsgauge[i] > 0:
            result.append((lsgauge[i], lsflv[i]))
        else:
            break

    # We return reversed so that the smallest node is first (tail)
    return list(reversed(result))


def t_so_even_ranks(
    rho: list[int], sigma: list[int] | None = None
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes ranks for $T^\sigma_\rho[SO(2N)]$.

    Args:
        rho (list[int]): D-partition $\rho$ of $2N$.
        sigma (list[int] | None, optional): Dual D-partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))`.
    """
    n2 = sum(rho)
    if sigma is None:
        sigma = [1] * n2

    lsig = len(sigma)
    lrho = len(rho)
    sigt = dual_partition(sigma)
    lsigt = len(sigt)
    max_len = max(lsig, lrho, lsigt) + 4

    sigma + [0] * (max_len - lsig)
    rho + [0] * (max_len - lrho)
    sigtp = sigt + [0] * (max_len - lsigt)

    # diff[j_] := sigtp[[j]] - sigtp[[j + 1]];
    diff = [sigtp[j] - sigtp[j + 1] for j in range(max_len - 1)]

    limit = lrho // 2
    lsflv = []
    for j in range(1, limit + 1):
        lsflv.append(
            ("SO", diff[2 * j - 2])
        )  # diff[2j-1] in 1-idx -> 2j-2 in 0-idx
        lsflv.append(("USp", diff[2 * j - 1]))

    # usig1[j_] := Sum[rho[[b]], {b, j + 1, Length[rho]}];
    def usig1(j_idx):
        return sum(rho[b] for b in range(j_idx, lrho))

    uo_sig1 = []
    for j in range(1, limit + 1):
        uo_sig1.append(r_usp(usig1(2 * j - 1)))
        uo_sig1.append(r_o_even(usig1(2 * j)))

    lsgauge = []
    for j in range(len(uo_sig1)):
        # gauge[j_] := UOsig1[[j]] - Sum[sigt[[i]], {i, j + 1, lsigt}];
        # i runs from j+1 to lsigt in 1-indexed. In python, from j+1 to lsigt-1
        s = sum(sigt[i] for i in range(j + 1, lsigt))
        gauge_val = uo_sig1[j] - s
        alg = "USp" if j % 2 == 0 else "SO"
        lsgauge.append((alg, gauge_val))

    result = []
    for i in range(len(lsflv) - 1):
        g_alg, g_n = lsgauge[i]
        f_alg, f_n = lsflv[i]
        if g_n <= 0 and f_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_usp_ranks(
    rho: list[int], sigma: list[int] | None = None
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes ranks for $T^\sigma_\rho[USp(2N)]$.

    Args:
        rho (list[int]): C-partition $\rho$ of $2N$.
        sigma (list[int] | None, optional): Dual C-partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))`.
    """
    n2 = sum(rho)
    if sigma is None:
        sigma = [1] * n2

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

    def usig1(j_idx):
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
        if g_n <= 0 and f_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_so_odd_ranks(
    rho: list[int], sigma: list[int] | None = None
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes ranks for $T^\sigma_\rho[SO(2N+1)]$.

    Args:
        rho (list[int]): B-partition $\rho$ of $2N+1$.
        sigma (list[int] | None, optional): Langlands dual C-partition
            $\sigma$ of $2N$. Defaults to $[1]^{2N}$.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))`.
    """
    # rho partition of 2N+1, sigma partition of 2N
    n2 = sum(rho) - 1
    if sigma is None:
        sigma = [1] * n2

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

    def usig1(j_idx):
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
        if g_n <= 0 and f_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def _build_orthosymplectic_quiver(
    ranks: list[tuple[tuple[str, int], tuple[str, int]]],
) -> Quiver:
    """Build linear quiver with alternating orthogonal and symplectic nodes."""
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


def t_su(rho: list[int], sigma: list[int] | None = None) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SU(N)]$ theory.

    Args:
        rho (list[int]): Partition $\rho$ of $N$.
        sigma (list[int] | None, optional): Dual partition $\sigma$ of $N$.
            Defaults to $[1]^N$.

    Returns:
        Quiver: The constructed linear quiver for the $T[SU(N)]$ family.
    """
    ranks = t_su_ranks(rho, sigma)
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


def t_so_even(rho: list[int], sigma: list[int] | None = None) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SO(2N)]$ theory.

    Args:
        rho (list[int]): Partition $\rho$ of $2N$ (even parts have even
            multiplicity).
        sigma (list[int] | None, optional): Dual partition $\sigma$. Defaults
            to $[1]^{2N}$ if None.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.
    """
    ranks = t_so_even_ranks(rho, sigma)
    return _build_orthosymplectic_quiver(ranks)


def t_usp(rho: list[int], sigma: list[int] | None = None) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[USp(2N)]$ theory.

    Args:
        rho (list[int]): Partition $\rho$ of $2N$ (odd parts have even
            multiplicity).
        sigma (list[int] | None, optional): Dual partition $\sigma$. Defaults
            to $[1]^{2N}$ if None.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.
    """
    ranks = t_usp_ranks(rho, sigma)
    return _build_orthosymplectic_quiver(ranks)


def t_so_odd(rho: list[int], sigma: list[int] | None = None) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[SO(2N+1)]$ theory.

    Args:
        rho (list[int]): Partition $\rho$ of $2N+1$ (even parts have even
            multiplicity).
        sigma (list[int] | None, optional): Partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$ if None.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.
    """
    ranks = t_so_odd_ranks(rho, sigma)
    return _build_orthosymplectic_quiver(ranks)


def t_usp_prime_ranks(
    rho: list[int], sigma: list[int] | None = None
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    r"""Computes gauge and flavor ranks for $T^\sigma_\rho[USp'(2N)]$.

    Args:
        rho (list[int]): Partition $\rho$ of $2N$.
        sigma (list[int] | None, optional): Dual partition $\sigma$ of $2N$.
            Defaults to $[1]^{2N}$.

    Returns:
        list[tuple[tuple[str, int], tuple[str, int]]]: List of
            `((gauge_alg, gauge_N), (flavor_alg, flavor_N))`.
    """
    n2 = sum(rho)
    if sigma is None:
        sigma = [1] * n2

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

    def usig1(j_idx):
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
        if g_n <= 0 and f_n <= 0:
            continue
        result.append(((g_alg, g_n), (f_alg, f_n)))

    return list(reversed(result))


def t_usp_prime(rho: list[int], sigma: list[int] | None = None) -> Quiver:
    r"""Generates the Quiver for the $T^\sigma_\rho[USp'(2N)]$ theory.

    Args:
        rho (list[int]): Partition $\rho$ of $2N$.
        sigma (list[int] | None, optional): Dual partition $\sigma$. Defaults
            to $[1]^{2N}$ if None.

    Returns:
        Quiver: The constructed orthosymplectic linear quiver.
    """
    ranks = t_usp_prime_ranks(rho, sigma)
    return _build_orthosymplectic_quiver(ranks)


# Backward compatibility (deprecated, will be removed in a future release)
TSU = t_su
TSO_even = t_so_even
TSO_odd = t_so_odd
TUSp = t_usp
TUSp_prime = t_usp_prime

