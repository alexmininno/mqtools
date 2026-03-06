from typing import List, Tuple

# Use full Quiver for return type
from ..quiver import Quiver, QuiverNode


def dual_partition(partition: List[int]) -> List[int]:
    """
    Computes the dual (conjugate) partition.
    Corresponds to DualPartition in the notebook.
    """
    if not partition:
        return []

    # Check if partition is valid (non-increasing positive integers)
    # The notebook implementation assumes valid input or handles it loosely.
    # We'll implement the logic: number of boxes in each column.

    dual = []
    # The length of the dual partition is the value of the first element
    # of the original
    max_val = partition[0]
    for i in range(1, max_val + 1):
        # Count how many elements in partition are >= i
        count = sum(1 for x in partition if x >= i)
        dual.append(count)

    return dual


def tsu_ranks(rho: List[int]) -> List[Tuple[int, int]]:
    """
    Computes the gauge and flavor ranks for T_rho[SU(N)] (with sigma = [1^N]).
    Replicates the logic of TSU[sig, rho] from the notebook where sig is
    full.



    Args:
        rho: The partition rho.

    Returns:
        A list of tuples (gauge_rank, flavor_rank).
    """
    # N is the sum of rho
    n = sum(rho)

    # Sigma is full partition of N: [1, 1, ..., 1] (N times)
    sig = [1] * n

    lsig = len(sig)  # N
    lrho = len(rho)

    sigt = dual_partition(sig)  # [N]
    lsigt = len(sigt)  # 1

    ll = max(lsig, lrho, lsigt)

    # Pad lists to length ll
    # sigp = sig + [0] * (ll - lsig) # Unused
    # rhop = rho + [0] * (ll - lrho) # Unused
    sigtp = sigt + [0] * (ll - lsigt)

    # Calculate flavor ranks (lsflv)
    # Table[sigtp[[j]] - sigtp[[j+1]], {j, 1, lrho - 1}]
    # Note: notebook uses 1-based indexing.
    # j goes from 0 to lrho - 2 in python (size lrho - 1)

    lsflv = []
    for j in range(lrho - 1):
        # sigtp indices j and j+1
        val = sigtp[j] - sigtp[j + 1]
        lsflv.append(val)

    # Calculate gauge ranks (lsgauge)
    # gaugesig1[j_] := Sum[rho[[b]], {b, j+1, Length[rho]}]
    # gauge[j_] := gaugesig1[j] - Sum[sigt[[i]], {i, j+1, lsigt}]

    lsgauge = []
    for j in range(lrho - 1):
        # nb_j is 0-indexed here, corresponding to notebook nb_j=1..lrho-1
        # notebook loop nb_j from 1 to lrho-1
        nb_j = j + 1

        # gaugesig1[nb_j]: sum rho[b] for b from nb_j+1 to len(rho)
        # python indices: b from nb_j to len(rho)-1
        gs1 = sum(rho[b] for b in range(nb_j, len(rho)))

        # Sum sigt[i] for i from nb_j+1 to lsigt
        # python indices: i from nb_j to lsigt-1
        # Since lsigt is 1 (for full sigma), if nb_j + 1 > 1, the range
        # is empty -> sum is 0. This matches our expectation that
        # gauge ranks are just rho tail sums.
        sub = 0
        if nb_j < lsigt:
            sub = sum(sigt[i] for i in range(nb_j, lsigt))

        gauge_val = gs1 - sub
        lsgauge.append(gauge_val)

    # Valid output consists of pairs {gauge, flavor}
    # Notebook returns Reverse of the table
    result = []
    for i in range(len(lsgauge)):
        result.append((lsgauge[i], lsflv[i]))

    return list(reversed(result))


def TSU(rho: List[int]) -> Quiver:
    """
    Generates the Quiver for T_rho[SU(N)].

    Args:
        rho: Partition of N.

    Returns:
        A Quiver object.
    """
    ranks = tsu_ranks(rho)

    # A better way to build edges:
    # First, collect all gauge nodes and flavor nodes logic.

    quiver_nodes = []
    quiver_edges = []

    gauge_indices = []

    for i, (g_rank, f_rank) in enumerate(ranks):
        # Gauge Node
        quiver_nodes.append(QuiverNode(rank=g_rank))
        g_idx = len(quiver_nodes) - 1
        gauge_indices.append(g_idx)

        # Flavor Node
        if f_rank > 0:
            quiver_nodes.append(QuiverNode(rank=f_rank, is_flavor=True))
            f_idx = len(quiver_nodes) - 1
            quiver_edges.append((g_idx, f_idx, 1))

    # Connect gauge nodes linearly
    for k in range(len(gauge_indices) - 1):
        u = gauge_indices[k]
        v = gauge_indices[k + 1]
        quiver_edges.append((u, v, 1))

    return Quiver(quiver_nodes, quiver_edges)
