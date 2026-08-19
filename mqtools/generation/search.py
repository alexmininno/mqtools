import itertools
from typing import List, Tuple, Generator, Union

# Clean imports from new structure
from ..quiver import Quiver
from .t_rho_sigma import TSU
from .merging import TSUMerger


def get_partitions(n: int) -> List[List[int]]:
    """
    Generates all integer partitions of n.
    Returns: List of partitions (each partition is a list of ints).
    """
    partitions = []
    # Implementation of a partition generator
    # A standard algorithm to generate partitions n = p1 + p2 + ... + pk

    def accel_asc(n):
        a = [0 for i in range(n + 1)]
        k = 1
        y = n - 1
        while k != 0:
            x = a[k - 1] + 1
            k -= 1
            while 2 * x <= y:
                a[k] = x
                y -= x
                k += 1
            idx_l = k + 1
            while x <= y:
                a[k] = x
                a[idx_l] = y
                yield a[: k + 2]
                x += 1
                y -= 1
            a[k] = x + y
            y = x + y - 1
            yield a[: k + 1]

    # Convert generator to list of lists, sort descending for standard form
    for p in accel_asc(n):
        # p is typically ascending in this algo, let's reverse to standard
        # descending
        partitions.append(sorted(p, reverse=True))

    return partitions


class StarQuiverDatabase:
    """
    Generator for creating databases of star-shaped quivers.
    
    A star-shaped quiver consists of a central U(N) gauge node with `k` 
    T_rho(SU(N)) tails attached. This class generates configurations that satisfy 
    given Coulomb Branch and Higgs Branch dimension constraints.
    """
    def __init__(
        self,
        N: int,
        k: int,
        min_hb: int = None,
        max_hb: int = None,
        min_cb: int = None,
        max_cb: int = None,
    ):
        """
        Initialize the database iterator for star-shaped quivers.

        Args:
            N (int): Rank of the central node.
            k (int): Number of T[SU(N)] tails to attach.
            min_hb (int, optional): Minimum Higgs Branch dimension (inclusive).
            max_hb (int, optional): Maximum Higgs Branch dimension (inclusive).
            min_cb (int, optional): Minimum Coulomb Branch dimension (inclusive).
            max_cb (int, optional): Maximum Coulomb Branch dimension (inclusive).
        """
        self.N = N
        self.k = k
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.partitions = get_partitions(N)

        # Pre-calculate metrics for each partition
        # Stores (excess_contrib, hb_contrib, cb_contrib)
        self._metrics_cache = {}
        for idx, rho in enumerate(self.partitions):
            self._metrics_cache[tuple(rho)] = self._calculate_metrics(rho)

    def _calculate_metrics(self, rho: List[int]) -> Tuple[int, int, int]:
        """
        Calculates contributions of a tail TSU(rho) to central Excess, HB,
        and CB.
        Returns: (excess_contrib, hb_contrib, cb_contrib)

        excess_contrib: weight * neighbor_rank
        hb_contrib: N_h_tail - N_v_tail
        cb_contrib: Sum of gauge ranks in tail
        """
        # Generate TSU
        q = TSU(rho)
        n_val = sum(rho)

        # 1. Excess Contrib
        # Find flavor node of rank N
        flavor_nodes = [n for n in q.nodes if n.is_flavor and n.rank == n_val]

        if not flavor_nodes:
            # Should not happen for valid TSU
            return 0, 0, 0

        # Find index of flavor node in graph
        flavor_idx = -1
        for i, node in q.graph.nodes(data=True):
            if node["data"] is flavor_nodes[0]:
                flavor_idx = i
                break

        if flavor_idx == -1:
            return 0, 0, 0

        neighbors = list(q.graph.neighbors(flavor_idx))
        if not neighbors:
            excess_contrib = 0
        else:
            neighbor_idx = neighbors[0]
            neighbor_rank = q.graph.nodes[neighbor_idx]["data"].rank
            weight = q.graph.edges[flavor_idx, neighbor_idx].get("weight", 1)
            excess_contrib = neighbor_rank * weight

        # 2. HB Contrib
        # HB dim = sum(Nh_tail - Nv_tail) - N^2 + 1
        # NH_tail: sum of r_i * r_j for all edges in tail + connection
        # to flavor.
        # Nv_tail: sum of r_i^2 for all gauge nodes in tail.
        # Note: We include the edge to the flavor node in Nh_tail because
        # that edge persists (connecting to Central N).

        nv_tail = 0
        nh_tail = 0

        # Iterate nodes to find GAUGE nodes
        for i, node_data in q.graph.nodes(data=True):
            node = node_data["data"]
            if not node.is_flavor:
                nv_tail += node.rank**2

        # Iterate edges
        # Count all edges in TSU(rho) as contributing to Nh_tail
        for u, v, data in q.graph.edges(data=True):
            node_u = q.graph.nodes[u]["data"]
            node_v = q.graph.nodes[v]["data"]
            w = data.get("weight", 1)
            nh_tail += (node_u.rank * node_v.rank) * w

        hb_contrib = nh_tail - nv_tail

        # 3. CB Contrib
        # Dim CB = N + sum(CB_tail_contrib) - 1
        # CB_tail_contrib = sum of gauge ranks in tail
        cb_contrib = sum(n.rank for n in q.nodes if not n.is_flavor)

        return excess_contrib, hb_contrib, cb_contrib

    def _check_config(self, tail_config: Tuple[List[int], ...]) -> bool:
        """Checks if a configuration satisfies all constraints."""
        total_excess_contrib = 0
        total_hb_contrib = 0
        total_cb_contrib = 0

        for rho in tail_config:
            e, h, c = self._metrics_cache[tuple(rho)]
            total_excess_contrib += e
            total_hb_contrib += h
            total_cb_contrib += c

        # Excess >= 0
        excess = total_excess_contrib - 2 * self.N
        if excess < 0:
            return False

        # Check HB
        if self.min_hb is not None or self.max_hb is not None:
            # HB = sum(Nh-Nv) - N^2 + 1
            hb_val = total_hb_contrib - (self.N**2) + 1
            if self.min_hb is not None and hb_val < self.min_hb:
                return False
            if self.max_hb is not None and hb_val > self.max_hb:
                return False

        # Check CB
        if self.min_cb is not None or self.max_cb is not None:
            # CB = N + sum(gauge_ranks) - 1
            cb_val = self.N + total_cb_contrib - 1
            if self.min_cb is not None and cb_val < self.min_cb:
                return False
            if self.max_cb is not None and cb_val > self.max_cb:
                return False

        return True

    def __iter__(self) -> Generator[List[List[int]], None, None]:
        """
        Iterates over all 'Good' star-shaped configurations.

        Yields:
            List[List[int]]: A list of k partitions (rhos) forming a good
                              quiver.
        """
        # Iterate over all combinations of k partitions with replacement
        for tail_config in itertools.combinations_with_replacement(
            self.partitions, self.k
        ):
            if self._check_config(tail_config):
                # Additional check for scaled affine
                # Construct the quiver to check its shape/ranks
                try:
                    q = TSUMerger.merge(list(tail_config))
                    if q.is_scaled_affine():
                        continue
                except Exception as e:
                    # If merging fails (shouldn't if check_config passed), ignore but log it
                    print(f"Warning: Failed to merge TSUs for tail_config {tail_config}: {e}")
                    pass

                yield list(tail_config)

    def count(self) -> int:
        """Returns the total number of Good quivers in this database."""
        return sum(1 for _ in self)

    def to_list(self) -> List[List[List[int]]]:
        """Materializes the database into a list of configurations."""
        return list(self)


class E8QuiverDatabase(StarQuiverDatabase):
    """
    Specialized generator for E8-type star-shaped quivers.
    """
    def __init__(
        self,
        N: int,
        min_hb: int = None,
        max_hb: int = None,
        min_cb: int = None,
        max_cb: int = None,
    ):
        """
        Initialize the E8 Quiver Database for a central rank N.
        
        E8 constraints:
        - Exactly k = 3 tails.
        - Tail 1: Partition length 1 (rho size 2).
        - Tail 2: Partition length 2 (rho size 3).
        - Tail 3: Partition length >= 5 (rho size >= 6).
        
        Args:
            N (int): Rank of the central node.
            min_hb (int, optional): Minimum Higgs Branch dimension.
            max_hb (int, optional): Maximum Higgs Branch dimension.
            min_cb (int, optional): Minimum Coulomb Branch dimension.
            max_cb (int, optional): Maximum Coulomb Branch dimension.
        """
        super().__init__(
            N, k=3, min_hb=min_hb, max_hb=max_hb, min_cb=min_cb, max_cb=max_cb
        )

        # Filter partitions
        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s2 = [p for p in self.partitions if len(p) == 3]
        self.s5 = [p for p in self.partitions if len(p) >= 6]

    def __iter__(self) -> Generator[List[List[int]], None, None]:
        # Iterate over product of sets
        for p1 in self.s1:
            for p2 in self.s2:
                for p5 in self.s5:
                    tail_config = (p1, p2, p5)
                    if self._check_config(tail_config):
                        # Additional check for scaled affine
                        try:
                            q = TSUMerger.merge(list(tail_config))
                            if q.is_scaled_affine():
                                continue
                        except Exception as e:
                            print(f"Warning: Failed to merge TSUs for tail_config {tail_config}: {e}")
                            pass

                        yield list(tail_config)


class E7QuiverDatabase(StarQuiverDatabase):
    """
    Specialized generator for E7-type star-shaped quivers.
    """
    def __init__(
        self,
        N: int,
        min_hb: int = None,
        max_hb: int = None,
        min_cb: int = None,
        max_cb: int = None,
    ):
        """
        Initialize the E7 Quiver Database for a central rank N.
        
        E7 constraints:
        - Exactly k = 3 tails.
        - Tail 1: Partition length 1 (rho size 2).
        - Tail 2: Partition length >= 3 (rho size >= 4).
        - Tail 3: Partition length >= 3 (rho size >= 4).
        
        Args:
            N (int): Rank of the central node.
            min_hb (int, optional): Minimum Higgs Branch dimension.
            max_hb (int, optional): Maximum Higgs Branch dimension.
            min_cb (int, optional): Minimum Coulomb Branch dimension.
            max_cb (int, optional): Maximum Coulomb Branch dimension.
        """
        super().__init__(
            N, k=3, min_hb=min_hb, max_hb=max_hb, min_cb=min_cb, max_cb=max_cb
        )

        self.s1 = [p for p in self.partitions if len(p) == 2]
        self.s3 = [p for p in self.partitions if len(p) >= 4]

    def __iter__(self) -> Generator[List[List[int]], None, None]:
        # Iterate p1 in s1
        for p1 in self.s1:
            # Iterate (p2, p3) in combinations_with_replacement(s3, 2)
            for p2, p3 in itertools.combinations_with_replacement(self.s3, 2):
                tail_config = (p1, p2, p3)
                if self._check_config(tail_config):
                    # Additional check for scaled affine
                    try:
                        q = TSUMerger.merge(list(tail_config))
                        if q.is_scaled_affine():
                            continue
                    except Exception as e:
                        print(f"Warning: Failed to merge TSUs for tail_config {tail_config}: {e}")
                        pass

                    yield list(tail_config)
