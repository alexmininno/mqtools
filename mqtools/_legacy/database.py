import itertools
from typing import List, Tuple, Generator, Union
from .tsu import TSU
from .quiver import Quiver
from .node import QuiverNode
import networkx as nx

# TSUMerger is used in __iter__ methods
from .merging import TSUMerger


def get_partitions(n: int) -> List[List[int]]:
    """
    Generates all integer partitions of n.
    Returns: List of partitions (each partition is a list of ints).
    """
    partitions = []
    # Implementation of a partition generator
    # A standard algorithm to generate partitions n = p1 + p2 + ... + pk
    # Here we can use a recursive approach or a library (if available).
    # Since n can be arbitrary, we'll implement a robust generator.
    # Algorithm: AccelAsc (efficient partition generation)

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
            min_hb, max_hb (int): Higgs Branch range (inclusive).
            min_cb, max_cb (int): Coulomb Branch range (inclusive).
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
                # We need TSUMerger here.
                # To avoid circular imports or heavy overhead, we might want to Import inside

                try:
                    q = TSUMerger.merge(list(tail_config))
                    if q.is_scaled_affine():
                        continue
                except Exception:
                    # If merging fails (shouldn't if check_config passed), ignore
                    pass

                yield list(tail_config)

    def count(self) -> int:
        """Returns the total number of Good quivers in this database."""
        return sum(1 for _ in self)

    def to_list(self) -> List[List[List[int]]]:
        """Materializes the database into a list of configurations."""
        return list(self)


class E8QuiverDatabase(StarQuiverDatabase):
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
        Constraints:
        - k = 3 tails.
        - Tail 1: length 1 (rho size 2).
        - Tail 2: length 2 (rho size 3).
        - Tail 3: length >= 5 (rho size >= 6).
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
                        except Exception:
                            pass

                        yield list(tail_config)


class E7QuiverDatabase(StarQuiverDatabase):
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
        Constraints:
        - k = 3 tails.
        - Tail 1: length 1 (rho size 2).
        - Tail 2: length >= 3 (rho size >= 4).
        - Tail 3: length >= 3 (rho size >= 4).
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
                    except Exception:
                        pass

                    yield list(tail_config)


class AffineDynkinQuivers:
    """
    Database of Affine Dynkin Quivers up to a given algebra rank.
    """

    def __init__(
        self,
        rank_algebra: int,
        min_hb: int = None,
        max_hb: int = None,
        min_cb: int = None,
        max_cb: int = None,
        algebra: Union[str, List[str]] = None,
        unique: bool = True,
    ):
        self.rank_algebra = rank_algebra
        self.min_hb = min_hb
        self.max_hb = max_hb
        self.min_cb = min_cb
        self.max_cb = max_cb
        self.algebra = algebra
        self.unique = unique

    @staticmethod
    def get_an(n: int) -> Quiver:
        if n == 1:
            nodes = [QuiverNode(rank=1), QuiverNode(rank=1)]
            edges = [(0, 1, 2)]
            return Quiver(nodes, edges)
        # A_n^(1) has n+1 nodes, all marks 1, cycle structure
        nodes = [QuiverNode(rank=1) for _ in range(n + 1)]
        edges = [(i, (i + 1) % (n + 1), 1) for i in range(n + 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int) -> Quiver:
        if n < 3:
            return None
        # B_n^(1) has n+1 nodes. Marks: 1, 1, 2, ..., 2, 1
        # Following convention n >= 3 to avoid B2 = C2 redundancy.
        # Following user description: fork {0, 1} -> 2 (U(2))
        ranks = [1, 1] + [2] * (n - 2) + [1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 2, 1), (1, 2, 1)]
        for i in range(2, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, 2))
        return Quiver(nodes, edges)

    @staticmethod
    def get_cn(n: int) -> Quiver:
        if n < 2:
            return None
        # C_n^(1) has n+1 nodes.
        # User: Affine is U(1) weight 2 to U(2) hub
        ranks = [1] + [2] * (n - 1) + [1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 2)]
        for i in range(1, n - 1):
            edges.append((i, i + 1, 1))
        edges.append((n - 1, n, 2))
        return Quiver(nodes, edges)

    @staticmethod
    def get_dn(n: int) -> Quiver:
        if n < 4:
            return None
        # D_n^(1) marks: 1, 1 at ends, 2 in middle.
        ranks = [1, 1] + [2] * (n - 3) + [1, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 2, 1), (1, 2, 1)]
        for i in range(2, n - 2):
            edges.append((i, i + 1, 1))
        edges.append((n - 2, n - 1, 1))
        edges.append((n - 2, n, 1))
        return Quiver(nodes, edges)

    @staticmethod
    def get_e6() -> Quiver:
        ranks = [1, 2, 3, 2, 1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 4, 1), (2, 5, 1), (5, 6, 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e7() -> Quiver:
        ranks = [1, 2, 3, 4, 3, 2, 1, 2]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (3, 7, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_e8() -> Quiver:
        # User requested numbering:
        # (0,1), (1,2), (2,3), (3,4), (4,5), (5,6), (6,4), (7,2)
        # and (8,3) attached to (5,6)
        ranks = [1, 2, 3, 4, 5, 6, 4, 2, 3]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [
            (0, 1, 1),
            (1, 2, 1),
            (2, 3, 1),
            (3, 4, 1),
            (4, 5, 1),
            (5, 6, 1),
            (6, 7, 1),
            (5, 8, 1),
        ]
        return Quiver(nodes, edges)

    @staticmethod
    def get_f4() -> Quiver:
        ranks = [1, 2, 3, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 4, 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_g2() -> Quiver:
        ranks = [1, 2, 1]
        nodes = [QuiverNode(rank=r) for r in ranks]
        edges = [(0, 1, 1), (1, 2, 3)]
        return Quiver(nodes, edges)

    def _get_quiver_hash(self, q: Quiver) -> str:
        # Create a copy of the graph with the rank as a node attribute
        # and weight as an edge attribute for hashing
        g = q.graph.copy()
        for i, data in g.nodes(data=True):
            g.nodes[i]["rank_label"] = str(data["data"].rank)

        # WL hash can take node_attr. We use weight as edge_attr.
        return nx.weisfeiler_lehman_graph_hash(
            g, node_attr="rank_label", edge_attr="weight"
        )

    def _filter(
        self, q: Quiver, seen_hashes: set = None
    ) -> Generator[Quiver, None, None]:
        if q is None:
            return
        hb = q.dimHB()
        cb = q.dimCB()
        if self.min_hb is not None and hb < self.min_hb:
            return
        if self.max_hb is not None and hb > self.max_hb:
            return
        if self.min_cb is not None and cb < self.min_cb:
            return
        if self.max_cb is not None and cb > self.max_cb:
            return

        if self.unique and seen_hashes is not None:
            h = self._get_quiver_hash(q)
            if h in seen_hashes:
                return
            seen_hashes.add(h)

        yield q

    def _matches_algebra(self, alg_type: str) -> bool:
        if self.algebra is None:
            return True
        algs = [self.algebra] if isinstance(self.algebra, str) else self.algebra
        for a in algs:
            if alg_type.startswith(a):
                return True
        return False

    def __iter__(self) -> Generator[Quiver, None, None]:
        seen_hashes = set() if self.unique else None

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, self.rank_algebra + 1):
            if self._matches_algebra("A"):
                yield from self._filter(self.get_an(r), seen_hashes)

        # 2. D
        for r in range(4, self.rank_algebra + 1):
            if self._matches_algebra("D"):
                yield from self._filter(self.get_dn(r), seen_hashes)

        # 3. E
        if self.rank_algebra >= 6 and self._matches_algebra("E6"):
            yield from self._filter(self.get_e6(), seen_hashes)
        if self.rank_algebra >= 7 and self._matches_algebra("E7"):
            yield from self._filter(self.get_e7(), seen_hashes)
        if self.rank_algebra >= 8 and self._matches_algebra("E8"):
            yield from self._filter(self.get_e8(), seen_hashes)

        # 4. C
        for r in range(2, self.rank_algebra + 1):
            if self._matches_algebra("C"):
                yield from self._filter(self.get_cn(r), seen_hashes)

        # 5. B
        for r in range(3, self.rank_algebra + 1):
            if self._matches_algebra("B"):
                yield from self._filter(self.get_bn(r), seen_hashes)

        # 6. F
        if self.rank_algebra >= 4 and self._matches_algebra("F4"):
            yield from self._filter(self.get_f4(), seen_hashes)

        # 7. G
        if self.rank_algebra >= 2 and self._matches_algebra("G2"):
            yield from self._filter(self.get_g2(), seen_hashes)

    @classmethod
    def get_templates(
        cls, rank_limit: int, algebra: Union[str, List[str]] = None
    ) -> Generator[Tuple[str, Quiver], None, None]:
        """
        Yields (name, quiver) for all minimal affine quivers up to limit.
        """
        temp_db = cls(rank_algebra=rank_limit, algebra=algebra, unique=True)

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, rank_limit + 1):
            if temp_db._matches_algebra("A"):
                yield f"A{r}^(1)", cls.get_an(r)

        # 2. D
        for r in range(4, rank_limit + 1):
            if temp_db._matches_algebra("D"):
                yield f"D{r}^(1)", cls.get_dn(r)

        # 3. E
        if rank_limit >= 6 and temp_db._matches_algebra("E6"):
            yield "E6^(1)", cls.get_e6()
        if rank_limit >= 7 and temp_db._matches_algebra("E7"):
            yield "E7^(1)", cls.get_e7()
        if rank_limit >= 8 and temp_db._matches_algebra("E8"):
            yield "E8^(1)", cls.get_e8()

        # 4. C
        for r in range(2, rank_limit + 1):
            if temp_db._matches_algebra("C"):
                yield f"C{r}^(1)", cls.get_cn(r)

        # 5. B
        for r in range(3, rank_limit + 1):
            if temp_db._matches_algebra("B"):
                yield f"B{r}^(1)", cls.get_bn(r)

        # 6. F
        if rank_limit >= 4 and temp_db._matches_algebra("F4"):
            yield "F4^(1)", cls.get_f4()

        # 7. G
        if rank_limit >= 2 and temp_db._matches_algebra("G2"):
            yield "G2^(1)", cls.get_g2()

    def count(self) -> int:
        return sum(1 for _ in self)

    def to_list(self) -> List[Quiver]:
        return list(self)


class DynkinDiagram:
    """
    Database of Finite Dynkin Diagrams.
    Derived from Affine Dynkin diagrams by removing the affine extension node.
    """

    @staticmethod
    def _remove_affine_node(q: Quiver, node_idx: int = 0) -> Quiver:
        """Helper to remove a node and return a new Quiver."""
        g = q.graph.copy()
        g.remove_node(node_idx)
        # Relabel nodes to be continuous 0...n-1
        mapping = {old: i for i, old in enumerate(sorted(g.nodes()))}
        new_g = nx.relabel_nodes(g, mapping)

        nodes = []
        for i in range(len(new_g)):
            nodes.append(new_g.nodes[i]["data"])

        edges = []
        for u, v, data in new_g.edges(data=True):
            edges.append((u, v, data.get("weight", 1)))

        return Quiver(nodes, edges)

    @staticmethod
    def get_an(n: int) -> Quiver:
        # Finite A_n is a line of n nodes, ranks all 1
        nodes = [QuiverNode(rank=1) for _ in range(n)]
        edges = [(i, i + 1, 1) for i in range(n - 1)]
        return Quiver(nodes, edges)

    @staticmethod
    def get_bn(n: int) -> Quiver:
        # B_n finite. Affine B_n has n+1 nodes.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_bn(n), node_idx=0
        )

    @staticmethod
    def get_cn(n: int) -> Quiver:
        # C_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_cn(n), node_idx=0
        )

    @staticmethod
    def get_dn(n: int) -> Quiver:
        # D_n finite.
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_dn(n), node_idx=0
        )

    @staticmethod
    def get_e6() -> Quiver:
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e6(), node_idx=0
        )

    @staticmethod
    def get_e7() -> Quiver:
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e7(), node_idx=0
        )

    @staticmethod
    def get_e8() -> Quiver:
        # Affine node is index 0 (rank 1)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_e8(), node_idx=0
        )

    @staticmethod
    def get_f4() -> Quiver:
        # Affine Node in F4^(1) is the first U(1) (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_f4(), node_idx=0
        )

    @staticmethod
    def get_g2() -> Quiver:
        # Affine Node in G2^(1) is the U(1) with single weight (index 0)
        return DynkinDiagram._remove_affine_node(
            AffineDynkinQuivers.get_g2(), node_idx=0
        )

    @classmethod
    def get_templates(
        cls, rank_limit: int, algebra: Union[str, List[str]] = None
    ) -> Generator[Tuple[str, Quiver], None, None]:
        """Yields (name, quiver) for finite Dynkin templates."""

        # Implementation similar to AffineDynkinQuivers.get_templates
        def matches(alg_type, search):
            if search is None:
                return True
            searches = [search] if isinstance(search, str) else search
            return any(alg_type.startswith(s) for s in searches)

        # Priority order: A, D, E, C, B, F, G
        # 1. A
        for r in range(1, rank_limit + 1):
            if matches(f"A{r}", algebra):
                yield f"A{r}", cls.get_an(r)

        # 2. D
        for r in range(4, rank_limit + 1):
            if matches(f"D{r}", algebra):
                yield f"D{r}", cls.get_dn(r)

        # 3. E
        if rank_limit >= 6 and matches("E6", algebra):
            yield "E6", cls.get_e6()
        if rank_limit >= 7 and matches("E7", algebra):
            yield "E7", cls.get_e7()
        if rank_limit >= 8 and matches("E8", algebra):
            yield "E8", cls.get_e8()

        # 4. C
        for r in range(2, rank_limit + 1):
            if matches(f"C{r}", algebra):
                yield f"C{r}", cls.get_cn(r)

        # 5. B
        for r in range(3, rank_limit + 1):
            if matches(f"B{r}", algebra):
                yield f"B{r}", cls.get_bn(r)

        # 6. F
        if rank_limit >= 4 and matches("F4", algebra):
            yield "F4", cls.get_f4()

        # 7. G
        if rank_limit >= 2 and matches("G2", algebra):
            yield "G2", cls.get_g2()
