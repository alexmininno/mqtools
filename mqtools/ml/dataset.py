import os
import json
import glob
import torch
import networkx as nx
import numpy as np
from torch_geometric.data import Dataset, Data
from tqdm import tqdm
from scipy.optimize import linear_sum_assignment


class QuiverDataset(Dataset):
    def __init__(
        self,
        root,
        transform=None,
        pre_transform=None,
        force_reload=False,
        chunk_size=1000,
        max_cache_size=50,
        num_ghost_nodes=10,
    ):
        self.force_reload = force_reload
        self.chunk_size = chunk_size
        self.max_cache_size = max_cache_size
        self.num_ghost_nodes = num_ghost_nodes

        if self.force_reload:
            import shutil

            processed_path = os.path.join(root, "processed")
            if os.path.exists(processed_path):
                shutil.rmtree(processed_path)

        super().__init__(root, transform, pre_transform)

        self.split_data = None
        self.metadata = None
        self.chunk_cache = {}
        self.chunk_access_order = []

        if os.path.exists(self.processed_paths[0]) and os.path.exists(
            self.processed_paths[1]
        ):
            self.split_data = torch.load(self.processed_paths[0], weights_only=False)
            self.metadata = torch.load(self.processed_paths[1], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return ["split.pt", "meta.pt"]

    def _load_chunk(self, chunk_idx):
        if chunk_idx in self.chunk_cache:
            self.chunk_access_order.remove(chunk_idx)
            self.chunk_access_order.append(chunk_idx)
            return self.chunk_cache[chunk_idx]

        chunk_path = os.path.join(self.processed_dir, f"chunk_{chunk_idx}.pt")
        if not os.path.exists(chunk_path):
            raise FileNotFoundError(f"Chunk file not found: {chunk_path}")

        data_list = torch.load(chunk_path, weights_only=False)

        if len(self.chunk_cache) >= self.max_cache_size:
            lru_idx = self.chunk_access_order.pop(0)
            del self.chunk_cache[lru_idx]

        self.chunk_cache[chunk_idx] = data_list
        self.chunk_access_order.append(chunk_idx)
        return data_list

    def process(self):
        if not self.force_reload and os.path.exists(self.processed_paths[0]):
            print("Processed file exists. Skipping processing.")
            return

        print("Processing JSON databases for Ghost Node Strategy...")

        # 1. Load Graphs
        full_graph = nx.DiGraph()
        search_path = os.path.join(self.raw_dir, "dataquiver_hb*.json")
        files = sorted(glob.glob(search_path))
        if not files:
            search_path = os.path.join(self.root, "dataquiver_hb*.json")
            files = sorted(glob.glob(search_path))

        if not files:
            raise FileNotFoundError("No raw data files found.")

        print(f"Found {len(files)} database files.")

        node_attributes = {}
        for fpath in tqdm(files, desc="Loading Graphs"):
            with open(fpath, "r") as f:
                data = json.load(f)
                g_part = nx.node_link_graph(data)
                full_graph = nx.compose(full_graph, g_part)
                for n, attrs in g_part.nodes(data=True):
                    if n not in node_attributes:
                        # Calculate degree for the current node in g_part
                        val_degree = g_part.degree(n)
                        node_attributes[n] = {
                            "rank": attrs.get("rank", 0),
                            "excess": attrs.get("excess", 0),
                            "degree": val_degree,
                        }

        # 2. Identify Principal Parent for each Class
        print("Grouping Classes and Finding Principal Parents...")
        undirected_g = full_graph.to_undirected()
        components = list(nx.connected_components(undirected_g))

        # Mappings
        child_to_parent = {}  # Map child_id -> parent_id (Principal)

        for comp in tqdm(components, desc="Processing Classes"):
            comp_list = list(comp)
            # Find node with max total rank in this component
            best_node = None
            max_rank_sum = -1

            for n in comp_list:
                ranks = node_attributes[n]["ranks"]
                if ranks is None:
                    continue
                s = sum(ranks)
                if s > max_rank_sum:
                    max_rank_sum = s
                    best_node = n
                elif s == max_rank_sum:
                    # Tie-break: max number of nodes
                    if len(ranks) > len(node_attributes[best_node]["ranks"]):
                        best_node = n

            if best_node is None:
                continue

            # Assign this Principal Parent to all nodes in component
            for n in comp_list:
                child_to_parent[n] = best_node

        # 3. Stratified Split (80/20)
        # We split by Component (Class) to test generalization to new classes?
        # NO. We want to test generalization to new structures within known physics.
        # But wait, purely random split is fine for regression if we assume physics is local.
        # Let's stick to Stratified Split by Class for robustness.

        class_map = {}
        for idx, comp in enumerate(components):
            for n in comp:
                class_map[n] = idx

        train_nodes = set()
        val_nodes = set()
        rng = np.random.RandomState(42)

        for idx, comp in enumerate(components):
            comp_list = list(comp)
            rng.shuffle(comp_list)
            n_train = int(len(comp_list) * 0.8)
            if n_train == 0 and len(comp_list) > 0:
                n_train = 1

            train_nodes.update(comp_list[:n_train])
            val_nodes.update(comp_list[n_train:])

        # 4. Processing Loop
        data_list = []
        chunk_idx = 0
        total_graphs = 0

        all_train_mask = []
        all_val_mask = []

        os.makedirs(self.processed_dir, exist_ok=True)
        for f in glob.glob(os.path.join(self.processed_dir, "chunk_*.pt")):
            os.remove(f)

        for child_id, parent_id in tqdm(
            child_to_parent.items(), desc="Generating Data"
        ):
            child_attrs = node_attributes[child_id]
            parent_attrs = node_attributes[parent_id]

            if not child_attrs["ranks"] or not parent_attrs["ranks"]:
                continue

            # Canonicalize and Align
            c_adj, c_ranks, c_perm = self._canonicalize(
                child_attrs["adj"], child_attrs["ranks"]
            )
            p_adj, p_ranks, p_perm = self._canonicalize(
                parent_attrs["adj"], parent_attrs["ranks"]
            )

            # Align Parent to Child (Topological Match)
            # Use fixed MAX_NODES for targets to support regression model
            MAX_NODES = 35

            # Debug check removed

            aligned_p_adj, aligned_p_ranks = self._align_parent_to_child(
                c_adj, c_ranks, p_adj, p_ranks
            )

            # Input: Child Ranks + Ghosts = [r1...rN, 0...0]
            # Input size is Variable (N_c + K)

            N_c = len(c_ranks)
            K = self.num_ghost_nodes

            x_seq = c_ranks + [0] * K
            x_in = torch.tensor(x_seq, dtype=torch.float).view(-1, 1)

            # Input Edges
            c_adj_np = np.array(c_adj)
            rows, cols = np.nonzero(c_adj_np)
            weights = c_adj_np[rows, cols]

            edge_index = torch.tensor([rows, cols], dtype=torch.long)
            edge_attr = torch.tensor(weights, dtype=torch.float).view(-1, 1)

            # Target: Fixed Size MAX_NODES
            # We map Aligned Parent (size N_p) into the first N_p slots of MAX_NODES.
            # Ideally, Aligned Parent nodes correspond to Canonical Child nodes.
            # Since both are canonicalized, index 0 is center, etc.

            N_p = len(aligned_p_ranks)

            y_ranks = np.zeros(MAX_NODES, dtype=np.float32)
            y_adj = np.zeros((MAX_NODES, MAX_NODES), dtype=np.float32)

            # Fill aligned parent data
            # Truncate if parent > MAX_NODES (unlikely with 35)
            limit = min(N_p, MAX_NODES)
            y_ranks[:limit] = aligned_p_ranks[:limit]

            # Pad parent adj to match MAX_NODES
            p_adj_np = np.array(aligned_p_adj)
            h, w = p_adj_np.shape
            h_lim, w_lim = min(h, MAX_NODES), min(w, MAX_NODES)
            y_adj[:h_lim, :w_lim] = p_adj_np[:h_lim, :w_lim]

            # Features: [Rank, IsGhost]
            # Ghost feat for input nodes
            ghost_feat = torch.zeros(len(x_seq), 1)
            ghost_feat[N_c:] = 1.0  # Last K are ghosts

            x = torch.cat([x_in, ghost_feat], dim=1)

            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                y_ranks=torch.tensor(y_ranks, dtype=torch.float),
                y_adj=torch.tensor(y_adj.flatten(), dtype=torch.float),
                num_real_nodes=N_c,
            )
            data.quiver_hash = child_id

            data_list.append(data)
            all_train_mask.append(child_id in train_nodes)
            all_val_mask.append(child_id in val_nodes)

            total_graphs += 1
            if len(data_list) >= self.chunk_size:
                torch.save(
                    data_list, os.path.join(self.processed_dir, f"chunk_{chunk_idx}.pt")
                )
                data_list = []
                chunk_idx += 1

        if data_list:
            torch.save(
                data_list, os.path.join(self.processed_dir, f"chunk_{chunk_idx}.pt")
            )
            chunk_idx += 1

        # Metadata
        torch.save(
            {
                "train_mask": torch.tensor(all_train_mask),
                "val_mask": torch.tensor(all_val_mask),
            },
            self.processed_paths[0],
        )

        torch.save(
            {
                "total_graphs": total_graphs,
                "num_chunks": chunk_idx,
                "chunk_size": self.chunk_size,
            },
            self.processed_paths[1],
        )

        print(f"Refactor Complete. Saved {total_graphs} graphs.")

    def _canonicalize(self, adj, ranks):
        """Re-orders nodes: Center FIRST, then Legs sorted by (Length, MaxRank)."""
        # Sanitize Adjacency: 'inf' from legacy code means NO EDGE -> 0
        adj = np.nan_to_num(np.array(adj), posinf=0, neginf=0)

        G = nx.from_numpy_array(adj)
        degree = dict(G.degree)

        # Find Center (max degree)
        center = max(degree, key=degree.get)

        # Identify Legs
        G_legs = G.copy()
        G_legs.remove_node(center)
        legs = list(nx.connected_components(G_legs))

        # Sort Legs
        # Criteria: 1. Length, 2. Sum of Ranks (using original idx)
        leg_info = []
        for leg in legs:
            leg_nodes = list(leg)
            # Find node connected to center
            root = None
            for n in leg_nodes:
                if any(nbr == center for nbr in G.neighbors(n)):
                    root = n
                    break

            # Sort node in leg from root outwards (BFS)
            # Assuming leg is line
            sorted_leg = []
            if root is not None:
                q = [root]
                visited = {root}
                while q:
                    curr = q.pop(0)
                    sorted_leg.append(curr)
                    for nbr in G.neighbors(curr):
                        if nbr in leg_nodes and nbr not in visited:
                            visited.add(nbr)
                            q.append(nbr)
            else:
                sorted_leg = leg_nodes  # fallback

            rank_sum = sum(ranks[n] for n in sorted_leg)
            leg_info.append(
                {"nodes": sorted_leg, "len": len(sorted_leg), "rank_sum": rank_sum}
            )

        # Sort: Descending Length, then Descending Rank Sum
        leg_info.sort(key=lambda x: (x["len"], x["rank_sum"]), reverse=True)

        # Build Permutation
        perm = [center]
        for info in leg_info:
            perm.extend(info["nodes"])

        # Apply Permutation
        N = len(ranks)
        if len(perm) < N:  # Isolated nodes?
            remaining = set(range(N)) - set(perm)
            perm.extend(list(remaining))

        new_ranks = [ranks[i] for i in perm]
        old_adj = np.array(adj)
        new_adj = old_adj[np.ix_(perm, perm)]

        return new_adj.tolist(), new_ranks, perm

    def _align_parent_to_child(self, c_adj, c_ranks, p_adj, p_ranks):
        """
        Both are canonical (Center first, sorted legs).
        We simply assume strict topological correspondence because
        Canonicalization sorts legs deterministically.
        Leg 1 of Child -> Leg 1 of Parent.
        The only mismatch is length.

        Since we aligned Center->Index 0, we are good.
        The canonical sort (Desc Length) puts longest legs first.
        If Child Leg 1 (Len 5) maps to Parent Leg 1 (Len 6), indices align perfectly
        until index 5. The 6th node of Parent (index X) will map to...
        Wait, we flattened the permutation.

        Canonical Order: [Center, L1_1, L1_2..., L2_1...]

        If Child has 3 legs, Parent has 3 legs.
        Structure:
        P: [C, P_L1(6), P_L2(4), P_L3(2)]
        C: [C, C_L1(5), C_L2(4), C_L3(1)]

        Flattened P: [0, 1..6, 7..10, 11..12]
        Flattened C: [0, 1..5, 6..9,  10]

        If we just map index-to-index:
        Idx 0 -> 0 (Center). OK.
        Idx 1..5 -> 1..5 (L1). OK.
        Idx 6 (C_L2_1) -> Idx 6 (P_L1_6). MISMATCH!

        We need to insert gaps in Child to match Parent's structure.
        OR re-order Parent to match Child's existing structure + gaps?

        Target construction:
        We want the NN to predict Parent.
        The NN input is Child + Ghosts.
        Input Nodes: [Center, C_L1, C_L2, C_L3, Ghost...]

        We want Target Nodes to be: [P_Center, P_L1, P_L2, P_L3]
        But we need to tell the NN *which* input node corresponds to *which* target node.
        Center -> P_Center.
        C_L1 -> P_L1 (first part).
        Ghosts -> Rest of P_L1? Or P_L4?

        Strategy:
        Construct "Ideal Input-Like Parent Vector".
        Iterate through legs.
        Map C_Leg_i to P_Leg_i.
        If P_Leg longer: Consume Ghosts.
        If P_Leg shorter: (Shouldn't happen for valid parent).

        This constructs a flexible mapping.
        """

        # Re-parse canonical structures to get leg boundaries
        # (We could have returned structure from _canonicalize but let's re-infer quickly)
        # Actually _canonicalize flattened it.
        # Let's improve detailed alignment later if needed.
        # For now, Simple Index Alignment after sorting legs BY ANGLE (similarity)
        # might be cleaner.
        # But Cost-Based Matching (Hungarian) on leg features is safest.

        # Let's trust the "Sort by Length" heuristic for now.
        # But we must handle the ID offsets.

        # Reconstruct structured legs from flat canonical lists
        # Center is 0.
        # BFS from 0 to find legs in P and C.

        def get_legs(adj):
            G = nx.from_numpy_array(np.array(adj))
            center = 0
            if G.degree[0] == 0:
                return []
            G.remove_node(0)
            comps = list(nx.connected_components(G))
            # Sort components by their first node index (to respect canonical order)
            comps.sort(key=lambda x: min(x))

            legs = []
            for comp in comps:
                # Order nodes
                l = sorted(list(comp))
                legs.append(l)
            return legs

        c_legs = get_legs(c_adj)
        p_legs = get_legs(p_adj)

        # Match legs C_i to P_j
        # Since both are sorted by length in Canonicalize,
        # C_legs[0] (max len) should map to P_legs[0] (max len).

        mapping = {0: 0}  # Center -> Center
        used_p_nodes = {0}

        # If mismatch in number of legs?
        # Map min(len(c), len(p)) legs.
        # Assume sorted matching is correct.

        n_legs = min(len(c_legs), len(p_legs))

        for i in range(n_legs):
            c_leg = c_legs[i]  # [idx1, idx2...]
            p_leg = p_legs[i]

            # Map node k of C-leg to node k of P-leg
            overlap = min(len(c_leg), len(p_leg))
            for k in range(overlap):
                mapping[c_leg[k]] = p_leg[k]
                used_p_nodes.add(p_leg[k])

            # If P leg is longer, the rest are "new nodes" (will come from ghosts)
            # If C leg is longer?? Parent shrank?
            # If C leg longer, extra C nodes map to NOTHING (removed).

        # Construct final aligned vectors
        # New Target Vector T of size N_c + Ghosts.
        # T[i] = P_Rank[mapping[i]] if i in mapping
        # For i > N_c (Ghosts), greedy fill from remaining P nodes.

        remaining_p = [n for n in range(len(p_ranks)) if n not in used_p_nodes]

        # Assume N_c + Ghosts >= N_p usually.
        # We need to map Ghosts -> Remaining P.

        # Create final P permutation
        final_p_indices = []  # Indices of P nodes that correspond to C nodes 0..Total

        # 1. Real Child Nodes
        N_c = len(c_ranks)
        for i in range(N_c):
            if i in mapping:
                final_p_indices.append(mapping[i])
            else:
                final_p_indices.append(None)  # Maps to nothing (deleted)

        # 2. Ghost Nodes
        # Map to remaining P nodes in order
        ghost_start = len(final_p_indices)
        for p_idx in remaining_p:
            final_p_indices.append(p_idx)

        # Construct Aligned Arrays
        # Size = len(final_p_indices)

        aligned_ranks = []
        old_to_new_p = {}  # Map P_old_idx -> P_new_idx (in the Aligned Vector)

        for new_idx, p_idx in enumerate(final_p_indices):
            if p_idx is not None:
                aligned_ranks.append(p_ranks[p_idx])
                old_to_new_p[p_idx] = new_idx
            else:
                aligned_ranks.append(0)  # Deleted node has rank 0 target

        # Rebuild Adj
        # Use old_to_new_p to map edges
        K_aligned = len(aligned_ranks)
        aligned_adj = np.zeros((K_aligned, K_aligned))

        p_adj_np = np.array(p_adj)
        rows, cols = np.nonzero(p_adj_np)
        for r, c in zip(rows, cols):
            if r in old_to_new_p and c in old_to_new_p:
                new_r, new_c = old_to_new_p[r], old_to_new_p[c]
                aligned_adj[new_r, new_c] = p_adj_np[r, c]

        return aligned_adj, aligned_ranks

    def len(self):
        if self.metadata is None:
            if os.path.exists(self.processed_paths[1]):
                self.metadata = torch.load(self.processed_paths[1], weights_only=False)
            else:
                return 0
        return self.metadata["total_graphs"]

    def get(self, idx):
        chunk_idx = idx // self.chunk_size
        offset = idx % self.chunk_size
        chunk_data = self._load_chunk(chunk_idx)
        return chunk_data[offset]

    @property
    def train_mask(self):
        if self.split_data is None:
            self.split_data = torch.load(self.processed_paths[0], weights_only=False)
        return self.split_data["train_mask"]

    @property
    def val_mask(self):
        if self.split_data is None:
            self.split_data = torch.load(self.processed_paths[0], weights_only=False)
        return self.split_data["val_mask"]


if __name__ == "__main__":
    if not os.path.exists("databases"):
        print("Error: 'databases' directory not found.")
    else:
        dataset = QuiverDataset(root="databases", force_reload=True)
        print(f"Dataset Length: {len(dataset)}")
        if len(dataset) > 0:
            d = dataset[0]
            print(f"Sample Data: {d}")
            print(f"Input nodes: {d.num_real_nodes} + K ghosts")
            print(f"Target Rank shape: {d.y_ranks.shape}")
