import torch
import json
import os
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from mqtools.ml.model import GenerativeGIN
from mqtools.ml.dataset import QuiverDataset  # to get max_nodes if needed
from mqtools.quiver import Quiver
from mqtools.node import QuiverNode


class InferenceModel:
    def __init__(
        self,
        model_path="ml/best_model.pt",
        device="auto",
        hidden_dim=128,
        layers=4,
        max_nodes=35,
        num_features=2,
    ):
        # Device
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        print(f"Using device: {self.device}")

        self.max_nodes = max_nodes
        self.num_ghost_nodes = 10  # Default from training

        # Load Model
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found at {model_path}")

        checkpoint = torch.load(model_path, map_location=self.device)

        # Handle full checkpoint vs state_dict
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        # Initialize Model
        self.model = GenerativeGIN(
            num_features=num_features,
            max_nodes=max_nodes,
            hidden_dim=hidden_dim,
            num_layers=layers,
        ).to(self.device)

        try:
            self.model.load_state_dict(state_dict)
        except RuntimeError as e:
            print(f"Warning: Model load error: {e}")
            raise

        self.model.eval()
        print("Model loaded successfully.")

    def predict(self, ranks, adj_matrix, threshold=0.5):
        """
        ranks: list of ranks (integers)
        adj_matrix: numpy array or list of lists
        """
        # Prepare Data
        # Input features: [Rank, IsGhost]
        # We need to add Ghost Nodes to input!

        input_ranks = list(ranks)
        num_input = len(input_ranks)
        K = self.num_ghost_nodes

        padded_ranks = input_ranks + [0] * K

        # Features
        # x is [rank, is_ghost]
        x = torch.zeros(len(padded_ranks), 2)
        x[:, 0] = torch.tensor(padded_ranks, dtype=torch.float)
        x[num_input:, 1] = 1.0  # Last K are ghosts

        # Edge Index
        adj_matrix = np.array(adj_matrix)
        # Sanitize: inf -> 0 (no edge)
        adj_matrix = np.nan_to_num(adj_matrix, posinf=0, neginf=0)

        rows, cols = np.nonzero(adj_matrix)
        weights = adj_matrix[rows, cols]

        edge_index = torch.tensor([rows, cols], dtype=torch.long)
        # We don't really use edge weight in GINConv unless modified, but let's pass it
        # edge_attr = torch.tensor(weights, dtype=torch.float).view(-1, 1)

        data = Data(x=x, edge_index=edge_index)

        # Add batch dim
        data.batch = torch.zeros(data.x.size(0), dtype=torch.long)
        data = data.to(self.device)

        with torch.no_grad():
            pred_ranks, pred_adj = self.model(data.x, data.edge_index, data.batch)

            # Post-process
            # Ranks: ReLU output. Round to nearest int.
            out_ranks = pred_ranks.cpu().numpy().flatten()
            out_ranks_rounded = np.round(out_ranks).astype(int)

            # Adjacency: ReLU output (weighted).
            # Thresholding for edges?
            # If we trained with MSE on weighted edges, we get weights.
            out_adj = pred_adj.cpu().numpy().reshape(self.max_nodes, self.max_nodes)

            # Zero out below threshold?
            # Or just round if we expect integers?
            out_adj_rounded = np.round(out_adj).astype(int)
            out_adj_rounded[out_adj_rounded < 0] = 0

            # Also, since it's directed, we keep as is.
            # But we might want to ensure zero diagonal if required?
            # For now, trust the model.

        return out_ranks_rounded, out_adj_rounded, out_ranks, out_adj

    def _to_quiver(self, ranks, adj_matrix):
        """Helper to convert ranks and adj to Quiver object."""

        # 1. Identify active edges (weight > 0)
        adj = np.array(adj_matrix)
        rows, cols = np.nonzero(adj)
        active_edges = []
        connected_nodes = set()

        for r, c in zip(rows, cols):
            w = adj[r, c]
            if w > 0:
                active_edges.append((r, c, int(w)))
                connected_nodes.add(r)
                connected_nodes.add(c)

        # 2. Filter Nodes
        # Keep node if:
        # (Rank > 0) AND (It is connected to something)
        # Exception: A single node graph (if trained on it) might be disconnected?
        # But for star quivers, everything is connected.
        # So we can safely drop disconnected nodes.

        nodes = []
        active_indices = []

        # Map old index -> new index
        idx_map = {}

        new_idx_counter = 0
        for i, r in enumerate(ranks):
            # Condition: Must have rank > 0 AND be in the connected set
            if r > 0 and i in connected_nodes:
                nodes.append(QuiverNode(rank=int(r)))
                idx_map[i] = new_idx_counter
                new_idx_counter += 1

        # 3. Re-map edges
        final_edges = []
        for r, c, w in active_edges:
            if r in idx_map and c in idx_map:
                final_edges.append((idx_map[r], idx_map[c], w))

        return Quiver(nodes, final_edges)

    def calculate_metrics(self, pred_ranks, pred_adj, true_ranks, true_adj):
        """
        Calculates a 'Resemblance Score' between predicted and true graphs.
        To align with visualization, we IGNORE nodes that are disconnected
        (rank > 0 but degree 0) in the PREDICTED graph.
        """

        # 1. Filter Prediction Ranks
        # If a predicted node has no edges, treat its rank as 0.
        # This matches _to_quiver behavior which drops such nodes.

        # Binary adjacency for degree calculation
        p_adj_bin = (pred_adj > 0).astype(int)
        t_adj_bin = (true_adj > 0).astype(int)

        pred_degrees = p_adj_bin.sum(axis=0) + p_adj_bin.sum(axis=1)

        # Mask out unconnected nodes in prediction
        filtered_pred_ranks = pred_ranks.copy()
        mask = pred_degrees == 0
        filtered_pred_ranks[mask] = 0

        # 2. Rank Similarity (Normalized L1)
        # Avoid division by zero
        total_true_rank = np.sum(true_ranks)
        if total_true_rank == 0:
            rank_score = 1.0 if np.sum(filtered_pred_ranks) == 0 else 0.0
        else:
            diff = np.abs(filtered_pred_ranks - true_ranks)
            error = np.sum(diff) / total_true_rank
            rank_score = max(0.0, 1.0 - error)

        # 3. Edge Similarity (IoU - Jaccard Index)
        intersection = np.sum(p_adj_bin & t_adj_bin)
        union = np.sum(p_adj_bin | t_adj_bin)

        if union == 0:
            edge_score = 1.0  # Both empty
        else:
            edge_score = intersection / union

        # Total Similarity
        # Weighted average? Equal weight?
        total_score = (rank_score + edge_score) / 2.0

        return {
            "rank_sim": rank_score * 100,
            "edge_sim": edge_score * 100,
            "total_sim": total_score * 100,
        }

    def plot_prediction(
        self,
        input_ranks,
        input_adj,
        pred_ranks,
        pred_adj,
        true_ranks=None,
        true_adj=None,
    ):
        """
        Plots the input quiver and the predicted parent theory side-by-side.
        """

        score_text = ""
        if true_ranks is not None and true_adj is not None:
            metrics = self.calculate_metrics(pred_ranks, pred_adj, true_ranks, true_adj)
            score_text = (
                f"\nResemblance: {metrics['total_sim']:.1f}% "
                f"(Ranks: {metrics['rank_sim']:.1f}%, Edges: {metrics['edge_sim']:.1f}%)"
            )

        fig, axes = plt.subplots(
            1,
            2 if true_ranks is None else 3,
            figsize=(14 if true_ranks is None else 20, 6),
        )

        # 1. Input Quiver
        q_in = self._to_quiver(input_ranks, input_adj)
        ax = axes[0]
        try:
            q_in.plot(ax=ax, label="rank")
            ax.set_title("Input Quiver")
        except Exception as e:
            ax.text(0.5, 0.5, f"Plot Error: {e}", ha="center")

        # 2. Predicted Parent
        q_pred = self._to_quiver(pred_ranks, pred_adj)
        ax = axes[1]
        try:
            q_pred.plot(ax=ax, label="rank")
            ax.set_title(f"Predicted Parent{score_text}")
        except Exception as e:
            ax.text(0.5, 0.5, f"Plot Error: {e}", ha="center")

        # 3. True Parent (if provided)
        if true_ranks is not None:
            q_true = self._to_quiver(true_ranks, true_adj)
            ax = axes[2]
            try:
                q_true.plot(ax=ax, label="rank")
                ax.set_title("True Parent")
            except Exception as e:
                ax.text(0.5, 0.5, f"Plot Error: {e}", ha="center")

        plt.tight_layout()
        plt.show()
