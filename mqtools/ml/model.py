import torch
import torch.nn.functional as F
from torch.nn import Linear, BatchNorm1d, ReLU, Sequential, MSELoss, Dropout
from torch_geometric.nn import GINConv, global_add_pool


class GenerativeGIN(torch.nn.Module):
    def __init__(self, num_features, max_nodes=35, hidden_dim=128, num_layers=4):
        super(GenerativeGIN, self).__init__()

        self.max_nodes = max_nodes
        self.output_ranks_dim = max_nodes
        self.output_adj_dim = max_nodes * max_nodes

        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        # Input feature dim is 2 (Rank, IsGhost)

        for i in range(num_layers):
            input_dim = num_features if i == 0 else hidden_dim

            mlp = Sequential(
                Linear(input_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim),
                BatchNorm1d(hidden_dim),
                ReLU(),
            )

            self.convs.append(GINConv(mlp, train_eps=True))
            self.batch_norms.append(BatchNorm1d(hidden_dim))

        # Heads
        # Latent -> Rank Vector
        self.rank_head = Sequential(
            Linear(hidden_dim, hidden_dim),
            ReLU(),
            Dropout(0.2),
            Linear(hidden_dim, self.output_ranks_dim),
            # ranks are >= 0. ReLU? Or learned?
            # Let's use ReLU to enforce non-negativity naturally
            ReLU(),
        )

        # Latent -> Adjacency Matrix (Flattened)
        self.adj_head = Sequential(
            Linear(hidden_dim, hidden_dim),
            ReLU(),
            Dropout(0.2),
            Linear(hidden_dim, self.output_adj_dim),
            # Weights are >= 0.
            ReLU(),
        )

    def forward(self, x, edge_index, batch):
        # x: [NumNodes, Features]
        # edge_index: [2, NumEdges]
        # batch: [NumNodes]

        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)

        # Global Pooling
        x = global_add_pool(x, batch)

        # Predict Ranks
        ranks = self.rank_head(x)

        # Predict Adjacency
        adj = self.adj_head(x)

        return ranks, adj


if __name__ == "__main__":
    # Test Forward Pass
    num_nodes = 10
    num_features = 2
    max_nodes = 35

    x = torch.randn(num_nodes, num_features)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    batch = torch.zeros(num_nodes, dtype=torch.long)

    model = GenerativeGIN(num_features, max_nodes=max_nodes)
    print("Model Architecture:")
    print(model)

    r, a = model(x, edge_index, batch)
    print(f"\nRanks Shape: {r.shape} (Expected 1, {max_nodes})")
    print(f"Adj Shape: {a.shape} (Expected 1, {max_nodes*max_nodes})")

    assert r.shape == (1, max_nodes)
    assert a.shape == (1, max_nodes * max_nodes)
    print("Forward pass successful.")
