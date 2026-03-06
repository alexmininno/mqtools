import argparse
import random
import torch
import numpy as np
from mqtools.ml.dataset import QuiverDataset
from mqtools.ml.inference import InferenceModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--samples", type=int, default=3, help="Number of random samples to test"
    )
    parser.add_argument("--model", type=str, default="ml/best_model.pt")
    args = parser.parse_args()

    # Load Dataset (Disk-based is fast to init)
    print("Loading Dataset...")
    dataset = QuiverDataset(root="databases")

    # Load Inference Model
    print("Loading Model...")
    try:
        inference = InferenceModel(
            model_path="ml/best_model.pt", hidden_dim=64, layers=3, max_nodes=35
        )  # No need for dataset_root
    except FileNotFoundError:
        print(f"Model not found at {args.model}. Please wait for training to finish.")
        return

    # Pick Random Samples
    print(f"\n--- Testing on {args.samples} random samples ---")

    indices = random.sample(range(len(dataset)), args.samples)

    for idx in indices:
        data = dataset.get(idx)

        # True Data
        # y_ranks: [35]
        # y_adj: [35*35]
        true_ranks = data.y_ranks.numpy().astype(int).tolist()
        true_adj = data.y_adj.view(35, 35).numpy()

        # Input Data (ranks)
        # data.x has [rank, is_ghost]
        # We need to extract ranks of REAL nodes + Ghosts
        # Actually dataset.get(idx) returns processed Data.
        # inference.predict takes just ranks array, and handles ghost padding itself?
        # NO, inference.predict expects INPUT ranks (without ghosts? or with?).
        # My previous inference.predict added ghosts.
        # But data.x ALREADY has ghosts and padding!
        # So we should extract the "Input Ranks" from data.x to simulate user input.
        # dataset.x has N_c + K nodes.
        # We want to pass the raw ranks of the child to predict.

        full_ranks = data.x[:, 0].numpy()
        is_ghost = data.x[:, 1].numpy()

        # Extract only real nodes
        real_ranks = full_ranks[is_ghost == 0]

        # Simulating inference from raw ranks
        # The inference.predict method adds ghosts padding.
        # So we pass real_ranks.

        # Input Adj
        # Construct dense adj from edge_index for visualization/input
        num_input_nodes = len(real_ranks)  # Should match N_c

        # But data.edge_index is for the full padded graph (including ghosts which are disconnected).
        # We need input adj for real nodes only.

        input_adj_full = np.zeros((len(full_ranks), len(full_ranks)))
        edge_index = data.edge_index
        weights = data.edge_attr.view(-1).numpy()

        for i in range(edge_index.size(1)):
            r, c = edge_index[0, i].item(), edge_index[1, i].item()
            input_adj_full[r, c] = weights[i]

        # Slice for real nodes
        input_adj = input_adj_full[:num_input_nodes, :num_input_nodes]

        print(f"\nSample {idx}:")
        print(f"  Input Ranks: {real_ranks.astype(int).tolist()}")

        # Predict
        pred_ranks, pred_adj, raw_r, raw_a = inference.predict(real_ranks, input_adj)

        print(f"  Predicted Ranks (First 10): {pred_ranks[:10]}")
        print(f"  True Ranks (First 10):      {true_ranks[:10]}")

        # Simple stats
        rank_mse = np.mean((pred_ranks - true_ranks) ** 2)
        print(f"  Rank MSE: {rank_mse:.4f}")

        # Check if match
        match = np.allclose(pred_ranks, true_ranks) and np.allclose(pred_adj, true_adj)
        print(f"  Exact Match: {'✅' if match else '❌'}")

        # Plot (Blocking if run interactively, will save to file here)
        # inference.plot_prediction(real_ranks, input_adj,
        #                           {"ranks": pred_ranks, "adj": pred_adj, "root_id": "?", "dimHB": "?"}, # wrapper dict for plot compatibility
        #                           true_ranks=true_ranks, true_adj=true_adj)

        # To make plot work, we need to adjust plot_prediction signature or partial mock
        # I updated inference.py plot_prediction to take (input_ranks, input_adj, pred_ranks, pred_adj, true_ranks, true_adj)
        # So I can call it directly.
        # inference.plot_prediction(real_ranks, input_adj, pred_ranks, pred_adj, true_ranks, true_adj)

    print("\nTo visualize these results, use the provided Jupyter Notebook snippet.")


if __name__ == "__main__":
    main()
