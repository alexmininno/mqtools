import os
import sys
import torch
import numpy as np
import argparse
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch_geometric.loader import DataLoader
from sklearn.model_selection import train_test_split
from mqtools.ml.dataset import QuiverDataset
from mqtools.ml.model import GenerativeGIN


from tqdm import tqdm


def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    total_rank_mse = 0
    total_adj_mse = 0

    for data in tqdm(loader, desc="Training"):
        data = data.to(device)
        optimizer.zero_grad()

        pred_ranks, pred_adj = model(data.x, data.edge_index, data.batch)

        # Targets
        # y_ranks: [Batch, MaxNodes]
        # y_adj: [Batch, MaxNodes*MaxNodes]
        # Note: PyG batches data.y if it can.
        # But our custom tensor attributes (y_ranks, y_adj) might be stacked differently?
        # PyG DataLoader stacks custom attributes if they match the number of graphs?
        # Let's verify dimensions.
        # If 'data.y_ranks' is [Batch*MaxNodes], we need to reshape.
        # But standard collate stacks list of tensors.
        # If each data.y_ranks is [MaxNodes], then batch is [Batch, MaxNodes].

        # Reshape inputs just in case
        batch_size = data.num_graphs
        target_ranks = data.y_ranks.view(batch_size, -1)
        target_adj = data.y_adj.view(batch_size, -1)

        loss_r = torch.nn.functional.mse_loss(pred_ranks, target_ranks)
        loss_a = torch.nn.functional.mse_loss(pred_adj, target_adj)

        loss = loss_r + loss_a

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        total_rank_mse += loss_r.item() * batch_size
        total_adj_mse += loss_a.item() * batch_size

    return (
        total_loss / len(loader.dataset),
        total_rank_mse / len(loader.dataset),
        total_adj_mse / len(loader.dataset),
    )


@torch.no_grad()
def test(model, loader, device):
    model.eval()
    total_loss = 0
    total_rank_mse = 0
    total_adj_mse = 0

    # Custom Metrics
    correct_ranks = 0  # Exact integer match after rounding
    correct_adj = 0  # Exact structure match after rounding
    total_samples = 0

    for data in loader:
        data = data.to(device)
        pred_ranks, pred_adj = model(data.x, data.edge_index, data.batch)

        batch_size = data.num_graphs
        target_ranks = data.y_ranks.view(batch_size, -1)
        target_adj = data.y_adj.view(batch_size, -1)

        loss_r = torch.nn.functional.mse_loss(pred_ranks, target_ranks)
        loss_a = torch.nn.functional.mse_loss(pred_adj, target_adj)
        loss = loss_r + loss_a

        total_loss += loss.item() * batch_size
        total_rank_mse += loss_r.item() * batch_size
        total_adj_mse += loss_a.item() * batch_size

        # Verify rounded accuracy
        rounded_ranks = torch.round(pred_ranks)
        rounded_adj = torch.round(pred_adj)

        # Check if ALL ranks in a graph are correct
        rank_match = torch.all(
            torch.isclose(rounded_ranks, target_ranks, atol=0.1), dim=1
        )
        adj_match = torch.all(torch.isclose(rounded_adj, target_adj, atol=0.1), dim=1)

        correct_ranks += rank_match.sum().item()
        correct_adj += adj_match.sum().item()
        total_samples += batch_size

    return (
        total_loss / total_samples,
        total_rank_mse / total_samples,
        total_adj_mse / total_samples,
        correct_ranks / total_samples,
        correct_adj / total_samples,
    )


def plot_metrics(log_file, output_file="ml/training_plots.png"):
    if not os.path.exists(log_file):
        return

    df = pd.read_csv(log_file)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Loss Plot
    ax1.plot(df["epoch"], df["train_loss"], label="Train Loss")
    ax1.plot(df["epoch"], df["val_loss"], label="Val Loss")
    ax1.plot(df["epoch"], df["val_rank_mse"], label="Val Rank MSE", linestyle="--")
    ax1.plot(df["epoch"], df["val_adj_mse"], label="Val Adj MSE", linestyle="--")
    ax1.set_title("Loss History (MSE)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)
    ax1.set_yscale("log")

    # Accuracy Plot (Exact Match)
    ax2.plot(df["epoch"], df["val_rank_acc"], label="Exact Rank Match %")
    ax2.plot(df["epoch"], df["val_adj_acc"], label="Exact Adj Match %")
    ax2.set_title("Exact Structure Reconstruction Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (0-1)")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig(output_file)
    # print(f"Plots saved to {output_file}")
    plt.close("all")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"]
    )
    args = parser.parse_args()

    # Seeds
    torch.manual_seed(args.seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Device
    if args.device == "auto":
        if torch.backends.mps.is_available():
            device = torch.device("mps")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"Using device: {device}")

    # Data
    if not os.path.exists("databases"):
        print("Error: 'databases' directory not found.")
        return

    dataset = QuiverDataset(root="databases")
    # For Generative Model, features=2 (Rank, IsGhost)
    # Output size depends on max nodes.
    # We should get max_nodes from dataset?
    # Dataset doesn't expose it directly, but we know it's N_child + K.
    # Let's peek at one sample.
    sample = dataset[0]
    input_features = sample.x.shape[1]
    # infer max_nodes from y_ranks
    max_nodes = sample.y_ranks.shape[0]

    print(f"Dataset Size: {len(dataset)}")
    print(f"Input Features: {input_features}")
    print(f"Output Max Nodes: {max_nodes}")

    # Splits
    if hasattr(dataset, "train_mask"):
        train_mask = dataset.train_mask
        val_mask = dataset.val_mask
        train_idx = torch.nonzero(train_mask).squeeze().numpy()
        test_idx = torch.nonzero(val_mask).squeeze().numpy()
    else:
        # Fallback
        indices = np.arange(len(dataset))
        train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=42)

    use_pin_memory = device.type != "cpu"

    train_loader = DataLoader(
        dataset[train_idx],
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=use_pin_memory,
    )
    test_loader = DataLoader(
        dataset[test_idx],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        persistent_workers=(args.num_workers > 0),
        pin_memory=use_pin_memory,
    )

    # Model
    model = GenerativeGIN(
        num_features=input_features,
        max_nodes=max_nodes,
        hidden_dim=args.hidden_dim,
        num_layers=args.layers,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    start_epoch = 1
    best_loss = float("inf")

    checkpoint_path = "ml/checkpoint.pt"
    log_file = "ml/training_log.csv"

    if args.resume and os.path.exists(checkpoint_path):
        print(f"Resuming from {checkpoint_path}...")
        try:
            checkpoint = torch.load(checkpoint_path)
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            best_loss = checkpoint.get("best_loss", float("inf"))
        except Exception as e:
            print(f"Failed to resume: {e}")

    elif not args.resume:
        with open(log_file, "w") as f:
            f.write(
                "epoch,train_loss,train_rank_mse,train_adj_mse,val_loss,val_rank_mse,val_adj_mse,val_rank_acc,val_adj_acc\n"
            )

    print("\n--- Starting Training (Generative Regression) ---")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            t_loss, t_r_mse, t_a_mse = train(model, train_loader, optimizer, device)
            v_loss, v_r_mse, v_a_mse, v_r_acc, v_a_acc = test(
                model, test_loader, device
            )

            # Log
            with open(log_file, "a") as f:
                f.write(
                    f"{epoch},{t_loss:.6f},{t_r_mse:.6f},{t_a_mse:.6f},{v_loss:.6f},{v_r_mse:.6f},{v_a_mse:.6f},{v_r_acc:.6f},{v_a_acc:.6f}\n"
                )

            # Save Best
            if v_loss < best_loss:  # Minimize MSE
                best_loss = v_loss
                torch.save(model.state_dict(), "ml/best_model.pt")

            # Checkpoint
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_loss": best_loss,
                },
                checkpoint_path,
            )

            if epoch % 5 == 0 or epoch == 1:
                print(
                    f"Epoch {epoch:03d} | Train Loss: {t_loss:.4f} | Val Loss: {v_loss:.4f} | Rank Acc: {v_r_acc:.4f} | Adj Acc: {v_a_acc:.4f}"
                )

            plot_metrics(log_file)

    except KeyboardInterrupt:
        print("\nInterrupted.")

    print(f"Best Val Loss: {best_loss:.6f}")
    plot_metrics(log_file)


if __name__ == "__main__":
    main()
