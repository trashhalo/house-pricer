#!/usr/bin/env python3
"""
Confidence filtering with Mixture Density Networks.

Act 1: Train a standard model — one number per prediction, uniform RMSE.
Act 2: Train an MDN — each prediction comes with a confidence (sigma).
Act 3: Filter by confidence — discard low-confidence predictions.
       The remaining predictions are dramatically more accurate.

Your model already knows when it's wrong. You just need to listen.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
N_GAUSSIANS = 3


# --- Standard Model (point estimate) ---

class PointModel(nn.Module):
    def __init__(self, n_features=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# --- Mixture Density Network ---

class MDN(nn.Module):
    """Predicts a mixture of Gaussians: weights, means, and stds."""

    def __init__(self, n_features=8, n_gaussians=3):
        super().__init__()
        self.n_gaussians = n_gaussians

        self.encoder = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
        )
        # Output: n_gaussians * 3 (weight, mean, log_std per component)
        self.head = nn.Linear(32, n_gaussians * 3)

    def forward(self, x):
        h = self.encoder(x)
        params = self.head(h)  # (B, n_gaussians * 3)

        weights, means, log_stds = params.chunk(3, dim=-1)

        weights = torch.softmax(weights, dim=-1)        # sum to 1
        stds = torch.exp(log_stds.clamp(-5, 2))         # positive, bounded

        return weights, means, stds

    def predict(self, x):
        """Return mean prediction and uncertainty (weighted std)."""
        weights, means, stds = self.forward(x)

        # Weighted mean
        pred = (weights * means).sum(dim=-1)

        # Total uncertainty: aleatoric + epistemic across components
        # Var = E[sigma^2] + E[mu^2] - E[mu]^2
        var = (weights * (stds ** 2 + means ** 2)).sum(dim=-1) - pred ** 2
        sigma = torch.sqrt(var.clamp(min=1e-6))

        return pred, sigma


def mdn_loss(weights, means, stds, target):
    """Negative log-likelihood of mixture of Gaussians."""
    target = target.unsqueeze(-1)  # (B, 1)

    # Log probability of each component
    log_probs = -0.5 * ((target - means) / stds) ** 2 - torch.log(stds) - 0.5 * np.log(2 * np.pi)

    # Log-sum-exp over components (weighted)
    log_weighted = torch.log(weights + 1e-8) + log_probs
    log_likelihood = torch.logsumexp(log_weighted, dim=-1)

    return -log_likelihood.mean()


# --- Training ---

def train_point_model(X_train, y_train):
    """Act 1: Train standard point estimate model."""
    print("=" * 60)
    print("ACT 1: Standard model (one number per prediction)")
    print("=" * 60)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    model = PointModel(n_features=X_train.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    model.train()
    for epoch in range(200):
        total = 0
        for xb, yb in loader:
            loss = loss_fn(model(xb), yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d}/200  loss={total/len(loader):.4f}")

    return model


def train_mdn(X_train, y_train):
    """Act 2: Train MDN — each prediction comes with confidence."""
    print("\n" + "=" * 60)
    print("ACT 2: Mixture Density Network (prediction + confidence)")
    print("=" * 60)

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)
    dataset = TensorDataset(X_t, y_t)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    model = MDN(n_features=X_train.shape[1], n_gaussians=N_GAUSSIANS)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"MDN parameters: {param_count:,} ({N_GAUSSIANS} Gaussian components)")

    model.train()
    for epoch in range(300):
        total = 0
        for xb, yb in loader:
            weights, means, stds = model(xb)
            loss = mdn_loss(weights, means, stds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1:3d}/300  nll={total/len(loader):.4f}")

    return model


# --- Act 3: Confidence Filtering ---

def confidence_filter_analysis(point_model, mdn_model, X_eval, y_eval):
    """Show that filtering by confidence dramatically improves accuracy."""
    print("\n" + "=" * 60)
    print("ACT 3: Confidence filtering")
    print("  Your model knows when it's wrong. Stop trusting it blindly.")
    print("=" * 60)

    X_t = torch.tensor(X_eval, dtype=torch.float32)

    # Point model — no confidence, just predictions
    point_model.eval()
    with torch.no_grad():
        point_pred = point_model(X_t).numpy()
    point_rmse = np.sqrt(np.mean((y_eval - point_pred) ** 2))

    # MDN — predictions + confidence
    mdn_model.eval()
    with torch.no_grad():
        mdn_pred, mdn_sigma = mdn_model.predict(X_t)
    mdn_pred = mdn_pred.numpy()
    mdn_sigma = mdn_sigma.numpy()

    mdn_rmse_all = np.sqrt(np.mean((y_eval - mdn_pred) ** 2))

    # Filter by confidence at different thresholds
    print(f"\n{'Keep %':>7} {'N':>6} {'MDN RMSE':>10} {'Point RMSE':>12} {'Improvement':>12}")
    print("-" * 52)

    percentiles = [100, 90, 80, 70, 60, 50]
    results = []

    for keep_pct in percentiles:
        if keep_pct == 100:
            mask = np.ones(len(y_eval), dtype=bool)
        else:
            threshold = np.percentile(mdn_sigma, keep_pct)
            mask = mdn_sigma <= threshold

        n = mask.sum()
        rmse_mdn = np.sqrt(np.mean((y_eval[mask] - mdn_pred[mask]) ** 2))
        rmse_point = np.sqrt(np.mean((y_eval[mask] - point_pred[mask]) ** 2))
        improvement = (1 - rmse_mdn / rmse_point) * 100

        results.append((keep_pct, n, rmse_mdn, rmse_point, improvement))
        print(f"{keep_pct:>6}% {n:>6} {rmse_mdn:>10.4f} {rmse_point:>12.4f} {improvement:>+11.1f}%")

    # Show the money shot
    best = results[-1]  # 50% filter
    all_rmse = results[0][2]  # 100%
    print(f"\n  Key insight:")
    print(f"  All predictions:     RMSE = {all_rmse:.4f}")
    print(f"  Top 50% confidence:  RMSE = {best[2]:.4f}")
    print(f"  That's {(1 - best[2]/all_rmse)*100:.0f}% better by just throwing away predictions the model isn't sure about.")

    # Show high vs low confidence examples
    print(f"\n  HIGH confidence predictions (model is sure):")
    print(f"  {'Actual':>8} {'Predicted':>10} {'Sigma':>8} {'Error':>8}")
    print(f"  " + "-" * 38)
    low_sigma_idx = np.argsort(mdn_sigma)[:5]
    for i in low_sigma_idx:
        err = abs(y_eval[i] - mdn_pred[i])
        print(f"  {y_eval[i]:>8.2f} {mdn_pred[i]:>10.2f} {mdn_sigma[i]:>8.3f} {err:>8.3f}")

    print(f"\n  LOW confidence predictions (model is guessing):")
    print(f"  {'Actual':>8} {'Predicted':>10} {'Sigma':>8} {'Error':>8}")
    print(f"  " + "-" * 38)
    high_sigma_idx = np.argsort(mdn_sigma)[-5:]
    for i in high_sigma_idx:
        err = abs(y_eval[i] - mdn_pred[i])
        print(f"  {y_eval[i]:>8.2f} {mdn_pred[i]:>10.2f} {mdn_sigma[i]:>8.3f} {err:>8.3f}")

    return results


def main():
    print("Loading data...")
    train_df = pd.read_csv("training_data.csv")
    eval_df = pd.read_csv("eval.csv")
    print(f"Train: {len(train_df)}, Eval: {len(eval_df)}\n")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[FEATURES].values)
    X_eval = scaler.transform(eval_df[FEATURES].values)
    y_train = train_df[TARGET].values.astype(np.float32)
    y_eval = eval_df[TARGET].values.astype(np.float32)

    # Act 1: Point model
    point_model = train_point_model(X_train, y_train)

    # Act 2: MDN
    mdn_model = train_mdn(X_train, y_train)

    # Act 3: Confidence filtering
    results = confidence_filter_analysis(point_model, mdn_model, X_eval, y_eval)

    # Save
    os.makedirs("house-model", exist_ok=True)
    torch.save({
        "point_state": point_model.state_dict(),
        "mdn_state": mdn_model.state_dict(),
        "scaler_mean": scaler.mean_,
        "scaler_scale": scaler.scale_,
    }, "house-model/models.pt")

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"\n  Your model already knows when it's wrong.")
    print(f"  MDN gives every prediction a confidence score (sigma).")
    print(f"  Filter out low-confidence predictions and accuracy jumps.")
    print(f"\n  You don't need a better model. You need to stop trusting")
    print(f"  your model when it tells you not to.")
    print("=" * 60)


if __name__ == "__main__":
    main()
