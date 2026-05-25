from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from .config import RANDOM_STATE
from .utils import log


class TorchTabularMLPClassifier(BaseEstimator, ClassifierMixin):
    """Small sklearn-compatible Torch MLP for tabular binary classification."""

    def __init__(
        self,
        hidden_units: tuple[int, ...] = (256, 128),
        dropout: float = 0.25,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 512,
        epochs: int = 40,
        patience: int = 6,
        random_state: int = RANDOM_STATE,
        verbose: bool = True,
    ) -> None:
        self.hidden_units = hidden_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose

    def fit(self, X, y):
        started = time.time()
        torch = _torch()
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset, random_split

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.input_dim_ = X_arr.shape[1]
        torch.manual_seed(self.random_state)
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

        self.model_ = _build_mlp(nn, self.input_dim_, self.hidden_units, self.dropout)
        optimizer = torch.optim.AdamW(self.model_.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        positives = max(float((y_arr == 1).sum()), 1.0)
        negatives = max(float((y_arr == 0).sum()), 1.0)
        pos_weight = torch.tensor([negatives / positives], dtype=torch.float32)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        dataset = TensorDataset(torch.tensor(X_arr, dtype=torch.float32), torch.tensor(y_arr, dtype=torch.float32))
        validation_size = max(1, int(len(dataset) * 0.15))
        train_size = len(dataset) - validation_size
        generator = torch.Generator().manual_seed(self.random_state)
        train_dataset, validation_dataset = random_split(dataset, [train_size, validation_size], generator=generator)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=0)
        validation_loader = DataLoader(validation_dataset, batch_size=self.batch_size, shuffle=False)

        best_loss = np.inf
        best_state = None
        stale_epochs = 0
        self.history_ = []
        if self.verbose:
            log(f"torch_mlp: training rows={len(X_arr):,} features={self.input_dim_:,} epochs={self.epochs} batch_size={self.batch_size}")
        for epoch in range(1, self.epochs + 1):
            epoch_started = time.time()
            self.model_.train()
            train_losses = []
            for batch_X, batch_y in train_loader:
                optimizer.zero_grad()
                logits = self.model_(batch_X).squeeze(1)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))

            val_loss = self._validation_loss(torch, criterion, validation_loader)
            self.history_.append({"epoch": epoch, "train_loss": float(np.mean(train_losses)), "validation_loss": val_loss})
            if self.verbose:
                log(
                    f"torch_mlp: epoch {epoch}/{self.epochs} "
                    f"train_loss={float(np.mean(train_losses)):.5f} "
                    f"validation_loss={val_loss:.5f} "
                    f"elapsed_seconds={time.time() - epoch_started:.1f}"
                )
            if val_loss < best_loss:
                best_loss = val_loss
                best_state = {key: value.detach().cpu().clone() for key, value in self.model_.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
                if stale_epochs >= self.patience:
                    if self.verbose:
                        log(f"torch_mlp: early stopping at epoch {epoch}")
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.classes_ = np.array([0, 1])
        if self.verbose:
            log(f"torch_mlp: training complete best_validation_loss={best_loss:.5f} elapsed_seconds={time.time() - started:.1f}")
        return self

    def predict_proba(self, X):
        torch = _torch()
        X_arr = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(X_arr), self.batch_size):
                batch = torch.tensor(X_arr[start : start + self.batch_size], dtype=torch.float32)
                logits = self.model_(batch).squeeze(1)
                probabilities.append(torch.sigmoid(logits).detach().cpu().numpy())
        positive = np.concatenate(probabilities) if probabilities else np.array([], dtype=float)
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def _validation_loss(self, torch, criterion, loader) -> float:
        self.model_.eval()
        losses = []
        with torch.no_grad():
            for batch_X, batch_y in loader:
                logits = self.model_(batch_X).squeeze(1)
                losses.append(float(criterion(logits, batch_y).detach().cpu()))
        return float(np.mean(losses)) if losses else float("inf")


def _build_mlp(nn, input_dim: int, hidden_units: tuple[int, ...], dropout: float):
    layers = []
    prev = input_dim
    for units in hidden_units:
        layers.extend([nn.Linear(prev, units), nn.LayerNorm(units), nn.ReLU(), nn.Dropout(dropout)])
        prev = units
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


def _torch():
    try:
        import torch
    except ImportError as exc:
        raise ImportError("torch is required for the torch_mlp model. Install requirements_home_credit.txt.") from exc
    return torch
