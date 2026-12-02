"""
torch_model.py — PyTorch tabular MLP (challenger model).

Architecture
------------
* Continuous features pass through a batch-norm layer then into the MLP.
* Each categorical feature gets its own embedding (dim = min(50, n_cats//2 + 1)).
* All representations are concatenated and passed through two hidden layers
  (512 → 256) with batch norm, dropout 0.3, and ReLU activations.
* Output is a single sigmoid-activated unit giving P(fraud).

This mirrors what a real DS team at Ravelin-style companies would build as a
neural-network challenger to a gradient boosting champion.
"""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, average_precision_score

DEVICE = torch.device("cpu")  # sandbox has no GPU

CAT_COLS = [
    "merchantCategoryCode",
    "posEntryMode",
    "posConditionCode",
    "transactionType",
    "acqCountry",
    "merchantCountryCode",
]

CONT_COLS_EXCLUDE = set(CAT_COLS)


def _split_cont_cat(X: pd.DataFrame) -> Tuple[np.ndarray, List[np.ndarray]]:
    cont_cols = [c for c in X.columns if c not in CONT_COLS_EXCLUDE]
    cont = X[cont_cols].values.astype(np.float32)
    cats = [X[c].values.astype(np.int64) for c in CAT_COLS if c in X.columns]
    return cont, cats


class FraudMLP(nn.Module):
    def __init__(self, n_cont: int, cat_dims: List[Tuple[int, int]]):
        """
        Parameters
        ----------
        n_cont     : number of continuous features
        cat_dims   : list of (num_categories, embed_dim) for each categorical
        """
        super().__init__()
        self.cont_bn = nn.BatchNorm1d(n_cont)

        self.embeddings = nn.ModuleList([
            nn.Embedding(n_cats + 1, emb_dim, padding_idx=n_cats)
            for n_cats, emb_dim in cat_dims
        ])
        total_emb = sum(d for _, d in cat_dims)

        in_dim = n_cont + total_emb
        self.layers = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, cont: torch.Tensor, cats: List[torch.Tensor]) -> torch.Tensor:
        x = self.cont_bn(cont)
        embs = [emb(c) for emb, c in zip(self.embeddings, cats)]
        if embs:
            x = torch.cat([x] + embs, dim=1)
        return torch.sigmoid(self.layers(x)).squeeze(1)


def build_model(X: pd.DataFrame, cat_mappings: dict) -> FraudMLP:
    cont_cols = [c for c in X.columns if c not in set(CAT_COLS)]
    n_cont    = len(cont_cols)
    cat_dims  = []
    for col in CAT_COLS:
        if col in cat_mappings:
            n_cats  = len(cat_mappings[col])
            emb_dim = min(50, n_cats // 2 + 1)
            cat_dims.append((n_cats, emb_dim))
    return FraudMLP(n_cont, cat_dims).to(DEVICE)


def _make_loader(X: pd.DataFrame, y: pd.Series, batch_size: int, shuffle: bool) -> DataLoader:
    cont, cats = _split_cont_cat(X)
    cont_t = torch.tensor(cont)
    cats_t = [torch.tensor(c) for c in cats]
    y_t    = torch.tensor(y.values, dtype=torch.float32)
    dataset = TensorDataset(cont_t, *cats_t, y_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def _unpack_batch(batch, n_cats):
    """Unpack (cont, cat_1, ..., cat_n, y) from DataLoader."""
    cont = batch[0]
    cats = list(batch[1 : 1 + n_cats])
    y    = batch[-1]
    return cont, cats, y


def train_torch(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val:   pd.DataFrame, y_val:   pd.Series,
    cat_mappings: dict,
    epochs: int = 10,
    batch_size: int = 4096,
    lr: float = 1e-3,
    patience: int = 3,
) -> Dict:
    """Train the MLP; return model and best val AUC."""
    # Class-weight for imbalance
    pos_weight = torch.tensor(
        [(y_train == 0).sum() / max((y_train == 1).sum(), 1)],
        dtype=torch.float32,
    ).to(DEVICE)

    model     = build_model(X_train, cat_mappings)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    # Re-do final layer without sigmoid for BCEWithLogitsLoss
    model.layers[-1] = nn.Linear(256, 1)

    n_cats       = sum(1 for c in CAT_COLS if c in X_train.columns)
    train_loader = _make_loader(X_train, y_train, batch_size, shuffle=True)
    val_loader   = _make_loader(X_val, y_val, batch_size, shuffle=False)

    best_auc   = 0.0
    best_state = None
    wait       = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            cont, cats, y = _unpack_batch(batch, n_cats)
            cont, cats, y = cont.to(DEVICE), [c.to(DEVICE) for c in cats], y.to(DEVICE)
            optimiser.zero_grad()
            logits = model(cont, cats).unsqueeze(1) if model.layers[-1].out_features == 1 else model(cont, cats)  # noqa: F841
            # forward with logits (last layer is linear now)
            raw_out = model.layers(torch.cat(
                [model.cont_bn(cont)] + [emb(c) for emb, c in zip(model.embeddings, cats)], dim=1
            ))
            loss = criterion(raw_out.squeeze(1), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()

        # Validation
        model.eval()
        all_logits, all_y = [], []
        with torch.no_grad():
            for batch in val_loader:
                cont, cats, y = _unpack_batch(batch, n_cats)
                cont, cats = cont.to(DEVICE), [c.to(DEVICE) for c in cats]
                raw = model.layers(torch.cat(
                    [model.cont_bn(cont)] + [emb(c) for emb, c in zip(model.embeddings, cats)], dim=1
                ))
                all_logits.append(raw.squeeze(1).cpu().numpy())
                all_y.append(y.numpy())
        logits_np = np.concatenate(all_logits)
        y_np      = np.concatenate(all_y)
        probs_np  = 1 / (1 + np.exp(-logits_np))
        val_auc   = roc_auc_score(y_np, probs_np)

        if val_auc > best_auc:
            best_auc   = val_auc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            wait       = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state:
        model.load_state_dict(best_state)
    # Switch last layer back to sigmoid output
    return {"model": model, "best_val_auc": best_auc, "n_cats": n_cats}


def predict_torch(result: dict, X: pd.DataFrame) -> np.ndarray:
    """Return fraud probability scores for X."""
    model  = result["model"]
    n_cats = result["n_cats"]
    loader = _make_loader(X, pd.Series(np.zeros(len(X))), batch_size=4096, shuffle=False)
    model.eval()
    scores = []
    with torch.no_grad():
        for batch in loader:
            cont, cats, _ = _unpack_batch(batch, n_cats)
            cont, cats = cont.to(DEVICE), [c.to(DEVICE) for c in cats]
            raw = model.layers(torch.cat(
                [model.cont_bn(cont)] + [emb(c) for emb, c in zip(model.embeddings, cats)], dim=1
            ))
            scores.append(torch.sigmoid(raw).squeeze(1).cpu().numpy())
    return np.concatenate(scores)


def evaluate_torch(result: dict, X: pd.DataFrame, y: pd.Series) -> dict:
    scores = predict_torch(result, X)
    return {
        "roc_auc":       round(roc_auc_score(y, scores), 4),
        "avg_precision": round(average_precision_score(y, scores), 4),
        "n":             len(y),
        "fraud":         int(y.sum()),
    }
