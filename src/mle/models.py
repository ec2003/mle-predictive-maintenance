"""Multi-family ML models (Linear, Bagging Trees, Monotone High-Res GBDTs, and GPU/CPU-Portable PyTorch ResNet DNN)."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.model_selection import StratifiedShuffleSplit
from xgboost import XGBClassifier

from mle import SEED
from mle.features import logistic_reg_reg_param_name, make_logistic_regression


def detect_torch_device(device: str = "auto") -> torch.device:
    """Resolve PyTorch accelerator automatically (CUDA on Google Colab GPU, else CPU)."""
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device)


class _ResNetTabularBlock(nn.Module):
    """Pre-norm residual MLP block tailored for tabular mechanical sensor features."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class _TabularResNetModule(nn.Module):
    def __init__(self, in_features: int, hidden_dim: int, n_blocks: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList([_ResNetTabularBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class TabularResNetClassifier(ClassifierMixin, BaseEstimator):
    """Scikit-Learn compatible PyTorch Tabular ResNet supporting GPU training & CPU-safe serialization.

    Always moves trained weights to CPU before storing and during pickling (`__getstate__`), so
    artifacts trained on Google Colab CUDA GPUs unpickle and run seamlessly on CPU-only laptops.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        n_blocks: int = 2,
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 2e-4,
        batch_size: int = 256,
        max_epochs: int = 45,
        patience: int = 9,
        pos_weight: float = 1.0,
        focal_gamma: float = 0.0,
        device: str = "auto",
        random_state: int = SEED,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.patience = patience
        self.pos_weight = pos_weight
        self.focal_gamma = focal_gamma
        self.device = device
        self.random_state = random_state

    def _compute_loss(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        pos_w = torch.tensor(float(self.pos_weight), dtype=torch.float32, device=logits.device)
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_w, reduction="none"
        )
        if self.focal_gamma > 0.0:
            probs = torch.sigmoid(logits)
            p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
            focal_factor = (1.0 - p_t).clamp(min=1e-6) ** float(self.focal_gamma)
            bce = focal_factor * bce
        return torch.mean(bce * weights)

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "TabularResNetClassifier":
        dev = detect_torch_device(self.device)
        if dev.type == "cpu":
            torch.set_num_threads(2)

        torch.manual_seed(self.random_state)
        if dev.type == "cuda":
            torch.cuda.manual_seed_all(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        if sample_weight is None:
            w_arr = np.ones(len(y_arr), dtype=np.float32)
        else:
            w_arr = np.asarray(sample_weight, dtype=np.float32)
            w_arr = w_arr / max(float(w_arr.mean()), 1e-6)

        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = X_arr.shape[1]

        # Internal early-stopping split strictly inside training data (no validation fold leakage)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.12, random_state=self.random_state)
        tr_idx, es_idx = next(sss.split(X_arr, y_arr.astype(int)))

        X_tr = torch.from_numpy(X_arr[tr_idx]).to(dev)
        y_tr = torch.from_numpy(y_arr[tr_idx]).to(dev)
        w_tr = torch.from_numpy(w_arr[tr_idx]).to(dev)

        X_es = torch.from_numpy(X_arr[es_idx]).to(dev)
        y_es = torch.from_numpy(y_arr[es_idx]).to(dev)
        w_es = torch.from_numpy(w_arr[es_idx]).to(dev)

        model = _TabularResNetModule(
            in_features=self.n_features_in_,
            hidden_dim=int(self.hidden_dim),
            n_blocks=int(self.n_blocks),
            dropout=float(self.dropout),
        ).to(dev)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay)
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=int(self.max_epochs), eta_min=float(self.lr) * 0.05
        )

        best_val_loss = float("inf")
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        wait = 0
        rng = np.random.RandomState(self.random_state)
        n_tr = len(X_tr)
        bs = int(self.batch_size)

        for _epoch in range(int(self.max_epochs)):
            model.train()
            perm = rng.permutation(n_tr)
            for start in range(0, n_tr, bs):
                b_idx = perm[start : start + bs]
                optimizer.zero_grad()
                logits = model(X_tr[b_idx])
                loss = self._compute_loss(logits, y_tr[b_idx], w_tr[b_idx])
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
            scheduler.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(X_es)
                val_loss = float(self._compute_loss(val_logits, y_es, w_es).item())

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= int(self.patience):
                    break

        # Store fitted model on CPU for universal cross-machine artifact portability
        model = model.to("cpu")
        model.load_state_dict(best_state)
        model.eval()
        self.model_ = model
        self.trained_device_ = str(dev)
        return self

    def __getstate__(self) -> dict[str, Any]:
        """Serialize PyTorch model as pure CPU state_dict so Colab-GPU artifacts load cleanly on CPU."""
        state = self.__dict__.copy()
        if "model_" in state and state["model_"] is not None:
            state["_model_state_dict_cpu"] = {
                k: v.detach().cpu().clone() for k, v in state["model_"].state_dict().items()
            }
            state["model_"] = None
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        cpu_sd = state.pop("_model_state_dict_cpu", None)
        self.__dict__.update(state)
        if cpu_sd is not None:
            model = _TabularResNetModule(
                in_features=int(self.n_features_in_),
                hidden_dim=int(self.hidden_dim),
                n_blocks=int(self.n_blocks),
                dropout=float(self.dropout),
            )
            model.load_state_dict(cpu_sd)
            model.eval()
            self.model_ = model

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_arr))
            probs = torch.sigmoid(logits).cpu().numpy()
        probs = np.clip(probs, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - probs, probs])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def get_model_specs(fast_mode: bool = False) -> list[dict[str, Any]]:
    """Define 8 diverse model families and RandomizedSearchCV parameter distributions.

    Key upgrades:
    - Cross-version scikit-learn LogisticRegression tuning (`alpha` on >=1.10, `C` on <1.10)
      backed by portable pure-NumPy piecewise basis (R1) & compact phase-gate features (R2).
    - Physics-monotone constraint support (`monotone_param`) across XGBoost, LightGBM,
      CatBoost, and HistGradientBoosting for Round 2.
    - High-resolution split quantization (`XGBoost tree_method='hist', device='cpu', max_bin=1024`,
      `LightGBM max_bin=1023`, `CatBoost border_count=512`) consistent & portable across CPU & GPU.
    - Pruned tree depth/leaf grids for RandomForest & ExtraTrees (<10 MB artifacts, ~3x faster on 2-vCPU Colab).
    """
    lr_param_name = logistic_reg_reg_param_name()
    lr_reg_grid = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    lr_param_values = lr_reg_grid if lr_param_name == "alpha" else [round(1.0 / a, 6) for a in lr_reg_grid]

    # Always train XGBoost on CPU (`device="cpu"`): fast (~30-60s on N=14k) and 100% immune to
    # XGBoost CUDA-to-CPU `grow_gpu_hist` pickle stream corruption when reloading Colab artifacts on laptops.
    xgb_kwargs: dict[str, Any] = {
        "tree_method": "hist",
        "device": "cpu",
        "max_bin": 1024,
        "random_state": SEED,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }

    return [
        {
            "name": "LogisticRegression_Spline",
            "r2_name": "LogisticRegression_CompactPhase",
            "family_group": "Linear Model",
            "preproc_family": "linear_spline",
            "n_iter": 3 if fast_mode else 10,
            "n_jobs_search": 1,
            "monotone_param": None,
            "estimator": make_logistic_regression(reg_strength=1.0, max_iter=1200, random_state=SEED),
            "param_distributions": {
                f"clf__{lr_param_name}": lr_param_values,
                "clf__class_weight": [None, {0: 1.0, 1: 1.5}, {0: 1.0, 1: 2.5}, "balanced"],
            },
        },
        {
            "name": "RandomForest",
            "family_group": "Tree (Bagging)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 10,
            "n_jobs_search": 1,
            "monotone_param": None,
            "estimator": RandomForestClassifier(random_state=SEED, n_jobs=-1),
            "param_distributions": {
                "clf__n_estimators": [120, 180] if fast_mode else [180, 260],
                "clf__max_depth": [6, 8, 10, 12],
                "clf__min_samples_leaf": [4, 6, 8],
                "clf__min_samples_split": [4, 8, 12],
                "clf__max_features": ["sqrt", 0.55],
                "clf__class_weight": [None, {0: 1.0, 1: 1.5}, {0: 1.0, 1: 2.0}],
            },
        },
        {
            "name": "ExtraTrees",
            "family_group": "Tree (Randomized Bagging)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 10,
            "n_jobs_search": 1,
            "monotone_param": None,
            "estimator": ExtraTreesClassifier(random_state=SEED, n_jobs=-1),
            "param_distributions": {
                "clf__n_estimators": [120, 180] if fast_mode else [180, 260],
                "clf__max_depth": [8, 12, 16],
                "clf__min_samples_leaf": [3, 5, 8],
                "clf__max_features": [0.6, 0.8, 1.0],
                "clf__class_weight": [None, {0: 1.0, 1: 1.5}, {0: 1.0, 1: 2.0}],
            },
        },
        {
            "name": "XGBoost",
            "family_group": "Tree (GBDT)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 18,
            "n_jobs_search": 1,
            "monotone_param": "monotone_constraints",
            "monotone_format": "tuple",
            "estimator": XGBClassifier(**xgb_kwargs),
            "param_distributions": {
                "clf__n_estimators": [160, 220] if fast_mode else [220, 320, 450],
                "clf__max_depth": [3, 4, 5],
                "clf__learning_rate": [0.025, 0.04, 0.06],
                "clf__subsample": [0.8, 0.9, 1.0],
                "clf__colsample_bytree": [0.75, 0.9, 1.0],
                "clf__min_child_weight": [1, 3, 6],
                "clf__reg_alpha": [0.0, 0.2, 0.5],
                "clf__reg_lambda": [2.0, 5.0, 8.0, 12.0],
                "clf__scale_pos_weight": [1.0, 1.5, 2.5],
            },
        },
        {
            "name": "LightGBM",
            "family_group": "Tree (GBDT)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 18,
            "n_jobs_search": 1,
            "monotone_param": "monotone_constraints",
            "monotone_format": "list",
            "estimator": LGBMClassifier(
                max_bin=1023,
                random_state=SEED,
                verbosity=-1,
                n_jobs=-1,
            ),
            "param_distributions": {
                "clf__n_estimators": [160, 220] if fast_mode else [220, 320, 450],
                "clf__num_leaves": [15, 23, 31],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.025, 0.04, 0.06],
                "clf__subsample": [0.8, 0.9, 1.0],
                "clf__colsample_bytree": [0.75, 0.9, 1.0],
                "clf__min_child_samples": [15, 25, 40],
                "clf__reg_alpha": [0.0, 0.2, 0.5],
                "clf__reg_lambda": [2.0, 5.0, 8.0],
                "clf__scale_pos_weight": [1.0, 1.5, 2.5],
            },
        },
        {
            "name": "CatBoost",
            "family_group": "Tree (Symmetric GBDT)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 10,
            "n_jobs_search": 1,
            "monotone_param": "monotone_constraints",
            "monotone_format": "str",
            "estimator": CatBoostClassifier(
                border_count=512,
                random_seed=SEED,
                verbose=0,
                allow_writing_files=False,
                thread_count=-1,
            ),
            "param_distributions": {
                "clf__iterations": [180, 260] if fast_mode else [220, 320, 420],
                "clf__depth": [3, 4, 5],
                "clf__learning_rate": [0.025, 0.04, 0.06],
                "clf__l2_leaf_reg": [3.0, 6.0, 10.0],
                "clf__scale_pos_weight": [1.0, 1.5, 2.0],
            },
        },
        {
            "name": "HistGradientBoosting",
            "family_group": "Tree (HistGBDT)",
            "preproc_family": "tree",
            "n_iter": 3 if fast_mode else 14,
            "n_jobs_search": 1,
            "monotone_param": "monotonic_cst",
            "monotone_format": "list",
            "estimator": HistGradientBoostingClassifier(
                max_bins=255,
                random_state=SEED,
            ),
            "param_distributions": {
                "clf__max_iter": [140, 200] if fast_mode else [200, 300, 400],
                "clf__max_depth": [3, 4, 5, 6],
                "clf__learning_rate": [0.025, 0.04, 0.06],
                "clf__min_samples_leaf": [15, 25, 40],
                "clf__l2_regularization": [1.0, 4.0, 8.0, 12.0],
            },
        },
        {
            "name": "TabularResNet_DNN",
            "family_group": "Deep Neural Network (PyTorch)",
            "preproc_family": "dnn",
            "n_iter": 2 if fast_mode else 10,
            "n_jobs_search": 1,
            "monotone_param": None,
            "estimator": TabularResNetClassifier(
                max_epochs=18 if fast_mode else 45,
                patience=5 if fast_mode else 9,
                random_state=SEED,
            ),
            "param_distributions": {
                "clf__hidden_dim": [96, 128] if fast_mode else [96, 128, 192],
                "clf__n_blocks": [2, 3],
                "clf__dropout": [0.10, 0.15, 0.25],
                "clf__lr": [1.2e-3, 2e-3, 3e-3],
                "clf__weight_decay": [1e-4, 3e-4, 1e-3],
                "clf__pos_weight": [1.0, 1.5, 2.0],
                "clf__focal_gamma": [0.0, 1.5],
            },
        },
    ]
