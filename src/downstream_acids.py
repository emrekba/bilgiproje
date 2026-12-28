"""
Fixed Downstream A-CIDS Pipeline (Frimpong et al., 2025 Algorithms 1, 2, and 3):
  1. UMAP dimensionality reduction (fit strictly on train_idx, unsupervised by default;
     val/test points are placed with reducer.transform)
  2. Variational Autoencoder (VAE) latent encoding + feature selection:
       latent_dim = 32, Imp[i] = Var(mu_i) + mean(sigma_i), Top-K selection
  3. Fine-Grained Extended Isolation Forest (FEIF) anomaly detection:
       100 oblique EIF trees, max_depth = 10, fine-grained boundary threshold eps = 0.05

Zero Data Leakage Guarantee:
  UMAP, Scalers, VAE, Top-K indices, and FEIF trees are fit EXCLUSIVELY on train_idx.
  Decision threshold is the paper's fixed rule theta = mu_C + 2*sigma_C (scores of train_idx records).
  test_idx is transformed once during final inference.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import umap

from src.utils import seeded_eigsh, set_global_seed
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


# ---------------------------------------------------------------------------
# Algorithm 2: Variational Autoencoder (VAE) Feature Selection
# ---------------------------------------------------------------------------

class ACIDSVariationalAutoencoder(nn.Module):
    """Lightweight VAE matching Frimpong et al. (2025) Eqs. (8)-(12) with latent_dim=32."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = torch.clamp(self.fc_logvar(h), min=-8.0, max=4.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar


def train_vae_and_select_features(
    Z_umap: np.ndarray,
    fit_idx: np.ndarray,
    train_idx: np.ndarray,
    vae_cfg: Dict[str, object],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Fit the VAE (and its input scaler) on fit_idx, a subset of train_idx; compute Algorithm 2 feature importance
    Imp[i] = Var(mu_i) + mean(sigma_i) on train_idx and return the Top-K latent features.

    vae_cfg["append_recon_error"] (default False, as in the paper: FEIF receives only the selected
    latents and only the encoder runs at inference). True appends the log reconstruction error as an
    extra FEIF input; this is our own extension, not part of the paper's method.
    """
    hidden_dim = int(vae_cfg.get("hidden_dim", 64))
    latent_dim = int(vae_cfg.get("latent_dim", 32))
    top_k = min(int(vae_cfg.get("top_k_features", 24)), latent_dim)
    epochs = int(vae_cfg.get("epochs", 50))
    batch_size = int(vae_cfg.get("batch_size", 128))
    lr = float(vae_cfg.get("learning_rate", 0.001))
    append_recon = bool(vae_cfg.get("append_recon_error", False))

    scaler = StandardScaler()
    scaler.fit(Z_umap[fit_idx])
    Z_scaled = scaler.transform(Z_umap).astype(np.float32)

    vae = ACIDSVariationalAutoencoder(
        input_dim=Z_scaled.shape[1], hidden_dim=hidden_dim, latent_dim=latent_dim
    ).to(device)
    optimizer = torch.optim.Adam(vae.parameters(), lr=lr)

    ds = TensorDataset(torch.from_numpy(Z_scaled[fit_idx]))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    t_train0 = time.perf_counter()
    vae.train()
    for _ in range(epochs):
        for (xb,) in loader:
            xb = xb.to(device)
            optimizer.zero_grad()
            x_hat, mu, logvar = vae(xb)
            # Negative of Eq. (10), averaged over the batch; no extra KL weight, as in the paper.
            # Reconstruction term: -log p(x|z) of a unit-variance Gaussian (up to a constant). The paper
            # does not specify p(x|z), so this standard choice is our assumption.
            recon_loss = 0.5 * (x_hat - xb).pow(2).sum(dim=1).mean()
            # Eq. (11): analytical Gaussian KL divergence, summed over the latent dimensions
            kl_loss = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1).mean()
            loss = recon_loss + kl_loss
            loss.backward()
            optimizer.step()
    train_sec = time.perf_counter() - t_train0

    # Algorithm 2 Step 3: Importance = Var(mu_i) + mean(sigma_i) strictly over train_idx
    vae.eval()
    with torch.no_grad():
        X_tr_t = torch.from_numpy(Z_scaled[train_idx]).to(device)
        mu_tr, logvar_tr = vae.encode(X_tr_t)
        imp = torch.var(mu_tr, dim=0) + torch.mean(torch.exp(0.5 * logvar_tr), dim=0)
        topk_indices = torch.argsort(imp, descending=True)[:top_k].cpu().numpy()

    # Inference across all samples (encoder only, unless append_recon_error is enabled)
    latent_selected = np.zeros((len(Z_scaled), top_k + int(append_recon)), dtype=np.float32)
    t_inf0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, len(Z_scaled), batch_size):
            xb = torch.from_numpy(Z_scaled[s : s + batch_size]).to(device)
            mu_b, _ = vae.encode(xb)
            sel = mu_b[:, topk_indices]
            if append_recon:
                x_hat_b = vae.decoder(mu_b)
                recon_err = torch.mean((xb - x_hat_b) ** 2, dim=1, keepdim=True)
                sel = torch.cat([sel, torch.log1p(recon_err)], dim=1)
            latent_selected[s : s + batch_size] = sel.cpu().numpy()
    vae_inf_ms = ((time.perf_counter() - t_inf0) * 1000.0) / max(1, len(Z_scaled))

    return latent_selected, topk_indices, {
        "vae_train_sec": float(train_sec),
        "vae_inference_ms_per_sample": float(vae_inf_ms),
        "selected_k": float(top_k),
    }


# ---------------------------------------------------------------------------
# Algorithm 3: Fine-Grained Extended Isolation Forest (FEIF)
# ---------------------------------------------------------------------------

def _bst_c(n: float) -> float:
    """Expected path length c(n) of unsuccessful search in a Binary Search Tree (Eq. 13-14)."""
    if n <= 1.0:
        return 0.0
    if n == 2.0:
        return 1.0
    euler_gamma = 0.5772156649
    return 2.0 * (np.log(n - 1.0) + euler_gamma) - (2.0 * (n - 1.0) / n)


@dataclass
class FEIFNode:
    is_leaf: bool
    size: int
    depth: int
    normal_vec: Optional[np.ndarray] = None
    intercept: Optional[np.ndarray] = None
    left: Optional["FEIFNode"] = None
    right: Optional["FEIFNode"] = None
    near: Optional["FEIFNode"] = None  # points with |<w, x - p>| < splitting_threshold


class FineGrainedExtendedIsolationForest:
    """
    Implementation of Frimpong et al. (2025) Algorithm 3 (FEIF):
    - Oblique hyperplanes <w, x - p> with random unit normal w and random point p in the node's range (EIF).
    - Fine-grained splitting: the first hyperplane is kept; points with |<w, x - p>| < splitting_threshold
      form their own group, which is split further by its own random hyperplanes ("sub-hyperplanes").
      All other points follow the standard EIF split.
    - A node is a leaf at max_depth or with <= 1 point.

    Our assumptions (not specified in the paper): how the sub-hyperplanes are generated (a separate third
    group, as above); the leaf path length depth + c(size) and the subsample size of 256 per tree follow
    the original Isolation Forest (Liu et al., 2008).
    """

    def __init__(
        self,
        n_trees: int = 100,
        max_depth: int = 10,
        splitting_threshold: float = 0.05,
        subsample_size: int = 256,
        seed: int = 42,
    ) -> None:
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.splitting_threshold = splitting_threshold
        self.subsample_size = subsample_size
        self.seed = seed
        self.trees: List[FEIFNode] = []
        self.c_norm: float = 1.0

    def fit(self, X: np.ndarray) -> "FineGrainedExtendedIsolationForest":
        rng = np.random.default_rng(self.seed)
        n_samples = len(X)
        psi = min(self.subsample_size, n_samples)
        self.c_norm = max(_bst_c(float(psi)), 1e-6)
        self.trees = []

        for _ in range(self.n_trees):
            replace = n_samples < psi
            sub_idx = rng.choice(n_samples, size=psi, replace=replace)
            X_sub = X[sub_idx]
            root = self._build_tree(X_sub, depth=0, rng=rng)
            self.trees.append(root)
        return self

    def _sample_hyperplane(
        self, X_node: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        d = X_node.shape[1]
        w = rng.normal(0.0, 1.0, size=d).astype(np.float32)
        norm = float(np.linalg.norm(w))
        w = w / (norm if norm > 1e-9 else 1.0)
        mins = X_node.min(axis=0)
        maxs = X_node.max(axis=0)
        p = rng.uniform(mins, maxs).astype(np.float32)
        proj = (X_node - p) @ w
        return w, p, proj

    def _build_tree(
        self, X_node: np.ndarray, depth: int, rng: np.random.Generator
    ) -> FEIFNode:
        n = len(X_node)
        if depth >= self.max_depth or n <= 1 or float(X_node.std(axis=0).max()) < 1e-7:
            return FEIFNode(is_leaf=True, size=n, depth=depth)

        w, p, proj = self._sample_hyperplane(X_node, rng)
        near = np.abs(proj) < self.splitting_threshold
        left = (proj <= 0.0) & ~near
        right = (proj > 0.0) & ~near
        return FEIFNode(
            is_leaf=False,
            size=n,
            depth=depth,
            normal_vec=w,
            intercept=p,
            left=self._build_tree(X_node[left], depth + 1, rng),
            right=self._build_tree(X_node[right], depth + 1, rng),
            # No near group if no training point fell there: such points use the standard EIF split
            near=self._build_tree(X_node[near], depth + 1, rng) if near.any() else None,
        )

    def _traverse_batch(self, node: FEIFNode, X: np.ndarray, idxs: np.ndarray, out_depths: np.ndarray) -> None:
        if len(idxs) == 0:
            return
        if node.is_leaf or node.normal_vec is None or node.intercept is None:
            out_depths[idxs] = float(node.depth) + _bst_c(float(node.size))
            return
        proj = (X[idxs] - node.intercept) @ node.normal_vec
        near_sel = (
            np.abs(proj) < self.splitting_threshold if node.near is not None else np.zeros(len(idxs), dtype=bool)
        )
        left_sel = (proj <= 0.0) & ~near_sel
        right_sel = (proj > 0.0) & ~near_sel
        if node.near is not None:
            self._traverse_batch(node.near, X, idxs[near_sel], out_depths)
        if node.left is not None:
            self._traverse_batch(node.left, X, idxs[left_sel], out_depths)
        if node.right is not None:
            self._traverse_batch(node.right, X, idxs[right_sel], out_depths)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Compute Eq. (14) anomaly score C(z_i) = 2^(-mean_path / c(psi)) in (0, 1]."""
        n = len(X)
        total_depths = np.zeros(n, dtype=np.float64)
        all_idxs = np.arange(n, dtype=np.int64)
        buf = np.zeros(n, dtype=np.float64)
        for tree in self.trees:
            buf.fill(0.0)
            self._traverse_batch(tree, X, all_idxs, buf)
            total_depths += buf
        mean_depth = total_depths / float(len(self.trees))
        scores = np.power(2.0, -mean_depth / self.c_norm)
        return scores.astype(np.float32)


def run_fixed_acids_downstream(
    X_fused: np.ndarray,
    y: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    acids_cfg: Dict[str, object],
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    """
    Execute fixed UMAP -> VAE -> FEIF pipeline for a single fused feature representation.
    Strictly fits UMAP, VAE, and FEIF on train_idx; uses the fixed threshold rule of the paper;
    evaluates once on held-out test_idx.
    """
    umap_cfg = dict(acids_cfg.get("umap", {}))
    vae_cfg = dict(acids_cfg.get("vae", {}))
    feif_cfg = dict(acids_cfg.get("feif", {}))

    n_comp = min(int(umap_cfg.get("n_components", 24)), X_fused.shape[1] - 1)
    n_neighbors = int(umap_cfg.get("n_neighbors", 15))
    min_dist = float(umap_cfg.get("min_dist", 0.1))
    n_epochs = int(umap_cfg.get("n_epochs", 150))

    # 1. UMAP: fitted STRICTLY on train_idx. By default UMAP is UNSUPERVISED (no labels), as an
    # unsupervised dimensionality-reduction stage of A-CIDS; set "supervised": true in the config
    # only as an explicitly reported deviation.
    # Training points keep the layout found by fit(): umap-learn recognizes the data it was fitted on and
    # transform() returns that stored embedding. New (val/test) points are placed by transform() relative
    # to their nearest training neighbours. Test data never influence the fitted layout.
    t_umap0 = time.perf_counter()
    if not bool(umap_cfg.get("enabled", True)):
        # Supplementary analysis only (U1): the VAE receives the fused branch features directly
        Z_umap, umap_test_ms = X_fused.astype(np.float32), 0.0
    else:
        supervised_umap = bool(umap_cfg.get("supervised", False))
        reducer = umap.UMAP(
            n_components=n_comp,
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_epochs=n_epochs,
            metric=str(umap_cfg.get("metric", "euclidean")),
            random_state=seed,
            n_jobs=1,
        )
        with seeded_eigsh(seed):
            if supervised_umap:
                reducer.fit(X_fused[train_idx], y=y[train_idx])
            else:
                reducer.fit(X_fused[train_idx])
        Z_umap = np.zeros((len(X_fused), n_comp), dtype=np.float32)
        Z_umap[train_idx] = reducer.transform(X_fused[train_idx])
        if len(val_idx) > 0:
            Z_umap[val_idx] = reducer.transform(X_fused[val_idx])

        t_umap_test0 = time.perf_counter()
        Z_umap[test_idx] = reducer.transform(X_fused[test_idx])
        umap_test_ms = ((time.perf_counter() - t_umap_test0) * 1000.0) / max(1, len(test_idx))
    umap_total_sec = time.perf_counter() - t_umap0

    # Records that the VAE, FEIF and the threshold statistics are fitted on (never val/test):
    #   "benign" (main experiment) only the normal training records; needs training labels. Our choice:
    #            the paper does not say whether attacks are removed from the training data.
    #   "train"  (supplementary T1-T4) the whole training set, unlabelled (the other possible reading).
    #            With 24-30% attacks the attacks are then learned as usual behaviour.
    # The main setting was returned to "benign" after a one-seed trial of "train" had collapsed.
    fit_on = str(acids_cfg.get("fit_on", "benign"))
    if fit_on == "train":
        fit_idx = train_idx
    elif fit_on == "benign":
        fit_idx = train_idx[y[train_idx] == 0]
    else:
        raise ValueError(f"downstream_acids.fit_on must be 'train' or 'benign', not {fit_on!r}")

    # 2. VAE Feature Selection. Seeded here so that the VAE start does not depend on which models or
    # variants were trained before this one.
    set_global_seed(seed)
    Z_vae, topk_idx, vae_stats = train_vae_and_select_features(
        Z_umap=Z_umap,
        fit_idx=fit_idx,
        train_idx=train_idx,
        vae_cfg=vae_cfg,
        device=device,
    )

    # The selected latents enter FEIF as they are (Algorithm 3). They are NOT standardized: that would
    # inflate collapsed, almost constant latents to the same scale as the informative ones.

    # 3. FEIF Anomaly Detection
    feif = FineGrainedExtendedIsolationForest(
        n_trees=int(feif_cfg.get("n_trees", 100)),
        max_depth=int(feif_cfg.get("max_depth", 10)),
        splitting_threshold=float(feif_cfg.get("splitting_threshold", 0.05)),
        subsample_size=int(feif_cfg.get("subsample_size", 256)),
        seed=seed,
    )
    t_feif_fit0 = time.perf_counter()
    feif.fit(Z_vae[fit_idx])
    feif_train_sec = time.perf_counter() - t_feif_fit0

    # mu_C and sigma_C of the anomaly scores (Algorithm 3). The paper does not say whether these are
    # training or test scores; we use the training records in fit_idx so that no test record is involved.
    fit_scores = feif.anomaly_score(Z_vae[fit_idx])
    mu_c = float(np.mean(fit_scores))
    sigma_c = float(np.std(fit_scores)) + 1e-6

    val_scores = feif.anomaly_score(Z_vae[val_idx]) if len(val_idx) > 0 else None

    t_feif_test0 = time.perf_counter()
    test_scores = feif.anomaly_score(Z_vae[test_idx])
    feif_test_ms = ((time.perf_counter() - t_feif_test0) * 1000.0) / max(1, len(test_idx))

    # Decision threshold theta = mu_C + lambda * sigma_C. The paper (Algorithm 3) uses the FIXED lambda = 2
    # (feif.fixed_lambda = 2.0 in the config; no labels needed). With fixed_lambda = null, lambda is
    # chosen on val_idx by Macro-F1 (our own variant, needs a validation subset; never uses test_idx).
    fixed_lambda = feif_cfg.get("fixed_lambda", 2.0)
    best_val_f1 = None
    if fixed_lambda is not None:
        best_thr = mu_c + float(fixed_lambda) * sigma_c
    else:
        if len(val_idx) == 0:
            raise ValueError("feif.fixed_lambda is null but there is no validation subset to choose lambda on.")
        best_thr, best_val_f1 = mu_c + 2.0 * sigma_c, -1.0
        for lam in np.linspace(-1.0, 6.0, 281):
            thr = float(mu_c + lam * sigma_c)
            f1_v = float(f1_score(y[val_idx], (val_scores >= thr).astype(np.int64), average="macro", zero_division=0))
            if f1_v > best_val_f1:
                best_val_f1, best_thr = f1_v, thr

    test_preds = (test_scores >= best_thr).astype(np.int64)

    return {
        "test_preds": test_preds,
        "test_scores": test_scores,
        "val_threshold": best_thr,
        "val_lambda": float((best_thr - mu_c) / sigma_c),
        "val_macro_f1": best_val_f1,
        "topk_latent_indices": topk_idx.tolist(),
        "timing": {
            "umap_total_sec": float(umap_total_sec),
            "umap_test_ms_per_sample": float(umap_test_ms),
            "vae_train_sec": vae_stats["vae_train_sec"],
            "vae_test_ms_per_sample": vae_stats["vae_inference_ms_per_sample"],
            "feif_train_sec": float(feif_train_sec),
            "feif_test_ms_per_sample": float(feif_test_ms),
            "downstream_test_ms_per_sample": float(
                umap_test_ms + vae_stats["vae_inference_ms_per_sample"] + feif_test_ms
            ),
        },
    }
