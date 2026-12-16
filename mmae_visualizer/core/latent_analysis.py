"""Reducción de dimensionalidad para el espacio latente (fused_representation)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class LatentProjection:
    method: str
    coords_2d: np.ndarray                     # (N, 2)
    explained_variance: Optional[tuple[float, float]] = None


def project_latent_space(
    embeddings: np.ndarray,
    method: str = "PCA",
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> LatentProjection:
    """Proyecta una matriz (N, D) a (N, 2) usando PCA, t-SNE o UMAP."""
    X = np.asarray(embeddings, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError("Se necesitan al menos 3 galaxias para proyectar el espacio latente.")

    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    X_std = (X - mean) / std

    method_upper = method.upper()

    if method_upper == "PCA":
        u, s, _ = np.linalg.svd(X_std, full_matrices=False)
        coords = u[:, :2] * s[:2]
        var = (s ** 2) / max(X_std.shape[0] - 1, 1)
        total_var = float(np.sum(var)) or 1.0
        exp_var = (float(var[0] / total_var * 100.0), float(var[1] / total_var * 100.0))
        return LatentProjection(method="PCA", coords_2d=coords, explained_variance=exp_var)

    if method_upper == "T-SNE":
        try:
            from sklearn.manifold import TSNE
        except ImportError as exc:
            raise ImportError("t-SNE requiere scikit-learn.") from exc

        safe_perp = min(perplexity, max(2.0, (X_std.shape[0] - 1) / 3.0))
        tsne = TSNE(
            n_components=2,
            perplexity=safe_perp,
            init="pca",
            learning_rate="auto",
            random_state=random_state,
        )
        coords = tsne.fit_transform(X_std)
        return LatentProjection(method="t-SNE", coords_2d=coords)

    if method_upper == "UMAP":
        try:
            import umap  # type: ignore
        except ImportError as exc:
            raise ImportError("UMAP requiere umap-learn.") from exc

        safe_nn = min(int(n_neighbors), max(2, X_std.shape[0] - 1))
        reducer = umap.UMAP(
            n_components=2,
            n_neighbors=safe_nn,
            min_dist=float(min_dist),
            random_state=random_state,
        )
        coords = reducer.fit_transform(X_std)
        return LatentProjection(method="UMAP", coords_2d=coords)

    raise ValueError(f"Método de proyección desconocido: {method}")