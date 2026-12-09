"""Agglomerative clustering for provincial public-health profiles."""

import os
import pickle
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering as SklearnAgglomerativeClustering
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


class AgglomerativeClustering:
    """Hierarchical clustering wrapper with evaluation and k selection."""

    def __init__(
        self,
        n_clusters: int = 4,
        linkage: str = "ward",
        metric: str = "euclidean",
    ) -> None:
        if n_clusters < 2:
            raise ValueError("n_clusters must be at least 2.")
        if linkage not in {"ward", "complete", "average", "single"}:
            raise ValueError("linkage must be ward, complete, average, or single.")
        if linkage == "ward" and metric != "euclidean":
            raise ValueError("Ward linkage requires the euclidean metric.")

        self.n_clusters = n_clusters
        self.linkage = linkage
        self.metric = metric
        self._model: SklearnAgglomerativeClustering | None = None
        self._labels: np.ndarray | None = None
        self._X: np.ndarray | None = None

    @staticmethod
    def _to_array(X) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            return X.select_dtypes(include=np.number).to_numpy(dtype=float)
        return np.asarray(X, dtype=float)

    def fit_predict(self, X) -> np.ndarray:
        self._X = self._to_array(X)
        if self._X.ndim != 2 or self._X.shape[0] <= self.n_clusters:
            raise ValueError("X must contain more rows than the requested cluster count.")
        if not np.isfinite(self._X).all():
            raise ValueError("X must contain only finite numeric values.")

        self._model = SklearnAgglomerativeClustering(
            n_clusters=self.n_clusters,
            linkage=self.linkage,
            metric=self.metric,
        )
        self._labels = self._model.fit_predict(self._X)
        return self._labels

    def evaluate_clustering(self) -> dict:
        if self._model is None or self._X is None or self._labels is None:
            raise RuntimeError("Call fit_predict() before evaluating the model.")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            silhouette = silhouette_score(self._X, self._labels)
            davies_bouldin = davies_bouldin_score(self._X, self._labels)
            calinski_harabasz = calinski_harabasz_score(self._X, self._labels)

        return {
            "silhouette_score": round(float(silhouette), 4),
            "davies_bouldin": round(float(davies_bouldin), 4),
            "calinski_harabasz": round(float(calinski_harabasz), 4),
            "n_clusters": self.n_clusters,
            "linkage": self.linkage,
            "metric": self.metric,
        }

    def tune_hyperparameters(self, X, k_range: range = range(2, 8)) -> dict:
        X_array = self._to_array(X)
        results = []
        for n_clusters in k_range:
            if not 2 <= n_clusters < len(X_array):
                continue
            labels = SklearnAgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=self.linkage,
                metric=self.metric,
            ).fit_predict(X_array)
            results.append({
                "n_clusters": n_clusters,
                "silhouette_score": round(float(silhouette_score(X_array, labels)), 4),
            })

        if not results:
            raise ValueError("k_range must include a cluster count between 2 and n_samples - 1.")

        best = max(results, key=lambda result: result["silhouette_score"])
        return {
            "best_k": best["n_clusters"],
            "best_score": best["silhouette_score"],
            "results": pd.DataFrame(results),
        }

    def save_model(self, path: str) -> None:
        if self._model is None:
            raise RuntimeError("Call fit_predict() before saving the model.")
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as model_file:
            pickle.dump(self, model_file)

