'''
clustering.py
=============
Entry point pipeline clustering.

Membaca feature mart ter-scale, menjalankan agglomerative clustering
dengan Ward linkage, lalu menyimpan label dan metrik ke warehouse.

Flow
----
    data/warehouse/facts/fact_clustering.csv          (placeholder)
    data/warehouse/facts/fact_healthcare_feature_mart.csv
    data/scaled_data.csv
        ↓
    tune → fit → evaluate
        ↓
    AgglomerativeClustering
        ↓
    data/warehouse/facts/fact_clustering_agglomerative.csv
    models/agglomerative_k{k}_ward.pkl
    data/warehouse/facts/cluster_evaluation.csv

Menjalankan
-----------
    python clustering.py
    python clustering.py --k 4 --linkage ward
    python clustering.py --tune          # pilih k dengan silhouette score
'''

import argparse
import os
import sys

import numpy as np
import pandas as pd

from src.clustering import AgglomerativeClustering, GMMClustering, KMeansClustering
from src.warehousing.facts_maker import FactsMaker


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------

DATA_DIR        = "data"
WAREHOUSE_DIR   = os.path.join(DATA_DIR, "warehouse")
FACTS_DIR       = os.path.join(WAREHOUSE_DIR, "facts")
MODELS_DIR      = "models"

SCALED_PATH     = os.path.join(DATA_DIR, "scaled_data.csv")
FEAT_MART_PATH  = os.path.join(FACTS_DIR, "fact_healthcare_feature_mart.csv")
CLUSTERING_PATH = os.path.join(FACTS_DIR, "fact_clustering.csv")

# Output
KM_RESULT_PATH  = os.path.join(FACTS_DIR, "fact_clustering.csv")
GMM_RESULT_PATH = os.path.join(FACTS_DIR, "fact_clustering_gmm.csv")
PROBA_PATH      = os.path.join(FACTS_DIR, "fact_cluster_probabilities.csv")
EVAL_PATH       = os.path.join(FACTS_DIR, "cluster_evaluation.csv")
AGGLOMERATIVE_RESULT_PATH = os.path.join(FACTS_DIR, "fact_clustering_agglomerative.csv")

PROVINCE_COL    = "Provinsi"

# Kolom yang dipakai sebagai feature matrix
# (kolom *_index_scaled dari fact_clustering placeholder)
SCALED_SUFFIX   = "_scaled"


# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------

def _check_inputs() -> None:
    missing = [p for p in [SCALED_PATH, FEAT_MART_PATH, CLUSTERING_PATH]
               if not os.path.exists(p)]
    if missing:
        print("\n[ERROR] File input tidak ditemukan:")
        for p in missing:
            print(f"  {p}")
        print(
            "\nPastikan preprocess.py dan warehousing.py sudah dijalankan:\n"
            "  python preprocess.py\n"
            "  python warehousing.py\n"
        )
        sys.exit(1)


def _load_feature_matrix(
    fact_clustering: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    '''
    Ekstrak feature matrix dari fact_clustering.

    Menggunakan kolom *_scaled (hasil normalisasi)
    sebagai input algoritma.

    Returns
    -------
    (subset_df, X_array, scaled_cols)
    '''
    scaled_cols = [
        c for c in fact_clustering.columns
        if c.endswith(SCALED_SUFFIX)
    ]

    if not scaled_cols:
        raise ValueError(
            "Tidak ada kolom *_scaled ditemukan di fact_clustering. "
            "Pastikan warehousing.py menghasilkan kolom tersebut."
        )

    X = fact_clustering[scaled_cols].values.astype(float)

    return fact_clustering, X, scaled_cols


def _print_separator(title: str) -> None:
    print("\n" + "=" * 58)
    print(f"  {title}")
    print("=" * 58)


def _save_evaluation(
    km_eval:  dict,
    gmm_eval: dict,
    path:     str,
) -> None:
    '''Simpan metrik evaluasi kedua model ke satu CSV.'''
    rows = [
        {"model": "kmeans", **km_eval},
        {"model": "gmm",    **gmm_eval},
    ]
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  saved -> {path}")


# ---------------------------------------------------------
# Sub-pipeline: KMeans
# ---------------------------------------------------------

def run_kmeans(
    fact_clustering: pd.DataFrame,
    X:               np.ndarray,
    n_clusters:      int,
    tune:            bool,
    k_range:         range,
) -> tuple[KMeansClustering, pd.DataFrame, dict]:
    '''
    Jalankan pipeline KMeans lengkap.

    Returns
    -------
    (model, updated_fact_clustering, eval_dict)
    '''
    _print_separator("K-MEANS CLUSTERING")

    km = KMeansClustering(n_clusters=n_clusters)

    # Tuning opsional
    if tune:
        print("  [tune] Mencari k dan n_init optimal...")
        result = km.tune_hyperparameters(X, k_range=k_range)
        n_clusters = result["best_k"]
        n_init     = result["best_n_init"]
        print(
            f"  [tune] best_k={n_clusters}, "
            f"best_n_init={n_init}, "
            f"silhouette={result['best_score']:.4f}"
        )
        km = KMeansClustering(n_clusters=n_clusters, n_init=n_init)
    else:
        print(f"  k = {n_clusters} (fixed)")

    # Elbow & silhouette summary (ringkas, tidak block pipeline)
    print("\n  [elbow]")
    elbow_df = km.elbow_method(X, k_range=k_range)
    print(elbow_df.to_string(index=False))

    # Fit
    print(f"\n  [fit] K-Means k={n_clusters}...")
    labels = km.fit_predict(X)

    # Evaluate
    eval_dict = km.evaluate_clustering()
    print(
        f"\n  [eval] silhouette={eval_dict['silhouette_score']:.4f}  "
        f"davies_bouldin={eval_dict['davies_bouldin']:.4f}  "
        f"calinski_harabasz={eval_dict['calinski_harabasz']:.4f}"
    )

    # Update fact table
    updated = FactsMaker.update_clustering_fact(
        fact_clustering = fact_clustering,
        cluster_labels  = labels,
        method          = "kmeans",
    )

    # Tampilkan distribusi cluster
    dist = updated.groupby("cluster_id")[PROVINCE_COL].count()
    print("\n  [distribusi cluster]")
    for cid, count in dist.items():
        provinces = updated.loc[
            updated["cluster_id"] == cid, PROVINCE_COL
        ].tolist()
        print(f"    cluster {cid}: {count} provinsi -> {provinces}")

    return km, updated, eval_dict


# ---------------------------------------------------------
# Sub-pipeline: GMM
# ---------------------------------------------------------

def run_gmm(
    fact_clustering:  pd.DataFrame,
    X:                np.ndarray,
    n_components:     int,
    covariance_type:  str,
    tune:             bool,
    k_range:          range,
) -> tuple[GMMClustering, pd.DataFrame, pd.DataFrame, dict]:
    '''
    Jalankan pipeline GMM lengkap.

    Returns
    -------
    (model, updated_fact_clustering, proba_df, eval_dict)
    '''
    _print_separator("GMM CLUSTERING")

    gmm = GMMClustering(
        n_components    = n_components,
        covariance_type = covariance_type,
    )

    # Tuning opsional
    if tune:
        print("  [tune] Mencari k, covariance_type, reg_covar optimal (BIC)...")
        result = gmm.tune_hyperparameters(X, k_range=k_range)
        n_components    = result["best_k"]
        covariance_type = result["best_covariance_type"]
        reg_covar       = result["best_reg_covar"]
        print(
            f"  [tune] best_k={n_components}, "
            f"cov={covariance_type}, "
            f"reg={reg_covar}, "
            f"BIC={result['best_score']:.4f}"
        )
        gmm = GMMClustering(
            n_components    = n_components,
            covariance_type = covariance_type,
            reg_covar       = reg_covar,
        )
    else:
        print(f"  k = {n_components}, covariance_type = {covariance_type} (fixed)")

    # BIC analysis ringkas
    print("\n  [BIC analysis]")
    bic_df = gmm.bic_analysis(X, k_range=k_range, cov_types=[covariance_type])
    print(bic_df.head(5).to_string(index=False))

    # Fit
    print(f"\n  [fit] GMM k={n_components} ({covariance_type})...")
    labels = gmm.fit_predict(X)

    # Evaluate
    eval_dict = gmm.evaluate_clustering()
    print(
        f"\n  [eval] silhouette={eval_dict['silhouette_score']:.4f}  "
        f"BIC={eval_dict['bic']:.4f}  "
        f"AIC={eval_dict['aic']:.4f}  "
        f"converged={eval_dict['converged']}"
    )

    # Update fact table
    updated = FactsMaker.update_clustering_fact(
        fact_clustering = fact_clustering.copy(),
        cluster_labels  = labels,
        method          = "gmm",
    )

    # Probabilitas membership
    provinces = fact_clustering[PROVINCE_COL].values
    proba_df  = gmm.get_cluster_probabilities(provinces=list(provinces))

    # Tampilkan distribusi cluster
    dist = updated.groupby("cluster_id")[PROVINCE_COL].count()
    print("\n  [distribusi cluster]")
    for cid, count in dist.items():
        provinces_list = updated.loc[
            updated["cluster_id"] == cid, PROVINCE_COL
        ].tolist()
        print(f"    cluster {cid}: {count} provinsi -> {provinces_list}")

    return gmm, updated, proba_df, eval_dict


# ---------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------

def clustering_pipeline(
    n_clusters:      int  = 4,
    linkage:         str  = "ward",
    metric:          str  = "euclidean",
    tune:            bool = False,
    k_range:         range = range(2, 8),
    save_models:     bool = True,
) -> dict:
    '''
    Main clustering pipeline using agglomerative hierarchical clustering.

    Parameters
    ----------
    n_clusters : int
        Jumlah cluster awal. Diabaikan jika tune=True.
    linkage : str
        Strategi penggabungan cluster. Ward is the default.
    metric : str
        Metrik jarak. Ward requires euclidean distance.
    tune : bool
        Jika True, pilih jumlah cluster berdasarkan silhouette score.
    k_range : range
        Rentang jumlah cluster untuk tuning.
    save_models : bool
        Simpan model ke models/ jika True.

    Returns
    -------
    dict
        agglomerative_model, agglomerative_fact, agglomerative_eval
    '''
    _check_inputs()
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(FACTS_DIR,  exist_ok=True)

    # ── Load ─────────────────────────────────────────────
    _print_separator("LOAD DATA")
    fact_clustering = pd.read_csv(CLUSTERING_PATH)
    print(f"  fact_clustering : {fact_clustering.shape[0]} provinsi")

    fact_clustering, X, scaled_cols = _load_feature_matrix(fact_clustering)
    print(f"  feature matrix  : {X.shape[0]} × {X.shape[1]}")
    print(f"  features        : {[c.replace(SCALED_SUFFIX,'') for c in scaled_cols]}")

    _print_separator("AGGLOMERATIVE CLUSTERING")
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=linkage,
        metric=metric,
    )

    if tune:
        tuning_result = model.tune_hyperparameters(X, k_range=k_range)
        n_clusters = tuning_result["best_k"]
        print(
            f"  [tune] best_k={n_clusters}, "
            f"silhouette={tuning_result['best_score']:.4f}"
        )
        model = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=linkage,
            metric=metric,
        )

    labels = model.fit_predict(X)
    evaluation = model.evaluate_clustering()
    clustered_fact = FactsMaker.update_clustering_fact(
        fact_clustering=fact_clustering,
        cluster_labels=labels,
        method="agglomerative",
    )

    print(
        f"  silhouette={evaluation['silhouette_score']:.4f}  "
        f"davies_bouldin={evaluation['davies_bouldin']:.4f}  "
        f"calinski_harabasz={evaluation['calinski_harabasz']:.4f}"
    )
    for cluster_id, group in clustered_fact.groupby("cluster_id"):
        provinces = group[PROVINCE_COL].tolist()
        print(f"  cluster {cluster_id}: {len(provinces)} provinsi -> {provinces}")

    _print_separator("EXPORT")
    clustered_fact.to_csv(AGGLOMERATIVE_RESULT_PATH, index=False)
    print(f"  saved -> {AGGLOMERATIVE_RESULT_PATH}")

    evaluation_row = {"model": "agglomerative", **evaluation}
    pd.DataFrame([evaluation_row]).to_csv(EVAL_PATH, index=False)
    print(f"  saved -> {EVAL_PATH}")

    if save_models:
        model.save_model(
            os.path.join(MODELS_DIR, f"agglomerative_k{n_clusters}_{linkage}.pkl")
        )

    _print_separator("SELESAI")
    print(
        f"  Agglomerative -> k={n_clusters}, linkage={linkage}, "
        f"silhouette={evaluation['silhouette_score']:.4f}\n"
    )

    return {
        "agglomerative_model": model,
        "agglomerative_fact": clustered_fact,
        "agglomerative_eval": evaluation,
    }


# ---------------------------------------------------------
# CLI
# ---------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clustering pipeline — agglomerative hierarchical clustering"
    )
    parser.add_argument(
        "--k", type=int, default=4,
        help="Jumlah cluster (default: 4). Diabaikan jika --tune."
    )
    parser.add_argument(
        "--linkage", type=str, default="ward",
        choices=["ward", "complete", "average", "single"],
        help="Linkage method (default: ward)."
    )
    parser.add_argument(
        "--metric", type=str, default="euclidean",
        choices=["euclidean", "l1", "l2", "manhattan", "cosine"],
        help="Distance metric (Ward requires euclidean; default: euclidean)."
    )
    parser.add_argument(
        "--tune", action="store_true",
        help="Jalankan hyperparameter search sebelum fit."
    )
    parser.add_argument(
        "--k-min", type=int, default=2,
        help="k minimum untuk search/elbow (default: 2)."
    )
    parser.add_argument(
        "--k-max", type=int, default=7,
        help="k maksimum untuk search/elbow (default: 7)."
    )
    parser.add_argument(
        "--no-save-models", action="store_true",
        help="Jangan simpan model .pkl."
    )
    return parser.parse_args()


if __name__ == "__main__":

    args = _parse_args()

    clustering_pipeline(
        n_clusters = args.k,
        linkage=args.linkage,
        metric=args.metric,
        tune=args.tune,
        k_range=range(args.k_min, args.k_max + 1),
        save_models=not args.no_save_models,
    )
