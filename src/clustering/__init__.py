'''
src/clustering
==============
Algoritma clustering untuk pengelompokan profil kesehatan provinsi.

Kelas
-----
AgglomerativeClustering : hard clustering hierarkis (utama)
KMeansClustering        : hard clustering berbasis centroid
GMMClustering           : soft clustering berbasis probabilitas Gaussian

Penggunaan cepat
----------------
from src.clustering import AgglomerativeClustering

model = AgglomerativeClustering(n_clusters=4, linkage="ward")
labels = model.fit_predict(scaled_feature_matrix)

Pembanding lama
---------------
from src.clustering import KMeansClustering, GMMClustering
'''

from .kmeans import KMeansClustering
from .agglomerative import AgglomerativeClustering
from .gmm import GMMClustering

__all__ = ["AgglomerativeClustering", "KMeansClustering", "GMMClustering"]