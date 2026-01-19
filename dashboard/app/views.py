import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from django.shortcuts import render
from sklearn.cluster import KMeans
from sklearn import metrics
from collections import Counter

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
PLOTS_PATH = os.path.join(BASE_DIR, "app", "static", "plots")

os.makedirs(PLOTS_PATH, exist_ok=True)


# ===== Funciones del notebook =====

def plot_data(X, y):
    plt.plot(X[:, 0][y == 0], X[:, 1][y == 0], 'k.', markersize=2)
    plt.plot(X[:, 0][y == 1], X[:, 1][y == 1], 'r.', markersize=2)

def plot_centroids(centroids, weights=None, circle_color='w', cross_color='k'):
    if weights is not None:
        centroids = centroids[weights > weights.max() / 10]
    plt.scatter(centroids[:, 0], centroids[:, 1], marker='o', s=30,
                linewidths=8, color=circle_color, zorder=10, alpha=0.9)
    plt.scatter(centroids[:, 0], centroids[:, 1], marker='x', s=50,
                linewidths=2, color=cross_color, zorder=11)

def plot_decision_boundaries(clusterer, X, y, resolution=1000, show_centroids=True):
    mins = X.min(axis=0) - 0.1
    maxs = X.max(axis=0) + 0.1
    xx, yy = np.meshgrid(
        np.linspace(mins[0], maxs[0], resolution),
        np.linspace(mins[1], maxs[1], resolution)
    )
    Z = clusterer.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(Z, extent=(mins[0], maxs[0], mins[1], maxs[1]), cmap="Pastel2")
    plt.contour(Z, extent=(mins[0], maxs[0], mins[1], maxs[1]),
                colors='k', linewidths=1)

    plot_data(X, y)
    if show_centroids:
        plot_centroids(clusterer.cluster_centers_)

def purity_score(y_true, y_pred):
    contingency_matrix = metrics.cluster.contingency_matrix(y_true, y_pred)
    return np.sum(np.amax(contingency_matrix, axis=0)) / np.sum(contingency_matrix)


# ===== Vista principal =====

def index(request):
    k = int(request.GET.get("k", 6))

    df = pd.read_csv(DATA_PATH)
    shape = df.shape
    class_counts = df["Class"].value_counts().to_dict()

    # --- Preparación de datos ---
    df2 = df.drop(["Time", "Amount"], axis=1)
    X = df2[["V10", "V14"]].copy()
    y = df2["Class"].copy()

   # --- KMeans dinámico (usar NumPy para evitar warnings y fallos de render) ---
    kmeans = KMeans(n_clusters=k, random_state=42)
    clusters = kmeans.fit_predict(X.values)


    # --- Gráfica dinámica ---
    plot_path = os.path.join(PLOTS_PATH, "kmeans.png")

    plt.figure(figsize=(12, 6))
    plot_decision_boundaries(kmeans, X.values, y.values)
    plt.xlabel("V10", fontsize=14)
    plt.ylabel("V14", fontsize=14)
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    # --- Métricas y conteos ---
    counter = Counter(clusters.tolist())
    bad_counter = Counter(clusters[y == 1].tolist())

    cluster_info = []
    for key in sorted(counter.keys()):
        cluster_info.append({
            "label": key,
            "total": counter[key],
            "malicious": bad_counter[key]
        })

    purity = round(purity_score(y, clusters), 4)
    silhouette = round(metrics.silhouette_score(X, clusters, sample_size=10000), 4)
    calinski = round(metrics.calinski_harabasz_score(X, clusters), 2)

    return render(request, "index.html", {
        "k": k,
        "shape": shape,
        "class_counts": class_counts,
        "cluster_info": cluster_info,
        "purity": purity,
        "silhouette": silhouette,
        "calinski": calinski,
        "plot_img": "/static/plots/kmeans.png"
    })
