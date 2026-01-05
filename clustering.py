#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
clustering.py

Cluster user embeddings for CARD.

Input:
- embeddings.npy
- user_ids.json

Output:
- cluster_info_k{k}_kmeans.json
- (optional) t-SNE scatter plots
"""

import os
import json
import argparse
import numpy as np
from collections import Counter
from typing import List, Dict, Any

from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


# ============================================================
# Utils
# ============================================================

def to_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, dict):
        return {k: to_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json(v) for v in obj]
    return obj


def parse_k_range(s: str) -> List[int]:
    parts = list(map(int, s.split("-")))
    if len(parts) == 2:
        return list(range(parts[0], parts[1] + 1))
    if len(parts) == 3:
        return list(range(parts[0], parts[1] + 1, parts[2]))
    raise ValueError("k_range must be start-end or start-end-step")


# ============================================================
# Clustering
# ============================================================

class ClusteringRunner:
    def __init__(self):
        pass

    def load_embeddings(self, embedding_dir: str):
        emb = np.load(os.path.join(embedding_dir, "embeddings.npy"))
        uids = json.load(open(os.path.join(embedding_dir, "user_ids.json")))
        return emb, uids

    def run_kmeans(self, embeddings: np.ndarray, k: int):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(embeddings)

        sil = None if k == 1 else float(silhouette_score(embeddings, labels))
        sizes = Counter(labels)

        return {
            "labels": labels,
            "silhouette": sil,
            "cluster_sizes": dict(sizes),
            "cluster_centers": km.cluster_centers_,
        }

    def save_cluster_info(
            self,
            embeddings: np.ndarray,
            labels: np.ndarray,
            user_ids: List[str],
            k: int,
            output_dir: str,
    ):
        clusters: Dict[int, List[str]] = {}
        for uid, lab in zip(user_ids, labels):
            clusters.setdefault(int(lab), []).append(uid)

        centers = []
        for cid in sorted(clusters):
            idx = labels == cid
            centers.append(np.mean(embeddings[idx], axis=0))

        info = {
            "n_clusters": k,
            "clustering_method": "kmeans",
            "clusters": {str(k): v for k, v in clusters.items()},
            "cluster_centers": centers,
        }

        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, f"cluster_info_k{k}_kmeans.json")
        json.dump(to_json(info), open(path, "w"), indent=2)

        print(f"Saved cluster info: {path}")

    def plot_tsne(self, embeddings, labels, out_path):
        z = TSNE(n_components=2, perplexity=min(30, len(embeddings) - 1),
                 init="pca", random_state=42).fit_transform(embeddings)

        plt.figure(figsize=(6, 5))
        plt.scatter(z[:, 0], z[:, 1], c=labels, s=8, alpha=0.8)
        plt.title("t-SNE (KMeans)")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()

    def run(
            self,
            embedding_dir: str,
            output_dir: str,
            k_range: List[int],
            plot_tsne: bool = True,
    ):
        emb, uids = self.load_embeddings(embedding_dir)

        all_results = {}
        best_k, best_sil = None, -1

        for k in tqdm(k_range, desc="KMeans sweep"):
            res = self.run_kmeans(emb, k)
            all_results[k] = res

            sil = res["silhouette"]
            if sil is not None and sil > best_sil:
                best_k, best_sil = k, sil

        if best_k is None:
            best_k = k_range[0]

        print(f"\nRecommended k = {best_k}")

        final = all_results[best_k]
        self.save_cluster_info(
            embeddings=emb,
            labels=final["labels"],
            user_ids=uids,
            k=best_k,
            output_dir=output_dir,
        )

        if plot_tsne:
            plot_dir = os.path.join(output_dir, "tsne")
            os.makedirs(plot_dir, exist_ok=True)
            self.plot_tsne(
                emb,
                final["labels"],
                os.path.join(plot_dir, f"tsne_k{best_k}.png"),
            )

        summary = {
            "recommended_k": best_k,
            "best_silhouette": best_sil,
        }
        json.dump(summary, open(os.path.join(output_dir, "summary.json"), "w"), indent=2)

        return summary


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser("User clustering for CARD")
    parser.add_argument("--embedding_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--k_range", type=str, default="1-50-10")
    parser.add_argument("--no_tsne", action="store_true")

    args = parser.parse_args()

    k_range = parse_k_range(args.k_range)

    runner = ClusteringRunner()
    runner.run(
        embedding_dir=args.embedding_dir,
        output_dir=args.output_dir,
        k_range=k_range,
        plot_tsne=not args.no_tsne,
    )


if __name__ == "__main__":
    main()
