from typing import Any, Dict, Literal

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from ..utils import vstore as V


class CitationContextCluster:
    def __init__(
            self,
            cluster_name: Literal["kmeans", "hdbscan"] = "kmeans",
            min_citations_full_clusters: int = 100,
            distance_metric: Literal[
                'cityblock', 'cosine', 'euclidean', 'l1', 'l2', 'manhattan', 'nan_euclidean'
            ] = "euclidean",
            quantile_cluster: float = 0.05,
            batch_size: int = 500,
            cluster_args: Dict[str, Any] = {},
    ):
        self.cluster_name = cluster_name
        self.min_citations_full_clusters = min_citations_full_clusters
        self.distance_metric = distance_metric
        self.quantile_cluster = quantile_cluster
        self.cluster_distance = None
        self.batch_size = batch_size
        self._cluster_args = cluster_args

    def cluster_full(self):
        if self.cluster_name == "hdbscan":
            return
        cluster_distances = []
        total_documents = len(V.papers_vs.get(
            where={"n_contexts": {"$gte": self.min_citations_full_clusters}},
            include=[],
        )["ids"])
        pbar = tqdm(total=total_documents, desc="Cluster full")
        used_doc_ids = set()
        while len(used_doc_ids) < total_documents:
            if used_doc_ids:
                where_cond = {"$and": [
                    {"n_contexts": {"$gte": self.min_citations_full_clusters}}, {"corpus_id": {"$nin": list(used_doc_ids)}}
                ]}
            else:
                where_cond = {"n_contexts": {"$gte": self.min_citations_full_clusters}}
            documents = V.papers_vs.get(
                where=where_cond,
                include=[],
                limit=self.batch_size
            )
            if len(documents["ids"]) == 0:
                break

            document_ids = documents["ids"]
            used_doc_ids |= {*document_ids}
            contexts = V.citation_contexts_vs.get(
                where={"cited_corpus_id": {"$in": document_ids}},
                include=["metadatas", "embeddings", "documents"],
            )
            all_embeddings = np.array(contexts["embeddings"])
            context_metadata = pd.DataFrame(contexts["metadatas"])
            context_metadata["row_index"] = context_metadata.index
            context_metadata = context_metadata.set_index("context_id").loc[contexts["ids"]]
            cluster_ids = {}
            for corpus_id, rows in context_metadata.groupby("cited_corpus_id", as_index=False):
                paper_context_embeddings = all_embeddings[rows["row_index"], :]
                kmeans = KMeans(**self._cluster_args)
                kmeans.fit(paper_context_embeddings)
                cluster_ids.update({
                    i: int(kmeans.labels_[j]) for j, (i, row) in enumerate(rows.iterrows())
                })
                dist_matrix = pairwise_distances(kmeans.cluster_centers_, metric=self.distance_metric)
                cluster_distances.append(dist_matrix[np.triu_indices_from(dist_matrix, k=1)])
                pbar.update()

            cluster_ids = pd.Series(cluster_ids)
            context_metadata.loc[cluster_ids.index, "cluster_id"] = cluster_ids

            for st in range(0, len(contexts["ids"]), 5000):
                parts = slice(st, st + 5000)
                V.citation_contexts_vs._collection.update(
                    documents=contexts["documents"][parts],
                    embeddings=contexts["embeddings"][parts],
                    metadatas=context_metadata[parts].to_dict(orient="records"),
                    ids=contexts["ids"][parts]
                )

        self.cluster_distance = np.percentile(np.concatenate(cluster_distances), 100 * self.quantile_cluster)

    def cluster_others(self, exclude_full_clusters: bool = True):
        if self.cluster_name == "hdbscan":
            exclude_full_clusters = False
        if exclude_full_clusters:
            all_ids = V.papers_vs.get(
                where={"n_contexts": {"$lt": self.min_citations_full_clusters}},
                include=[],
            )["ids"]
            total_documents = len(all_ids)
        else:
            total_documents = V.papers_vs._collection.count()
            all_ids = V.papers_vs.get(include=[])["ids"]
        pbar = tqdm(total=total_documents, desc="Cluster others")
        all_clusters = []
        for st in range(0, total_documents, self.batch_size):
            document_ids = all_ids[st:st + self.batch_size]
            contexts = V.citation_contexts_vs.get(
                where={"cited_corpus_id": {"$in": document_ids}},
                include=["metadatas", "embeddings", "documents"],
            )
            all_embeddings = np.array(contexts["embeddings"])
            if all_embeddings.shape[0] > 0:
                context_metadata = pd.DataFrame(contexts["metadatas"])
            else:
                context_metadata = pd.DataFrame(columns=[
                    'cited_semantic_id', 'index', 'total', 'cluster_id', 'context_id',
                    'cited_corpus_id', 'citing_semantic_id'
                ])
            context_metadata["row_index"] = context_metadata.index
            context_metadata = context_metadata.set_index("context_id").loc[contexts["ids"]]
            cluster_ids = {}
            other_cluster_info = {}
            for corpus_id, rows in context_metadata.groupby("cited_corpus_id", as_index=False):
                paper_context_embeddings = all_embeddings[rows["row_index"], :]
                labels = None
                if self.cluster_name == "kmeans":
                    max_n_clusters = self._cluster_args.get("n_clusters", 5)
                    n_clusters = max_n_clusters
                    for n_clusters in range(min(paper_context_embeddings.shape[0], max_n_clusters), 0, -1):
                        kmeans = KMeans(
                            n_clusters=n_clusters, **{k: v for k, v in  self._cluster_args.items() if k != "n_clusters"}
                        )
                        kmeans.fit(paper_context_embeddings)
                        dist_matrix = pairwise_distances(kmeans.cluster_centers_, metric=self.distance_metric)
                        pw_distances = dist_matrix[np.triu_indices_from(dist_matrix, k=1)]
                        n_violations_allowed = (np.random.random(n_clusters) < self.quantile_cluster).sum()
                        labels = kmeans.labels_
                        if np.sum(pw_distances < self.cluster_distance) <= n_violations_allowed:
                            break
                else:
                    if "prob" not in other_cluster_info:
                        other_cluster_info["prob"] = {}
                    if paper_context_embeddings.shape[0] < self._cluster_args.get("min_cluster_size") * 2:
                        other_cluster_info["prob"].update({
                            i: 0 for i, row in rows.iterrows()
                        })
                        n_clusters = 1
                    else:
                        hdbscan = HDBSCAN(metric="cosine", **self._cluster_args)
                        hdbscan.fit(paper_context_embeddings)
                        labels = hdbscan.labels_
                        n_clusters = labels.max() + 1
                        other_cluster_info["prob"].update({
                            i: hdbscan.probabilities_[j] for j, (i, row) in enumerate(rows.iterrows())
                        })
                all_clusters.append(max(1, n_clusters))
                if n_clusters <= 1:
                    cluster_ids.update({
                        i: 0 for i, row in rows.iterrows()
                    })
                else:
                    cluster_ids.update({
                        i: labels[j] for j, (i, row) in enumerate(rows.iterrows())
                    })

                pbar.update()

            cluster_ids = pd.Series(cluster_ids)
            context_metadata.loc[cluster_ids.index, f"{self.cluster_name}_cluster_id"] = cluster_ids
            for k, v in other_cluster_info.items():
                info = pd.Series(v)
                context_metadata.loc[info.index, f"{self.cluster_name}_{k}"] = info
            for st2 in range(0, len(contexts["ids"]), 5000):
                parts = slice(st2, st2 + 5000)
                V.citation_contexts_vs._collection.update(
                    documents=contexts["documents"][parts],
                    embeddings=contexts["embeddings"][parts],
                    metadatas=context_metadata[parts].to_dict(orient="records"),
                    ids=contexts["ids"][parts]
                )

            pbar.update(len(set(document_ids) - set(context_metadata["cited_corpus_id"].tolist())))
            pbar.set_postfix({
                "n clusters": np.mean(all_clusters),
                "no clusters": (np.array(all_clusters) <= 1).astype(np.float32).mean(),
                "max clusters": np.quantile(all_clusters, q=0.95)
            })
