"""The indexer for all retrievable units."""
from typing import Any, List, Literal, Optional, Self, Tuple

import numpy as np
import pandas as pd
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_chroma.vectorstores import DEFAULT_K
from sklearn.metrics.pairwise import rbf_kernel
from scipy.sparse import csgraph
from tqdm import tqdm

from ..utils import const as C, vstore as V


def laplacian_rls_with_confidence(
        base_scores: np.ndarray, target_scores: np.ndarray, is_known: np.ndarray, weights: np.ndarray,
        doc_emb: np.ndarray, emb_weight: float = 0.1, base_weight: float = 0.5, min_weight: float = 0.25,
        gamma: float = 1.0, lambda_: float = 0.1
):
    base_scores = (base_scores - base_scores.mean()) / base_scores.std()
    target_scores = (target_scores - target_scores.mean()) / target_scores.std()
    n = base_scores.shape[0]
    y = np.zeros(n)
    y[is_known] = base_weight * target_scores + (1 - base_weight) * base_scores[is_known]
    y[~is_known] = base_scores[~is_known]

    if emb_weight >= 0:
        W = rbf_kernel(np.concatenate([doc_emb * emb_weight, base_scores.reshape((-1, 1))], axis=-1), gamma=gamma)
    else:
        W = rbf_kernel(base_scores.reshape((-1, 1)), gamma=gamma)
    np.fill_diagonal(W, 0)

    L = csgraph.laplacian(W, normed=False)
    weights_placeholder = np.zeros_like(base_scores)
    weights_placeholder[is_known] = weights
    weights_placeholder = weights_placeholder * (1 - min_weight) + min_weight
    # import pandas as pd
    # print(pd.Series(weights_placeholder).describe())
    W_l = np.diag(weights_placeholder)

    A = W_l + lambda_ * L
    b = W_l @ y
    f = np.linalg.solve(A, b)

    return f


class CiteEdgeChroma(Chroma):
    def __init__(self, *args,
                 max_units: int = 500, gamma: float = 100.0, lambda_: float = 1,
                 emb_weight: float = -1, base_weight: float = 0.75, min_weight: float = 0.25,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.max_units = max_units
        self.gamma = gamma
        self.lambda_ = lambda_
        self.emb_weight = emb_weight
        self.base_weight = base_weight
        self.min_weight = min_weight

    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: Optional[dict[str, str]] = None,  # noqa: A002
        where_document: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:  # return papers
        documents = V.papers_vs.similarity_search_with_score(query, k, filter, where_document, **kwargs)
        doc_retrieved_ids = V.papers_vs.get(
            ids=[doc.metadata["corpus_id"] for doc, _ in documents],
            where={"n_contexts": {"$gt": 1}}, include=[]
        )["ids"]
        doc_retrieved_ids = set(doc_retrieved_ids)
        scores = {}
        retrieved_ids = []
        all_retrieved_ids = set()
        while True:
            retrieved = super().similarity_search_with_score(query, k, filter, where_document, **kwargs)
            if len(retrieved) == 0:
                break
            for doc, score in retrieved:
                doc_id = doc.metadata["cited_corpus_id"]
                if doc_id in all_retrieved_ids:
                    continue
                retrieved_ids.append(doc_id)
                all_retrieved_ids.add(doc_id)
                scores[doc_id] = score
            if len(doc_retrieved_ids - all_retrieved_ids) == 0:
                break

            if filter is None:
                filter = {"cited_corpus_id": {"$nin": retrieved_ids}}
            else:
                filter["cited_corpus_id"] = {"$nin": retrieved_ids}

        existing_doc_ids = set([doc.metadata["corpus_id"] for doc, _ in documents])
        new_doc_ids = all_retrieved_ids - existing_doc_ids
        new_documents = V.papers_vs.similarity_search_with_score(
            query, k, {"corpus_id": {"$in": [*new_doc_ids]}} if new_doc_ids else None, where_document, **kwargs
        )
        doc_scores = {
            doc.metadata["corpus_id"]: score for doc, score in documents
        } | {
            doc.metadata["corpus_id"]: score for doc, score in new_documents
        }
        doc_scores = pd.Series(doc_scores)
        scores = pd.Series(scores)
        all_scores = doc_scores.to_frame(name="doc_score")
        all_scores.loc[scores.index, "ctx_score"] = scores
        metadatas = V.papers_vs.get(ids=all_scores.index.tolist(), include=["metadatas"])["metadatas"]
        metadatas = pd.DataFrame(metadatas).set_index("corpus_id")
        all_scores.loc[metadatas.index, "weight"] = np.log(
            np.minimum(self.max_units, metadatas["n_contexts"]) + 1
        ) / np.log(self.max_units + 1)

        all_papers = V.papers_vs.get(ids=all_scores.index.tolist(), include=["embeddings"])
        embeddings = np.array(all_papers["embeddings"])
        ids = np.array(all_papers["ids"])
        embeddings = pd.DataFrame(embeddings, index=ids)
        new_scores = laplacian_rls_with_confidence(
            all_scores["doc_score"].values, all_scores["ctx_score"].dropna().values,
            all_scores["ctx_score"].notna().values,
            all_scores["weight"][all_scores["ctx_score"].notna()].values,
            embeddings.loc[all_scores.index].values,
            emb_weight=self.emb_weight, base_weight=self.base_weight, min_weight=self.min_weight,
            gamma=self.gamma, lambda_=self.lambda_
        )
        new_scores = pd.Series(new_scores, index=all_scores.index)
        results = []
        for doc, _ in documents + new_documents:
            results.append((doc, new_scores[doc.metadata["corpus_id"]]))

        return results

    @classmethod
    def initialize_by_centroid(
            cls, cluster_name: Literal["kmeans", "hdbscan"],
            batch_size: int = 1000, doc_weight: float = 0.5
    ) -> Self:
        result = cls(
            persist_directory=V.persistent_path,
            collection_name=f"{C.DATASET}-{cluster_name}-clusters-{doc_weight}",
            embedding_function=None
        )
        all_doc_ids = V.papers_vs.get(
            include=[]
        )["ids"]
        pbar = tqdm(total=len(all_doc_ids), desc="Indexing with centroid")
        for st in range(0, len(all_doc_ids), batch_size):
            retrieved_documents = V.papers_vs.get(
                include=["embeddings"] if doc_weight > 0 else [],
                where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
            )
            document_ids = retrieved_documents["ids"]
            if len(document_ids) == 0:
                break
            if doc_weight > 0:
                doc_embeddings = pd.DataFrame(np.array(retrieved_documents["embeddings"]), index=document_ids)
            else:
                doc_embeddings = None

            citation_contexts = V.citation_contexts_vs.get(
                where={"cited_corpus_id": {"$in": document_ids}}, include=["metadatas", "embeddings"]
            )
            metadatas = pd.DataFrame(citation_contexts["metadatas"])
            embeddings = np.array(citation_contexts["embeddings"])
            new_ids = []
            new_embeddings = []
            new_metadatas = []

            for (paper_id, cluster_id), rows in metadatas.groupby(["cited_corpus_id", f"{cluster_name}_cluster_id"]):
                if cluster_id < 0:
                    continue
                if cluster_name == "kmeans":
                    this_emb = embeddings[rows.index, :].mean(axis=0)
                else:
                    probs = rows["hdbscan_prob"]
                    probs = probs / probs.sum()
                    this_emb = (embeddings[rows.index, :] * probs.values.reshape((-1, 1))).sum(axis=0)
                if doc_weight > 0:
                    this_emb = doc_embeddings.loc[paper_id].values * doc_weight + this_emb * (1 - doc_weight)
                new_ids.append(f"{paper_id}--{cluster_id}")
                new_embeddings.append(this_emb.tolist())
                new_metadatas.append({
                    "cited_corpus_id": paper_id, "cluster_id": cluster_id
                })


            result._collection.add(
                ids=new_ids,
                embeddings=new_embeddings,
                metadatas=new_metadatas,
                documents=["placeholder"] * len(new_ids)
            )
            pbar.update(len(document_ids))

        V.auxiliary_vs = result
        return result
