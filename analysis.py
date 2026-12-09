import collections
import os
from typing import Any, Dict, List, Tuple, Literal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from datasets import Dataset, Features, List as FList, Value, load_dataset
from langchain.schema import Document
from langchain_chroma import Chroma
from matplotlib.legend_handler import HandlerBase
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from pytrec_eval import RelevanceEvaluator
from scipy import stats
from sklearn.manifold import TSNE
from sklearn.metrics import pairwise_distances
from tqdm import tqdm

from citeedge import initialize
from citeedge.index.indexer import CiteEdgeChroma, laplacian_rls_with_confidence
from citeedge.utils import const as C, vstore as V


class GradientHandler(HandlerBase):
    def __init__(self, cmap, **kw):
        self.cmap = cmap
        super().__init__(**kw)

    def create_artists(self, legend, orig_handle,
                       xdescent, ydescent, width, height, fontsize, trans):
        w_rect = width / 5
        h_rect = height

        rects = []
        for i in range(5):
            color = self.cmap(i / (5 - 1))
            rect = Rectangle((i * w_rect, 0), w_rect, h_rect,
                             facecolor=color, transform=trans)
            rects.append(rect)

        return rects



def draw_one(dataset: C.DATASET_NAME):
    initialize(
        dataset=dataset, do_embed=True, do_vectorstore=True
    )
    idx = 44  # 1: positive, 2: hard negative, 3: easy negative
    cluster_id = "cluster_id"
    data = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}-retrieval.jsonl"), split="train"
    )[idx]
    query_embedding = np.array(V.papers_vs.embeddings.embed_documents([data["query"]]))
    answer_ids = [x["corpus_id"] for x in data["passages"]]
    retrieved1 = V.papers_vs.get(
        ids=answer_ids, limit=1,
        include=["embeddings"], where={"n_contexts": {"$gt": 5}}
    )
    retrieved2 = V.papers_vs.similarity_search(
        data["query"], k=1, filter={"$and": [
            {"corpus_id": {"$nin": answer_ids}}, {"n_contexts": {"$gt": 5}}
        ]
        })
    retrieved2_id = retrieved2[0].metadata["corpus_id"]
    retrieved2 = V.papers_vs.get(ids=[retrieved2_id], include=["embeddings"])
    ortho = np.random.rand(query_embedding.shape[1])
    proj = (np.dot(ortho, query_embedding[0]) / np.dot(query_embedding[0], query_embedding[0])) * query_embedding[0]
    ortho = ortho - proj
    retrieved3 = V.papers_vs.similarity_search_by_vector(
        ortho, k=1, filter={"$and": [
            {"n_contexts": {"$gt": 5}},
            {"corpus_id": {"$nin": answer_ids + [retrieved2_id]}},
        ]}
    )
    retrieved3 = V.papers_vs.get(ids=[retrieved3[0].metadata["corpus_id"]], include=["embeddings"])

    cluster_centroids1, context_embeddings1, metadatas1, paper_embeddings1 = _extract_paper_info(cluster_id, retrieved1)
    cluster_centroids2, context_embeddings2, metadatas2, paper_embeddings2 = _extract_paper_info(cluster_id, retrieved2)
    cluster_centroids3, context_embeddings3, metadatas3, paper_embeddings3 = _extract_paper_info(cluster_id, retrieved3)

    tsne = TSNE()
    tsne_out = tsne.fit_transform(np.concatenate([
        query_embedding, paper_embeddings1, paper_embeddings2, paper_embeddings3,
        cluster_centroids1.values, cluster_centroids2.values, cluster_centroids3.values,
        context_embeddings1, context_embeddings2, context_embeddings3
    ], axis=0))
    all_legend_elements = []
    plt.scatter(tsne_out[0, 0], tsne_out[0, 1], s=300, marker="x", color="orange")
    color_scales = ["red", "green", "blue"]
    for i in range(3):
        plt.scatter(
            tsne_out[i + 1, 0], tsne_out[i + 1, 1], s=300, marker="^", color=color_scales[i]
        )
    handler_map = {}
    for c, l in zip(color_scales, ["pos.", "hard neg.", "easy neg."]):
        proxy = Rectangle((0, 0), 1, 0.5, label=l)
        handler_map[proxy] = GradientHandler(getattr(plt.cm, c.capitalize() + "s"))
        all_legend_elements.append(proxy)
    all_legend_elements.extend([
        Line2D([0], [0], marker="x", color="white", markersize=np.sqrt(300)),
        Line2D([0], [0], marker="x", linewidth=0, markerfacecolor="orange",
               markersize=np.sqrt(300), label="query", markeredgecolor="orange"),
        Line2D([0], [0], marker="^", linewidth=0, markeredgecolor="black", markerfacecolor="white",
               markersize=np.sqrt(300), label="paper")
    ])
    st = 4
    for centroid, color in zip(
            [cluster_centroids1, cluster_centroids2, cluster_centroids3], color_scales
    ):
        shape = centroid.shape[0]
        centroids = pd.DataFrame(tsne_out[st:st + shape], columns=["x", "y"])
        st += shape
        centroids["cluster"] = centroid.index.astype(int)
        sns.scatterplot(
            centroids, x="x", y="y", hue="cluster", s=100, legend=False, palette=color.capitalize() + "s",
        )
    all_legend_elements.append(
        Line2D([0], [0], marker="o", linewidth=0, markeredgecolor="black", markerfacecolor="white",
               markersize=10, label="cluster")
    )

    tsne_out = pd.DataFrame(tsne_out[st:], columns=["x", "y"])
    tsne_out["cluster"] = (metadatas1[cluster_id].tolist() + metadatas2[cluster_id].tolist() +
                           metadatas3[cluster_id].tolist())
    tsne_out = tsne_out.astype({"cluster": int})
    st = 0
    for shape, color in zip(
            [context_embeddings1.shape[0], context_embeddings2.shape[0], context_embeddings3.shape[0]],
            color_scales
    ):
        sns.scatterplot(
            tsne_out[st:st + shape], x="x", y="y", hue="cluster", s=10, palette=color.capitalize() + "s", legend=False
        )
        st += shape
    all_legend_elements.append(
        Line2D([0], [0], marker="o", linewidth=0, markeredgecolor="black", markerfacecolor="white",
               markersize=np.sqrt(10), label="context")
    )

    plt.xlabel("")
    plt.ylabel("")
    plt.legend(
        loc='center left', bbox_to_anchor=(1.0, 0.5), title=None,
        handles=all_legend_elements, frameon=False, labelspacing=1.5,
        handler_map=handler_map
    )
    plt.tight_layout()
    plt.savefig(f"temp/sample-emb-{idx}.pdf")


def _extract_paper_info(
        cluster_id: str, retrieved: dict[str, Document]
) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    retrieved_id = retrieved["ids"][0]
    paper_embeddings1 = np.array(retrieved["embeddings"][:1])
    contexts = V.citation_contexts_vs.get(
        where={"cited_corpus_id": retrieved_id}, include=["embeddings", "metadatas"]
    )
    metadatas = pd.DataFrame(contexts["metadatas"])
    context_embeddings = np.array(contexts["embeddings"])
    cluster_centroids = pd.concat({
        "meta": metadatas, "emb": pd.DataFrame(context_embeddings)
    }, axis=1).groupby([("meta", cluster_id)])["emb"].mean()["emb"]
    cluster_centroids.index.name = "cluster_id"
    return cluster_centroids, context_embeddings, metadatas, paper_embeddings1


def draw_retrieval(dataset: C.DATASET_NAME, model_alias: str = C.DEFAULT_EMBEDDING_ALIAS):
    initialize(
        dataset=dataset, do_embed=False, do_vectorstore=False
    )
    run_dir = C.retrieval_run_dir(dataset, model_alias, allow_legacy=True)
    scores = pd.read_csv(os.path.join(run_dir, "raw-scores.csv"))
    renames = {
        "doc-only": "Doc", "doc-cit": "Doc + Ctx",
        "kmeans-clusters-0.5-False": "Doc + KMeans",
        "hdbscan-clusters-0.5-False": "Doc + HDBSCAN",
    }
    scores["name"].replace(renames, inplace=True)
    metric_names = set()
    k_values = set()
    for c in scores.columns:
        if "@" in c:
            metric_name, k = c.split("@")
            metric_names.add(metric_name)
            k_values.add(k)
    for metric_name in metric_names:
        results = pd.DataFrame()
        results["src"] = scores["name"]
        for k in k_values:
            results[int(k)] = scores[f"{metric_name}@{k}"]
        results = results.melt(id_vars="src", var_name="k", value_name=metric_name)
        sns.lineplot(results, x="k", y=metric_name, hue="src", palette="twilight_shifted", )
        plt.xscale("log")
        plt.savefig(f"temp/{dataset}-retrieval-{metric_name}.png")
        plt.close()


def draw_distances(dataset: C.DATASET_NAME, limit: int):
    distances = _collect_distances(dataset, limit)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharex=True, sharey=True)
    hue_order = ["doc", "best ctx.", "best KM.", "rand ctx.", "rand KM."]
    name_map = {
        "neg": "hard neg.",
        "pos": "pos.",
        "rand": "rand. neg."
    }
    for ax, (doc_type, this_distances) in zip(axes[[1, 0, 2]], distances.groupby("doc")):
        sns.kdeplot(
            data=this_distances, x="distance", hue="target", ax=ax, fill=True, palette="twilight_shifted",
            hue_order=hue_order
        )
        means = this_distances.groupby("target")["distance"].mean()
        for i, k in enumerate(hue_order):
            ax.axvline(means[k], color=sns.color_palette("twilight_shifted", 5)[i], linestyle="--")
        print(doc_type, means)
        stds = this_distances.groupby("target")["distance"].std()
        print(doc_type, stds)
        ax.set_title(name_map[doc_type])
    plt.tight_layout(rect=[0.03, 0.03, 1, 0.95])
    plt.savefig("temp/emb-dist-dist.pdf")


@C.memory.cache
def _collect_distances(dataset: C.DATASET_NAME, limit: int) -> pd.DataFrame:
    initialize(
        dataset=dataset, do_embed=True, do_vectorstore=True
    )
    V.auxiliary_vs = Chroma(
        persist_directory=V.persistent_path,
        collection_name=f"{C.DATASET}-kmeans-clusters-0.0",
        embedding_function=V.citation_contexts_vs.embeddings
    )
    if V.auxiliary_vs._collection.count() == 0:
        raise RuntimeError("Incorrect auxiliary.")
    cluster_id = "cluster_id"
    data = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}-retrieval.jsonl"), split="train"
    )
    # compare to corpus: positive, hard negatives, random
    # query - doc, closest citation context, closest centroid
    distances = []
    pbar = tqdm(total=limit, desc="Collecting")
    acc = 0
    for item in data:
        query = item["query"]
        query_embeddings = V.papers_vs.embeddings.embed_query(query)
        query_embeddings_array = np.array(query_embeddings)
        positive_ids = [x["corpus_id"] for x in item["passages"]]
        positive_documents = V.papers_vs.get(
            ids=positive_ids, where={"n_contexts": {"$gt": 2}}, include=["embeddings"]
        )
        positive_ids = positive_documents["ids"]
        positive_embeddings = np.array(positive_documents["embeddings"])
        if len(positive_ids) == 0:
            continue
        negatives = V.papers_vs.similarity_search_by_vector(
            query_embeddings, k=len(positive_ids), filter={"$and": [
                {"n_contexts": {"$gt": 2}}, {"corpus_id": {"$nin": positive_ids}},
            ]}
        )
        negative_ids = [x.metadata["corpus_id"] for x in negatives]
        negative_embeddings = np.array(V.papers_vs.get(
            ids=negative_ids, include=["embeddings"]
        )["embeddings"])
        random = V.papers_vs.get(where={"$and": [
            {"n_contexts": {"$gt": 2}}, {"corpus_id": {"$nin": positive_ids + negative_ids}},
        ]}, include=["embeddings"], limit=len(positive_ids))
        random_ids = random["ids"]
        random_embeddings = np.array(random["embeddings"])

        distances.extend([
            _get_distances(query_embeddings_array, positive_embeddings, "pos", "doc"),
            _get_distances(query_embeddings_array, negative_embeddings, "neg", "doc"),
            _get_distances(query_embeddings_array, random_embeddings, "rand", "doc"),
        ])

        id_dict = {"pos": positive_ids, "neg": negative_ids, "rand": random_ids}
        for doc_type, doc_ids in id_dict.items():
            all_best_ctx_embeddings = []
            all_best_centroid_embeddings = []
            all_another_ctx_embeddings = []
            all_another_centroid_embeddings = []
            for doc_id in doc_ids:
                (ctx_embeddings, centroid_embeddings,
                 another_ctx_embeddings, another_centroid_embeddings) = _get_embeddings(query_embeddings, doc_id, cluster_id)
                all_best_ctx_embeddings.append(ctx_embeddings)
                all_best_centroid_embeddings.append(centroid_embeddings)
                all_another_ctx_embeddings.append(another_ctx_embeddings)
                all_another_centroid_embeddings.append(another_centroid_embeddings)
            all_best_ctx_embeddings = np.stack(all_best_ctx_embeddings)
            all_best_centroid_embeddings = np.stack(all_best_centroid_embeddings)
            all_another_ctx_embeddings = np.stack(all_another_ctx_embeddings)
            all_another_centroid_embeddings = np.stack(all_another_centroid_embeddings)
            distances.extend([
                _get_distances(query_embeddings_array, all_best_ctx_embeddings, doc_type, "best ctx."),
                _get_distances(query_embeddings_array, all_best_centroid_embeddings, doc_type, "best KM."),
                _get_distances(query_embeddings_array, all_another_ctx_embeddings, doc_type, "rand ctx."),
                _get_distances(query_embeddings_array, all_another_centroid_embeddings, doc_type, "rand KM."),
            ])

        acc += 1
        pbar.update()
        if acc > limit:
            break

    return pd.concat(distances, ignore_index=True)


def _get_distances(
        query: np.ndarray, target: np.ndarray,
        doc_type: Literal["pos", "neg", "rand"],
        target_type: Literal["doc", "best ctx.", "best KM.", "rand ctx.", "rand KM."]
) -> pd.DataFrame:
    return pd.DataFrame({
        "distance": pairwise_distances(query.reshape((1, -1)), target, metric="cosine")[0],
        "doc": doc_type,
        "target": target_type,
    })


def _get_embeddings(
        query_embeddings: List[float], paper_id: str, cluster_id_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    retrieved = V.citation_contexts_vs.similarity_search_by_vector(
        query_embeddings, filter={"cited_corpus_id": paper_id}, k=1
    )
    ctx_embeddings = V.citation_contexts_vs.get(
        ids=[retrieved[0].id], include=["embeddings"]
    )["embeddings"][0]

    retrieved_cluster = V.auxiliary_vs.similarity_search_by_vector(
        query_embeddings, filter={"cited_corpus_id": paper_id}, k=1
    )
    cluster_id = retrieved_cluster[0].metadata["cluster_id"]
    cluster_centroid = V.auxiliary_vs.get(
        ids=[retrieved_cluster[0].id], include=["embeddings"]
    )["embeddings"][0]

    another_sample = V.citation_contexts_vs.get(include=["embeddings", "metadatas"], where={"$and": [
        {"cited_corpus_id": {"$eq": paper_id}}, {cluster_id_name: {"$ne": cluster_id}}
    ]})
    another_ctx_embeddings = another_sample["embeddings"][0]
    another_cluster_id = another_sample["metadatas"][0][cluster_id_name]
    another_cluster_members = np.array(V.citation_contexts_vs.get(where={"$and": [
        {"cited_corpus_id": paper_id}, {cluster_id_name: another_cluster_id}
    ]}, include=["embeddings"])["embeddings"])
    another_cluster_centroid = another_cluster_members.mean(axis=0)
    return ctx_embeddings, cluster_centroid, another_ctx_embeddings, another_cluster_centroid


def _collect_n_contexts(item: Dict[str, Any]) -> Dict[str, Any]:
    n_contexts = len(item["contexts"])
    sentences_map = collections.defaultdict(list)
    for ctx in item["contexts"]:
        citing_id = ctx["paper_id"]
        sentences = ctx["context_sentences"]
        for sent in sentences:
            # if sent in sentences_map:
            #     from citeedge.utils.semantic import collect_paper_details
            #     this_paper = collect_paper_details(citing_id)
            #     other_papers = []
            #     for i in sentences_map[sent]:
            #         other_papers.append(collect_paper_details(i))
            #     print(this_paper)
            #     print(other_papers)
            #     raise ValueError(f"sentence: {sent}, {sentences_map[sent]}, {citing_id}")
            sentences_map[sent].append(citing_id)

    for sent, ids in sentences_map.items():
        if len(ids) > 3:
            print("sentence!!", sent)
            papers = []
            from citeedge.utils.semantic import collect_paper_details
            for i in ids:
                papers.append(collect_paper_details(i))
            print(papers)
            raise ValueError()
    #  - multiple groups in one sentence
    # - experiment section
    # - both
    # + co-citations in corpus
    # + co-citations unrestricted
    return {
        "baseline": n_contexts,
        "w/o multi groups": 1
    }


def sample_clusters(dataset: C.DATASET_NAME, idx: int):
    cluster_name = "kmeans"
    initialize(
        dataset=dataset, do_embed=True, do_vectorstore=True
    )
    all_doc_ids = V.papers_vs.get(
        include=[]
    )["ids"]
    retrieved_documents = V.papers_vs.get(
        include=["documents"],
        where={"corpus_id": {"$in": [idx]}}
    )
    document_ids = retrieved_documents["ids"]
    if len(document_ids) != 1:
        raise ValueError()
    documents = retrieved_documents["documents"]
    print(documents[0])

    citation_contexts = V.citation_contexts_vs.get(
        where={"cited_corpus_id": {"$in": document_ids}}, include=["metadatas", "documents"]
    )
    if not citation_contexts["ids"]:
        raise ValueError()
    metadatas = pd.DataFrame(citation_contexts["metadatas"])
    citation_documents = np.array(citation_contexts["documents"])
    for (paper_id, cluster_id), rows in metadatas.groupby(["cited_corpus_id", f"{cluster_name}_cluster_id"]):
        if cluster_id < 0:
            continue
        print("cited documents", int(cluster_id))
        print(citation_documents[rows.index])


def get_dataset_statistics(dataset: C.DATASET_NAME):
    initialize(
        dataset=dataset, do_embed=True, do_vectorstore=True
    )
    data = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}.jsonl"), split="train"
    )
    citation_stats = data.map(_collect_n_contexts, desc="Collect citation stats.").to_pandas()
    print(citation_stats)


def bubble_swap_count_perm(arr: np.ndarray) -> int:
    swaps = 0
    for i in range(len(arr)):
        for j in range(i + 1, len(arr)):
            if arr[i] > arr[j]:
                swaps += 1
    return swaps


def filter_cut(qrel: Dict[str, Dict[str, float]], weight, cut) -> Dict[str, Dict[str, float]]:
    return {
        qid: {did: s for did, s in scores.items() if weight[did] > cut}
        for qid, scores in qrel.items()
    }


def visualize_reranker(dataset: C.DATASET_NAME, idx: int, k: int = 1000, tails: List[str] = [
    'citation-contexts', 'kmeans-clusters-0.5', 'kmeans-clusters-0.0'
], k_values: List[int] = [5, 10, 20, 100, 1000], weight_cuts: List[float] = [0., 0.1, 0.2, 0.3, 0.4, 0.5]):
    initialize(
        dataset=dataset, do_embed=True, do_vectorstore=True
    )
    data = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}-retrieval.jsonl"), split="train"
    )[idx]
    query = data['query']
    with open("config/train.yaml", "r") as f:
        config = yaml.safe_load(f)
    groundtruth_metadatas = V.papers_vs.get(
        ids=[x["corpus_id"] for x in data["passages"]], include=["metadatas"]
    )["metadatas"]
    groundtruth_metadatas = pd.DataFrame(groundtruth_metadatas).set_index("corpus_id")
    max_units = config.get("retriever", {}).get("max_units", 500)
    groundtruth_weights = np.log(
        np.minimum(max_units, groundtruth_metadatas["n_contexts"]) + 1
    ) / np.log(max_units + 1)

    all_swaps = pd.DataFrame()
    metric_strings = set()
    metric_strings.add("ndcg_cut." + ",".join([str(k) for k in k_values]))
    metric_strings.add("map_cut." + ",".join([str(k) for k in k_values]))
    metric_strings.add("recall." + ",".join([str(k) for k in k_values]))
    metric_strings.add("P." + ",".join([str(k) for k in k_values]))
    qrel = {
        data["query_id"]: {
            item["corpus_id"]: int(item["score"]) for item in data["passages"]
        }
    }
    eval_comparison = {c: pd.DataFrame() for c in weight_cuts}

    for tail in tails:
        indexer = CiteEdgeChroma(
            persist_directory=V.persistent_path, collection_name=f"{dataset}-{tail}",
            embedding_function=V.citation_contexts_vs.embeddings,
            **config.get("retriever", {})
        )
        if indexer._collection.count() == 0:
            raise ValueError(f"Invalid name {tail}")
        documents = V.papers_vs.similarity_search_with_score(query, k)

        filter = None
        doc_retrieved_ids = V.papers_vs.get(
            ids=[doc.metadata["corpus_id"] for doc, _ in documents],
            where={"n_contexts": {"$gt": 1}}, include=[]
        )["ids"]
        doc_retrieved_ids = set(doc_retrieved_ids)
        scores = {}
        retrieved_ids = []
        all_retrieved_ids = set()
        while True:
            retrieved = V.Chroma.similarity_search_with_score(indexer, query, k, filter)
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
            query, k, {"corpus_id": {"$in": [*new_doc_ids]}} if new_doc_ids else None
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
            np.minimum(indexer.max_units, metadatas["n_contexts"]) + 1
        ) / np.log(indexer.max_units + 1)

        all_papers = V.papers_vs.get(ids=all_scores.index.tolist(), include=["embeddings"])
        embeddings = np.array(all_papers["embeddings"])
        ids = np.array(all_papers["ids"])
        embeddings = pd.DataFrame(embeddings, index=ids)
        new_scores = laplacian_rls_with_confidence(
            all_scores["doc_score"].values, all_scores["ctx_score"].dropna().values,
            all_scores["ctx_score"].notna().values,
            all_scores["weight"][all_scores["ctx_score"].notna()].values,
            embeddings.loc[all_scores.index].values,
            emb_weight=indexer.emb_weight, base_weight=indexer.base_weight, min_weight=indexer.min_weight,
            gamma=indexer.gamma, lambda_=indexer.lambda_
        )
        new_scores = pd.Series(new_scores, index=all_scores.index)
        all_scores.loc[new_scores.index, "new score"] = new_scores
        all_scores.loc[all_scores["ctx_score"].notna(), "ctx_rank"] = np.argsort(all_scores["ctx_score"].dropna())
        all_scores["ctx_rank"] *= all_scores.shape[0] / all_scores["ctx_score"].notna().sum()
        all_scores["new_rank"] = np.argsort(all_scores["new score"])
        all_scores["doc_rank"] = np.argsort(all_scores["doc_score"])
        sns.scatterplot(all_scores[["doc_score", "ctx_rank", "weight"]].rename(columns={"ctx_rank": "rank"}), x="doc_score", y="rank", hue="weight", s=10, palette="Reds", edgecolor='none')
        sns.scatterplot(all_scores[["doc_score", "new_rank", "weight"]].rename(columns={"new_rank": "rank"}), x="doc_score", y="rank", hue="weight", s=10, palette="Blues", edgecolor='none')
        ax = sns.scatterplot(all_scores[["doc_score", "doc_rank", "weight"]].rename(columns={"doc_rank": "rank"}), x="doc_score", y="rank", hue="weight", s=10, palette="Greens", edgecolor='none')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', borderaxespad=0)
        plt.tight_layout()
        plt.savefig(f"temp/laplsr/{dataset}-{idx}-{tail}.png")
        plt.close()

        filtered_scores = all_scores[all_scores["ctx_score"].notna()].sort_values("doc_score")
        all_swaps.loc[tail, "reranked"] = bubble_swap_count_perm(np.argsort(filtered_scores["new score"].values))
        all_swaps.loc[tail, "ctx"] = bubble_swap_count_perm(np.argsort(filtered_scores["ctx_score"].values))
        all_swaps.loc[tail, "rand"] = bubble_swap_count_perm(np.random.permutation(filtered_scores.shape[0]))

        query_id = data["query_id"]
        doc_results = {
            query_id: all_scores["doc_score"].to_dict()
        }
        ctx_results = {
            query_id: all_scores[all_scores["ctx_score"].notna()]["ctx_score"].to_dict()
        }
        reranked_results = {
            query_id: all_scores["new score"].to_dict()
        }

        for cut in weight_cuts:
            filtered_qrel = filter_cut(qrel, groundtruth_weights, cut)
            evaluator = RelevanceEvaluator(filtered_qrel, metric_strings)
            doc_scores = evaluator.evaluate(filter_cut(doc_results, all_scores["weight"], cut))[query_id]
            evaluator = RelevanceEvaluator(filtered_qrel, metric_strings)
            ctx_scores = evaluator.evaluate(filter_cut(ctx_results, all_scores["weight"], cut))[query_id]
            evaluator = RelevanceEvaluator(filtered_qrel, metric_strings)
            reranked_scores = evaluator.evaluate(filter_cut(reranked_results, all_scores["weight"], cut))[query_id]
            combined_scores = {"doc": doc_scores, "ctx": ctx_scores, "reranked": reranked_scores}
            for k in k_values:
                for setting, scores in combined_scores.items():
                    eval_comparison[cut].loc[f"{tail}:{setting}", f"NDCG@{k}"] = scores["ndcg_cut_" + str(k)]
                    eval_comparison[cut].loc[f"{tail}:{setting}", f"MAP@{k}"] = scores["map_cut_" + str(k)]
                    eval_comparison[cut].loc[f"{tail}:{setting}", f"Recall@{k}"] = scores["recall_" + str(k)]
                    eval_comparison[cut].loc[f"{tail}:{setting}", f"P@{k}"] = scores["P_" + str(k)]

    print(all_swaps)
    all_swaps.to_csv(f"temp/laplsr/{dataset}-{idx}-all-swaps.csv", index_label="model")
    for cut, scores in eval_comparison.items():
        print(f"Cut {cut}")
        print(scores)


def trend_n_ctx(
        dataset: C.DATASET_NAME, k_values: List[int] = [5, 10, 20, 100, 200],
        min_ctx: List[int] = [0, 1, 5, 10, 25, 50, 100], batch_size: int = 5000,
        model_alias: str = C.DEFAULT_EMBEDDING_ALIAS,
):
    initialize(dataset, do_embed=False, do_vectorstore=True)
    groundtruth_metadatas = V.papers_vs.get(
        include=["metadatas"]
    )["metadatas"]
    groundtruth_metadatas = pd.DataFrame(groundtruth_metadatas).set_index("corpus_id")
    paper_n_contexts = groundtruth_metadatas["n_contexts"]
    print("Average ctx.", paper_n_contexts.mean(), paper_n_contexts.shape)
    for c in min_ctx:
        print("Cut", c, (paper_n_contexts > c).mean(), paper_n_contexts[paper_n_contexts > c].mean())

    features = Features({
        "query_id": Value("string"),
        "passages": FList({
            "corpus_id": Value("string"),
            "score": Value("float32")
        })
    })
    groundtruth_features = features.copy()
    groundtruth_features["query"] = Value("string")
    groundtruth = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}-retrieval.jsonl"), split="train",
        features=groundtruth_features
    ).sort("query_id")
    run_dir = C.retrieval_run_dir(dataset, model_alias, allow_legacy=True)
    all_scores, summary_scores = _compute_retrieval_score(
        batch_size, dataset, features, groundtruth, k_values, min_ctx, paper_n_contexts, run_dir
    )

    for mname, mvalues in all_scores.items():
        for k, per_kvalues in mvalues.items():
            for cut, cvalues in per_kvalues.items():
                for model_name, values in cvalues.items():
                    cnts = np.array([x[1] for x in values])
                    scores = np.array([x[0] for x in values])
                    score = (scores * (cnts / cnts.sum())).sum()
                    summary_scores[mname][k].loc[model_name, cut] = score

    for mname, mvalues in summary_scores.items():
        fig, axes = plt.subplots(nrows=1, ncols=len(k_values), figsize=(15, 2.5), sharex=True)
        for (k, values), ax in zip(mvalues.items(), axes):
            # print("scores", mname, k)
            # print(values)
            values = values.reset_index(drop=False).rename(columns={"index": "model"}).melt(
                id_vars=["model"], var_name="min ctx.", value_name=mname
            )
            sns.lineplot(
                values, x="min ctx.", y=mname, hue="model", ax=ax,
                palette=sns.color_palette("twilight_shifted", n_colors=values["model"].nunique()),
                marker="o", markers=True, markersize=5
            )
            ax.set_xscale('function', functions=(np.log1p, np.expm1))
            ax.set_title(f"{mname}@{k}")

        handles, labels = axes[-1].get_legend_handles_labels()
        for ax in axes:
            ax.legend_.remove()
        fig.legend(
            handles, labels, loc='center left', bbox_to_anchor=(0.88, 0.5),
            title="Model", frameon=False
        )

        fig.tight_layout(rect=(0, 0, 0.9, 1))
        fig.savefig(f"temp/{dataset}-ctx-trend-{mname}.pdf")


@C.memory.cache
def _compute_retrieval_score(batch_size: int, dataset: Literal["nfcorpus", "train"], features: Features,
                             groundtruth: Dataset, k_values: List[int], min_ctx: List[int],
                             paper_n_contexts: pd.Series, run_dir: str) -> Tuple[
        Dict[str, Dict[int, Dict[int, Dict[str, List[Tuple[float, int]]]]]], Dict[str, Dict[int, pd.DataFrame]]]:
    metric_names = {
        "NDCG": "ndcg_cut", "MAP": "map_cut", "Recall": "recall", "P": "P"
    }
    metric_strings = set()
    for v in metric_names.values():
        metric_strings.add(v + "." + ",".join([str(k) for k in k_values]))

    all_scores = {
        mname: {k: {cut: collections.defaultdict(list) for cut in min_ctx} for k in k_values} for mname in metric_names
    }
    summary_scores = {mname: {k: pd.DataFrame() for k in k_values} for mname in metric_names}
    file_to_model_name = {
        "doc-only": "Doc",
        "doc-cit-cad8025229ce4ce451b9363d8125a1e11752c93134f122d27426987f": "Doc + ctx.",
        "kmeans-clusters-0.0-cad8025229ce4ce451b9363d8125a1e11752c93134f122d27426987f": "Doc + KM."
    }

    for file in os.listdir(run_dir):
        if not file.endswith(".jsonl"):
            continue
        if file[:-9] not in file_to_model_name:
            continue

        predictions = load_dataset(
            "json", data_files=os.path.join(run_dir, file),
            split="train", features=features
        ).sort("query_id")
        pbar = tqdm(desc=f"Evaluating {dataset} {file}", total=len(groundtruth) * len(min_ctx))
        for st in range(0, len(groundtruth), batch_size):
            qrel = {}
            batch_groundtruth = groundtruth[st:st + batch_size]
            for query_id, passages in zip(batch_groundtruth["query_id"], batch_groundtruth["passages"]):
                qrel[query_id] = {
                    item["corpus_id"]: int(item["score"]) for item in passages
                }
            results = {}
            batch_predictions = predictions[st:st + batch_size]
            for query_id, passages in zip(batch_predictions["query_id"], batch_predictions["passages"]):
                max_score = np.max([s["score"] for s in passages])
                if max_score > 1:
                    max_score = max_score + 1
                else:
                    max_score = 1
                results[query_id] = {
                    passage["corpus_id"]: (max_score - passage["score"]) / max_score for passage in passages
                }
            if {*qrel.keys()} != {*results.keys()}:
                raise ValueError("Queries IDS different.")

            for cut in min_ctx:
                filtered_qrel = filter_cut(qrel, paper_n_contexts, cut)
                filtered_qrel = {k: v for k, v in filtered_qrel.items() if len(v) > 0}
                evaluator = RelevanceEvaluator(filtered_qrel, metric_strings)
                eval_scores = evaluator.evaluate(filter_cut(results, paper_n_contexts, cut))
                this_scores = {mname: {k: [] for k in k_values} for mname in metric_names}
                this_cnt = 0

                for query_id, query_scores in eval_scores.items():
                    for k in k_values:
                        for mname, other_name in metric_names.items():
                            this_scores[mname][k].append(query_scores[f"{other_name}_{k}"])
                    this_cnt += 1
                    pbar.update()

                for mname, mvalues in this_scores.items():
                    for k, values in mvalues.items():
                        all_scores[mname][k][cut][file_to_model_name[file[:-9]]].append((np.mean(values), this_cnt))
    return all_scores, summary_scores


def _sample_cnts(n):
    if n is None:
        zn = cnts.shape[0]
    else:
        zn = n
    zeros = np.zeros((int(np.round(zn*0.429)),))
    if n is None:
        others = cnts
    else:
        others = np.random.choice(cnts, size=n-zeros.shape[0])
    return np.concatenate([zeros, others])


@C.memory.cache
def _fit_lognormal(n, min_val):
    arr = _sample_cnts(n).clip(min=min_val)
    shape, loc, scale = stats.lognorm.fit(arr)
    d, p = stats.kstest(arr, "lognorm", args=(shape, loc, scale))
    if p > 0.05:
        raise ValueError("lognormal")
    return shape, loc, scale, p


@C.memory.cache
def _compute_expression(r, s, mu, sigma, b, num_samples=100000):
    X = np.random.normal(loc=mu, scale=sigma, size=num_samples)
    log_terms = np.exp(X) * np.log(1 - s)
    max_log = np.max(log_terms)
    log_expectation = max_log * np.log(np.mean(np.exp(log_terms - max_log)))
    log_numerator = b * np.log(1 - s) + log_expectation
    result = 1 + (r-1) * np.exp(log_numerator)
    return result


@C.memory.cache
def _find_p_of(n):
    s, l, sc, pv = _fit_lognormal(None, n)
    a = _compute_expression(0.7, 0.1, np.log(sc), s, l)
    return (a - 0.7) / 0.3, s, l, sc, a, pv


def trend_ap(dataset):
    global cnts
    initialize("nfcorpus", do_embed=False, do_vectorstore=False, do_s2orc_corpus=False)
    all_cnts = pd.read_csv(os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv")).set_index("index")["ctx-count"]
    data = load_dataset(
        "json", data_files=os.path.join(C.DATA_DIR, f"{dataset}-retrieval.jsonl"), split="train"
    ).map(lambda item: {"n_ctx": all_cnts[item["semantic_id"]] if "semantic_id" in item else 0}).to_pandas()["n_ctx"]
    cnts = data.values
    ns = np.concatenate([np.arange(10), (np.arange(9) + 1) * 10, (np.arange(9) + 1) * 100])
    ps = []
    ss = []
    ls = []
    scs = []
    a_s = []
    nas = []
    for n in ns:
        p, s, l, sc, a, pv = _find_p_of(n)
        ps.append(p)
        ss.append(s)
        ls.append(l)
        scs.append(sc)
        a_s.append(a)
        nas.append(p + (1-p)*0.7)

        if n in {0, 5, 10, 100}:
            print("Min val", n)
            print("Got", p, s, l, np.log(sc), a, pv)

    ns = np.asarray(ns, dtype=np.float32)
    ps = np.asarray(ps, dtype=np.float32)
    plt.rcParams["figure.figsize"] = (4, 4)
    sns.lineplot(x=np.log1p(ns), y=ps, palette="twilight_shifted", marker="o", markers=True, markersize=5)
    plt.gca().xaxis.set_major_formatter(FuncFormatter(lambda val, _: f"{int(np.expm1(val))}"))
    plt.xticks()
    plt.xlabel("min K")
    plt.ylabel("p")
    plt.tight_layout()
    plt.savefig("temp/ap.pdf")
    plt.close()

    ps = np.linspace(0, 1, 100)
    ns = [0, 2, 5, 10, 100]
    df = pd.DataFrame({"p": ps, "no ctx.": ps + (1 - ps) * 0.7})
    for n in ns:
        p, s, l, sc, a, pv = _find_p_of(n)
        df[str(n)] = ps + (1 - ps) * a
    sns.lineplot(
        df.drop(columns=["no ctx."]).melt(id_vars="p", var_name="min K", value_name="A"), x="p", y="A", hue="min K",
        palette="twilight_shifted"
    )
    sns.lineplot(df, x="p", y="no ctx.", color="black", linestyle=":", label="no ctx.")
    plt.tight_layout()
    plt.savefig("temp/As.pdf")


if __name__ == "__main__":
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.size"] = 14
    # draw_one("nfcorpus")
    # draw_retrieval("nfcorpus")
    # draw_distances(dataset="nfcorpus", limit=30)
    # get_dataset_statistics("nfcorpus")
    # sample_clusters("nfcorpus", 1)
    # visualize_reranker("nfcorpus", 20)
    # trend_n_ctx("nfcorpus")
    cnts = None
    trend_ap(dataset="nfcorpus")
