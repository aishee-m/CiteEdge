import gzip
import json
import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from sklearn.cluster import KMeans
from transformers import AutoConfig, AutoTokenizer

from ..utils import const as C, embed as E


def preprocess(example: Dict[str, Any], n_clusters: int = 5, **kwargs) -> Dict[str, Any]:
    paper_id = example["index"]
    with open(os.path.join(C.S2ORC_DIR, "by-id", "papers", f"{paper_id}.json"), "r") as f:
        paper = json.load(f)
    out = {
        "paper_id": paper_id, "title": paper["title"], "abstract": paper["abstract"]
    }
    all_contexts = load_dataset(
        "json", data_files=[os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{paper_id}.jsonl")], split="train"
    ).to_pandas()
    all_sentences = []
    other_papers = []
    other_paper_ids = []
    for sid in all_contexts["citing_sentence_id"]:
        with open(os.path.join(C.S2ORC_DIR, "by-id", "sentences", f"{sid}.json"), "r") as f:
            sentence_info = json.load(f)
        sentence = sentence_info["sentence"]
        all_sentences.append(sentence)

        other_paper_id = sentence_info["paper_id"]
        with open(os.path.join(C.S2ORC_DIR, "by-id", "papers", f"{other_paper_id}.json"), "r") as f:
            other_paper = json.load(f)
        other_papers.append(other_paper["title"] + ". " + other_paper["abstract"])
        other_paper_ids.append(other_paper_id)

    out["contexts"] = out

    embeddings = np.array(E.embeddings.embed_documents([
        paper["title"] + ". " + paper["abstract"], *all_sentences, *other_papers
    ]))
    kmeans = KMeans(n_clusters=n_clusters, **kwargs)
    kmeans.fit(embeddings[1:len(all_sentences) + 1])
    out["ctx-labels"] = kmeans.labels_
    out["cluster-embeddings"] = kmeans.cluster_centers_
    out["ctx-embeddings"] = embeddings[1:len(all_sentences) + 1]
    out["embeddings"] = embeddings[0]
    out["ctx-paper-embeddings"] = embeddings[len(all_sentences) + 1:]
    out["ctx-paper-ids"] = other_paper_ids
    return out


class Collator:
    def __init__(
            self, model: str = "allenai/scibert_scivocab_uncased", n_clusters: int = 5, scale: float = 2,
            pad_scale: float = .01, max_cluster_size: int = 100, sample_ratio: float = 0.5, **kwargs
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.n_clusters = n_clusters
        self.scale = scale
        self.pad_scale = pad_scale
        self.max_cluster_size = max_cluster_size
        self.sample_ratio = sample_ratio
        config = AutoConfig.from_pretrained(model)
        if hasattr(config, "max_position_embeddings"):
            self._max_len = config.max_position_embeddings - self.n_clusters
        else:
            raise ValueError("No max length available.")
        self._kmeans_args = kwargs
        self._citation_counts = pd.read_csv(os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv"))["ctx-count"].values

    def _sample_n_contexts(self, n: int) -> np.ndarray:
        zero_ratio = 0.42850828  # Collected from actual S2ORC statistics
        non_zero_mask = np.random.random(n) >= zero_ratio
        sampled_n_contexts = np.zeros(n, dtype=np.int32)
        sampled_n_contexts[non_zero_mask] = np.random.choice(self._citation_counts, size=non_zero_mask.sum())
        return sampled_n_contexts

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        n_contexts = self._sample_n_contexts(len(batch))
        texts = []
        text_embeddings = []
        input_cluster_embeddings = torch.normal(
            mean=0, std=self.pad_scale, size=(len(batch), self.n_clusters, E.embed_size)
        )
        actual_cluster_embeddings = torch.empty(len(batch), self.n_clusters, E.embed_size)
        context_embeddings = torch.zeros(len(batch), self.n_clusters, self.max_cluster_size, E.embed_size)
        other_paper_embeddings = torch.zeros(len(batch), self.n_clusters, self.max_cluster_size, E.embed_size)
        context_sizes = torch.zeros(len(batch), self.n_clusters, dtype=torch.long)
        other_paper_sizes = torch.zeros(len(batch), self.n_clusters, dtype=torch.long)

        for (i, item), n_c in zip(enumerate(batch), n_contexts):
            texts.append(item["title"] + ". " + item["abstract"])
            text_embeddings.append(torch.from_numpy(item["embeddings"]))
            if n_c == 1:
                selected_context = np.random.randint(low=0, high=len(item["contexts"]))
                ctx_embedding = item["ctx-embeddings"][selected_context]
                active_id = np.random.randint(low=0, high=self.n_clusters)
                input_cluster_embeddings[i][active_id] = ctx_embedding
            elif n_c > 1:
                selected_contexts = np.random.permutation(len(item["contexts"]))[:n_c]
                ctx_embeddings = item["ctx-embeddings"][selected_contexts]
                n_clusters = min(int(np.round(np.sqrt(n_c) * self.scale)), n_c, self.n_clusters)
                kmeans = KMeans(n_clusters=n_clusters, **self._kmeans_args)
                kmeans.fit(ctx_embeddings)
                active_ids = np.random.permutation(self.n_clusters)[:n_clusters]
                input_cluster_embeddings[i][active_ids] = torch.from_numpy(kmeans.cluster_centers_)

            actual_cluster_embeddings[i] = torch.from_numpy(item["cluster-embeddings"])
            labels = item["ctx-labels"]
            context_maintained: np.ndarray = np.random.random(labels.shape[0]) < self.sample_ratio
            other_paper_maintained: np.ndarray = np.random.random(labels.shape[0]) < self.sample_ratio
            other_paper_ids = np.array(item["other-paper-ids"])
            other_paper_maintained[other_paper_ids == item["paper_id"]] = False
            for label_id in np.unique(labels):
                label_mask: np.ndarray = labels == label_id
                cluster_context_size = context_maintained[label_mask].sum()
                if cluster_context_size > self.max_cluster_size:
                    ctx_ids = np.nonzero(label_mask & context_maintained)[0]
                    ctx_ids = np.random.choice(ctx_ids, size=self.max_cluster_size, replace=False)
                    context_embeddings[i, label_id] = torch.from_numpy(
                        item["ctx-embeddings"][ctx_ids]
                    )
                    context_sizes[i, label_id] = self.max_cluster_size
                else:
                    context_embeddings[i, label_id, :cluster_context_size] = torch.from_numpy(
                        item["ctx-embeddings"][label_mask & context_maintained]
                    )
                    context_sizes[i, label_id] = cluster_context_size

                maintained_ids = np.nonzero(label_mask & other_paper_maintained)[0]
                cluster_other_paper_ids = other_paper_ids[label_mask & other_paper_maintained]
                cluster_other_paper_ids, in_group_indices = np.unique(cluster_other_paper_ids, return_index=True)
                maintained_ids = maintained_ids[in_group_indices]
                if maintained_ids.shape[0] > self.max_cluster_size:
                    maintained_ids = np.random.choice(maintained_ids, size=self.max_cluster_size, replace=False)
                other_paper_embeddings[i, label_id, :maintained_ids.shape[0]] = torch.from_numpy(
                    item["ctx-paper-embeddings"][maintained_ids]
                )
                other_paper_sizes[i, label_id] = maintained_ids.shape[0]

        tokenized = self.tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt", max_length=2048, return_length=True
        )
        input_ids = []
        attention_mask = []
        for ii, am, l in zip(tokenized.input_ids, tokenized.attention_mask, tokenized.length):
            if l <= self._max_len:
                input_ids.append(ii[:self._max_len])
                attention_mask.append(am[:self._max_len])
            else:
                st = np.random.randint(low=0, high=l - self._max_len + 1)
                input_ids.append(ii[st:st + self._max_len])
                attention_mask.append(am[st:st + self._max_len])

        return {
            "input_cluster_emb": input_cluster_embeddings,  # B, K, E
            "input_ids": torch.stack(input_ids),  # B, L
            "attention_mask": torch.stack(attention_mask),  # B, L
            "paper_emb": torch.stack(text_embeddings),  # B, E
            "other_paper_emb": other_paper_embeddings,  # B, K, M, E
            "other_paper_sizes": other_paper_sizes,  # B, K
            "context_emb": context_embeddings,  # B, K, M, E
            "context_sizes": context_sizes,  # B, K
            "cluster_emb": actual_cluster_embeddings  # B, K, E
        }


def prepare_dataset(min_ctx: int = 100, n_clusters: int = 5, **kwargs) -> Dataset:
    dataset = load_dataset(
        "csv", data_files=os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv"), split="train", streaming=True
    ).filter(lambda item: item["ctx-count"] >= min_ctx).map(
        lambda item: preprocess(item, nclusters=n_clusters, **kwargs)
    )
    try:
        with gzip.open(os.path.join(C.DATA_DIR, f"pre-train-data-{E.embeddings.alias}.jsonl.gz"), "wt") as f:
            for item in dataset:
                json.dump(item, f)
                f.write("\n")
    except Exception as e:
        os.remove(os.path.join(C.DATA_DIR, f"pre-train-data-{E.embeddings.alias}.jsonl.gz"))
        raise e
    return dataset
