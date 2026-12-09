import json
import os
import sys
from typing import Any, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_chroma.vectorstores import DEFAULT_K
from pyserini.index.lucene import LuceneIndexReader
from torch_geometric.nn import TransformerConv
from tqdm import tqdm

if sys.path[0].endswith('baselines'):
    sys.path.insert(0, os.path.dirname(sys.path[0]))

from citeedge import initialize
from citeedge.utils import vstore as V, const as C, embed as E


class GraphTransformer(nn.Module):
    def __init__(self, in_dim, hidden_dim=1024, heads=4, layers=2):
        super().__init__()
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        self.layers.append(TransformerConv(in_dim, hidden_dim // heads, heads=heads))
        for _ in range(layers - 1):
            self.layers.append(TransformerConv(hidden_dim, hidden_dim // heads, heads=heads))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x, edge_index, delta_q, alpha):
        h = x
        for conv, norm in zip(self.layers, self.norms):
            old_h = h
            h = conv(h, edge_index, edge_attr=alpha)
            h *= delta_q[edge_index[1]].view(-1, 1)
            h = norm(h + old_h)
        return h  # [num_nodes, hidden_dim]


class DenseEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=1024):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
    def forward(self, x):
        return self.mlp(x)


class GraphRetriever(nn.Module):
    def __init__(self, emb_dim=E.embed_size, graph_hidden=1024):
        super().__init__()
        self.dense_encoder = DenseEncoder(emb_dim, graph_hidden)
        self.graph_encoder = GraphTransformer(in_dim=graph_hidden)
        self.mlp_phi = nn.Sequential(
            nn.Linear(graph_hidden, 512),
            nn.ReLU(),
            nn.Linear(512, 1)
        )
        self.sparse_reader = LuceneIndexReader(os.path.join(C.S2ORC_DIR, "bm25-index"))

    def forward(self, query: str, nodes: List[str], edge_index: torch.Tensor):
        # nodes by indexes
        delta_q = torch.zeros(len(nodes), dtype=torch.float32, device=edge_index.device)
        for j, node in enumerate(nodes):
            delta_q[j] = self.sparse_reader.compute_query_document_score(node, query)

        if self.training:
            texts = []
            for node in nodes:
                texts.append(V.s2orc_corpus_bm25.doc(node).raw())
            embeddings = torch.tensor(
                E.embeddings.embed_documents(texts), dtype=torch.float32, device=edge_index.device
            )
        else:
            retrieved_embeddings = V.papers_vs.get(include=["embeddings"], ids=nodes)
            id_to_emb = {
                i: emb for i, emb in zip(retrieved_embeddings["ids"], retrieved_embeddings["embeddings"])
            }
            embeddings = torch.tensor([
                id_to_emb[i] for i in nodes
            ], dtype=torch.float32, device=edge_index.device)
        src, dst = edge_index
        diff = embeddings[src] - embeddings[dst]
        alpha = self.mlp_phi(diff)

        h_graph = self.graph_encoder(embeddings, edge_index, alpha=alpha, delta_q=delta_q)
        q_dense = torch.tensor(E.embeddings.embed_query(query), dtype=torch.float32, device=edge_index.device)
        scores = (h_graph * q_dense).sum(dim=1)
        return scores


def build_training_samples():
    """
    Build dataset for training GraphRetriever from a single graph.
    Returns list of dicts:
        {query, nodes, edge_index, label}
    """
    paper_ids = {x[:-5] for x in os.listdir(os.path.join(C.S2ORC_DIR, "by-id", "papers"))}
    all_results = []

    for paper_id in paper_ids:
        nodes = {paper_id}
        edges = []
        citations = []
        with open(os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{paper_id}.jsonl"), "r") as f:
            for line in f.readlines():
                citation = json.loads(line)
                citing_paper_id = citation["citing_paper_id"]
                nodes.add(citing_paper_id)
                edges.append((paper_id, citing_paper_id))
                if citing_paper_id in paper_ids:
                    citations.append(citation)
                    with open(os.path.join(
                            C.S2ORC_DIR, "by-id", "citations", f"{citing_paper_id}.jsonl"
                    ), "r") as f2:
                        for other_line in f2.readlines():
                            other_citation = json.loads(other_line)
                            other_citing_paper_id = other_citation["citing_paper_id"]
                            if other_citing_paper_id in paper_ids:
                                nodes.add(other_citing_paper_id)
                                edges.append((citing_paper_id, other_citing_paper_id))

        nodes = list(nodes)
        node_to_id = {n: i for i, n in enumerate(nodes)}
        edge_index = []
        for src, dst in edges:
            edge_index.append([node_to_id[src], node_to_id[dst]])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t()
        label = node_to_id[paper_id]
        for citation in citations:
            query = citation["sentence"]
            all_results.append({
                "query": query, "nodes": nodes, "edges": edge_index, "label": label
            })

    return all_results


def train_cgrag():
    train_data = build_training_samples()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphRetriever().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)

    pbar = tqdm(total=len(train_data) * 50, desc="Training")
    for epoch in range(50):
        model.train()
        perm = np.random.permutation(len(train_data))
        for st in range(0, len(train_data), 64):
            all_logits = []
            all_labels = []
            for i in perm[st:st + 64]:
                query = train_data[i]["query"]
                nodes = train_data[i]["nodes"]
                edges = train_data[i]["edges"]
                label = train_data[i]["label"]
                logits = model(query, nodes, edges)
                all_logits.append(logits)
                all_labels.append(label)

            max_nodes = max(log.size() for log in all_logits)
            padded_logits = torch.zeros(len(all_logits), max_nodes, dtype=torch.float32, device=device)
            for i, log in enumerate(all_logits):
                padded_logits[i, :log.size(0)] = log
            all_labels = torch.tensor(all_labels).to(device)
            loss = criterion(padded_logits, all_labels)
            loss.backward()
            optimizer.step()
            pbar.update(len(all_logits))
            pbar.set_postfix(loss=loss.item(), epoch=epoch)

    os.makedirs(os.path.join(C.S2ORC_DIR, "cgrag"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(C.OUT_DIR, "cgrag", "pretrained.pt"))


class CGRAGChroma(Chroma):
    def __init__(self, *args, nodes, edges, **kwargs):
        super().__init__(*args, **kwargs)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = GraphRetriever().to(device)
        self.model.load_state_dict(torch.load(os.path.join(C.OUT_DIR, "cgrag", "pretrained.pt")))
        self.model.eval()
        self.nodes = nodes
        self.edges = edges
        self.node_id_to_idx = {d: i for i, d in enumerate(nodes)}
        self.device = device

    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: Optional[dict[str, str]] = None,  # noqa: A002
        where_document: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        scores = self.model(query, self.nodes, self.edges)
        topk_values, topk_indices = torch.topk(scores, k=k, dim=0)
        document_ids = [self.nodes[i.item()] for i in topk_indices]

        documents = self.get_by_ids(document_ids)
        documents = {doc.id: doc for doc in documents}
        results = []
        for v, i in zip(topk_values, document_ids):
            results.append((documents[i], v))
        return results

    @classmethod
    def initialize_cgrag_chroma(cls, batch_size: int = 200) -> "CGRAGChroma":
        device =torch.device("cuda" if torch.cuda.is_available() else "cpu")
        all_doc_ids = V.papers_vs.get(
            include=[]
        )["ids"]
        doc_id_to_index = {d: i for i, d in enumerate(all_doc_ids)}
        all_corpus_ids = {}
        pbar = tqdm(total=len(all_doc_ids), desc="Collecting semantic IDs")
        for st in range(0, len(all_doc_ids), batch_size * 10):
            retrieved_documents = V.papers_vs.get(
                include=["metadatas"],
                where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
            )
            for did, meta in zip(retrieved_documents["ids"], retrieved_documents["metadatas"]):
                semantic_id = meta["semantic_id"]
                if semantic_id is not None:
                    all_corpus_ids[semantic_id] = did
            pbar.update(len(retrieved_documents["ids"]))

        edges = []
        all_edges = set()
        pbar = tqdm(total=len(all_doc_ids), desc="Constructing Graph")
        for st in range(0, len(all_doc_ids), batch_size):
            retrieved_documents = V.papers_vs.get(
                include=["metadatas"],
                where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
            )
            for did, meta in zip(retrieved_documents["ids"], retrieved_documents["metadatas"]):
                semantic_id = meta["semantic_id"]
                edge_path = os.path.join(C.S2ORC_DIR, "by-id", "citations", f"{semantic_id}.jsonl")
                if not os.path.exists(edge_path):
                    continue
                with open(edge_path, "r") as f:
                    for line in f.readlines():
                        citation = json.loads(line)
                        citing_id = citation["citing_id"]
                        if citing_id in all_corpus_ids:
                            this_edge = doc_id_to_index[did], doc_id_to_index[all_corpus_ids[citing_id]]
                            if this_edge in all_edges:
                                continue
                            edges.append(this_edge)
                            all_edges.add(this_edge)
                pbar.update()

        edges = torch.tensor(edges, device=device)
        graph_info = {"nodes": len(all_corpus_ids), "edges": len(edges)}
        with open(os.path.join(C.OUT_DIR, "cgrag", f"graph-{C.DATASET}.json"), "w") as f:
            json.dump(graph_info, f, indent=2)

        return cls(nodes=all_doc_ids, edges=edges)


if __name__ == "__main__":
    with open("config/llm_config.yaml", "r") as f:
        llm_config = yaml.safe_load(f)
    initialize(
        do_embed=True, do_s2orc_corpus=True, do_vectorstore=True,
        embed_args={k: v for k, v in llm_config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
    )
    train_cgrag()
