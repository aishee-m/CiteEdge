import json
import os
import sys
from typing import List, Set, Optional, Any

import numpy as np
import torch
import torch.nn as nn
import yaml
from datasets import load_dataset
from langchain.schema import Document
from langchain_chroma import Chroma
from langchain_chroma.vectorstores import DEFAULT_K
from tqdm import tqdm

if sys.path[0].endswith('baselines'):
    sys.path.insert(0, os.path.dirname(sys.path[0]))

from citeedge import initialize
from citeedge.utils import vstore as V, const as C, embed as E


class GraphRetriever(nn.Module):
    def __init__(self, hidden_size: int = 512):
        super(GraphRetriever, self).__init__()
        self.query_proj = nn.Linear(E.embed_size, hidden_size)
        self.core_proj = nn.Linear(E.embed_size, hidden_size)
        self.neighbor_proj = nn.Linear(E.embed_size, hidden_size, bias=False)
        self.pseudo_query_proj = nn.Sequential(
            nn.Linear(E.embed_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.during_training = True

    def forward(self, query: List[str], nodes: List[str], neighbors: List[List[str]]):
        if query is not None:
            if self.during_training:
                texts = []
                for q in query:
                    texts.append(V.s2orc_corpus_bm25.doc(q).raw())
                query = texts
            raw_query = torch.tensor(E.embeddings.embed_documents(query), dtype=torch.float32, device=self.device)
            query = self.query_proj(raw_query)
        else:
            raw_query = None
            
        if nodes is not None:
            if self.during_training:
                texts = []
                for node in nodes:
                    texts.append(V.s2orc_corpus_bm25.doc(node).raw())
                for n in neighbors:
                    for x in n:
                        texts.append(V.s2orc_corpus_bm25.doc(x).raw())
                embeddings = torch.tensor(
                    E.embeddings.embed_documents(texts), dtype=torch.float32, device=self.device
                )
                neighbor_embeddings = embeddings[len(nodes):].split([len(x) for x in neighbors])
                embeddings = embeddings[:len(nodes)]
            else:
                all_node_ids = {*nodes}
                for n in neighbors:
                    for x in n:
                        all_node_ids.add(x)
                all_node_ids = list(all_node_ids)
                retrieved_embeddings = V.papers_vs.get(include=["embeddings"], ids=all_node_ids)
                id_to_emb = {
                    i: emb for i, emb in zip(retrieved_embeddings["ids"], retrieved_embeddings["embeddings"])
                }
                embeddings = torch.tensor([
                    id_to_emb[i] for i in nodes
                ], dtype=torch.float32, device=self.device)
                neighbor_embeddings = [
                    torch.tensor([id_to_emb[i] for i in n], dtype=torch.float32, device=self.device)
                    for n in neighbors
                ]

            candidate_embeddings = self.core_proj(embeddings)
            for i, neighbor in enumerate(neighbor_embeddings):
                if neighbor.size(0) > 0:
                    candidate_embeddings[i] += self.neighbor_proj(neighbor).mean(dim=0)
    
            pseudo_query = self.pseudo_query_proj(candidate_embeddings)
        
        else:
            candidate_embeddings = None
            pseudo_query = None

        return raw_query, query, candidate_embeddings, pseudo_query


#     query: List[str], nodes: List[str], neighbors: List[List[str]], pos: List[List[str]], neg: List[List[str]]
class DataCollator:
    def __init__(self, paper_ids: Set[str]):
        all_citations = load_dataset(
            "json", data_files=[os.path.join(C.S2ORC_DIR, "all-edges.jsonl")], split="train"
        ).filter(
            lambda item: item["citing_paper_id"] in paper_ids and item["citing_sentence_id"].split("-")[0] in paper_ids,
            desc="Filter to current dataset"
        ).map(
            lambda item: {"src": item["citing_sentence_id"].split("-")[0], "dst": item["cited_paper_id"]},
            remove_columns="id, cited_paper_id, citing_sentence_id, group_id, item_id, start, end, shard".split(", "),
            desc="Collecting edges"
        ).to_pandas().drop_duplicates()
        self.is_train = np.random.random(len(all_citations)) < 0.8
        self.valid_train_queries = all_citations[self.is_train]["src"].unique()
        self.valid_val_queries = all_citations[~self.is_train]["src"].unique()
        self.train_citations_groupby_src = all_citations[self.is_train].groupby("src")
        self.train_citations_groupby_dst = all_citations[self.is_train].groupby("dst")
        self.train_ans_set_sizes = self.train_citations_groupby_src.size()

        self.nodes = [*paper_ids]
        self.val_neighbors = []
        val_citations_groupby_src = all_citations[~self.is_train].groupby("src")
        val_citations_groupby_dst = all_citations[~self.is_train].groupby("dst")
        for n in self.nodes:
            neighbors = {
                *val_citations_groupby_src.get_group(n),
                *val_citations_groupby_dst.get_group(n)
            } - {n}
            self.val_neighbors.append(neighbors)
        self.val_labels = []
        node_to_id = {d: i for i, d in enumerate(self.nodes)}
        for q in self.valid_val_queries:
            all_dst_nodes = val_citations_groupby_src.get_group(q)["dst"]
            all_dst_nodes = all_dst_nodes[all_dst_nodes != q]
            self.val_labels.append([node_to_id[n] for n in all_dst_nodes])

    def collate_train(self, batch):
        queries = np.random.choice(self.valid_train_queries, size=len(batch), replace=False)
        all_nodes = set()
        labels = []
        neg_labels = []
        all_queries = {*queries}
        for q in queries:
            all_dst_nodes = self.train_citations_groupby_src.get_group(q)["dst"]
            all_dst_nodes = all_dst_nodes[all_dst_nodes.notin(all_queries)]
            if len(all_dst_nodes) > 10:
                pos_nodes = all_dst_nodes.sample(10).tolist()
            else:
                pos_nodes = all_dst_nodes.tolist()
            labels.append(pos_nodes)
            all_nodes |= {*pos_nodes}

            all_src_nodes = self.train_citations_groupby_dst.get_group(q)["src"]
            to_exclude = {*all_queries, *all_dst_nodes}
            all_src_nodes = all_src_nodes[all_src_nodes.notin(to_exclude)]
            if len(all_src_nodes) > 10:
                neg_nodes = all_src_nodes.sample(10).tolist()
            else:
                neg_nodes = all_src_nodes.tolist()
            neg_labels.append(neg_nodes)
            all_nodes |= {*neg_nodes}

        nodes = [*all_nodes]
        neighbors = []
        for n in nodes:
            this_neighbors = {
                *self.train_citations_groupby_src.get_group(n)["dst"],
                *self.train_citations_groupby_dst.get_group(n)["src"],
            } & all_nodes
            neighbors.append([*this_neighbors])

        return queries, nodes, neighbors, labels, neg_labels


def train_litfm():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphRetriever().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    paper_ids = {x[:-5] for x in os.listdir(os.path.join(C.S2ORC_DIR, "by-id", "papers"))}
    collator = DataCollator(paper_ids)

    batch_size = 10
    criterion = nn.CrossEntropyLoss()
    pbar = tqdm(total=len(paper_ids) // batch_size * 500, desc="Training")
    prev_result = -1
    n_no_improvement = 0
    for e in range(500):
        model.train()
        for _ in range(len(paper_ids) // batch_size):
            queries, nodes, neighbors, labels, neg_labels = collator.collate_train([0] * batch_size)

            raw_query, query, candidate_embeddings, pseudo_query = model(queries, nodes, neighbors)

            label_node_indices = [[nodes.index(label)] for label in labels]
            recon_losses = []
            for q, l in zip(raw_query, label_node_indices):
                recon_losses.append(torch.norm(q.view(1, -1) - pseudo_query[l], p=1, dim=-1))
            recon_loss = torch.concatenate(recon_losses).mean()

            nce_losses = []
            neg_label_node_indices = [[nodes.index(label)] for label in neg_labels]
            for q, l, nl in zip(query, label_node_indices, neg_label_node_indices):
                pos = candidate_embeddings[l] + pseudo_query[l]
                neg = candidate_embeddings[nl] + pseudo_query[nl]
                pos_sim = torch.cosine_similarity(q.view(1, -1), pos)
                neg_sim = torch.cosine_similarity(q.view(1, -1), neg)
                all_dist = torch.cat([pos_sim, neg_sim])
                nce_losses.append(criterion(all_dist.expand(pos_sim.size(0), -1), torch.arange(pos_sim.size(0))))
            nce_loss = torch.stack(nce_losses).mean()

            loss = recon_loss + nce_loss
            loss.backward()
            optimizer.step()
            pbar.update()
            pbar.set_postfix(loss=loss.item(), recon=recon_loss.item(), nce=nce_loss.item(), epoch=e)

        model.eval()
        results = []
        for st in range(0, len(collator.valid_val_queries), batch_size):
            queries = collator.valid_val_queries[st:st+batch_size]
            raw_query, query, candidate_embeddings, pseudo_query = model(
                queries, collator.nodes, collator.val_neighbors
            )
            labels = collator.val_labels[st:st+batch_size]

            pw_sim = torch.cosine_similarity(query, candidate_embeddings + pseudo_query)
            _, top_indices = torch.topk(pw_sim, k=5)

            for a, l in zip(top_indices, labels):
                results.append(torch.isin(a, torch.tensor(l, device=device)).mean())

        result = torch.stack(results).mean().item()
        if result > prev_result:
            prev_result = result
        else:
            n_no_improvement += 1
        if n_no_improvement > 5:
            break

    os.makedirs(os.path.join(C.S2ORC_DIR, "litfm"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(C.S2ORC_DIR, "litfm", "pretrained.pt"))


class LitFMChroma(Chroma):
    def __init__(self, *args, model, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = model
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: Optional[dict[str, str]] = None,  # noqa: A002
        where_document: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        raw_query, query, _, _ = self.model([query], None, None)
        return self.similarity_search_by_vector_with_relevance_scores(
            query[0].detach().cpu().numpy().tolist(), k=k, where_document=where_document,
            filter=filter, **kwargs,
        )

    @classmethod
    def initialize_litfm_chroma(cls, batch_size: int = 2000) -> "LitFMChroma":
        all_doc_ids = V.papers_vs.get(
            include=[]
        )["ids"]

        all_corpus_ids = {}
        pbar = tqdm(total=len(all_doc_ids), desc="Collecting semantic IDs")
        for st in range(0, len(all_doc_ids), batch_size):
            retrieved_documents = V.papers_vs.get(
                include=["metadatas"],
                where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
            )
            for did, meta in zip(retrieved_documents["ids"], retrieved_documents["metadatas"]):
                semantic_id = meta["semantic_id"]
                if semantic_id is not None:
                    all_corpus_ids[semantic_id] = did
            pbar.update(len(retrieved_documents["ids"]))
        
        neighbors = {n: set() for n in all_doc_ids}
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
                            src = did
                            dst = all_corpus_ids[citing_id]
                            if dst == src:
                                continue
                            neighbors[dst].add(src)
                            neighbors[src].add(dst)
                pbar.update()
        neighbors = {n: [*v] for n, v in neighbors.items()}

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = GraphRetriever().to(device)
        model.during_training = False
        model.load_state_dict(torch.load(os.path.join(C.S2ORC_DIR, "litfm", "pretrained.pt")))
        model.eval()

        result = Chroma(
            persist_directory=V.persistent_path,
            collection_name=f"{C.DATASET}-litfm",
            embedding_function=None
        )
        _, _, candidate_embeddings, pseudo_query = model(
            None, all_doc_ids, neighbors
        )
        all_embeddings = candidate_embeddings + pseudo_query
        pbar = tqdm(total=len(all_doc_ids), desc="Indexing LitFM")
        for st in range(0, len(all_doc_ids), batch_size):
            new_ids = all_doc_ids[st:st + batch_size]
            result._collection.add(
                ids=new_ids,
                embeddings=all_embeddings[st:st + batch_size].detach().cpu().numpy().tolist(),
                metadatas=[{}] * len(new_ids),
                documents=["placeholder"] * len(new_ids),
            )
            pbar.update(len(new_ids))

        return cls(nodes=all_doc_ids, neighbors=neighbors, model=model)


if __name__ == "__main__":
    with open("config/llm_config.yaml", "r") as f:
        llm_config = yaml.safe_load(f)
    initialize(
        do_embed=True, do_s2orc_corpus=True, do_vectorstore=True,
        embed_args={k: v for k, v in llm_config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
    )
    train_litfm()
