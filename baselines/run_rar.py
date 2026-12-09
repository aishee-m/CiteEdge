import os
import sys

import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from tqdm import tqdm

if sys.path[0].endswith('baselines'):
    sys.path.insert(0, os.path.dirname(sys.path[0]))

from citeedge.utils import vstore as V, const as C


def initialize_rar_chroma(batch_size: int = 1000, ) -> Chroma:
    result = Chroma(
        persist_directory=V.persistent_path,
        collection_name=f"{C.DATASET}-rar",
        embedding_function=None
    )
    all_doc_ids = V.papers_vs.get(
        include=[]
    )["ids"]
    pbar = tqdm(total=len(all_doc_ids), desc="Indexing RAR")
    for st in range(0, len(all_doc_ids), batch_size):
        retrieved_documents = V.papers_vs.get(
            include=["embeddings"],
            where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
        )
        document_ids = retrieved_documents["ids"]
        if len(document_ids) == 0:
            break
        per_paper_embeddings = {
            did: [np.array(emb).reshape((1, -1))] for did, emb in zip(document_ids, retrieved_documents["embeddings"])
        }

        citation_contexts = V.citation_contexts_vs.get(
            where={"cited_corpus_id": {"$in": document_ids}}, include=["metadatas", "embeddings"]
        )
        metadatas = pd.DataFrame(citation_contexts["metadatas"])
        embeddings = np.array(citation_contexts["embeddings"])

        for paper_id, rows in metadatas.groupby("cited_corpus_id"):
            per_paper_embeddings[paper_id].append(embeddings[rows.index, :])

        new_ids = []
        new_embeddings = []
        for paper_id, embeddings in per_paper_embeddings.items():
            new_ids.append(paper_id)
            new_embeddings.append(np.concatenate(embeddings, axis=0).mean(axis=0).tolist())

        result._collection.add(
            ids=new_ids,
            embeddings=new_embeddings,
            metadatas=[{}] * len(new_ids),
            documents=["placeholder"] * len(new_ids)
        )
        pbar.update(len(document_ids))

    return result
