import json
import os
import sys
from typing import Optional, Any

from langchain_chroma import Chroma
from langchain_chroma.vectorstores import DEFAULT_K
from langchain_core.documents import Document
from pyserini.index import IndexWriter
from pyserini.search import SimpleSearch

if sys.path[0].endswith('baselines'):
    sys.path.insert(0, os.path.dirname(sys.path[0]))

from citeedge.utils import vstore as V, const as C


def index_bm25(batch_size: int = 1000):
    os.makedirs(os.path.join(C.OUT_DIR, "bm25"), exist_ok=True)
    temp_path = os.path.join(C.OUT_DIR, "bm25", "temp.jsonl")
    all_doc_ids = V.papers_vs.get(include=[])["ids"]
    if os.path.exists(temp_path):
        os.remove(temp_path)
    for st in range(0, len(all_doc_ids), batch_size):
        retrieved_documents = V.papers_vs.get(
            include=["documents"],
            where={"corpus_id": {"$in": all_doc_ids[st:st + batch_size]}}
        )
        for did, text in zip(retrieved_documents["ids"], retrieved_documents["documents"]):
            with open(temp_path, "a") as f:
                f.write(json.dumps({"id": did, "contents": text}) + "\n")

    indexer = IndexWriter(os.path.join(C.OUT_DIR, "bm25", C.DATASET), overwrite=True)
    indexer.add_collection(temp_path, generator="DefaultLuceneDocumentGenerator")
    indexer.close()
    os.remove(temp_path)


class BM25Chroma(Chroma):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.bm25_searcher = SimpleSearch(os.path.join(C.OUT_DIR, "bm25", C.DATASET))
        self.bm25_searcher.set_bm25()

    def similarity_search_with_score(
        self,
        query: str,
        k: int = DEFAULT_K,
        filter: Optional[dict[str, str]] = None,  # noqa: A002
        where_document: Optional[dict[str, str]] = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        sparse_retrieved = self.bm25_searcher.search(query, k=k)
        results = []
        all_ids = [doc.docid for doc in sparse_retrieved]
        id_to_scores = {
            doc.docid: doc.score for doc in sparse_retrieved
        }
        retrieved_docs = self.get(ids=all_ids, include=["documents", "metadatas"])
        for did, text, meta in zip(retrieved_docs["ids"], retrieved_docs["documents"], retrieved_docs["metadatas"]):
            results.append((Document(text, metadata=meta, id=did), id_to_scores[did]))
        return results
