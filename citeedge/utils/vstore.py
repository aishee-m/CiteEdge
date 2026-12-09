import os.path
from typing import List, Optional

import pandas as pd
from langchain.schema import Document
from langchain_chroma import Chroma
from pyserini.search.lucene import LuceneSearcher

from . import const as C, embed

papers_vs: Optional[Chroma] = None
citation_contexts_vs: Optional[Chroma] = None
auxiliary_vs: Optional[Chroma] = None
s2orc_citation_vs: Optional[Chroma] = None
s2orc_corpus_bm25: Optional[LuceneSearcher] = None
s2orc_citation_counts: Optional[pd.Series] = None
persistent_path: Optional[str] = None

def initialize_vectorstore(ds_dir: str = C.VECTORSTORE_DIR, dataset: C.DATASET_NAME = "nfcorpus"):
    global papers_vs, citation_contexts_vs, persistent_path, s2orc_citation_vs
    alias = embed.embeddings.alias
    persistent_path = f"{ds_dir}-{alias}"
    ds_dir = persistent_path
    papers_vs = Chroma(
        persist_directory=ds_dir, collection_name=f"{dataset}-papers", embedding_function=embed.embeddings,
    )
    citation_contexts_vs = Chroma(
        persist_directory=ds_dir, collection_name=f"{dataset}-citation-contexts", embedding_function=embed.embeddings,
    )
    s2orc_citation_vs = Chroma(
        persist_directory=os.path.join(C.S2ORC_DIR, "db"),
        collection_name="s2orc-citation",
        embedding_function=embed.embeddings,
    )
    # # docker run -p 9200:9200 -e "discovery.type=single-node" docker.elastic.co/elasticsearch/elasticsearch:8.8.1
    # #
    # s2orc_paper_vs = Elasticsearch("http://localhost:9200")
    # print(s2orc_paper_vs.info())
    # raise ValueError()
    # if not s2orc_paper_vs.indices.exists(index=C.S2ORC_COLLECTION):
    #     s2orc_paper_vs.create(index=C.S2ORC_COLLECTION, body={"mappings": {"properties": {
    #         "paper_id": {"type": "keyword"},
    #         "metadata": {"type": "object", "enabled": False},
    #         "text": {"type": "text"}
    #     }}})


    # s2orc_citation_vs = chromadb.PersistentClient(
    #     os.path.join(C.S2ORC_DIR, "bm25-db")
    # ).get_or_create_collection("s2orc-citation")
    # s2orc_paper_vs = chromadb.PersistentClient(
    #     os.path.join(C.S2ORC_DIR, "bm25-db")
    # ).get_or_create_collection("s2orc-paper")

    # s2orc_citation_vs = Chroma(
    #     persist_directory=os.path.join(C.S2ORC_DIR, "bm25-db"),
    #     collection_name="s2orc-citation",
    #     # embedding_function=BM25Embeddings(),
    # )
    # s2orc_paper_vs = Chroma(
    #     persist_directory=os.path.join(C.S2ORC_DIR, "bm25-db"),
    #     collection_name="s2orc-paper",
    #     # embedding_function=BM25Embeddings(),
    # )


def initialize_s2orc_corpus():
    global s2orc_corpus_bm25, s2orc_citation_counts
    s2orc_corpus_bm25 = LuceneSearcher(os.path.join(C.S2ORC_DIR, "bm25-index"))
    s2orc_corpus_bm25.set_bm25()
    s2orc_citation_counts = pd.read_csv(
        os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv")
    ).set_index("index")["ctx-count"]


def add_documents(vs: Chroma, documents: List[Document], ids: List[str]):
    existing_ids = vs.get(ids=ids, include=[])["ids"]
    id_to_doc = {i: d for i, d in zip(ids, documents)}
    if existing_ids:
        vs.update_documents(documents=[id_to_doc[i] for i in existing_ids], ids=existing_ids)
    new_ids = [*(set(ids) - set(existing_ids))]
    if new_ids:
        vs.add_documents(documents=[id_to_doc[i] for i in new_ids], ids=new_ids)
