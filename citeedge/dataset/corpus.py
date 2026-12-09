import os
from typing import Any, Dict, Literal, Optional

from datasets import Features, List, Value, load_dataset
from langchain.schema import Document
from tqdm import tqdm

from ..utils import const as C, vstore as V
from ..utils.semantic import CitationInfo, find_paper as api_find_paper, retrieve_citations as api_retrieve_citations
from ..utils.s2orc import find_paper as s2orc_find_paper, retrieve_citations as s2orc_retrieve_citations

def collect_citation_contexts(
        title: str, abstract: str,
        k: int = 3, n_trials: int = 5, bleu_threshold: float = 0.7, limit: int = 200,
        corpus: Literal["semantic", "s2orc"] = "s2orc",
) -> Dict[str, Any]:
    if corpus == "semantic":
        retrieved_paper = api_find_paper(title, abstract, k, n_trials, bleu_threshold)
    elif corpus == "s2orc":
        retrieved_paper = s2orc_find_paper(title, abstract, k, bleu_threshold)
    else:
        raise ValueError(f"Unknown corpus: {corpus}")
    if retrieved_paper is None:
        return {
            "title": title,
            "abstract": abstract,
            "n_citations": None,
            "semantic_id": None,
            "contexts": []
        }
    title, abstract, n_citations, semantic_id = retrieved_paper
    if corpus == "semantic":
        contexts = api_retrieve_citations(semantic_id, n_citations, limit, n_trials)
    elif corpus == "s2orc":
        contexts = s2orc_retrieve_citations(semantic_id, n_citations)
    else:
        raise ValueError(f"Unknown corpus: {corpus}")
    result = {
        "title": title,
        "abstract": abstract,
        "n_citations": n_citations,
        "semantic_id": semantic_id,
        "contexts": [x._asdict() for x in contexts],
    }
    return result


features = Features({
    "corpus_id": Value("string"),
    "semantic_id": Value("string"),
    "title": Value("string"),
    "abstract": Value("string"),
    "n_citations": Value("int32"),
    "contexts": List({
        "paper_id": Value("string"),
        "context_sentences": List(Value("string"))
    })
})


def process_dataset(dataset: Optional[str] = None, data_dir: Optional[str] = None, **kwargs):
    if dataset is None:
        dataset = C.DATASET
    if data_dir is None:
        data_dir = C.DATA_DIR
    os.makedirs(data_dir, exist_ok=True)
    if dataset == "nfcorpus":
        loaded_dataset = load_dataset("mteb/nfcorpus", "corpus", split="corpus")
        loaded_dataset = loaded_dataset.rename_columns({"_id": "corpus_id", "text": "abstract"})
    else:
        raise ValueError(f"Dataset {dataset} is not yet supported.")
    loaded_dataset = loaded_dataset.map(
        lambda row: collect_citation_contexts(row["title"], row["abstract"], **kwargs), remove_columns=[],
        desc="Collecting citation contexts", features=features
    )
    loaded_dataset.to_json(os.path.join(data_dir, f"{dataset}.jsonl"), orient="records", lines=True)
    # each row has columns: corpus_id, semantic_id, title, abstract, n_citations, contexts (List[Tuple[str, List[str]]])


def index_corpus(dataset: Optional[str] = None, data_dir: Optional[str] = None, group_size: int = 4000):
    if dataset is None:
        dataset = C.DATASET
    if data_dir is None:
        data_dir = C.DATA_DIR
    dataset = load_dataset(
        "json", data_files=os.path.join(data_dir, f"{dataset}.jsonl"), split="train", features=features
    )

    papers_buffer = []
    citation_contexts_buffer = []
    for row in tqdm(dataset, "Indexing corpus"):
        cnt = 0
        for item in row["contexts"]:
            paper_id, contexts = CitationInfo(**item)
            for i, context in enumerate(contexts):
                citation_contexts_buffer.append(Document(context, metadata={
                    "citing_semantic_id": paper_id, "index": i, "total": len(contexts),
                    "cited_semantic_id": row["semantic_id"], "cited_corpus_id": row["corpus_id"],
                    "context_id": f"{row['corpus_id']}-{paper_id}-{i}"
                }))
                cnt += 1
        papers_buffer.append(Document(f'{row["title"]}. {row["abstract"]}', metadata={
            "title": row["title"], "corpus_id": row["corpus_id"], "semantic_id": row["semantic_id"],
            "n_citations": row["n_citations"], "n_contexts": cnt
        }))

        if len(papers_buffer) > group_size:
            V.add_documents(V.papers_vs, papers_buffer, [doc.metadata["corpus_id"] for doc in papers_buffer])
            papers_buffer = []

        if len(citation_contexts_buffer) > group_size:
            V.add_documents(
                V.citation_contexts_vs, citation_contexts_buffer,
                [doc.metadata["context_id"] for doc in citation_contexts_buffer]
            )
            citation_contexts_buffer = []

    if papers_buffer:
        V.add_documents(V.papers_vs, papers_buffer, [doc.metadata["corpus_id"] for doc in papers_buffer])

    if citation_contexts_buffer:
        V.add_documents(
            V.citation_contexts_vs, citation_contexts_buffer,
            [doc.metadata["context_id"] for doc in citation_contexts_buffer]
        )


