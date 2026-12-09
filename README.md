# CiteEdge · Scientific Paper Retrieval

**When does the way other researchers cite a paper help us find it?**

CiteEdge is a research prototype for scientific search. We represent each paper with a dense embedding of its title and abstract, plus vectors that summarize how other papers cite it. A query can match a paper through either route. [Read the technical report](CiteEdge_final.pdf)

## Results on NFCorpus

**Citation-context clusters helped most when papers had ample citation evidence.** In the reported experiment, only **9.9%** of NFCorpus papers had available citation contexts, and document-only retrieval generally performed better across the full corpus.

The table compares three ranking methods on the same subset of papers with **more than 100 citation contexts**. Scores are approximate values extracted from Figure 9 of the report.

| Ranking method | nDCG@10 | Recall@100 |
| --- | ---: | ---: |
| GritLM-7B document embeddings | 0.318 | 0.686 |
| Documents + individual citation contexts | 0.340 | 0.902 |
| Documents + K-means citation clusters | **0.342** | **0.904** |

On this subset, clustered contexts improved nDCG@10 by about **0.024** and Recall@100 by **0.219** over the document-only baseline. Raw contexts recovered most of the gain. The experiment combined NFCorpus’s train, validation, and test splits for evaluation and used pretrained GritLM-7B without additional neural training. For each cutoff in Figure 9, the analysis filtered both the rankings and the relevance judgments by citation-context count. [Figure 9 and experimental setup](CiteEdge_final.pdf) · [Threshold analysis](analysis.py#L610)

![Figure 9 from the CiteEdge report showing nDCG and recall for documents alone, documents plus raw citation contexts, and documents plus K-means clusters at different citation-context thresholds](docs/figures/nfcorpus-context-coverage.png)

## How retrieval works

```mermaid
flowchart LR
    Q["Search query"] --> QE["GritLM-7B query embedding"]
    P["Paper title and abstract"] -->|"GritLM-7B embedding"| D["Document index"]
    C["Snippets from papers that cite it"] --> E["GritLM-7B context embeddings"]
    E --> K["K-means centroids per cited paper"]
    K --> X["Context index"]
    QE --> D
    QE --> X
    D --> R["Confidence-weighted score fusion and Laplacian reranking"]
    X --> R
    R --> O["Ranked papers"]
```

1. **Index.** GritLM-7B embeds each paper’s title and abstract and its incoming citation snippets. K-means groups each paper’s snippets into centroids that can represent different aspects of the cited work. The vectors are indexed with Chroma.
2. **Retrieve.** A query searches both the document index and the citation-context index. The closest retrieved context vector or centroid supplies the context score for its cited paper.
3. **Rerank.** The system combines document and context scores, using the number of available contexts to weight confidence. Laplacian regularization smooths scores across candidates. The reported configuration constructs this graph from document-score similarity. Citation links identify which paper each snippet describes. [Ranking implementation](citeedge/index/indexer.py) · [Experiment configuration](config/train.yaml)

## Experiment workflow

We ran the reported experiments with Python 3.11 on a Linux server with an NVIDIA A40. The NFCorpus workflow uses Semantic Scholar for citation contexts, a local vLLM endpoint for GritLM-7B embeddings, Chroma for indexing, and `pytrec_eval` for scoring. The embedding model and endpoint are configured in [`config/llm.yaml`](config/llm.yaml). [NFCorpus data](https://huggingface.co/datasets/mteb/nfcorpus) · [Semantic Scholar API](https://www.semanticscholar.org/product/api)

| Stage | Entry point |
| --- | --- |
| Collect citation contexts, embed the corpus, and prepare queries and relevance judgments | [`preprocess.py`](preprocess.py) |
| Estimate cluster settings from a citation-rich sample and build the centroid index | [`preliminary.py`](preliminary.py) |
| Run the document, raw-context, and centroid configurations | [`downstream.py`](downstream.py) · modes `doc`, `wo-cluster`, `centroid` |
| Score rankings and analyze citation-context coverage | [`evaluation.py`](evaluation.py) · [`analysis.py`](analysis.py) |

Corpus preparation writes `data/nfcorpus.jsonl` for the indexer. With the default embedding configuration, retrieval writes rankings to `out/nfcorpus-grit-retrieval/` and evaluation writes `raw-scores.csv` beside those rankings. For a custom run, pass the same `--output-path` and `--llm-config-path` to both commands. [Retrieval options](downstream.py) · [Evaluation options](evaluation.py)

The repo also includes code for the proposed S2ORC pretraining extension. Figure 9 covers the experiments with a frozen embedding model. [S2ORC notes](docs/s2orc.md) · [Technical report, Appendix F](CiteEdge_final.pdf)

**Authors** Jiayu Li, Lam Do, and Aishee Mondal.
