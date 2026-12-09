import argparse
import hashlib
import json
import os
import time

import yaml
from datasets import load_dataset
from tqdm import tqdm

from citeedge import initialize
from citeedge.index import CiteEdgeChroma
from citeedge.utils import const as C, vstore as V, embed as E
from baselines.run_bm25 import BM25Chroma
from baselines.run_cgrag import CGRAGChroma
from baselines.run_litfm import LitFMChroma
from baselines.run_rar import initialize_rar_chroma


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )
    parser.add_argument("--data-path", "-s", type=str, default=C.DATA_DIR)
    parser.add_argument("--dataset", "-d", type=str, default="nfcorpus", choices=C.supported_datasets)
    parser.add_argument("--config-path", "-c", type=str, default="config/train.yaml")
    parser.add_argument("--cluster-config-path", "-t", type=str, default="config/cluster.yaml")
    parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)
    parser.add_argument("--output-path", "-o", type=str, default=C.OUT_DIR)
    parser.add_argument("--llm-config-path", "-l", type=str, default="config/llm.yaml")
    parser.add_argument("--repeats", "-r", type=int, default=1)

    subparsers = parser.add_subparsers(dest="command")
    retrieve_parser = subparsers.add_parser("retrieve")
    retrieve_parser.add_argument(
        "--model", "-m", choices=[
            "doc", "wo-cluster", "centroid", "citeedge", "rar", "cgrag", "bm25", "litfm"
        ], default="doc"
    )
    retrieve_parser.add_argument("--top-k", "-k", type=int, default=1000)

    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    if args.command == "retrieve":
        with open(args.llm_config_path, "r") as f:
            llm_config = yaml.safe_load(f)
        with open(args.cluster_config_path, "r") as f:
            cluster_config = yaml.safe_load(f)
        initialize(
            args.dataset, args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            out_dir=args.output_path,
            do_embed=True, do_vectorstore=True, do_s2orc_corpus=True,
            embed_args={k: v for k, v in llm_config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
        )
        if args.model == "doc":
            indexer = V.papers_vs
            name = "doc-only"
        elif args.model == "wo-cluster":
            indexer = CiteEdgeChroma(
                persist_directory=V.persistent_path, collection_name=f"{args.dataset}-citation-contexts",
                embedding_function=V.citation_contexts_vs.embeddings,
                **config.get("retriever", {})
            )
            name = "doc-cit"
        elif args.model == "centroid":
            centroid_config = config.get("centroid_indexer", {})
            indexer = CiteEdgeChroma(
                persist_directory=V.persistent_path,
                collection_name=f"{args.dataset}-{cluster_config.get('cluster_name', 'kmeans')}-clusters-"
                                f"{centroid_config.get('doc_weight', 0.5)}",
                embedding_function=V.citation_contexts_vs.embeddings,
                **config.get("retriever", {})
            )
            name = f"{cluster_config.get('cluster_name', 'kmeans')}-clusters-{centroid_config.get('doc_weight', 0.5)}"
        elif args.model == "rar":
            indexer = initialize_rar_chroma()
            name = "rar"
        elif args.model == "cgrag":
            indexer = CGRAGChroma.initialize_cgrag_chroma()
            name = "cgrag"
        elif args.model == "bm25":
            indexer = BM25Chroma()
            name = "bm25"
        elif args.model == "litfm":
            indexer = LitFMChroma.initialize_litfm_chroma()
            name = "litfm"
        else:
            raise NotImplementedError()

        dataset = load_dataset(
            "json", data_files=os.path.join(C.DATA_DIR, f"{args.dataset}-retrieval.jsonl"), split="train"
        )
        exp_output_path = C.retrieval_run_dir(args.dataset, E.embeddings.alias)
        os.makedirs(exp_output_path, exist_ok=True)

        retriever_hash = hashlib.sha224(json.dumps(config.get("retriever", {})).encode("utf-8")).hexdigest()
        if args.model != "doc":
            name = f"{name}-{retriever_hash}"
            with open(os.path.join(exp_output_path, f"{retriever_hash}_params.json"), "w") as f:
                json.dump(config.get("retriever", {}), f, indent=2)
        timing = []
        for r in range(args.repeats):
            out_path = os.path.join(exp_output_path, f"{name}-{r:02d}.jsonl")
            start_time = time.time()
            if os.path.exists(out_path):
                with open(out_path, "r", encoding="utf-8") as f:
                    rows = sum(1 for _ in f)
                if rows == len(dataset):
                    continue
                os.remove(out_path)
            for row in tqdm(dataset, f"Retrieve results (repeat={r + 1})"):
                results = indexer.similarity_search_with_score(row["query"], k=args.top_k)
                with open(out_path, "a") as f:
                    f.write(json.dumps({
                        "query_id": row["query_id"],
                        "passages": [
                            {"corpus_id": doc.metadata["corpus_id"], "score": score}
                            for doc, score in results
                        ]
                    }) + "\n")
            end_time = time.time()
            timing.append(end_time - start_time)
        timing_path = os.path.join(exp_output_path, "timing.json")
        if os.path.exists(timing_path):
            with open(timing_path, "r") as f:
                history_timing = json.load(f)
        else:
            history_timing = {}
        history_timing[name] = timing
        with open(timing_path, "w") as f:
            json.dump(history_timing, f)

    else:
        raise ValueError(f"Command {args.command} is not recognized.")


if __name__ == "__main__":
    main()
