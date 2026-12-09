import argparse
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import yaml
from datasets import load_dataset, Features, List, Value
from pytrec_eval import RelevanceEvaluator

from citeedge import initialize
from citeedge.utils import const as C


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )
    parser.add_argument("--dataset", "-d", type=str, default="nfcorpus", choices=C.supported_datasets)
    parser.add_argument("--output-path", "-o", type=str, default=C.OUT_DIR)
    parser.add_argument("--config-path", "-c", type=str, default="config/eval.yaml")
    parser.add_argument("--llm-config-path", "-l", type=str, default="config/llm.yaml")
    parser.add_argument("--data-path", "-s", type=str, default=C.DATA_DIR)

    subparsers = parser.add_subparsers(dest="command")
    retrieve_parser = subparsers.add_parser("retrieve")

    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
    batch_size = config.get("batch_size", 10000)

    if args.command == "retrieve":
        with open(args.llm_config_path, "r") as f:
            llm_config = yaml.safe_load(f) or {}
        model_alias = llm_config.get("embed", {}).get("model_alias", C.DEFAULT_EMBEDDING_ALIAS)
        retrieval_config = config.get("retrieval", {})
        k_values = retrieval_config.get("k_values", [])
        use_ndcg = retrieval_config.get("use_ndcg", True)
        use_map = retrieval_config.get("use_map", True)
        use_recall = retrieval_config.get("use_recall", True)
        use_precision = retrieval_config.get("use_precision", True)
        initialize(
            args.dataset, args.env_file, data_dir=args.data_path, out_dir=args.output_path,
            do_embed=False, do_vectorstore=False
        )
        run_dir = C.retrieval_run_dir(args.dataset, model_alias, allow_legacy=True)
        features = Features({
            "query_id": Value("string"),
            "passages": List({
                "corpus_id": Value("string"),
                "score": Value("float32")
            })
        })
        groundtruth_features = features.copy()
        groundtruth_features["query"] = Value("string")
        groundtruth = load_dataset(
            "json", data_files=os.path.join(C.DATA_DIR, f"{args.dataset}-retrieval.jsonl"), split="train",
            features=groundtruth_features
        ).sort("query_id")
        metric_strings = set()
        if use_ndcg:
            metric_strings.add("ndcg_cut." + ",".join([str(k) for k in k_values]))
        if use_map:
            metric_strings.add("map_cut." + ",".join([str(k) for k in k_values]))
        if use_recall:
            metric_strings.add("recall." + ",".join([str(k) for k in k_values]))
        if use_precision:
            metric_strings.add("P." + ",".join([str(k) for k in k_values]))

        metrics = []
        for k in k_values:
            if use_ndcg:
                metrics.append(f"NDCG@{k}")
            if use_map:
                metrics.append(f"MAP@{k}")
            if use_recall:
                metrics.append(f"Recall@{k}")
            if use_precision:
                metrics.append(f"P@{k}")
        summary_performance = pd.DataFrame(
            columns=metrics, index=pd.MultiIndex.from_frame(pd.DataFrame(columns=["name", "repeat"]))
        )

        for file in os.listdir(run_dir):
            if not file.endswith(".jsonl"):
                continue

            predictions = load_dataset(
                "json", data_files=os.path.join(run_dir, file),
                split="train", features=features
            ).sort("query_id")
            scores = defaultdict(list)
            for st in range(0, len(groundtruth), batch_size):
                qrel = {}
                batch_groundtruth = groundtruth[st:st + batch_size]
                for query_id, passages in zip(batch_groundtruth["query_id"], batch_groundtruth["passages"]):
                    if len(passages) <= 0:
                        continue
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
                        passage["corpus_id"]: max_score - passage["score"] for passage in passages
                    }
                if {*qrel.keys()} != {*results.keys()}:
                    raise ValueError("Queries IDS different.")
                evaluator = RelevanceEvaluator(qrel, metric_strings)
                eval_scores = evaluator.evaluate(results)
                this_scores = defaultdict(list)
                this_cnt = 0

                for query_id, query_scores in eval_scores.items():
                    for k in k_values:
                        if use_ndcg:
                            this_scores[f"NDCG@{k}"].append(query_scores["ndcg_cut_" + str(k)])
                        if use_map:
                            this_scores[f"MAP@{k}"].append(query_scores["map_cut_" + str(k)])
                        if use_recall:
                            this_scores[f"Recall@{k}"].append(query_scores["recall_" + str(k)])
                        if use_precision:
                            this_scores[f"P@{k}"].append(query_scores["P_" + str(k)])
                    this_cnt += 1

                for k, v in this_scores.items():
                    scores[k].append((np.mean(v), this_cnt))

            name = file[:-9]
            repeat = int(file[-8:-6])
            for k, v in scores.items():
                cnts = np.array([x[1] for x in v])
                weights = cnts / cnts.sum()
                values = np.array([x[0] for x in v])
                summary_performance.loc[(name, repeat), k] = (values * weights).sum()

        summary_performance.to_csv(os.path.join(run_dir, "raw-scores.csv"))

    else:
        raise ValueError(f"Command {args.command} is not recognized.")


if __name__ == "__main__":
    main()
