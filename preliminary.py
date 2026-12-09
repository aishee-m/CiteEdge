import argparse
import json
import os

import yaml

from citeedge import initialize
from citeedge.dataset import index_corpus
from citeedge.index import CitationContextCluster, CiteEdgeChroma
from citeedge.utils import const as C
from citeedge.utils.semantic import load_papers_for_training


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )
    parser.add_argument("--data-path", "-d", type=str, default=C.DATA_DIR)

    subparsers = parser.add_subparsers(dest="command")
    collect_parser = subparsers.add_parser("collect")
    collect_parser.add_argument("--config-path", "-c", type=str, default="config/train.yaml")
    collect_parser.add_argument("--n-papers", "-n", type=int, default=10000)

    corpus_parser = subparsers.add_parser("corpus")
    corpus_parser.add_argument("--config-path", "-c", type=str, default="config/llm.yaml")
    corpus_parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)

    cluster_parser = subparsers.add_parser("cluster")
    cluster_parser.add_argument("--config-path", "-c", type=str, default="config/cluster.yaml")
    cluster_parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config-path", "-c", type=str, default="config/train.yaml")

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("--config-path", "-c", type=str, default="config/train.yaml")
    index_parser.add_argument("--cluster-config-path", "-l", type=str, default="config/cluster.yaml")
    index_parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)
    index_parser.add_argument("--dataset", "-d", type=str, default="nfcorpus", choices=C.supported_datasets)

    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)

    if args.command == "collect":
        initialize(
            "train", args.env_file, data_dir=args.data_path,
            do_embed=False, do_vectorstore=False
        )
        config = config.get("collection", {})
        config["n_papers"] = args.n_papers
        load_papers_for_training(**config, output_path=os.path.join(C.DATA_DIR, "train.jsonl"))

    elif args.command == "corpus":
        initialize(
            "train", args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            do_embed=True, do_vectorstore=True,
            embed_args={k: v for k, v in config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
        )
        index_corpus("train", C.DATA_DIR, group_size=config.get("embed", {}).get("max_batch_size", 5000))

    elif args.command == "cluster":
        initialize(
            "train", args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            do_embed=False, do_vectorstore=True,
        )
        cluster = CitationContextCluster(**config)
        cluster.cluster_full()
        cluster.cluster_others()
        with open(os.path.join(C.VECTORSTORE_DIR, "clusters.json"), "w") as f:
            json.dump({"cluster-distance": cluster.cluster_distance}, f, indent=2)

    elif args.command == "index":
        with open(args.cluster_config_path, "r") as f:
            cluster_config = yaml.safe_load(f)
        initialize(
            args.dataset, args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            do_embed=False, do_vectorstore=True,
        )
        CiteEdgeChroma.initialize_by_centroid(
            cluster_name=cluster_config.get("cluster_name", "kmeans"), **config.get("centroid_indexer", {})
        )

    else:
        raise ValueError(f"Command {args.command} is not recognized.")


if __name__ == "__main__":
    main()
