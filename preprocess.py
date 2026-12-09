# Preprocess datasets
import argparse
import json
import os

import yaml

from citeedge import initialize
from citeedge.dataset import index_corpus, process_corpus, process_retrieval
from citeedge.index import CitationContextCluster
from citeedge.utils import const as C, s2orc as S


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", "-d", type=str, default="nfcorpus", choices=C.supported_datasets)
    parser.add_argument("--data-path", "-p", type=str, default=C.DATA_DIR)
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )

    subparsers = parser.add_subparsers(dest="command")
    s2orc_parser = subparsers.add_parser("s2orc")
    s2orc_subparsers = s2orc_parser.add_subparsers(dest="s2_command")
    download_parser = s2orc_subparsers.add_parser("download")
    process_parser = s2orc_subparsers.add_parser("process")
    process_parser.add_argument("--resume", "-r", action="store_true", default=False)
    analyze_parser = s2orc_subparsers.add_parser("analyze")
    separate_parser = s2orc_subparsers.add_parser("separate")
    separate_parser.add_argument("--min-ctx", "-m", type=int, default=100)

    corpus_parser = subparsers.add_parser("corpus")
    corpus_parser.add_argument("--config-path", "-c", type=str, default="config/preprocess.yaml")

    retrieval_parser = subparsers.add_parser("retrieval")

    index_parser = subparsers.add_parser("index")
    index_parser.add_argument("--config-path", "-c", type=str, default="config/llm.yaml")
    index_parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)

    cluster_parser = subparsers.add_parser("cluster")
    cluster_parser.add_argument("--config-path", "-c", type=str, default="config/cluster.yaml")
    cluster_parser.add_argument("--vectorstore-path", "-v", type=str, default=C.VECTORSTORE_DIR)

    return parser.parse_args()


def main():
    args = parse_args()
    if args.command not in ["retrieval", "s2orc"]:
        with open(args.config_path, "r") as f:
            config = yaml.safe_load(f)

    if args.command == "s2orc":
        initialize(do_embed=False, do_vectorstore=False, )
        if args.s2_command == "download":
            S.download()

        elif args.s2_command == "process":
            S.process_s2orc_citations(args.resume)

        elif args.s2_command == "analyze":
            S.collect_statistics()

        elif args.s2_command == "separate":
            S.separate(args.min_ctx)

    elif args.command == "corpus":
        initialize(args.dataset, args.env_file, data_dir=args.data_path, do_embed=False, do_vectorstore=False)
        process_corpus(args.dataset, **config)

    elif args.command == "retrieval":
        initialize(args.dataset, args.env_file, data_dir=args.data_path, do_embed=False, do_vectorstore=False)
        process_retrieval(args.dataset, C.DATA_DIR)

    elif args.command == "index":
        initialize(
            args.dataset, args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            do_embed=True, do_vectorstore=True,
            embed_args={k: v for k, v in config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
        )
        index_corpus(args.dataset, C.DATA_DIR, group_size=config.get("embed", {}).get("max_batch_size", 5000))

    elif args.command == "cluster":
        initialize(
            args.dataset, args.env_file, data_dir=args.data_path, vectorstore_dir=args.vectorstore_path,
            do_embed=False, do_vectorstore=True,
        )
        cluster = CitationContextCluster(**config)
        with open(os.path.join(C.VECTORSTORE_DIR, "clusters.json"), "r") as f:
            distance = json.load(f)["cluster-distance"]
            cluster.cluster_distance = distance
        cluster.cluster_others(exclude_full_clusters=False)

    else:
        raise ValueError(f"Command {args.command} is not recognized.")


if __name__ == "__main__":
    main()
