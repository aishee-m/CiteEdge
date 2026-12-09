import argparse
import os

from huggingface_hub import HfApi, HfFolder, create_repo, upload_file
from transformers import AutoModel

from citeedge import initialize
from citeedge.utils import const as C


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )
    parser.add_argument("--data-path", "-d", type=str, default=C.DATA_DIR)
    parser.add_argument("--output-path", "-o", type=str, default=C.OUT_DIR)


def push_s2orc(hf_username: str, project_name: str):
    s2orc_dataset_repo_id = f"{hf_username}/{project_name}-S2ORC-citations"
    create_repo(s2orc_dataset_repo_id, repo_type="dataset", exist_ok=True)

    upload_file(
        path_or_fileobj=os.path.join(C.S2ORC_DIR, "all-papers.jsonl"),
        path_in_repo="papers/train.jsonl",
        repo_id=s2orc_dataset_repo_id,
        repo_type="dataset",
        commit_message="Upload papers"
    )

    upload_file(
        path_or_fileobj=os.path.join(C.S2ORC_DIR, "all-citations.jsonl"),
        path_in_repo="citation-sentences/train.jsonl",
        repo_id=s2orc_dataset_repo_id,
        repo_type="dataset",
        commit_message="Upload citation sentences"
    )

    upload_file(
        path_or_fileobj=os.path.join(C.S2ORC_DIR, "all-edges.jsonl"),
        path_in_repo="in-text-citations/train.jsonl",
        repo_id=s2orc_dataset_repo_id,
        repo_type="dataset",
        commit_message="Upload in-text citation items"
    )

    upload_file(
        path_or_fileobj=os.path.join(C.S2ORC_DIR, "citation-ctx-counts.csv"),
        path_in_repo="n-cited-sentences/train.csv",
        repo_id=s2orc_dataset_repo_id,
        repo_type="dataset",
        commit_message="Upload citation sentence counts"
    )

    upload_file(
        path_or_fileobj=os.path.join("docs/s2orc.md"),
        path_in_repo="README.md",
        repo_id=s2orc_dataset_repo_id,
        repo_type="dataset",
        commit_message="Upload documentation"
    )


def push_model(hf_username: str, project_name: str):
    embedders = ["grit", "specter2"]
    for e in embedders:
        model = AutoModel.from_pretrained(os.path.join(C.OUT_DIR, "pretrain", f"final-{e}"))
        repo_id = f"{hf_username}/{project_name}-{e}"
        create_repo(repo_id, repo_type="model", exist_ok=True)
        model.push_to_hub(repo_id)


def push_repo():
    args = parse_args()
    initialize(
        env_file=args.env_file, data_dir=args.data_path, out_dir=args.output_path, do_embed=False, do_vectorstore=False,
    )
    project_name = "CiteEdge"
    hf_username = os.getenv("HF_USERNAME")
    hf_token = os.getenv("HF_TOKEN")

    HfFolder.save_token(hf_token)
    api = HfApi()

    push_s2orc(hf_username, project_name)
    push_model(hf_username, project_name)


if __name__ == "__main__":
    push_repo()