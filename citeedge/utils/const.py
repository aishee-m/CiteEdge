import os
from typing import Literal
from joblib import Memory

DATA_DIR = "data"
VECTORSTORE_DIR = "data/db"
ENV_FILE = ".env"
OUT_DIR = "out"
DEFAULT_EMBEDDING_ALIAS = "grit"
DATASET_NAME = Literal["nfcorpus", "train"]
supported_datasets = ["nfcorpus"]
DATASET: DATASET_NAME = "nfcorpus"
S2ORC_DIR = "/scratch/s2orc-20251016"
S2ORC_COLLECTION = "s2orc-paper"

memory = Memory(location="/scratch/jiayul11/CiteEdge/out/cache", verbose=0)


def retrieval_run_dir(dataset: str, model_alias: str = DEFAULT_EMBEDDING_ALIAS, *, allow_legacy: bool = False) -> str:
    run_dir = os.path.join(OUT_DIR, f"{dataset}-{model_alias}-retrieval")
    if allow_legacy and model_alias == DEFAULT_EMBEDDING_ALIAS and not os.path.isdir(run_dir):
        legacy_dir = os.path.join(OUT_DIR, f"{dataset}-retrieval")
        if os.path.isdir(legacy_dir):
            return legacy_dir
    return run_dir
