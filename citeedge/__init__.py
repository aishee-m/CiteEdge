import os
from pathlib import Path
from typing import Any, Dict

from dotenv import load_dotenv

from .utils import const as C, initialize_embeddings, initialize_s2orc_corpus, initialize_vectorstore


def initialize(
        dataset: C.DATASET_NAME = "nfcorpus", env_file: str = C.ENV_FILE, data_dir: str = C.DATA_DIR,
        vectorstore_dir: str = C.VECTORSTORE_DIR, out_dir: str = C.OUT_DIR,
        do_embed: bool = False, embed_args: Dict[str, Any] = {},
        do_vectorstore: bool = False,
        do_s2orc_corpus: bool = False
):
    C.DATASET = dataset
    C.ENV_FILE = env_file
    if os.path.exists(env_file):
        load_dotenv(env_file)
    base_out_dir = os.getenv("BASE_OUT", ".")
    C.DATA_DIR = os.path.join(base_out_dir, data_dir)
    C.VECTORSTORE_DIR = os.path.join(base_out_dir, vectorstore_dir)
    C.OUT_DIR = os.path.join(base_out_dir, out_dir)
    Path(C.DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(C.VECTORSTORE_DIR).mkdir(parents=True, exist_ok=True)
    Path(C.OUT_DIR).mkdir(parents=True, exist_ok=True)

    if do_embed:
        initialize_embeddings(**embed_args)
    if do_vectorstore:
        initialize_vectorstore(ds_dir=C.VECTORSTORE_DIR, dataset=dataset)
    if do_s2orc_corpus:
        initialize_s2orc_corpus()
