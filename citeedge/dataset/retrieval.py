import functools
import os
from typing import Any, Dict

from datasets import (
    Dataset, List, Value,
    concatenate_datasets, disable_progress_bar, enable_progress_bar, load_dataset
)

from ..utils import const as C


def _process_nfcorpus(row: Dict[str, Any], answers: Dataset) -> Dict[str, Any]:
    disable_progress_bar()
    result = {"passages": [
        {"corpus_id": ans["corpus-id"], "score": ans["score"]} for ans in
        answers.filter(lambda ans: ans["query-id"] == row["query_id"], desc=None)
    ]}
    enable_progress_bar()
    return result


def process_dataset(dataset: C.DATASET_NAME, data_dir: str = C.DATA_DIR):
    os.makedirs(data_dir, exist_ok=True)
    new_feature = List({
        "corpus_id": Value("string"),
        "score": Value("float32")
    })
    if dataset == "nfcorpus":
        loaded_dataset = load_dataset("mteb/nfcorpus", "queries", split="queries")
        loaded_dataset = loaded_dataset.rename_columns({"_id": "query_id", "text": "query"})
        answers = load_dataset("mteb/nfcorpus", "default")
        answers = concatenate_datasets([answers[split] for split in answers])
        features = loaded_dataset.features.copy()
        features["passages"] = new_feature
        loaded_dataset = loaded_dataset.map(
            functools.partial(_process_nfcorpus, answers=answers), remove_columns=[], desc="Combining dataset",
            features=features,
        )
    else:
        raise ValueError(f"Dataset {dataset} is not yet supported.")

    seen_ids = set()
    loaded_dataset = loaded_dataset.filter(lambda x: not (x["query_id"] in seen_ids or seen_ids.add(x["query_id"])))
    loaded_dataset.to_json(os.path.join(data_dir, f"{dataset}-retrieval.jsonl"), orient="records", lines=True)
    # each row has columns: query_id, query, passages {corpus_id, score}