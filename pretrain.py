import argparse
import os

import yaml
from transformers import TrainingArguments

from citeedge import initialize
from citeedge.index.pretrain import CiteEdgeTrainer
from citeedge.utils import const as C, embed as E


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env-file", "-e", type=str, default=C.ENV_FILE, )
    parser.add_argument("--data-path", "-d", type=str, default=C.DATA_DIR)
    parser.add_argument("--config-path", "-c", type=str, default="config/pretrain.yaml")
    parser.add_argument("--output-path", "-o", type=str, default=C.OUT_DIR)
    parser.add_argument("--llm-config-path", "-l", type=str, default="config/llm.yaml")
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config_path, "r") as f:
        config = yaml.safe_load(f)
    with open(args.llm_config_path, "r") as f:
        llm_config = yaml.safe_load(f)
    initialize(
        env_file=args.env_file, data_dir=args.data_path, out_dir=args.output_path, do_embed=True, do_vectorstore=False,
        embed_args={k: v for k, v in llm_config.get("embed", {}).items() if k not in {"device_id", "max_batch_size"}}
    )

    os.makedirs(os.path.join(C.OUT_DIR, "pretrain"), exist_ok=True)
    training_args = TrainingArguments(
        **config.get("training", {}), output_dir=os.path.join(C.OUT_DIR, "pretrain", f"trainer-{E.embeddings.alias}")
    )
    trainer = CiteEdgeTrainer(**config.get("citeedge", {}), args=training_args)
    trainer.train()

    trainer.model.save_pretrained(os.path.join(C.OUT_DIR, "pretrain", f"final-{E.embeddings.alias}"))


if __name__ == "__main__":
    main()
