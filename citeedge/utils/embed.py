# launch vllm endpoint before running
from typing import List, Optional

import requests
import torch
from langchain_core.embeddings import Embeddings
from .const import DEFAULT_EMBEDDING_ALIAS
# from langchain_openai.embeddings import OpenAIEmbeddings

class VLLMEmbeddings(Embeddings):
    def __init__(self, model_name: str, port: int, alias: str):
        super().__init__()
        self.model_name = model_name
        self.alias = alias
        self.port = port

    def embed(self, sentences: List[str]) -> torch.Tensor:
        if "gritlm" in self.model_name.lower():
            sentences = [
                f"<|embed|>\n{s}" for s in sentences
            ]
        response = requests.post(f"http://localhost:{self.port}/v1/embeddings", json={
            "model": self.model_name,
            "input": sentences,
        })
        response.raise_for_status()
        result = []
        for item in response.json()["data"]:
            result.append(item["embedding"])
        return torch.tensor(result)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.embed(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self.embed([text]).tolist()[0]

embeddings: Optional[VLLMEmbeddings] = None
embed_size: int = -1


def initialize_embeddings(
        model: str = "parasail-ai/GritLM-7B-vllm", port: int = 8001, model_alias: str = DEFAULT_EMBEDDING_ALIAS,
        embedding_ctx_length: int = 32700
):
    global embeddings, embed_size
    # embeddings = OpenAIEmbeddings(
    #     model=model, base_url=f"http://localhost:{port}/v1", api_key="not-needed",
    #     check_embedding_ctx_length=True, tiktoken_enabled=False, embedding_ctx_length=embedding_ctx_length
    # )
    embeddings = VLLMEmbeddings(model, port, model_alias)
    embed_size = len(embeddings.embed_query("test"))
