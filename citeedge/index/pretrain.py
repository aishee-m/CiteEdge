import os
from typing import Union, Any, Optional

import torch
from datasets import load_dataset
from scipy.optimize import linear_sum_assignment
from torch import nn
from transformers import AutoModel, PreTrainedModel, Trainer

from ..dataset.pretrain import Collator, prepare_dataset
from ..utils import const as C, embed as E


class ClusterRepresenter(nn.Module):
    def __init__(self, base_model: PreTrainedModel):
        super().__init__()
        self.model = base_model
        if hasattr(base_model.config, "d_model"):
            self.hidden_size = base_model.config.d_model
        elif hasattr(base_model.config, "hidden_size"):
            self.hidden_size = base_model.config.hidden_size
        else:
            raise ValueError("No hidden size defined")
        self.in_proj = nn.Sequential(
            nn.Linear(E.embed_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.LayerNorm(self.hidden_size),
            nn.ReLU(),
            nn.Linear(self.hidden_size, E.embed_size),
        )

    def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor, cluster_inputs: torch.Tensor
    ) -> torch.Tensor:
        embeddings = self.model.get_input_embeddings()
        text_embeds = embeddings(input_ids=input_ids, attention_mask=attention_mask)  # B, L, E
        device = text_embeds.device
        batch_size = text_embeds.size(0)
        n_clusters = cluster_inputs.size(1)
        cluster_inputs = self.in_proj(cluster_inputs.view(-1, cluster_inputs.size(-1))).view(
            batch_size, n_clusters, self.hidden_size
        )
        outputs = self.model(
            inputs_embeds=torch.cat([cluster_inputs, text_embeds], dim=1),  # B, K+L, E
            attention_mask=torch.cat([
                torch.ones(batch_size, n_clusters, dtype=attention_mask.dtype, device=device),
                attention_mask
            ], dim=1)  # B, K+L
        )
        out_emb = outputs.last_hidden_state[:, :n_clusters, :]  # B, K, E
        return self.out_proj(out_emb.view(-1, out_emb.size(-1))).view(batch_size, n_clusters, E.embed_size)


class CiteEdgeTrainer(Trainer):
    def __init__(
            self, model: str = "allenai/scibert_scivocab_uncased", n_clusters: int = 5, min_ctx: int = 100, *args,
            loss_offset: float = 3,
            scale: float = 2, pad_scale: float = .01, max_cluster_size: int = 100, sample_ratio: float = 0.5,
            include_paper_loss: bool = True, include_other_paper_loss: bool = True,
            include_context_loss: bool = True, include_other_context_loss: bool = True,
            include_other_cluster_loss: bool = True,
            **kwargs
    ):
        dataset_path = os.path.join(C.DATA_DIR, f"pre-train-data-{E.embeddings.alias}.jsonl.gz")
        if os.path.exists(dataset_path):
            dataset = load_dataset("json", data_files=[dataset_path], split="train", streaming=True)
        else:
            dataset = prepare_dataset(n_clusters=n_clusters, min_ctx=min_ctx)
        super().__init__(
            *args, model=ClusterRepresenter(AutoModel.from_pretrained(model)),
            train_dataset=dataset,
            data_collator=Collator(model, n_clusters, scale, pad_scale, max_cluster_size, sample_ratio),
            **kwargs
        )
        self.loss_offset = loss_offset

        self.include_paper_loss = include_paper_loss
        self.include_other_paper_loss = include_other_paper_loss
        self.include_context_loss = include_context_loss
        self.include_other_context_loss = include_other_context_loss
        self.include_other_cluster_loss = include_other_cluster_loss

    def compute_loss(
        self,
        model: ClusterRepresenter,
        inputs: dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: Optional[torch.Tensor] = None,
    ):
        attention_mask = inputs["attention_mask"]  # B, L
        device = attention_mask.device
        batch_size = attention_mask.shape[0]
        input_cluster_emb = inputs["input_cluster_emb"]  # B, K, E
        n_clusters = input_cluster_emb.shape[1]
        learned_clusters = model(inputs["input_ids"], attention_mask, input_cluster_emb)  # B, K, E
        actual_cluster_emb = inputs["cluster_emb"]  # B, K, E
        distances = torch.cdist(actual_cluster_emb, learned_clusters)  # B, K, K
        matched_indices = [linear_sum_assignment(d.cpu().numpy()) for d in distances]
        for i, (ai, li) in enumerate(matched_indices):
            sorted_indices = np.argsort(ai)
            learned_clusters[i] = learned_clusters[i][li[sorted_indices]]

        if self.include_paper_loss:
            paper_loss_term = torch.norm(learned_clusters - inputs["paper_emb"].unsqueeze(1), dim=-1)  # B, K
        else:
            paper_loss_term = torch.zeros(batch_size, n_clusters, device=device, dtype=torch.float)
        other_paper_sizes = inputs["other_paper_sizes"]  # B, K (max M)
        other_paper_emb = inputs["other_paper_emb"]  # B, K, M, E
        max_size = other_paper_emb.shape[2]
        if self.include_other_paper_loss:
            other_paper_mask = (torch.arange(max_size, device=device).expand(batch_size, n_clusters, max_size) <
                                other_paper_sizes.unsqueeze(-1))  # B, K, M
            l2norm_distances = torch.norm(
                learned_clusters.unsqueeze(2).repeat((1, 1, max_size, 1))[other_paper_mask]
                - other_paper_emb[other_paper_mask], dim=-1
            )  # BKM'
            other_lengths = other_paper_sizes.flatten()  # BK
            weight = (1 / other_lengths).repeat_interleave(other_lengths)  # BKM'
            other_paper_loss_term = torch.stack([
                x.sum() for x in (l2norm_distances * weight).split(other_lengths.tolist())
            ]).view(batch_size, n_clusters)  # B, K
        else:
            other_paper_loss_term = torch.zeros(batch_size, n_clusters, device=device, dtype=torch.float)

        if self.include_context_loss:
            context_sizes = inputs["context_sizes"]  # B, K (max E)
            context_emb = inputs["context_emb"]  # B, K, M, E
            context_mask = (torch.arange(max_size, device=device).expand(batch_size, n_clusters, max_size)
                            < context_sizes.unsqueeze(-1))  # B, K, M
            l2norm_distances = torch.norm(
                learned_clusters.unsqueeze(2).repeat((1, 1, max_size, 1))[context_mask]
                - context_emb[context_mask], dim=-1
            )  # BKM'
            other_lengths = context_sizes.flatten()
            weight = (1 / other_lengths).repeat_interleave(other_lengths)  # BKM'
            context_loss_term = torch.stack([
                x.sum() for x in (l2norm_distances * weight).split(other_lengths.tolist())
            ]).view(batch_size, n_clusters)   # B, K
        else:
            context_loss_term = torch.zeros(batch_size, n_clusters, device=device, dtype=torch.float)

        other_context_loss_term = torch.zeros(batch_size, n_clusters, device=device, dtype=torch.float)
        other_cluster_loss_term = torch.zeros(batch_size, n_clusters, device=device, dtype=torch.float)
        for cluster_id in range(n_clusters):
            if self.include_other_context_loss or self.include_other_cluster_loss:
                cluster_mask = torch.ones(n_clusters, device=device, dtype=torch.bool)
                cluster_mask[cluster_id] = False

            if self.include_other_context_loss:
                other_context_mask = context_mask[:, cluster_mask]  # B, K-1, M
                learned_cluster = learned_clusters[:, cluster_id]  # B, E
                l2norm_distances = torch.norm(
                    learned_cluster.unsqueeze(1).unsqueeze(1).repeat((1, n_clusters - 1, max_size, 1))[other_context_mask]
                    - context_emb[:, cluster_mask][other_context_mask], dim=-1
                )  # B(K-1)M'
                other_context_sizes = context_sizes[:, cluster_mask].flatten()  # B(K-1)
                weight = (1 / other_context_sizes).repeat_interleave(other_context_sizes)  # B(K-1)M'
                other_context_loss_term[cluster_id] = torch.stack([
                    x.sum() for x in (l2norm_distances * weight).split(other_context_sizes.tolist())
                ]).view(batch_size, n_clusters - 1).mean(dim=-1)  # B

            if self.include_other_cluster_loss:
                other_learned_clusters = learned_clusters[:, cluster_mask]  # B, K-1, E
                other_cluster_loss_term[cluster_id] = torch.norm(
                    learned_cluster.unsqueeze(1) - other_learned_clusters, dim=-1
                ).mean(dim=-1)  # B

        loss = (paper_loss_term - other_paper_loss_term + context_loss_term
                - other_context_loss_term - other_cluster_loss_term)  # B, K
        loss = (loss + self.loss_offset).clamp(min=0).mean()

        return (loss, learned_clusters) if return_outputs else loss