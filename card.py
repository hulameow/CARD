#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
card.py

CARD: Cluster-level Adaptation with Reward-guided Decoding
Paper-aligned implementation.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Config
# ============================================================

@dataclass
class CardLogitSteerConfig:
    hidden_size: int
    projection_dim: int
    vocab_size: int
    num_users: int
    fix_user_embeddings: bool = False
    freeze_base_model: bool = True


# ============================================================
# Model
# ============================================================

class CardLogitSteerModel(nn.Module):
    """
    CARD logit steering model.

    - Uses last-4-layer hidden states
    - Applies token-level steering
    - Restricts correction to answer positions during training
    """

    def __init__(self, base_model: nn.Module, config: CardLogitSteerConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config

        if config.freeze_base_model:
            for p in self.base_model.parameters():
                p.requires_grad = False

        base_dtype = next(base_model.parameters()).dtype

        # P: 4H -> J
        self.proj = nn.Linear(
            4 * config.hidden_size,
            config.projection_dim,
            bias=False,
            ).to(dtype=base_dtype)

        # U: J -> |V|
        self.vocab_map = nn.Linear(
            config.projection_dim,
            config.vocab_size,
            bias=False,
        ).to(dtype=base_dtype)

        # λ_u
        self.user_embeddings = nn.Embedding(
            config.num_users,
            config.projection_dim,
        ).to(dtype=base_dtype)

        if config.fix_user_embeddings:
            for p in self.user_embeddings.parameters():
                p.requires_grad = False

    # --------------------------------------------------------

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            user_ids: Optional[torch.Tensor] = None,
            labels: Optional[torch.Tensor] = None,
            beta: float = 1.0,
            top_k: Optional[int] = None,
            return_correction: bool = False,
            **base_model_kwargs,
    ):
        """
        Args:
            input_ids: (B, T)
            attention_mask: (B, T)
            user_ids: (B,)
            labels: (B, T), -100 for non-answer tokens
            beta: steering strength
            top_k: restrict correction to top-k base logits
        """
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            **base_model_kwargs,
        )

        base_logits = outputs.logits            # (B, T, V)
        hidden_states = outputs.hidden_states   # tuple[(B, T, H)]

        if user_ids is None:
            return base_logits, None

        if user_ids.dim() > 1:
            user_ids = user_ids.view(-1)

        B, T, V = base_logits.shape

        # last-4 layers
        h = torch.cat(hidden_states[-4:], dim=-1)   # (B, T, 4H)

        # projection
        z = self.proj(h)                             # (B, T, J)

        # user modulation
        u = self.user_embeddings(user_ids).unsqueeze(1)  # (B, 1, J)
        s = z * u                                    # (B, T, J)

        # vocab correction
        delta = self.vocab_map(s)                    # (B, T, V)

        # mask to answer positions
        if labels is not None:
            mask = (labels != -100).unsqueeze(-1).float()
            delta = delta * mask

        # top-k restriction
        if top_k is not None and top_k < V:
            k = max(1, min(top_k, V))
            _, idx = torch.topk(base_logits, k=k, dim=-1)
            keep = torch.zeros_like(base_logits, dtype=torch.bool)
            keep.scatter_(2, idx, True)
            delta = torch.where(keep, delta, torch.zeros_like(delta))

        logits = base_logits + beta * delta
        return (logits, delta) if return_correction else (logits, None)


# ============================================================
# Log-prob utilities
# ============================================================

def _sequence_logprobs(
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
) -> torch.Tensor:
    B, T, V = logits.shape

    logits = logits.view(B * T, V)
    labels = labels.view(B * T)

    ce = F.cross_entropy(
        logits,
        labels,
        reduction="none",
        ignore_index=ignore_index,
    ).view(B, T)

    mask = (labels.view(B, T) != ignore_index).float()
    return (-ce * mask).sum(dim=1)


def pairwise_preference_loss(
        pos_logits: torch.Tensor,
        neg_logits: torch.Tensor,
        pos_labels: torch.Tensor,
        neg_labels: torch.Tensor,
        ignore_index: int = -100,
) -> torch.Tensor:
    """
    Bradley–Terry pairwise loss with length normalization.
    """
    pos_lp = _sequence_logprobs(pos_logits, pos_labels, ignore_index)
    neg_lp = _sequence_logprobs(neg_logits, neg_labels, ignore_index)

    pos_len = (pos_labels != ignore_index).sum(dim=1).clamp(min=1)
    neg_len = (neg_labels != ignore_index).sum(dim=1).clamp(min=1)

    pos_lp = pos_lp / pos_len
    neg_lp = neg_lp / neg_len

    return -F.logsigmoid(pos_lp - neg_lp).mean()


# ============================================================
# Training loop
# ============================================================

def train_one_epoch(
        model: CardLogitSteerModel,
        data_loader: Iterable,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        tokenizer,
        beta: float = 1.0,
        top_k: Optional[int] = 100,
        ignore_index: int = -100,
) -> float:
    model.train()
    total_loss, n = 0.0, 0

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise ValueError("tokenizer.pad_token_id is None")

    for batch in data_loader:
        (
            pos_ids,
            pos_labels,
            pos_users,
            neg_ids,
            neg_labels,
            neg_users,
        ) = batch

        pos_ids = pos_ids.to(device)
        pos_labels = pos_labels.to(device)
        pos_users = pos_users.to(device)

        neg_ids = neg_ids.to(device)
        neg_labels = neg_labels.to(device)
        neg_users = neg_users.to(device)

        pos_mask = (pos_ids != pad_id).long()
        neg_mask = (neg_ids != pad_id).long()

        optimizer.zero_grad()

        pos_logits, _ = model(
            pos_ids,
            pos_mask,
            pos_users,
            pos_labels,
            beta=beta,
            top_k=top_k,
        )
        neg_logits, _ = model(
            neg_ids,
            neg_mask,
            neg_users,
            neg_labels,
            beta=beta,
            top_k=top_k,
        )

        loss = pairwise_preference_loss(
            pos_logits,
            neg_logits,
            pos_labels,
            neg_labels,
            ignore_index,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        n += 1

    return total_loss / max(1, n)
