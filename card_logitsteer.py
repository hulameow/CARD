#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
card_logitsteer.py

Card-LogitSteer: decoding-time personalization via logit steering.

Learns:
- P : projection from last-4-layer hidden states to low-rank space
- U : mapping from low-rank space to vocabulary logits
- e_u : per-user preference vectors

Base model is frozen by default.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional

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
    def __init__(self, base_model: nn.Module, config: CardLogitSteerConfig):
        super().__init__()
        self.base_model = base_model
        self.config = config

        if config.freeze_base_model:
            for p in self.base_model.parameters():
                p.requires_grad = False

        # P: (J, 4H)
        self.P = nn.Parameter(
            torch.randn(config.projection_dim, 4 * config.hidden_size) * 0.02
        )

        # U: (V, J)
        self.U = nn.Parameter(
            torch.randn(config.vocab_size, config.projection_dim) * 0.02
        )

        # user embeddings: (|U|, J)
        self.user_embeddings = nn.Embedding(
            config.num_users, config.projection_dim
        )

        if config.fix_user_embeddings:
            for p in self.user_embeddings.parameters():
                p.requires_grad = False

    # --------------------------------------------------------

    @staticmethod
    def extract_last_four(hidden_states: Tuple[torch.Tensor, ...]) -> torch.Tensor:
        # hidden_states: (layer, B, T, H)
        return torch.cat(hidden_states[-4:], dim=-1)  # (B, T, 4H)

    # --------------------------------------------------------

    def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
            user_ids: Optional[torch.Tensor] = None,
            return_correction: bool = False,
    ):
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        base_logits = outputs.logits  # (B, T, V)

        if user_ids is None:
            return base_logits, None

        # (B, T, 4H)
        h = self.extract_last_four(outputs.hidden_states)

        # pool over tokens
        h_bar = h.mean(dim=1)  # (B, 4H)

        # low-rank projection
        z = h_bar @ self.P.t()  # (B, J)

        # user modulation
        e_u = self.user_embeddings(user_ids)  # (B, J)
        s = z * e_u

        # vocab correction
        delta = s @ self.U.t()  # (B, V)

        # apply to all time steps
        delta = delta.unsqueeze(1).expand_as(base_logits)
        logits = base_logits + delta

        return (logits, delta) if return_correction else (logits, None)


# ============================================================
# Pairwise preference loss
# ============================================================

def pairwise_loss(
        pos_logits: torch.Tensor,
        neg_logits: torch.Tensor,
        labels: torch.Tensor,
        beta: float = 1.0,
) -> torch.Tensor:
    """
    Bradley–Terry / BPR-style loss:
        L = - log σ( β ( log p(y|x,u)_pos - log p(y|x,u)_neg ) )
    """

    pos_nll = F.cross_entropy(
        pos_logits.view(-1, pos_logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view(labels.size()).sum(dim=1)

    neg_nll = F.cross_entropy(
        neg_logits.view(-1, neg_logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view(labels.size()).sum(dim=1)

    diff = beta * (-pos_nll + neg_nll)
    return -F.logsigmoid(diff).mean()


# ============================================================
# One epoch training loop (template)
# ============================================================

def train_one_epoch(
        model: CardLogitSteerModel,
        dataloader,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        beta: float = 1.0,
):
    """
    Expects batches of:
      (pos_input_ids, pos_labels, pos_user_ids,
       neg_input_ids, neg_labels, neg_user_ids)
    """

    model.train()
    total_loss, n = 0.0, 0

    for batch in dataloader:
        (
            pos_ids, pos_labels, pos_users,
            neg_ids, neg_labels, neg_users,
        ) = [x.to(device) for x in batch]

        optimizer.zero_grad()

        pos_logits, _ = model(pos_ids, user_ids=pos_users)
        neg_logits, _ = model(neg_ids, user_ids=neg_users)

        loss = pairwise_loss(pos_logits, neg_logits, pos_labels, beta)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        n += 1

    return total_loss /_
