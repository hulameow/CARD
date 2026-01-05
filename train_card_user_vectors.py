#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_card_user_vectors.py

Train CARD user preference vectors for LaMP-7 Tweet Paraphrase.

- Uses preference pairs (gold vs cluster-LoRA output)
- Chat-style prompts (user only, thinking disabled)
- Pairwise Bradley–Terry loss
- Base model + cluster LoRA are frozen
"""

import os
import json
import random
import argparse
from functools import partial

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from tqdm import tqdm

from card import (
    CardLogitSteerModel,
    CardLogitSteerConfig,
    train_one_epoch,
)


# ============================================================
# Dataset
# ============================================================

class PreferenceDataset(Dataset):
    """
    LaMP-7 preference dataset with pre-tokenization.
    Each question_id corresponds to one user.
    """

    def __init__(self, data, tokenizer, max_length):
        self.tokenizer = tokenizer
        self.max_length = max_length

        users = sorted(set(x["in"] for x in data))
        self.user_to_idx = {u: i for i, u in enumerate(users)}
        self.num_users = len(users)

        self.samples = []

        for x in tqdm(data, desc="Tokenizing"):
            uid = self.user_to_idx[x["in"]]

            messages = [{"role": "user", "content": x["xn"]}]
            chat = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

            prompt_ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            pos_ids = tokenizer(" " + x["y1n"], add_special_tokens=False)["input_ids"]
            neg_ids = tokenizer(" " + x["y2n"], add_special_tokens=False)["input_ids"]

            pos_input = (prompt_ids + pos_ids)[:max_length]
            neg_input = (prompt_ids + neg_ids)[:max_length]

            pos_labels = ([-100] * len(prompt_ids) + pos_ids)[:max_length]
            neg_labels = ([-100] * len(prompt_ids) + neg_ids)[:max_length]

            self.samples.append({
                "pos_input_ids": pos_input,
                "pos_labels": pos_labels,
                "neg_input_ids": neg_input,
                "neg_labels": neg_labels,
                "user_idx": uid,
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


# ============================================================
# Collator
# ============================================================

def collate_fn(batch, pad_id):
    max_pos = max(len(x["pos_input_ids"]) for x in batch)
    max_neg = max(len(x["neg_input_ids"]) for x in batch)

    def pad(seq, L, v):
        return seq + [v] * (L - len(seq))

    pos_ids, pos_lbls = [], []
    neg_ids, neg_lbls = [], []
    users = []

    for x in batch:
        pos_ids.append(pad(x["pos_input_ids"], max_pos, pad_id))
        pos_lbls.append(pad(x["pos_labels"], max_pos, -100))
        neg_ids.append(pad(x["neg_input_ids"], max_neg, pad_id))
        neg_lbls.append(pad(x["neg_labels"], max_neg, -100))
        users.append(x["user_idx"])

    users = torch.tensor(users, dtype=torch.long)

    return (
        torch.tensor(pos_ids),
        torch.tensor(pos_lbls),
        users,
        torch.tensor(neg_ids),
        torch.tensor(neg_lbls),
        users,
    )


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preference-data", required=True)
    parser.add_argument("--cluster-lora-path", required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", default="./card_models_lamp7")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pairs-per-user", type=int, default=10)
    args = parser.parse_args()

    # --------------------------------------------------------
    # Load preference data
    # --------------------------------------------------------

    data = json.load(open(args.preference_data))
    random.seed(42)

    user_map = {}
    for x in data:
        user_map.setdefault(x["in"], []).append(x)

    filtered = []
    for xs in user_map.values():
        filtered.extend(xs[: args.max_pairs_per_user])

    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    dataset = PreferenceDataset(filtered, tokenizer, args.max_length)
    collate = partial(collate_fn, pad_id=tokenizer.pad_token_id)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )

    # --------------------------------------------------------
    # Load base model + cluster LoRA
    # --------------------------------------------------------

    base = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if os.path.isdir(args.cluster_lora_path):
        base = PeftModel.from_pretrained(base, args.cluster_lora_path)

    config = CardLogitSteerConfig(
        hidden_size=base.config.hidden_size,
        projection_dim=args.projection_dim,
        vocab_size=base.config.vocab_size,
        num_users=dataset.num_users,
        freeze_base_model=True,
    )

    model = CardLogitSteerModel(base, config)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.P},
            {"params": model.U},
            {"params": model.user_embeddings.parameters()},
        ],
        lr=args.lr,
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    for epoch in range(args.epochs):
        loss = train_one_epoch(
            model=model,
            dataloader=loader,
            optimizer=optimizer,
            device=device,
            beta=args.beta,
        )
        print(f"Epoch {epoch+1}: loss={loss:.4f}")

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    os.makedirs(args.output_dir, exist_ok=True)

    torch.save(
        {
            "P": model.P.state_dict(),
            "U": model.U.state_dict(),
            "user_embeddings": model.user_embeddings.state_dict(),
            "user_to_idx": dataset.user_to_idx,
            "config": vars(config),
        },
        os.path.join(args.output_dir, "card_parameters.pt"),
    )

    print(f"Saved to {args.output_dir}")


if __name__ == "__main__":
    main()
