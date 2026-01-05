#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_card_new_users_from_pref_pairs.py
Step 2: Train new-user preference vectors (λ_u) using offline preference pairs.
Input:
  - JSONL from prepare_lamp4_pref_pairs_vllm.py
  - Original CARD checkpoints per cluster (card_dir/cluster_{cid}/card_parameters.pt)
  - LoRA adapters per cluster (lora_dir/cluster_{cid})
Output:
  - One updated CARD checkpoint per cluster:
      output_card_dir/cluster_{cid}/card_parameters.pt
Only user_embeddings are updated; base model, LoRA, proj, and vocab_map remain frozen.
单卡示例：
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
python train_card_new_users_from_pref_pairs.py \
  --pref-jsonl       /opt/tiger/PLLM2.0/lamp4_pref_pairs_dev.jsonl \
  --base-model       Qwen/Qwen3-8B \
  --lora-dir         /opt/tiger/PLLM2.0/cluster_loras_lamp4 \
  --card-dir         /opt/tiger/PLLM2.0/card_models_lamp4 \
  --output-card-dir  /opt/tiger/PLLM2.0/card_new_users/updated_card_lamp4 \
  --max-length       1024 \
  --batch-size       4 \
  --epochs           3 \
  --lr               1e-2 \
  --beta             1.0 \
  --top-k            0
8 卡并行示例见文件尾注释。
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

from train_card_new_users_from_pref_pairs import CardLogitSteerModel, CardLogitSteerConfig


# ---------------------------------------------------------------------
# Encoding and loss utilities
# ---------------------------------------------------------------------

def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "user", "content": user_prompt},
    ]
    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return chat_text


def encode_with_labels(tokenizer, user_prompt: str, answer: str, max_length: int):
    """
    Chat-style encoding:
      [chat_prompt(user)] + answer
    The chat prompt part is masked with -100 in labels, so loss is only on answer tokens.
    """
    chat_prompt = build_chat_prompt(tokenizer, user_prompt)

    ctx_ids = tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
    ans_ids = tokenizer(f" {answer}", add_special_tokens=False)["input_ids"]

    full_ids = ctx_ids + ans_ids
    labels = [-100] * len(ctx_ids) + ans_ids

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        labels = labels[:max_length]

    pad_len = max_length - len(full_ids)
    if pad_len > 0:
        full_ids = full_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

    return (
        torch.tensor(full_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


def compute_log_prob(
        logits: torch.Tensor,
        labels: torch.Tensor,
        ignore_index: int = -100,
        length_normalize: bool = True,
) -> torch.Tensor:
    """
    Compute log p(answer | context) per sample, optionally normalized by answer length.
    """
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    batch_size, seq_len, vocab_size = log_probs.shape

    log_probs_flat = log_probs.view(batch_size * seq_len, vocab_size)
    labels_flat = labels.view(batch_size * seq_len)

    mask = labels_flat != ignore_index
    if mask.sum() == 0:
        return torch.zeros(batch_size, device=log_probs.device)

    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    labels_valid = labels_flat[idx]
    log_probs_valid = log_probs_flat[idx, labels_valid]

    sample_ids = idx // seq_len
    log_prob_sum = torch.zeros(batch_size, device=log_probs.device)
    token_count = torch.zeros(batch_size, device=log_probs.device)

    log_prob_sum.index_add_(0, sample_ids, log_probs_valid)
    token_count.index_add_(0, sample_ids, torch.ones_like(log_probs_valid))

    if length_normalize:
        token_count = torch.clamp(token_count, min=1.0)
        log_prob_sum = log_prob_sum / token_count

    return log_prob_sum


def preference_loss(
        card_model: CardLogitSteerModel,
        pos_ids: torch.Tensor,
        pos_labels: torch.Tensor,
        pos_user_ids: torch.Tensor,
        neg_ids: torch.Tensor,
        neg_labels: torch.Tensor,
        neg_user_ids: torch.Tensor,
        beta: float,
        top_k: int,
        pad_token_id: int,
        ignore_index: int = -100,
        length_normalize: bool = True,
) -> torch.Tensor:
    device = pos_ids.device
    pos_attn = (pos_ids != pad_token_id).long()
    neg_attn = (neg_ids != pad_token_id).long()

    pos_logits, _ = card_model(pos_ids, pos_attn, pos_user_ids, pos_labels, beta, top_k)
    neg_logits, _ = card_model(neg_ids, neg_attn, neg_user_ids, neg_labels, beta, top_k)

    logp_pos = compute_log_prob(pos_logits, pos_labels, ignore_index, length_normalize)
    logp_neg = compute_log_prob(neg_logits, neg_labels, ignore_index, length_normalize)

    diff = logp_pos - logp_neg
    loss = -torch.log(torch.sigmoid(diff + 1e-8)).mean()
    return loss


# ---------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------

class PrefDataset(Dataset):
    def __init__(
            self,
            records: List[Dict[str, Any]],
            tokenizer,
            max_length: int,
    ):
        """
        records: list of dicts with keys: user_id, user_prompt, pos, neg.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        self.examples: List[Dict[str, Any]] = []
        self.user2idx: Dict[str, int] = {}

        for rec in records:
            uid = str(rec["user_id"])
            if uid not in self.user2idx:
                self.user2idx[uid] = len(self.user2idx)

        print(f"[dataset] Number of new users in this cluster: {len(self.user2idx)}")
        print(f"[dataset] Number of preference examples in this cluster: {len(records)}")

        for rec in records:
            uid = str(rec["user_id"])
            user_prompt = rec["user_prompt"]
            pos = rec["pos"]
            neg = rec["neg"]

            pos_ids, pos_labels = encode_with_labels(
                tokenizer, user_prompt, pos, max_length
            )
            neg_ids, neg_labels = encode_with_labels(
                tokenizer, user_prompt, neg, max_length
            )

            self.examples.append(
                {
                    "user_local_idx": self.user2idx[uid],
                    "pos_ids": pos_ids,
                    "pos_labels": pos_labels,
                    "neg_ids": neg_ids,
                    "neg_labels": neg_labels,
                }
            )

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx: int):
        e = self.examples[idx]
        return {
            "user_local_idx": e["user_local_idx"],
            "pos_ids": e["pos_ids"],
            "pos_labels": e["pos_labels"],
            "neg_ids": e["neg_ids"],
            "neg_labels": e["neg_labels"],
        }


# ---------------------------------------------------------------------
# CARD loader
# ---------------------------------------------------------------------

def load_card_for_cluster(
        cid: int,
        base_model_name: str,
        lora_dir: str,
        card_dir: str,
        device: torch.device,
) -> Tuple[CardLogitSteerModel, Dict[str, Any]]:
    """
    Load base model, cluster LoRA, and CARD parameters for a specific cluster.
    """
    print(f"[card] Loading cluster {cid} CARD + base + LoRA")

    base = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    lora_path = os.path.join(lora_dir, f"cluster_{cid}")
    if os.path.isdir(lora_path):
        print(f"[card] Loading LoRA from {lora_path}")
        base = PeftModel.from_pretrained(base, lora_path)
    else:
        print(f"[card] WARNING: no LoRA dir for cluster {cid}, using base model only")

    card_path = os.path.join(card_dir, f"cluster_{cid}", "card_parameters.pt")
    if not os.path.exists(card_path):
        raise FileNotFoundError(f"CARD parameters not found: {card_path}")

    ckpt = torch.load(card_path, map_location="cpu")
    cfg = ckpt["config"]

    card_cfg = CardLogitSteerConfig(
        hidden_size=cfg["hidden_size"],
        projection_dim=cfg["projection_dim"],
        vocab_size=cfg["vocab_size"],
        num_users=cfg["num_users"],
        freeze_base_model=True,
    )

    card_model = CardLogitSteerModel(base, card_cfg)
    card_model.proj.load_state_dict(ckpt["proj"])
    card_model.vocab_map.load_state_dict(ckpt["vocab_map"])
    card_model.user_embeddings.load_state_dict(ckpt["user_embeddings"])

    card_model.to(device)
    print(f"[card] Loaded CARD for cluster {cid}, training users: {cfg['num_users']}")
    return card_model, cfg


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pref-jsonl", type=str, required=True,
                        help="Preference pairs JSONL from prepare_lamp4_pref_pairs_vllm.py.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--lora-dir", type=str, required=True,
                        help="Directory with cluster_{cid} LoRA adapters.")
    parser.add_argument("--card-dir", type=str, required=True,
                        help="Directory with original CARD checkpoints (cluster_{cid}/card_parameters.pt).")
    parser.add_argument("--output-card-dir", type=str, required=True,
                        help="Directory to save updated CARD checkpoints with new users.")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0,
                        help="CARD steering top-k; <= 0 means no top-k truncation.")
    # 🔽 新增：cluster 分片参数，用于多 GPU 并行
    parser.add_argument("--cluster-shard-index", type=int, default=0,
                        help="Shard index of clusters to train on (0-based).")
    parser.add_argument("--cluster-shard-total", type=int, default=1,
                        help="Total number of cluster shards (e.g., 8 for 8 GPUs).")

    args = parser.parse_args()

    print("\n====================== Step 2: Train new-user lambdas (λ_u) ======================\n")
    print(f"Cluster shard: index={args.cluster_shard_index}, total={args.cluster_shard_total}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    effective_top_k = args.top_k if args.top_k and args.top_k > 0 else None

    # -----------------------------------------------------------------
    # Load all preference pairs and group them by cluster
    # -----------------------------------------------------------------
    cluster_to_records: Dict[int, List[Dict[str, Any]]] = defaultdict(list)

    with open(args.pref_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            cid = int(rec["cluster_id"])
            cluster_to_records[cid].append(rec)

    print("[data] Clusters found in pref JSONL:")
    for cid, recs in sorted(cluster_to_records.items()):
        print(f"  Cluster {cid}: {len(recs)} preference samples")

    # -----------------------------------------------------------------
    # Tokenizer
    # -----------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id

    # -----------------------------------------------------------------
    # Train per cluster
    # -----------------------------------------------------------------
    output_root = Path(args.output_card_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    for cid, records in sorted(cluster_to_records.items()):
        # 🔽 分片逻辑：每个进程只训练自己的那部分 cluster
        if args.cluster_shard_total > 1:
            if (cid % args.cluster_shard_total) != args.cluster_shard_index:
                continue

        print(f"\n========== Training cluster {cid} ==========")

        cluster_output_dir = output_root / f"cluster_{cid}"
        cluster_output_dir.mkdir(parents=True, exist_ok=True)
        out_card_path = cluster_output_dir / "card_parameters.pt"

        dataset = PrefDataset(records, tokenizer, args.max_length)
        if len(dataset) == 0:
            print(f"[cluster {cid}] No preference examples, skipping.")
            continue

        data_loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
        )

        # ---- safely load CARD; skip clusters with no checkpoint ----
        try:
            card_model, cfg = load_card_for_cluster(
                cid, args.base_model, args.lora_dir, args.card_dir, device
            )
        except FileNotFoundError as e:
            print(f"[cluster {cid}] {e}. Skipping this cluster.")
            continue

        # Expand user_embeddings: old users + new users
        old_emb = card_model.user_embeddings
        old_num_users, dim = old_emb.weight.shape
        num_new_users = len(dataset.user2idx)

        new_emb = torch.nn.Embedding(
            old_num_users + num_new_users,
            dim,
            dtype=old_emb.weight.dtype,
            ).to(device)

        with torch.no_grad():
            new_emb.weight[:old_num_users] = old_emb.weight.data.clone()
            new_emb.weight[old_num_users:].zero_()

        card_model.user_embeddings = new_emb

        # Freeze everything except user_embeddings
        for p in card_model.parameters():
            p.requires_grad = False
        card_model.user_embeddings.weight.requires_grad = True

        optimizer = torch.optim.AdamW(
            [{"params": [card_model.user_embeddings.weight], "lr": args.lr}]
        )

        print(
            f"[cluster {cid}] old_num_users = {old_num_users}, "
            f"num_new_users = {num_new_users}, "
            f"total_user_embeddings = {old_num_users + num_new_users}"
        )

        for epoch in range(1, args.epochs + 1):
            card_model.train()
            total_loss = 0.0
            num_batches = 0

            for batch in data_loader:
                pos_ids = batch["pos_ids"].to(device)
                pos_labels = batch["pos_labels"].to(device)
                neg_ids = batch["neg_ids"].to(device)
                neg_labels = batch["neg_labels"].to(device)

                user_local = batch["user_local_idx"].to(device)
                user_global = user_local + old_num_users

                optimizer.zero_grad()
                loss = preference_loss(
                    card_model,
                    pos_ids,
                    pos_labels,
                    user_global,
                    neg_ids,
                    neg_labels,
                    user_global,
                    args.beta,
                    effective_top_k,
                    pad_token_id,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    card_model.user_embeddings.weight, max_norm=1.0
                )
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            print(f"[cluster {cid}] Epoch {epoch} - loss = {avg_loss:.4f}")

        # Save updated CARD parameters (including new user embeddings and mapping)
        card_model.eval()
        ckpt_out = {
            "config": cfg,
            "proj": card_model.proj.state_dict(),
            "vocab_map": card_model.vocab_map.state_dict(),
            "user_embeddings": card_model.user_embeddings.state_dict(),
            "old_num_users": old_num_users,
            "user2idx_new": dataset.user2idx,
        }
        torch.save(ckpt_out, out_card_path)
        print(f"[cluster {cid}] Saved updated CARD checkpoint to: {out_card_path}")

    print("\n[done] All clusters processed.")


if __name__ == "__main__":
    main()