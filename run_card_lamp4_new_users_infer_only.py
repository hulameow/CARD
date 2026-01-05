#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_card_lamp4_new_users_infer_only.py
Step 3: Inference only.
For each user in the LaMP-4 dev set:
  - Use profile history to assign a cluster.
  - Use pre-trained CARD with new-user embeddings (from step 2).
  - Evaluate on the main dev question:
      baseline: LoRA-only (beta=0, no CARD)
      personalized: LoRA + CARD with user-specific λ_u
Output: JSON list with baseline and personalized headlines and basic stats.
Example:
python run_card_lamp4_new_users_infer_only.py \
  --test-data    /opt/tiger/PLLM2.0/dataset/LaMP_7_user/dev/dev_questions.json \
  --outputs-data /opt/tiger/PLLM2.0/dataset/LaMP_7_user/dev/dev_outputs.json \
  --cluster-info /opt/tiger/PLLM2.0/clustering_lamp7/cluster_info_k5_kmeans.json \
  --base-model   Qwen/Qwen3-8B \
  --lora-dir     /opt/tiger/PLLM2.0/cluster_loras_lamp7_k5\
  --card-dir     /opt/tiger/PLLM2.0/card_new_users/updated_card_lamp7 \
  --output-json  /opt/tiger/PLLM2.0/card_new_users/lamp7_new_users_dev_results_100.json \
  --train-history 10 \
  --beta          1.0 \
  --top-k         0 \
  --max-new-tokens 32 \
  --repetition-penalty 1.1
"""

import os
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sentence_transformers import SentenceTransformer

from card import CardLogitSteerModel, CardLogitSteerConfig

# ---------------------------------------------------------------------
# Stopping & repetition control
# ---------------------------------------------------------------------

STOP_STRINGS = ["\n", "\n\n", "###", "Title:", "HEADLINE:", "--", " - ", ">"]


# ---------------------------------------------------------------------
# Cluster utilities
# ---------------------------------------------------------------------

def load_centroids(cluster_info_path: str) -> np.ndarray:
    with open(cluster_info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    if "centroids" in info:
        arr = np.array(info["centroids"], dtype=np.float32)
    elif "cluster_centers" in info:
        arr = np.array(info["cluster_centers"], dtype=np.float32)
    else:
        raise ValueError("cluster_info must contain 'centroids' or 'cluster_centers'")
    print(f"[load_centroids] centroids shape: {arr.shape}")
    return arr


def embed_profile_lamp4(
        st_model: SentenceTransformer,
        profile: List[Dict[str, str]],
        max_chars: int = 2000,
        max_posts: int = 50,
) -> np.ndarray:
    titles: List[str] = []
    texts: List[str] = []
    for hist in profile[:max_posts]:
        title = str(hist.get("title", "")).strip()
        text = str(hist.get("text", "")).strip()
        if not title or not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars]
        titles.append(title)
        texts.append(text)
    if not titles:
        return st_model.encode("(no style history)", normalize_embeddings=False).astype(np.float32)

    head_embs = st_model.encode(titles, normalize_embeddings=False)
    art_embs = st_model.encode(texts, normalize_embeddings=False)

    if head_embs.shape != art_embs.shape:
        raise ValueError(f"headline/text embedding shape mismatch: {head_embs.shape} vs {art_embs.shape}")

    style_embs = head_embs - art_embs
    style_mean = style_embs.mean(axis=0)
    norm = np.linalg.norm(style_mean) + 1e-9
    style_mean = style_mean / norm
    return style_mean.astype(np.float32)


def assign_cluster(embedding: np.ndarray, centroids: np.ndarray) -> int:
    diff = centroids - embedding[None, :]
    dist2 = (diff ** 2).sum(axis=1)
    return int(dist2.argmin())


# ---------------------------------------------------------------------
# Prompt builders and generation
# ---------------------------------------------------------------------

def build_prompt_lamp4(article: str, context_profile: List[Dict[str, str]]) -> str:
    article_str = str(article).strip()
    if not context_profile:
        return f'Generate a headline for the following article "{article_str}". Headline:'

    history_prompts = []
    for p in context_profile:
        title = str(p.get("title", "")).strip()
        text = str(p.get("text", "")).strip()
        if title and text:
            history_prompts.append(f'"{title}" is the title for "{text}"')

    if not history_prompts:
        return f'Generate a headline for the following article "{article_str}". Headline:'

    history_text = ", and ".join(history_prompts)
    return f'{history_text}. Following these examples, generate a headline for the following article: "{article_str}". Headline:'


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


def generate_with_card(
        card_model: CardLogitSteerModel,
        tokenizer,
        user_prompt: str,
        device: torch.device,
        max_new_tokens: int,
        beta: float = 0.0,
        top_k: int = None,
        user_idx: int = None,
        repetition_penalty: float = 1.0,
) -> str:
    """
    CARD-based greedy generation in chat mode:
      - baseline: beta=0.0, user_idx=None
      - personalized: beta>0.0, user_idx=new_user_idx
    """
    card_model.eval()

    chat_prompt = build_chat_prompt(tokenizer, user_prompt)
    inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    attention_mask = (input_ids != tokenizer.pad_token_id).long()

    generated = input_ids.clone()
    prompt_len = input_ids.shape[1]

    with torch.no_grad():
        for _ in range(max_new_tokens):
            use_steering = (user_idx is not None) and (beta > 0)

            if use_steering:
                user_ids = torch.tensor([user_idx], dtype=torch.long, device=device)
                logits, _ = card_model(
                    generated,
                    attention_mask,
                    user_ids,
                    None,
                    beta,
                    top_k,
                )
            else:
                logits, _ = card_model(
                    generated,
                    attention_mask,
                    None,
                    None,
                    0.0,
                    None,
                )

            # repetition penalty
            if repetition_penalty and repetition_penalty > 1.0:
                gen_tokens = generated[0]
                unique_tokens = torch.unique(gen_tokens)
                last_logits = logits[0, -1, :]

                penalty = repetition_penalty
                mask = torch.zeros_like(last_logits, dtype=torch.bool)
                mask[unique_tokens] = True

                pos_mask = mask & (last_logits > 0)
                neg_mask = mask & (last_logits < 0)
                last_logits[pos_mask] = last_logits[pos_mask] / penalty
                last_logits[neg_mask] = last_logits[neg_mask] * penalty

                logits[0, -1, :] = last_logits

            # greedy argmax
            next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_tok], dim=1)

            # update attention
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), device=device, dtype=attention_mask.dtype)],
                dim=1,
            )

            # stop if EOS
            if next_tok.item() == tokenizer.eos_token_id:
                break

    # decode continuation only
    out = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()

    # custom stopping rules
    for stop in STOP_STRINGS:
        idx = out.find(stop)
        if idx != -1 and idx > 2:
            out = out[:idx].strip()
            break

    # remove bracketed tails
    for marker in ["(", "["]:
        if marker in out:
            pos = out.find(marker)
            if pos > 5:
                out = out[:pos].strip()
                break

    return out


# ---------------------------------------------------------------------
# CARD loader
# ---------------------------------------------------------------------

def load_card_for_cluster(
        cid: int,
        base_model_name: str,
        lora_dir: str,
        card_dir: str,
        device: torch.device,
):
    """
    Load base model + cluster LoRA + updated CARD checkpoint (with new users).
    """
    print(f"[card] Loading cluster {cid} for inference")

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
        print(f"[card] WARNING: No CARD checkpoint for cluster {cid}, skipping this cluster.")
        return None, None, None

    ckpt = torch.load(card_path, map_location="cpu")

    cfg = ckpt["config"]

    user_emb_weight = ckpt["user_embeddings"]["weight"]
    num_users_ckpt, emb_dim = user_emb_weight.shape

    card_cfg = CardLogitSteerConfig(
        hidden_size=cfg["hidden_size"],
        projection_dim=cfg["projection_dim"],
        vocab_size=cfg["vocab_size"],
        num_users=num_users_ckpt,
        freeze_base_model=True,
    )

    card_model = CardLogitSteerModel(base, card_cfg)
    card_model.proj.load_state_dict(ckpt["proj"])
    card_model.vocab_map.load_state_dict(ckpt["vocab_map"])
    card_model.user_embeddings.load_state_dict(ckpt["user_embeddings"])
    card_model.to(device)

    old_num_users = ckpt.get("old_num_users", cfg["num_users"])
    user2idx_new = ckpt.get("user2idx_new", {})

    print(
        f"[card] Loaded cluster {cid}: total user_embeddings = {card_model.user_embeddings.num_embeddings}, "
        f"old_num_users = {old_num_users}, new_users = {len(user2idx_new)}"
    )

    return card_model, old_num_users, user2idx_new


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-data", type=str, required=True,
                        help="LaMP-4 dev questions JSON (with 'profile' and 'input').")
    parser.add_argument("--outputs-data", type=str, required=True,
                        help="LaMP-4 dev outputs JSON (with 'golds' or list of {id, output}).")
    parser.add_argument("--cluster-info", type=str, required=True,
                        help="Residual-style centroids JSON.")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--lora-dir", type=str, required=True,
                        help="Directory with cluster_{cid} LoRA adapters.")
    parser.add_argument("--card-dir", type=str, required=True,
                        help="Directory with updated CARD checkpoints from step 2.")
    parser.add_argument("--output-json", type=str, required=True,
                        help="Output JSON file with evaluation results.")
    parser.add_argument("--train-history", type=int, default=10,
                        help="Number of profile items per user used as context.")
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--repetition-penalty", type=float, default=1.1,
                        help="Repetition penalty (>1.0 discourages repeated tokens).")
    parser.add_argument(
        "--selected-ids",
        type=str,
        default=None,
        help="Optional txt file containing list of user IDs to evaluate; if provided, sampling is skipped.",
    )
    args = parser.parse_args()

    print("\n====================== Step 3: Inference (baseline vs personalized) ======================\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    effective_top_k = args.top_k if args.top_k and args.top_k > 0 else None
    rep_penalty = args.repetition_penalty

    # -----------------------------------------------------------------
    # Load dev questions and outputs
    # -----------------------------------------------------------------
    print(f"[data] Loading dev questions from: {args.test_data}")
    with open(args.test_data, "r", encoding="utf-8") as f:
        raw_q = json.load(f)
    questions = raw_q["questions"] if isinstance(raw_q, dict) and "questions" in raw_q else raw_q
    id2question = {str(q["id"]): q for q in questions}

    print(f"[data] Loading dev outputs from: {args.outputs_data}")
    with open(args.outputs_data, "r", encoding="utf-8") as f:
        raw_out = json.load(f)
    if isinstance(raw_out, dict) and "golds" in raw_out:
        outputs_list = raw_out["golds"]
    elif isinstance(raw_out, list):
        outputs_list = raw_out
    else:
        raise ValueError("outputs_data must be a list or a dict with 'golds' field")
    id2gold = {str(o["id"]): o["output"] for o in outputs_list}

    # -----------------------------------------------------------------
    # Build user_data with train_profile
    # -----------------------------------------------------------------
    user_data: Dict[str, Dict[str, Any]] = {}
    for q in questions:
        uid = str(q["id"])
        profile = q.get("profile", [])
        processed_profile = []
        for hist in profile:
            title = hist.get("title", "")
            text = hist.get("text", "")
            if title and text:
                processed_profile.append({"title": title, "text": text})
        if len(processed_profile) >= args.train_history:
            train_profile = processed_profile[:args.train_history]
            user_data[uid] = {
                "question_id": uid,
                "train_profile": train_profile,
            }

    print(f"[data] Users with >= {args.train_history} history items: {len(user_data)}")

    # -----------------------------------------------------------------
    # Cluster assignment
    # -----------------------------------------------------------------
    centroids = load_centroids(args.cluster_info)
    st_model = SentenceTransformer("all-mpnet-base-v2", device="cuda" if torch.cuda.is_available() else "cpu")

    user_to_cluster: Dict[str, int] = {}
    cluster_to_users: Dict[int, List[str]] = defaultdict(list)

    for uid, data in user_data.items():
        if uid not in id2question or uid not in id2gold:
            continue
        emb = embed_profile_lamp4(st_model, data["train_profile"])
        cid = assign_cluster(emb, centroids)
        user_to_cluster[uid] = cid
        cluster_to_users[cid].append(uid)

    print("[cluster] Distribution over dev users:")
    for cid, users in sorted(cluster_to_users.items()):
        print(f"  Cluster {cid}: {len(users)} users")

    selected_users_set: set[str] = set()
    if args.selected_ids is not None:
        print(f"[info] Loading selected user IDs from: {args.selected_ids}")
        with open(args.selected_ids, "r", encoding="utf-8") as f:
            for line in f:
                uid = line.strip()
                if not uid:
                    continue
                if uid in user_data:
                    selected_users_set.add(uid)
                else:
                    print(f"[warn] Selected ID {uid} not found in user_data; skipping.")
        print(f"[info] Loaded {len(selected_users_set)} selected users from file.")
    else:
        max_users = 50
        selected_users: List[str] = []
        cluster_ids = sorted(cluster_to_users.keys())
        cluster_pos = {cid: 0 for cid in cluster_ids}

        while len(selected_users) < max_users:
            made_progress = False
            for cid in cluster_ids:
                pos = cluster_pos[cid]
                users = cluster_to_users[cid]
                if pos >= len(users):
                    continue
                uid = users[pos]
                cluster_pos[cid] += 1
                if uid in selected_users:
                    continue
                selected_users.append(uid)
                made_progress = True
                if len(selected_users) >= max_users:
                    break
            if not made_progress:
                break

        selected_users_set = set(selected_users)
    print(f"[debug] Selected {len(selected_users_set)} users for CARD inference.")
    print(f"[debug] Selected user IDs (len={len(selected_users_set)}): {sorted(list(selected_users_set))}")

    out_path = Path(args.output_json)
    selected_ids_path = out_path.parent / (out_path.stem + "_selected_ids.txt")
    selected_ids_path.parent.mkdir(parents=True, exist_ok=True)
    with selected_ids_path.open("w", encoding="utf-8") as f_sel:
        for uid in sorted(selected_users_set):
            f_sel.write(uid + "\n")
    print(f"[debug] Saved selected user IDs to: {selected_ids_path}")

    # -----------------------------------------------------------------
    # Tokenizer
    # -----------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id

    # -----------------------------------------------------------------
    # Inference cluster by cluster (only on selected users)
    # -----------------------------------------------------------------
    results = []

    for cid in sorted(cluster_to_users.keys()):
        users_in_cluster = [uid for uid in cluster_to_users[cid] if uid in selected_users_set]
        if not users_in_cluster:
            continue

        print(f"\n========== Inference for cluster {cid}: {len(users_in_cluster)} users ==========")

        card_model, old_num_users, user2idx_new = load_card_for_cluster(
            cid, args.base_model, args.lora_dir, args.card_dir, device
        )

        if card_model is None:
            print(f"[cluster {cid}] No CARD checkpoint. Skipping cluster {cid}.")
            continue

        for idx, uid in enumerate(users_in_cluster):
            data = user_data[uid]
            train_profile = data["train_profile"]

            if uid not in user2idx_new:
                print(f"[cluster {cid}] WARNING: user {uid} not found in user2idx_new; skipping personalized inference.")
                continue

            new_local_idx = user2idx_new[uid]
            new_user_idx = old_num_users + new_local_idx

            q = id2question[uid]
            article = q["input"]
            gold = id2gold[uid]

            user_prompt = build_prompt_lamp4(article, train_profile)

            print(f"\n[user {idx+1}/{len(users_in_cluster)}] id={uid}")
            print(f"  Article snippet: {str(article)[:80]}...")
            print(f"  Gold: {gold}")

            baseline = generate_with_card(
                card_model,
                tokenizer,
                user_prompt,
                device,
                args.max_new_tokens,
                beta=0.0,
                top_k=None,
                user_idx=None,
                repetition_penalty=rep_penalty,
            )

            personalized = generate_with_card(
                card_model,
                tokenizer,
                user_prompt,
                device,
                args.max_new_tokens,
                beta=args.beta,
                top_k=effective_top_k,
                user_idx=new_user_idx,
                repetition_penalty=rep_penalty,
            )

            print(f"  [LoRA] {baseline}")
            print(f"  [CARD] {personalized}")
            if baseline == personalized:
                print("  WARNING: baseline and personalized outputs are identical.")
            else:
                print("  OK: baseline and personalized outputs differ.")

            results.append(
                {
                    "user_id": uid,
                    "cluster_id": cid,
                    "article_snippet": str(article)[:120],
                    "ground_truth": gold,
                    "baseline": baseline,
                    "personalized": personalized,
                }
            )

    # -----------------------------------------------------------------
    # Save results
    # -----------------------------------------------------------------
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[done] Saved inference results to: {out_path}")
    print(f"[stats] total evaluated samples: {len(results)}")
    same_count = sum(1 for r in results if r["baseline"] == r["personalized"])
    if results:
        print(f"[stats] baseline == personalized: {same_count / len(results) * 100:.1f}% ({same_count} equal)")


if __name__ == "__main__":
    main()