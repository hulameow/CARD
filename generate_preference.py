#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_preference.py

Generate preference pairs for LaMP-7 using:
- vLLM
- cluster-level LoRA adapters
- greedy decoding (temperature=0)

Output format:
{
  "xn": user_prompt,
  "y1n": gold_tweet,
  "y2n": cluster_generated_tweet,
  "in": question_id,
  "cluster": cluster_id,
  "An": 1,
  "target_idx": 0
}
"""

import os
import json
import argparse
from typing import Dict, List, Any
from collections import defaultdict

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


# ============================================================
# Data loading
# ============================================================

def load_cluster_mapping(path: str) -> Dict[str, int]:
    info = json.load(open(path))
    q2c = {}
    for cid, qids in info["clusters"].items():
        for qid in qids:
            q2c[str(qid)] = int(cid)
    return q2c


def load_questions(path: str) -> List[Dict]:
    raw = json.load(open(path))
    return raw["questions"] if isinstance(raw, dict) else raw


def load_outputs(path: str) -> Dict[str, str]:
    raw = json.load(open(path))
    outputs = raw["golds"] if isinstance(raw, dict) else raw
    return {str(x["id"]): x["output"] for x in outputs}


# ============================================================
# Prompt construction
# ============================================================

def build_user_prompt(inp: str, profile: List[Dict[str, Any]]) -> str:
    history = [
        f"tweet: {p['text']}"
        for p in profile if p.get("text")
    ]
    history_block = "\n".join(history)

    if history_block:
        return (
            f"{history_block}\n\n"
            "Paraphrase the following text into tweet without any explanation.\n"
            f"text: {inp}\n"
            "tweet:"
        )

    return (
        "Paraphrase the following text into tweet without any explanation.\n"
        f"text: {inp}\n"
        "tweet:"
    )


def clean_output(text: str) -> str:
    if not text:
        return ""
    t = text.strip().split("\n")[0].strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in {"'", '"'}:
        t = t[1:-1].strip()
    return t


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model-name", required=True)
    parser.add_argument("--cluster-loras-dir", required=True)
    parser.add_argument("--cluster-info-path", required=True)
    parser.add_argument("--input-data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cluster-range", nargs=2, type=int, required=True)
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-history", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load mappings and data
    q2c = load_cluster_mapping(args.cluster_info_path)
    questions = load_questions(args.input_data)
    outputs = load_outputs(args.input_data.replace("_questions.json", "_outputs.json"))

    start, end = args.cluster_range

    # Extract samples
    samples = []
    for q in questions:
        qid = str(q["id"])
        cid = q2c.get(qid)
        if cid is None or not (start <= cid < end):
            continue

        inp = q.get("input", "").strip()
        gold = outputs.get(qid, "").strip()
        if not inp or not gold:
            continue

        profile = [
            {"text": p["text"][:1000]}
            for p in q.get("profile", [])[:args.max_history]
            if p.get("text")
        ]

        samples.append({
            "qid": qid,
            "cid": cid,
            "input": inp,
            "gold": gold,
            "profile": profile,
        })

    if not samples:
        print("No samples found.")
        return

    # Group by cluster
    grouped = defaultdict(list)
    for s in samples:
        grouped[s["cid"]].append(s)

    # Tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model_name, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    # vLLM
    llm = LLM(
        model=args.base_model_name,
        tokenizer=args.base_model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_lora=True,
        gpu_memory_utilization=0.9,
    )

    sampling = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=args.max_new_tokens,
    )

    results = []

    for cid, group in sorted(grouped.items()):
        lora_path = os.path.join(args.cluster_loras_dir, f"cluster_{cid}")
        if not os.path.isdir(lora_path):
            continue

        prompts = []
        user_prompts = []

        for s in group:
            up = build_user_prompt(s["input"], s["profile"])
            user_prompts.append(up)
            chat = tokenizer.apply_chat_template(
                [{"role": "user", "content": up}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            prompts.append(chat)

        lora_req = LoRARequest(
            f"cluster_{cid}", cid + 1, lora_path
        )

        outputs_gen = llm.generate(prompts, sampling, lora_request=lora_req)

        for s, up, out in zip(group, user_prompts, outputs_gen):
            if not out.outputs:
                continue
            pred = clean_output(out.outputs[0].text)
            if not pred or len(pred) > 300:
                continue

            results.append({
                "xn": up,
                "y1n": s["gold"],
                "y2n": pred,
                "in": s["qid"],
                "cluster": cid,
                "An": 1,
                "target_idx": 0,
            })

    out_path = os.path.join(
        args.output_dir,
        f"preference_lamp7_{start}_{end}.json",
    )
    json.dump(results, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"Saved {len(results)} samples to {out_path}")


if __name__ == "__main__":
    main()
