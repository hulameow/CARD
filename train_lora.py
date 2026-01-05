#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
train_llm.py

Cluster-level LoRA training for CARD.

Supported tasks:
- abstract_generation
- topic_writing
- lamp4_headline
- lamp7_paraphrase

Key design:
- Chat template (user only, thinking disabled)
- Loss masking: only compute loss on target outputs
- One LoRA per cluster
"""

import os
import json
import sys
import gc
import argparse
from typing import List, Dict, Any

import torch
from datasets import Dataset, load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from accelerate import PartialState
from tqdm import tqdm

os.environ["TOKENIZERS_PARALLELISM"] = "false"


# ============================================================
# Distributed state
# ============================================================

_STATE = None


def get_state():
    global _STATE
    if _STATE is None:
        _STATE = PartialState()
    return _STATE


# ============================================================
# Prompt generator
# ============================================================

class PromptGenerator:
    def __init__(self, task_type: str):
        self.task = task_type

    def build(self, inp: str, profile: List[Dict[str, Any]]) -> str:
        if self.task == "lamp4_headline":
            demos = [
                f"\"{p['title']}\" is the title for \"{p['text']}\""
                for p in profile
                if "title" in p and "text" in p
            ]
            if demos:
                return (
                        ", ".join(demos)
                        + f'. Generate a headline for "{inp}". OUTPUT:'
                )
            return f'Generate a headline for "{inp}". OUTPUT:'

        if self.task == "lamp7_paraphrase":
            demos = [f"tweet: {p['text']}" for p in profile if "text" in p]
            return (
                    "\n".join(demos)
                    + "\n\nParaphrase the following text into tweet.\n"
                    + f"text: {inp}\n"
                    + "tweet:"
            )

        return inp


# ============================================================
# LoRA Trainer
# ============================================================

class LoRATrainer:
    def __init__(self, model_name: str, lora_r: int, lora_alpha: int):
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.state = get_state()
        self.is_main = self.state.is_main_process

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # --------------------------------------------------------

    def load_data(self, path: str) -> List[Dict[str, Any]]:
        raw = json.load(open(path))
        if isinstance(raw, dict) and "questions" in raw:
            raw = raw["questions"]
        return raw

    def load_cluster_info(self, path: str) -> Dict[str, Any]:
        if os.path.isdir(path):
            files = sorted(f for f in os.listdir(path) if f.startswith("cluster_info"))
            path = os.path.join(path, files[-1])
        return json.load(open(path))

    # --------------------------------------------------------

    def prepare_training_data(
            self,
            data: List[Dict[str, Any]],
            cluster_users: List[str],
            task_type: str,
    ):
        pg = PromptGenerator(task_type)
        samples = []

        for u in data:
            uid = str(u["user_id"])
            if uid not in cluster_users:
                continue

            profile = u.get("profile_data", [])
            for q in u.get("query", []):
                inp, out = q["input"], q["output"]
                if not inp or not out:
                    continue
                samples.append({
                    "prompt": pg.build(inp, profile),
                    "response": out,
                })

        if self.is_main:
            print(f"Prepared {len(samples)} samples")

        return samples

    # --------------------------------------------------------

    def train_cluster(self, cluster_id: int, samples, output_dir: str):
        if not samples:
            return

        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id}")
        if self.is_main:
            os.makedirs(cluster_dir, exist_ok=True)

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        lora_cfg = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True
        )
        tokenizer.pad_token = tokenizer.eos_token

        def build_chat(prompt):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )

        # Build dataset with masking
        data_dict = {"input_ids": [], "attention_mask": [], "labels": []}

        for s in samples:
            chat = build_chat(s["prompt"])
            p_ids = tokenizer(chat, add_special_tokens=False)["input_ids"]
            r_ids = tokenizer(" " + s["response"], add_special_tokens=False)["input_ids"]

            ids = p_ids + r_ids
            labels = [-100] * len(p_ids) + r_ids

            data_dict["input_ids"].append(ids[:2048])
            data_dict["attention_mask"].append([1] * len(ids[:2048]))
            data_dict["labels"].append(labels[:2048])

        ds = Dataset.from_dict(data_dict)

        args = TrainingArguments(
            output_dir=cluster_dir,
            num_train_epochs=10,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            bf16=True,
            logging_steps=20,
            save_steps=500,
            save_total_limit=2,
            remove_unused_columns=False,
            report_to="none",
            disable_tqdm=not self.is_main,
        )

        def collator(batch):
            max_len = max(len(x["input_ids"]) for x in batch)

            def pad(seq, v):
                return seq + [v] * (max_len - len(seq))

            return {
                "input_ids": torch.tensor(
                    [pad(x["input_ids"], tokenizer.pad_token_id) for x in batch]
                ),
                "attention_mask": torch.tensor(
                    [pad(x["attention_mask"], 0) for x in batch]
                ),
                "labels": torch.tensor(
                    [pad(x["labels"], -100) for x in batch]
                ),
            }

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            tokenizer=tokenizer,
            data_collator=collator,
        )

        trainer.train()
        trainer.save_model(cluster_dir)
        tokenizer.save_pretrained(cluster_dir)

        del model, trainer
        torch.cuda.empty_cache()
        gc.collect()

    # --------------------------------------------------------

    def train_all(
            self,
            data_path: str,
            cluster_info_path: str,
            output_dir: str,
            task_type: str,
    ):
        data = self.load_data(data_path)
        clusters = self.load_cluster_info(cluster_info_path)["clusters"]

        if self.is_main:
            print(f"Training {len(clusters)} clusters")

        for cid, users in clusters.items():
            samples = self.prepare_training_data(data, users, task_type)
            self.train_cluster(int(cid), samples, output_dir)


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--cluster_info_path", required=True)
    parser.add_argument("--output_dir", default="./cluster_loras")
    parser.add_argument("--model_name", default="Qwen/Qwen3-8B")
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument(
        "--task_type",
        choices=[
            "abstract_generation",
            "topic_writing",
            "lamp4_headline",
            "lamp7_paraphrase",
        ],
        required=True,
    )

    args = parser.parse_args()

    trainer = LoRATrainer(
        args.model_name, args.lora_r, args.lora_alpha
    )
    trainer.train_all(
        args.data_path,
        args.cluster_info_path,
        args.output_dir,
        args.task_type,
    )


if __name__ == "__main__":
    main()
