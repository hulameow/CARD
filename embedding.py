#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compute_embeddings.py

Compute user embeddings for CARD.

Supported tasks:
- topic_writing
- abstract_generation
- lamp4_headline (headline–article residual style embedding)
- lamp7_paraphrase (tweet-level mean pooling)

Default embedding model: BAAI/bge-m3 (1024-d)
"""

import os
import json
import argparse
import numpy as np
import torch
from tqdm import tqdm
from collections import defaultdict
from typing import List, Dict, Any

from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer


class EmbeddingComputer:
    def __init__(self, embedding_model: str = "BAAI/bge-m3", device: str = "cuda"):
        self.embedding_model_name = embedding_model
        self.device = device
        self.embedding_dim = 1024

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        if embedding_model.startswith("bert"):
            self.embedding_model = self._load_bert_model(embedding_model)
        else:
            self.embedding_model = SentenceTransformer(embedding_model, device=device)

    def _load_bert_model(self, model_name: str):
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModel.from_pretrained(model_name).to(self.device).eval()
        return {"model": model, "tokenizer": tokenizer}

    # ---------------- Task detection ----------------

    def detect_task_type(self, data: List[Dict[str, Any]]) -> str:
        if not data:
            return "unknown"

        x = data[0]

        if "author" in x:
            return "topic_writing"
        if "name" in x:
            return "abstract_generation"
        if "id" in x and "profile" in x:
            prof = x.get("profile", [])
            if prof and "title" in prof[0]:
                return "lamp4_headline"
            if prof and "text" in prof[0]:
                return "lamp7_paraphrase"

        return "unknown"

    # ---------------- Extractors ----------------

    def extract_topic_writing(self, data):
        texts, user_ids = [], []

        for item in tqdm(data, desc="Topic Writing"):
            user_ids.append(item.get("author", "unknown"))
            posts = item.get("profile", [])[:50]
            merged = [
                f"{p.get('input','')} {p.get('output','')}"
                for p in posts if p.get("input") and p.get("output")
            ]
            texts.append(" ".join(merged))

        return texts, user_ids

    def extract_abstract(self, data):
        texts, user_ids = [], []

        for item in tqdm(data, desc="Abstract Generation"):
            user_ids.append(item.get("name", "unknown"))
            papers = item.get("profile", [])[:50]
            merged = [
                f"{p.get('title','')} {p.get('abstract','')}"
                for p in papers if p.get("title") and p.get("abstract")
            ]
            texts.append(" ".join(merged))

        return texts, user_ids

    def extract_lamp7(self, data):
        user_embs, user_ids = [], []

        for item in tqdm(data, desc="LaMP-7 (mean pooling)"):
            uid = str(item.get("id", "unknown"))
            user_ids.append(uid)

            tweets = [
                p.get("text", "").strip()
                for p in item.get("profile", [])[:50]
                if p.get("text")
            ]

            if not tweets:
                user_embs.append(np.zeros(self.embedding_dim))
                continue

            embs = self.embedding_model.encode(tweets, convert_to_numpy=True)
            user_embs.append(np.mean(embs, axis=0))

        return np.vstack(user_embs), user_ids

    # ---------------- LaMP-4 style residual ----------------

    def extract_lamp4(self, data):
        articles, headlines, user_ids_flat = [], [], []

        for item in tqdm(data, desc="LaMP-4 collect pairs"):
            uid = str(item.get("id", "unknown"))
            for p in item.get("profile", [])[:50]:
                if p.get("text") and p.get("title"):
                    articles.append(p["text"])
                    headlines.append(p["title"])
                    user_ids_flat.append(uid)

        art_emb = self.embedding_model.encode(articles, convert_to_numpy=True)
        head_emb = self.embedding_model.encode(headlines, convert_to_numpy=True)
        residual = head_emb - art_emb

        user_map = defaultdict(list)
        for v, uid in zip(residual, user_ids_flat):
            user_map[uid].append(v)

        user_ids, user_embs = [], []
        for uid, vecs in user_map.items():
            user_ids.append(uid)
            user_embs.append(np.mean(vecs, axis=0))

        return np.vstack(user_embs), user_ids

    # ---------------- Encode & Save ----------------

    def encode_texts(self, texts: List[str]):
        return self.embedding_model.encode(
            texts, convert_to_numpy=True, show_progress_bar=True
        )

    def save(self, embeddings, user_ids, output_dir, task_type):
        os.makedirs(output_dir, exist_ok=True)

        np.save(f"{output_dir}/embeddings.npy", embeddings)
        json.dump(user_ids, open(f"{output_dir}/user_ids.json", "w"), indent=2)

        meta = {
            "task_type": task_type,
            "embedding_model": self.embedding_model_name,
            "num_users": len(user_ids),
            "embedding_dim": embeddings.shape[1],
        }
        json.dump(meta, open(f"{output_dir}/embedding_meta.json", "w"), indent=2)

    # ---------------- Main ----------------

    def run(self, data_path: str, output_dir: str):
        data = json.load(open(data_path))
        task = self.detect_task_type(data)

        if task == "lamp4_headline":
            emb, uids = self.extract_lamp4(data)
        elif task == "lamp7_paraphrase":
            emb, uids = self.extract_lamp7(data)
        elif task == "topic_writing":
            texts, uids = self.extract_topic_writing(data)
            emb = self.encode_texts(texts)
        elif task == "abstract_generation":
            texts, uids = self.extract_abstract(data)
            emb = self.encode_texts(texts)
        else:
            raise ValueError(f"Unknown task type: {task}")

        self.save(emb, uids, output_dir, task)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--embedding_model", type=str, default="BAAI/bge-m3")
    args = parser.parse_args()

    EmbeddingComputer(args.embedding_model).run(args.data_path, args.output_dir)


if __name__ == "__main__":
    main()
