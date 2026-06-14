# -*- coding: utf-8 -*-
"""
predict.py — Load saved GPT and answer questions.

Usage:
    python predict.py "what is a black hole"
    python predict.py                            # interactive mode
"""

import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Embedding, Dense, LayerNormalization,
    MultiHeadAttention, Dropout, TextVectorization,
)
from tensorflow.keras import Model

MODELS_DIR = "models"

# ─── Custom layers (must match train.py) ──────────────────────────────────────

class PositionalEmbedding(tf.keras.layers.Layer):
    def __init__(self, sequence_length, vocab_size, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.token_embedding    = Embedding(vocab_size, embed_dim, mask_zero=True)
        self.position_embedding = Embedding(sequence_length, embed_dim)
        self.sequence_length    = sequence_length
        self.vocab_size         = vocab_size
        self.embed_dim          = embed_dim

    def call(self, inputs):
        length    = tf.shape(inputs)[-1]
        positions = tf.range(0, length)
        return self.token_embedding(inputs) + self.position_embedding(positions)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"sequence_length": self.sequence_length,
                    "vocab_size": self.vocab_size, "embed_dim": self.embed_dim})
        return cfg


class GPTBlock(tf.keras.layers.Layer):
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention    = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim,
                                               dropout=dropout_rate)
        self.ffn          = tf.keras.Sequential([
            Dense(ff_dim, activation="gelu"),
            Dense(embed_dim),
            Dropout(dropout_rate),
        ])
        self.norm1        = LayerNormalization(epsilon=1e-6)
        self.norm2        = LayerNormalization(epsilon=1e-6)
        self.dropout      = Dropout(dropout_rate)
        self.embed_dim    = embed_dim
        self.num_heads    = num_heads
        self.ff_dim       = ff_dim
        self.dropout_rate = dropout_rate

    def call(self, inputs, training=False):
        attn_out = self.attention(inputs, inputs, use_causal_mask=True, training=training)
        out1     = self.norm1(inputs + self.dropout(attn_out, training=training))
        return self.norm2(out1 + self.ffn(out1, training=training))

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                    "ff_dim": self.ff_dim, "dropout_rate": self.dropout_rate})
        return cfg


# ─── Load assets ──────────────────────────────────────────────────────────────

def load_assets():
    custom_objects = {"PositionalEmbedding": PositionalEmbedding, "GPTBlock": GPTBlock}
    model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "gpt_qa.keras"), custom_objects=custom_objects
    )

    with open(os.path.join(MODELS_DIR, "vocab.pkl"),        "rb") as f:
        vocab = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "word_to_idx.pkl"), "rb") as f:
        word_to_idx = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "config.pkl"),      "rb") as f:
        config = pickle.load(f)

    vectorizer = TextVectorization(
        max_tokens=config["vocab_size"],
        output_mode="int",
        output_sequence_length=config["sequence_length"],
        standardize=None,
        vocabulary=vocab,
    )
    idx_to_word = {i: w for i, w in enumerate(vocab)}
    return model, vectorizer, word_to_idx, idx_to_word, config


# ─── Answer function ──────────────────────────────────────────────────────────

def answer(question: str, model, vectorizer, word_to_idx, idx_to_word, config,
           temperature: float = 0.7, max_new_tokens: int = 40) -> str:
    question = question.strip().lower()
    prompt   = f"[START] {question} [SEP]"
    seq_len  = config["sequence_length"]

    generated = prompt
    for _ in range(max_new_tokens):
        tokens  = vectorizer([generated])
        preds   = model(tokens, training=False)

        # Index of the last real token in the generated sequence
        words      = generated.split()
        cur_len    = min(len(words), seq_len - 1)
        logits     = preds[0, cur_len - 1, :].numpy()

        # Temperature sampling
        logits     = np.log(logits + 1e-10) / temperature
        logits    -= logits.max()
        probs      = np.exp(logits) / np.exp(logits).sum()
        token_idx  = np.random.choice(len(probs), p=probs)
        token      = idx_to_word.get(token_idx, "")

        if token in ("[END]", "", "[PAD]"):
            break
        generated += " " + token

    # Extract only the answer part (after [SEP])
    if "[SEP]" in generated:
        answer_part = generated.split("[SEP]", 1)[1].strip()
    else:
        answer_part = generated.replace("[START]", "").replace(question, "").strip()

    return answer_part


# ─── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading model …")
    model, vectorizer, word_to_idx, idx_to_word, config = load_assets()
    print("Ready.\n")

    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:])
        print(f"Q: {q}")
        print(f"A: {answer(q, model, vectorizer, word_to_idx, idx_to_word, config)}")
    else:
        while True:
            q = input("Question (or 'quit'): ").strip()
            if q.lower() in ("quit", "exit", "q"):
                break
            if q:
                a = answer(q, model, vectorizer, word_to_idx, idx_to_word, config)
                print(f"Answer: {a}\n")