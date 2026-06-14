# -*- coding: utf-8 -*-
"""
train.py — Decoder-only GPT for Question Answering
Trained on curated QA pairs; saves model + vocabulary to models/.

Run:
    python train.py
"""

import os
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import (
    Embedding, Dense, LayerNormalization, MultiHeadAttention, Dropout
)
from tensorflow.keras import Model

from dataset import QA_PAIRS

# ─── Hyperparameters ──────────────────────────────────────────────────────────

VOCAB_SIZE      = 2000
SEQUENCE_LENGTH = 60       # max tokens per QA pair (Q + [SEP] + A)
EMBED_DIM       = 128
NUM_HEADS       = 4
FF_DIM          = 256
NUM_LAYERS      = 3        # stacked GPT blocks
DROPOUT_RATE    = 0.1
EPOCHS          = 500
BATCH_SIZE      = 16

MODELS_DIR = "models"
os.makedirs(MODELS_DIR, exist_ok=True)

SEP_TOKEN   = "[SEP]"
PAD_TOKEN   = "[PAD]"
START_TOKEN = "[START]"
END_TOKEN   = "[END]"

# ─── Build corpus ─────────────────────────────────────────────────────────────

def build_sequences(pairs):
    """Format:  [START] question [SEP] answer [END]"""
    return [f"{START_TOKEN} {q} {SEP_TOKEN} {a} {END_TOKEN}" for q, a in pairs]

sequences = build_sequences(QA_PAIRS)

# ─── Tokenisation ─────────────────────────────────────────────────────────────

from tensorflow.keras.layers import TextVectorization

vectorizer = TextVectorization(
    max_tokens=VOCAB_SIZE,
    output_mode="int",
    output_sequence_length=SEQUENCE_LENGTH,
    standardize=None,          # keep our special tokens as-is
)
vectorizer.adapt(sequences)

tokenized = vectorizer(sequences)          # (N, SEQ_LEN)

# Input  = all tokens except last
# Target = all tokens except first (shifted by 1)
inputs  = tokenized[:, :-1]
targets = tokenized[:, 1:]

vocab = vectorizer.get_vocabulary()
word_to_idx = {w: i for i, w in enumerate(vocab)}
idx_to_word = {i: w for i, w in enumerate(vocab)}

with open(os.path.join(MODELS_DIR, "vocab.pkl"),        "wb") as f:
    pickle.dump(vocab, f)
with open(os.path.join(MODELS_DIR, "word_to_idx.pkl"), "wb") as f:
    pickle.dump(word_to_idx, f)
with open(os.path.join(MODELS_DIR, "config.pkl"), "wb") as f:
    pickle.dump({
        "vocab_size":      VOCAB_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "embed_dim":       EMBED_DIM,
        "num_heads":       NUM_HEADS,
        "ff_dim":          FF_DIM,
        "num_layers":      NUM_LAYERS,
        "dropout_rate":    DROPOUT_RATE,
    }, f)

print(f"Vocabulary size : {len(vocab)}")
print(f"Training samples: {len(sequences)}")

# ─── Model definition ─────────────────────────────────────────────────────────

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
                    "vocab_size": self.vocab_size,
                    "embed_dim":  self.embed_dim})
        return cfg


class GPTBlock(tf.keras.layers.Layer):
    """Single decoder-only Transformer block with causal masking."""
    def __init__(self, embed_dim, num_heads, ff_dim, dropout_rate=0.1, **kwargs):
        super().__init__(**kwargs)
        self.attention  = MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim,
                                             dropout=dropout_rate)
        self.ffn        = tf.keras.Sequential([
            Dense(ff_dim, activation="gelu"),
            Dense(embed_dim),
            Dropout(dropout_rate),
        ])
        self.norm1      = LayerNormalization(epsilon=1e-6)
        self.norm2      = LayerNormalization(epsilon=1e-6)
        self.dropout    = Dropout(dropout_rate)
        self.embed_dim  = embed_dim
        self.num_heads  = num_heads
        self.ff_dim     = ff_dim
        self.dropout_rate = dropout_rate

    def call(self, inputs, training=False):
        attn_out = self.attention(inputs, inputs, use_causal_mask=True,
                                  training=training)
        out1     = self.norm1(inputs + self.dropout(attn_out, training=training))
        ffn_out  = self.ffn(out1, training=training)
        return self.norm2(out1 + ffn_out)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"embed_dim": self.embed_dim, "num_heads": self.num_heads,
                    "ff_dim": self.ff_dim, "dropout_rate": self.dropout_rate})
        return cfg


def build_gpt(vocab_size, sequence_length, embed_dim, num_heads, ff_dim,
              num_layers, dropout_rate):
    inp  = tf.keras.Input(shape=(None,), dtype="int64")
    x    = PositionalEmbedding(sequence_length, vocab_size, embed_dim)(inp)
    x    = Dropout(dropout_rate)(x)
    for _ in range(num_layers):
        x = GPTBlock(embed_dim, num_heads, ff_dim, dropout_rate)(x)
    out  = Dense(vocab_size, activation="softmax")(x)
    return Model(inp, out)


# ─── Build & compile ──────────────────────────────────────────────────────────

gpt = build_gpt(VOCAB_SIZE, SEQUENCE_LENGTH, EMBED_DIM,
                NUM_HEADS, FF_DIM, NUM_LAYERS, DROPOUT_RATE)

gpt.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
gpt.summary()

# ─── Train ────────────────────────────────────────────────────────────────────

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(monitor="loss", factor=0.5,
                                         patience=30, verbose=1),
    tf.keras.callbacks.EarlyStopping(monitor="loss", patience=60,
                                     restore_best_weights=True, verbose=1),
]

print(f"\nTraining for up to {EPOCHS} epochs …")
gpt.fit(
    inputs, targets,
    batch_size=BATCH_SIZE,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1,
)

# ─── Save ─────────────────────────────────────────────────────────────────────

gpt.save(os.path.join(MODELS_DIR, "gpt_qa.keras"))
print("\n✅  Model and vocab saved to ./models/")