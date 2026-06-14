# -*- coding: utf-8 -*-
"""
app.py — Streamlit QA Bot powered by a from-scratch GPT
Run:  streamlit run app.py
"""

import os
import pickle
import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.layers import (
    Embedding, Dense, LayerNormalization,
    MultiHeadAttention, Dropout, TextVectorization,
)

MODELS_DIR = "models"

# ─── Custom layers ────────────────────────────────────────────────────────────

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


# ─── Load (cached) ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading GPT model …")
def load_assets():
    custom_objects = {"PositionalEmbedding": PositionalEmbedding, "GPTBlock": GPTBlock}
    model = tf.keras.models.load_model(
        os.path.join(MODELS_DIR, "gpt_qa.keras"),
        custom_objects=custom_objects,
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


def answer(question, model, vectorizer, word_to_idx, idx_to_word, config,
           temperature=0.7, max_new_tokens=40):
    question  = question.strip().lower()
    prompt    = f"[START] {question} [SEP]"
    seq_len   = config["sequence_length"]
    generated = prompt

    for _ in range(max_new_tokens):
        tokens   = vectorizer([generated])
        preds    = model(tokens, training=False)
        words    = generated.split()
        cur_len  = min(len(words), seq_len - 1)
        logits   = preds[0, cur_len - 1, :].numpy()
        logits   = np.log(logits + 1e-10) / temperature
        logits  -= logits.max()
        probs    = np.exp(logits) / np.exp(logits).sum()
        idx      = np.random.choice(len(probs), p=probs)
        token    = idx_to_word.get(idx, "")
        if token in ("[END]", "", "[PAD]"):
            break
        generated += " " + token

    if "[SEP]" in generated:
        return generated.split("[SEP]", 1)[1].strip()
    return generated.replace("[START]", "").replace(question, "").strip()


# ─── Example questions grouped by topic ───────────────────────────────────────

EXAMPLES = {
    "🔬 Science": [
        "what is photosynthesis",
        "what is dna",
        "what is the big bang theory",
        "what is a black hole",
    ],
    "🏛️ History": [
        "when did world war two end",
        "who was napoleon bonaparte",
        "what was the silk road",
        "when did humans first land on the moon",
    ],
    "🌍 Geography": [
        "what is the longest river in the world",
        "what is the tallest mountain",
        "what is the amazon rainforest",
        "where is the dead sea",
    ],
    "💻 Technology": [
        "what is machine learning",
        "what is a neural network",
        "what is encryption",
        "what is the transformer architecture",
    ],
}

# ─── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="GPT QA Bot",
    page_icon="🤖",
    layout="centered",
)

# ─── CSS ──────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 20px;
    padding: 2.8rem 2rem 2.2rem;
    text-align: center;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: "";
    position: absolute; inset: 0;
    background: radial-gradient(circle at 70% 30%, rgba(139,92,246,.35) 0%, transparent 60%);
    pointer-events: none;
}
.hero-icon  { font-size: 3rem; margin-bottom: .5rem; }
.hero h1    { font-size: 2rem; font-weight: 700; color: #fff; margin: 0; letter-spacing: -.5px; }
.hero p     { color: rgba(255,255,255,.65); margin: .4rem 0 0; font-size: .95rem; }

/* ── Chat bubbles ── */
.chat-wrap  { display: flex; flex-direction: column; gap: .9rem; margin: 1.5rem 0; }

.bubble-user {
    align-self: flex-end;
    background: #7c3aed;
    color: #fff;
    border-radius: 18px 18px 4px 18px;
    padding: .75rem 1.1rem;
    max-width: 78%;
    font-size: .95rem;
    font-weight: 500;
}
.bubble-bot {
    align-self: flex-start;
    background: #1e1b4b;
    color: #e0e7ff;
    border-radius: 18px 18px 18px 4px;
    padding: .85rem 1.2rem;
    max-width: 88%;
    font-size: .93rem;
    line-height: 1.6;
    border: 1px solid #312e81;
}
.bubble-label {
    font-size: .68rem;
    font-weight: 700;
    letter-spacing: 1.2px;
    text-transform: uppercase;
    opacity: .55;
    margin-bottom: .3rem;
}

/* ── Topic pills ── */
.pill-row   { display: flex; flex-wrap: wrap; gap: .45rem; margin-bottom: .5rem; }
.pill       {
    background: #ede9fe;
    color: #5b21b6;
    border-radius: 999px;
    padding: .22rem .85rem;
    font-size: .78rem;
    font-weight: 600;
    cursor: default;
}

/* ── Temp slider label ── */
.temp-label { font-size: .82rem; color: #6d28d9; font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─── Hero ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero">
  <div class="hero-icon">🤖</div>
  <h1>GPT Question-Answer Bot</h1>
  <p>Decoder-only Transformer · trained from scratch · 50 QA pairs across 5 topics</p>
</div>
""", unsafe_allow_html=True)

# ─── Model check ──────────────────────────────────────────────────────────────

if not os.path.exists(os.path.join(MODELS_DIR, "gpt_qa.keras")):
    st.error(
        "**Model not found.** Train it first:\n\n"
        "```bash\npython train.py\n```"
    )
    st.stop()

model, vectorizer, word_to_idx, idx_to_word, config = load_assets()

# ─── Session state ────────────────────────────────────────────────────────────

if "history" not in st.session_state:
    st.session_state.history = []   # list of (question, answer) tuples

# ─── Sidebar settings ─────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Generation settings")
    temperature = st.slider("Temperature", 0.1, 1.5, 0.7, 0.05,
                            help="Higher = more creative, lower = more focused")
    max_tokens  = st.slider("Max answer tokens", 10, 60, 40, 5)
    st.markdown("---")
    if st.button("🗑️ Clear chat history"):
        st.session_state.history = []
        st.rerun()

    st.markdown("### 📊 Model info")
    st.markdown(f"""
    | | |
    |---|---|
    | Layers | {config['num_layers']} GPT blocks |
    | Heads | {config['num_heads']} |
    | Embed dim | {config['embed_dim']} |
    | FF dim | {config['ff_dim']} |
    | Vocab | {config['vocab_size']} |
    | Seq len | {config['sequence_length']} |
    """)

# ─── Example questions ────────────────────────────────────────────────────────

st.markdown("#### 💡 Try an example")
chosen = None
for topic, questions in EXAMPLES.items():
    st.markdown(f"<div class='pill-row'><span class='pill'>{topic}</span></div>",
                unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(questions):
        if cols[i % 2].button(q, use_container_width=True, key=f"ex_{q}"):
            chosen = q

# ─── Input ────────────────────────────────────────────────────────────────────

st.markdown("#### ✍️ Or type your question")
col1, col2 = st.columns([5, 1])
with col1:
    user_q = st.text_input("Question", placeholder="e.g. what is a black hole",
                           label_visibility="collapsed")
with col2:
    ask_btn = st.button("Ask →", use_container_width=True)

question = chosen or (user_q if ask_btn and user_q else None)

# ─── Generate ─────────────────────────────────────────────────────────────────

if question:
    with st.spinner("Thinking …"):
        ans = answer(question, model, vectorizer, word_to_idx, idx_to_word, config,
                     temperature=temperature, max_new_tokens=max_tokens)
    st.session_state.history.append((question, ans))

# ─── Chat history ─────────────────────────────────────────────────────────────

if st.session_state.history:
    st.markdown("---")
    st.markdown("#### 💬 Conversation")
    st.markdown("<div class='chat-wrap'>", unsafe_allow_html=True)
    for q, a in reversed(st.session_state.history):
        st.markdown(f"""
        <div class="bubble-user">
            <div class="bubble-label">You</div>
            {q}
        </div>
        <div class="bubble-bot">
            <div class="bubble-label">GPT</div>
            {a}
        </div>
        """, unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ─── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Toy model trained on 50 curated QA pairs. "
    "Best results on questions similar to the training set. "
    "Adjust temperature in the sidebar to control output creativity."
)