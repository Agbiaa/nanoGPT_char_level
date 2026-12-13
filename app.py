import math
import os
import sys

import matplotlib.pyplot as plt
import streamlit as st
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "src"))   # model.py est dans src/

from model import CharGPT

plt.rcParams["text.parse_math"] = False


@st.cache_resource
def load():
    path = os.path.join(HERE, "ckpt_best.pt")
    if not os.path.exists(path):
        path = os.path.join(HERE, "checkpoints", "ckpt_best.pt")
    ck = torch.load(path, map_location="cpu")
    model = CharGPT(**ck["config"])
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["config"], ck["stoi"], ck["itos"]


model, config, stoi, itos = load()


def encode(text):
    return torch.tensor([[stoi[c] for c in text if c in stoi]])


def show(c):
    return {" ": "␣", "\n": "\\n", "\t": "\\t"}.get(c, c)


st.title("CharGPT : mon modèle de code Python")
tab_gen, tab_perp, tab_att = st.tabs(["Génération", "Perplexité", "Attention"])

with tab_gen:
    prompt = st.text_area("Début du code", "def add(a, b):\n")
    n_tokens = st.slider("Nombre de caractères", 1, 1000, 200)
    temperature = st.slider("Température", 0.1, 1.5, 0.8)
    if st.button("Générer"):
        ids = encode(prompt)
        if ids.shape[1] == 0:
            st.warning("Écrivez au moins un caractère.")
        else:
            with st.spinner("Génération..."):
                out = model.generate(ids, n_tokens, temperature=temperature)
            st.code("".join(itos[i] for i in out[0].tolist()), language="python")

with tab_perp:
    text = st.text_area("Code à évaluer (256 caractères utilisés au maximum)",
                        "for i in range(10):\n    print(i)\n")
    ids = encode(text)[:, : config["block_size"] + 1]
    if ids.shape[1] < 2:
        st.info("Écrivez au moins deux caractères.")
    else:
        with torch.no_grad():
            logits, _ = model(ids[:, :-1])
        loss = F.cross_entropy(logits[0], ids[0, 1:]).item()
        st.metric("Perplexité (plus petite = mieux)", f"{math.exp(loss):.2f}")

with tab_att:
    snippet = st.text_input("Extrait court", "total = total + 1")
    layer = st.selectbox("Bloc", range(config["n_layer"]), index=config["n_layer"] - 1)
    head = st.selectbox("Tête", range(config["n_head"]))
    ids = encode(snippet)[:, :80]
    if ids.shape[1] > 0:
        model.set_save_attn(True)
        with torch.no_grad():
            model(ids)
        model.set_save_attn(False)
        att = model.blocks[layer].attn.attn_weights[0, head].numpy()
        labels = [show(itos[i]) for i in ids[0].tolist()]
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(att, cmap="Blues")
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(f"B{layer}-T{head}")
        st.pyplot(fig)
        plt.close(fig)
