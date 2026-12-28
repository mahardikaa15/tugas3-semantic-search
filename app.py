import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

NAMA_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FOLDER = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Semantic Search Berita Olahraga", layout="centered")


@st.cache_resource(show_spinner="Memuat model dan indeks dokumen...")
def siapkan():
    df = pd.read_csv(os.path.join(FOLDER, "dokumen_bersih.csv")).fillna("")
    E = np.load(os.path.join(FOLDER, "embeddings.npy")).astype("float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    pemilik = np.load(os.path.join(FOLDER, "pemilik.npy"))
    with open(os.path.join(FOLDER, "potongan.json"), encoding="utf-8") as f:
        potongan = json.load(f)
    return df, SentenceTransformer(NAMA_MODEL), potongan, pemilik, E


st.title("Pencarian berita olahraga")
st.caption("Semantic Search: query dan dokumen diubah menjadi vektor, lalu dibandingkan dengan cosine similarity.")
df, model, potongan, pemilik, E = siapkan()

query = st.text_input("Apa yang ingin Anda cari?", placeholder="contoh: pembalap motor juara dunia di Lombok")
k = st.slider("Jumlah hasil", 5, 20, 5)

if query.strip():
    skor = E @ model.encode([query], normalize_embeddings=True)[0]
    terbaik = {}
    for j in np.argsort(-skor):
        terbaik.setdefault(int(pemilik[j]), int(j))
        if len(terbaik) == k:
            break
    for rank, (i, j) in enumerate(terbaik.items(), 1):
        d = df.iloc[i]
        with st.container(border=True):
            st.subheader(f"{rank}. {d['judul']}")
            st.caption(f"ID {d['id']} | cosine similarity {skor[j]:.4f}")
            st.write("Bagian yang paling mirip dengan query:")
            st.text(potongan[j][len(d["judul"]) + 2:])
            with st.expander("Baca teks lengkap"):
                st.write(d["teks"])
            if str(d["url"]).startswith("http"):
                st.link_button("Buka sumber asli", d["url"])
    st.caption("Sistem menghitung kedekatan representasi vektor, bukan memahami makna seperti manusia.")
else:
    st.info("Ketik query lalu tekan Enter.")
