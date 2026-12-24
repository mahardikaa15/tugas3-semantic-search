import html
import json
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

NAMA_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FOLDER = os.path.dirname(os.path.abspath(__file__))
CONTOH = [
    "pembalap motor juara dunia di Lombok",
    "pesepak bola asing yang menjadi WNI",
    "petenis putri Indonesia di turnamen internasional",
    "klub Inggris terkena sanksi keuangan",
    "Messi mengakhiri kariernya di timnas",
]

st.set_page_config(page_title="Cari Berita Olahraga", page_icon="🔎", layout="centered")

st.markdown(
    """
<style>
.block-container {max-width: 820px; padding-top: 1.5rem;}
.hero {background: linear-gradient(135deg, #0f766e 0%, #1d4ed8 100%); color: #fff;
       padding: 2rem 1.8rem; border-radius: 18px; margin-bottom: 1rem;}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 .4rem 0; padding: 0; line-height: 1.2;}
.hero p {color: rgba(255,255,255,.9); margin: 0; font-size: 1rem;}
.stats {display: flex; gap: .5rem; flex-wrap: wrap; margin-top: 1rem;}
.pill {background: rgba(255,255,255,.18); border-radius: 999px; padding: .2rem .8rem; font-size: .82rem;}
.card {background: #fff; border: 1px solid #e5e7eb; border-radius: 14px; padding: 1rem 1.2rem .9rem;
       margin-top: 1rem; box-shadow: 0 1px 3px rgba(15,23,42,.06);}
.head {display: flex; gap: .7rem; align-items: flex-start;}
.rank {flex: none; width: 32px; height: 32px; border-radius: 50%; background: #0f766e; color: #fff;
       display: flex; align-items: center; justify-content: center; font-weight: 700; font-size: .95rem;}
.title {font-weight: 700; font-size: 1.08rem; line-height: 1.35; color: #0f172a;}
.meta {color: #64748b; font-size: .82rem; margin-top: .15rem;}
.bar {background: #e5e7eb; border-radius: 999px; height: 6px; margin: .8rem 0 .2rem; overflow: hidden;}
.fill {height: 100%; background: linear-gradient(90deg, #14b8a6, #2563eb); border-radius: 999px;}
.score {color: #475569; font-size: .8rem;}
.snip {color: #334155; font-size: .95rem; line-height: 1.6; margin-top: .6rem;}
.snip mark {background: #fde68a; color: #0f172a; padding: 0 2px; border-radius: 3px;}
.note {color: #64748b; font-size: .8rem; margin-top: 1.5rem; text-align: center;}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Memuat model dan indeks dokumen...")
def siapkan():
    df = pd.read_csv(os.path.join(FOLDER, "dokumen_bersih.csv")).fillna("")
    E = np.load(os.path.join(FOLDER, "embeddings.npy")).astype("float32")
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    pemilik = np.load(os.path.join(FOLDER, "pemilik.npy"))
    with open(os.path.join(FOLDER, "potongan.json"), encoding="utf-8") as f:
        potongan = json.load(f)
    return df, SentenceTransformer(NAMA_MODEL), potongan, pemilik, E


def sorot(teks, query):
    aman = html.escape(teks)
    kata = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    if not kata:
        return aman
    pola = re.compile("(" + "|".join(map(re.escape, kata)) + ")", re.IGNORECASE)
    return pola.sub(r"<mark>\1</mark>", aman)


def pilih_contoh(teks):
    st.session_state["q"] = teks


df, model, potongan, pemilik, E = siapkan()

st.markdown(
    f"""
<div class="hero">
  <h1>Cari berita olahraga berdasarkan makna</h1>
  <p>Ketik pertanyaan dengan kata-katamu sendiri. Sistem mencari berita yang isinya paling dekat, tidak harus memuat kata yang sama.</p>
  <div class="stats">
    <span class="pill">{len(df)} berita ANTARA</span>
    <span class="pill">{len(potongan)} potongan teks</span>
    <span class="pill">Semantic Search</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Pengaturan")
    k = st.slider("Jumlah hasil", 5, 20, 5)
    st.caption(f"Model: {NAMA_MODEL.split('/')[-1]}")
    st.caption("Skor adalah cosine similarity antara vektor query dan vektor potongan dokumen.")

query = st.text_input("Apa yang ingin kamu cari?", key="q", placeholder="contoh: pembalap motor juara dunia di Lombok")

st.caption("Coba contoh:")
kolom = st.columns(len(CONTOH))
for kol, teks in zip(kolom, CONTOH):
    kol.button(teks, on_click=pilih_contoh, args=(teks,), use_container_width=True)

if query.strip():
    skor = E @ model.encode([query], normalize_embeddings=True)[0]
    terbaik = {}
    for j in np.argsort(-skor):
        terbaik.setdefault(int(pemilik[j]), int(j))
        if len(terbaik) == k:
            break
    st.markdown(f"**{len(terbaik)} hasil teratas** untuk “{html.escape(query)}”")
    for rank, (i, j) in enumerate(terbaik.items(), 1):
        d = df.iloc[i]
        persen = max(0.0, min(1.0, float(skor[j]))) * 100
        cuplikan = potongan[j][len(d["judul"]) + 2:]
        st.markdown(
            f"""
<div class="card">
  <div class="head">
    <div class="rank">{rank}</div>
    <div>
      <div class="title">{html.escape(d['judul'])}</div>
      <div class="meta">ID {html.escape(str(d['id']))}</div>
    </div>
  </div>
  <div class="bar"><div class="fill" style="width:{persen:.0f}%"></div></div>
  <div class="score">Cosine similarity {skor[j]:.4f}</div>
  <div class="snip">{sorot(cuplikan, query)}</div>
</div>
""",
            unsafe_allow_html=True,
        )
        kiri, kanan = st.columns([3, 1])
        with kiri:
            with st.expander("Baca teks lengkap"):
                st.write(d["teks"])
        with kanan:
            if str(d["url"]).startswith("http"):
                st.link_button("Sumber asli", d["url"], use_container_width=True)
    st.markdown(
        '<div class="note">Sistem menghitung kedekatan representasi vektor, bukan memahami makna seperti manusia.</div>',
        unsafe_allow_html=True,
    )
else:
    st.info("Ketik query atau pilih salah satu contoh di atas.")
