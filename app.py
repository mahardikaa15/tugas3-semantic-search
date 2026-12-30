import html
import json
import os
import re
import time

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
KOLOM = ["Precision@5", "Recall@5", "MRR", "MAP@5"]
ASLI = {
    "TF-IDF": [0.74, 0.7275, 0.9500, 0.8290],
    "BM25": [0.78, 0.7751, 1.0000, 0.9147],
    "Semantic": [0.54, 0.5827, 0.8083, 0.6167],
    "Hybrid (RRF)": [0.76, 0.7597, 1.0000, 0.9027],
}
PARAFRASA = {
    "TF-IDF": [0.44, 0.4741, 0.9333, 0.5263],
    "BM25": [0.46, 0.5273, 0.8583, 0.5447],
    "Semantic": [0.40, 0.4895, 0.6033, 0.4710],
    "Hybrid (RRF)": [0.44, 0.5330, 0.7333, 0.5513],
}

st.set_page_config(page_title="Dashboard Pencarian Berita Olahraga", page_icon="🔎", layout="wide")

LIGHT = {
    "bg": "linear-gradient(160deg, #eef2ff 0%, #ecfeff 45%, #fdf2f8 100%)",
    "text": "#0f172a", "muted": "#64748b", "snip": "#334155", "card": "rgba(255,255,255,.92)",
    "border": "#e2e8f0", "kpi": "rgba(255,255,255,.8)", "kg1": "#4338ca", "kg2": "#0d9488",
    "inputbg": "#ffffff", "chipbg": "rgba(255,255,255,.85)", "chiptext": "#3730a3", "chipborder": "#c7d2fe",
    "track": "#e2e8f0", "shadow": "rgba(15,23,42,.08)",
    "side": "linear-gradient(180deg, #e0e7ff 0%, #cffafe 60%, #d1fae5 100%)", "sidetext": "#1e293b",
    "sidecard": "rgba(255,255,255,.65)", "sideborder": "rgba(99,102,241,.25)",
}
DARK = {
    "bg": "linear-gradient(160deg, #0b1020 0%, #0f172a 45%, #1e1038 100%)",
    "text": "#e2e8f0", "muted": "#94a3b8", "snip": "#cbd5e1", "card": "rgba(30,41,59,.78)",
    "border": "#334155", "kpi": "rgba(30,41,59,.7)", "kg1": "#a5b4fc", "kg2": "#5eead4",
    "inputbg": "#1e293b", "chipbg": "rgba(30,41,59,.8)", "chiptext": "#c7d2fe", "chipborder": "#4f46e5",
    "track": "#334155", "shadow": "rgba(0,0,0,.35)",
    "side": "linear-gradient(180deg, #1e1b4b 0%, #0f172a 55%, #064e3b 100%)", "sidetext": "#e2e8f0",
    "sidecard": "rgba(255,255,255,.06)", "sideborder": "rgba(165,180,252,.25)",
}


def variabel(p):
    return "".join(f"--{k}:{v};" for k, v in p.items())


try:
    tema = st.context.theme.type  # "light" atau "dark" sesuai tema aktif
except Exception:
    tema = None
if tema == "dark":
    AKAR = ":root{" + variabel(DARK) + "}"
elif tema == "light":
    AKAR = ":root{" + variabel(LIGHT) + "}"
else:  # tema tidak terdeteksi: ikuti mode sistem
    AKAR = ":root{" + variabel(LIGHT) + "} @media (prefers-color-scheme: dark){:root{" + variabel(DARK) + "}}"

CSS = """
<style>
/*AKAR*/
.stApp {background: var(--bg); color: var(--text);}
header[data-testid="stHeader"] {background: transparent;}
.block-container {max-width: 1100px; padding-top: 1.2rem;}
.stApp h1, .stApp h2, .stApp h3, .stApp label, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p {color: var(--text);}
.stApp [data-testid="stCaptionContainer"], .stApp [data-testid="stCaptionContainer"] p {color: var(--muted);}
button[data-baseweb="tab"] p {color: var(--muted); font-weight: 600;}
button[data-baseweb="tab"][aria-selected="true"] p {color: var(--text);}
div[data-baseweb="tab-highlight"] {background: linear-gradient(90deg, #4338ca, #0d9488) !important; height: 3px;}
div[data-baseweb="tab-border"] {background: var(--border) !important;}
div[data-baseweb="input"] {border-radius: 14px; background: var(--inputbg) !important; border: 1px solid var(--border);}
div[data-baseweb="input"] input {color: var(--text) !important; background: transparent !important;}
.stButton > button {border-radius: 999px; border: 1px solid var(--chipborder); background: var(--chipbg);
                    color: var(--chiptext); font-size: .82rem; padding: .25rem .6rem;}
.stButton > button:hover {border-color: #2563eb; color: #fff; background: linear-gradient(90deg, #4338ca, #2563eb);}
.hero {background: linear-gradient(120deg, #4338ca 0%, #2563eb 50%, #0d9488 100%); color: #fff;
       padding: 2.2rem 2rem; border-radius: 22px; box-shadow: 0 12px 30px rgba(37,99,235,.28);
       position: relative; overflow: hidden;}
.hero::after {content: ""; position: absolute; right: -60px; top: -60px; width: 240px; height: 240px;
              border-radius: 50%; background: rgba(255,255,255,.12);}
.hero h1 {color: #fff !important; font-size: 2.1rem; margin: 0 0 .5rem 0; padding: 0; line-height: 1.2;}
.hero p {color: rgba(255,255,255,.92) !important; margin: 0; font-size: 1.02rem; max-width: 640px;}
.kpis {display: grid; grid-template-columns: repeat(4, 1fr); gap: .8rem; margin: 1rem 0 .4rem;}
.kpi {background: var(--kpi); border: 1px solid var(--border); border-radius: 16px; padding: .9rem 1.1rem;
      box-shadow: 0 4px 14px var(--shadow);}
.kpi .v {font-size: 1.55rem; font-weight: 800; line-height: 1.2;
         background: linear-gradient(90deg, var(--kg1), var(--kg2)); -webkit-background-clip: text;
         background-clip: text; color: transparent;}
.kpi .l {color: var(--muted); font-size: .8rem; margin-top: .1rem;}
@media (max-width: 700px) {.kpis {grid-template-columns: repeat(2, 1fr);} .hero h1 {font-size: 1.6rem;}}
.hasil-info {color: var(--muted); margin: .8rem 0 0;}
.hasil-info b {color: var(--text);}
.card {position: relative; overflow: hidden; background: var(--card); border: 1px solid var(--border);
       border-radius: 16px; padding: 1rem 1.3rem 1rem 1.6rem; margin-top: 1rem; box-shadow: 0 6px 18px var(--shadow);}
.card::before {content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 6px;
               background: linear-gradient(180deg, #4338ca, #2563eb, #0d9488);}
.head {display: flex; gap: .8rem; align-items: flex-start;}
.rank {flex: none; width: 34px; height: 34px; border-radius: 50%; color: #fff; font-weight: 800;
       background: linear-gradient(135deg, #4338ca, #0d9488); display: flex; align-items: center;
       justify-content: center;}
.title {font-weight: 700; font-size: 1.08rem; line-height: 1.35; color: var(--text);}
.meta {color: var(--muted); font-size: .82rem; margin-top: .15rem;}
.badge {margin-left: auto; flex: none; color: #fff; font-weight: 700; font-size: .85rem; border-radius: 999px;
        padding: .2rem .8rem; background: linear-gradient(90deg, #2563eb, #0d9488);}
.bar {background: var(--track); border-radius: 999px; height: 7px; margin: .8rem 0 .5rem; overflow: hidden;}
.fill {height: 100%; border-radius: 999px; background: linear-gradient(90deg, #6366f1, #2563eb, #14b8a6);}
.snip {color: var(--snip); font-size: .95rem; line-height: 1.65;}
.snip mark {background: #fde68a; color: #1f2937; padding: 0 2px; border-radius: 3px;}
.note {color: var(--muted); font-size: .8rem; margin-top: 1.5rem; text-align: center;}
.langkah {background: var(--card); border-radius: 14px; padding: .8rem 1.1rem; margin-top: .6rem;
          border: 1px solid var(--border); color: var(--snip);}
section[data-testid="stSidebar"] {background: var(--side) !important;}
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {color: var(--sidetext);}
.brand {background: linear-gradient(135deg, #4338ca, #2563eb 55%, #0d9488); border-radius: 16px; padding: 1.1rem 1.1rem;
        color: #fff; box-shadow: 0 8px 20px rgba(37,99,235,.3);}
.brand .t {font-weight: 800; font-size: 1.15rem; line-height: 1.25;}
.brand .s {font-size: .82rem; opacity: .9; margin-top: .25rem;}
.sidecard {background: var(--sidecard); border: 1px solid var(--sideborder); border-radius: 14px;
           padding: .8rem .95rem; margin-top: .8rem; color: var(--sidetext); font-size: .85rem; line-height: 1.5;}
.sidecard b {display: block; margin-bottom: .2rem;}
</style>
"""
st.markdown(CSS.replace("/*AKAR*/", AKAR), unsafe_allow_html=True)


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
    """
<div class="hero">
<h1>Dashboard Pencarian Berita Olahraga</h1>
<p>Cari berita dengan kata-katamu sendiri. Sistem membandingkan makna query dengan isi berita menggunakan embedding dan cosine similarity, tidak harus memuat kata yang sama.</p>
</div>
""",
    unsafe_allow_html=True,
)
st.markdown(
    f"""
<div class="kpis">
<div class="kpi"><div class="v">{len(df)}</div><div class="l">Berita ANTARA</div></div>
<div class="kpi"><div class="v">{len(potongan)}</div><div class="l">Potongan teks terindeks</div></div>
<div class="kpi"><div class="v">{E.shape[1]}</div><div class="l">Dimensi vektor</div></div>
<div class="kpi"><div class="v">MiniLM-L12</div><div class="l">Model multibahasa</div></div>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="t">Semantic Search</div>'
        '<div class="s">Pencarian berita olahraga berbasis embedding</div></div>',
        unsafe_allow_html=True,
    )
    k = st.slider("Jumlah hasil", 5, 20, 5)
    st.markdown(
        '<div class="sidecard"><b>Cara membaca skor</b>Cosine similarity antara vektor query dan vektor potongan '
        "berita. Makin tinggi, makin dekat representasi vektornya, bukan jaminan jawabannya tepat.</div>"
        '<div class="sidecard"><b>Dataset</b>250 berita olahraga dan sepak bola dari ANTARA News.</div>'
        '<div class="sidecard"><b>Model</b>paraphrase-multilingual-MiniLM-L12-v2</div>',
        unsafe_allow_html=True,
    )

tab_cari, tab_eval, tab_info = st.tabs(["Pencarian", "Hasil evaluasi", "Tentang sistem"])

with tab_cari:
    query = st.text_input("Apa yang ingin kamu cari?", key="q", placeholder="contoh: pembalap motor juara dunia di Lombok")
    st.caption("Coba contoh:")
    for kol, teks in zip(st.columns(len(CONTOH)), CONTOH):
        kol.button(teks, on_click=pilih_contoh, args=(teks,), width="stretch")

    if query.strip():
        mulai = time.perf_counter()
        skor = E @ model.encode([query], normalize_embeddings=True)[0]
        terbaik = {}
        for j in np.argsort(-skor):
            terbaik.setdefault(int(pemilik[j]), int(j))
            if len(terbaik) == k:
                break
        ms = (time.perf_counter() - mulai) * 1000
        st.markdown(
            f'<div class="hasil-info"><b>{len(terbaik)} hasil teratas</b> untuk “{html.escape(query)}” ({ms:.0f} ms)</div>',
            unsafe_allow_html=True,
        )
        for rank, (i, j) in enumerate(terbaik.items(), 1):
            d = df.iloc[i]
            persen = max(0.0, min(1.0, float(skor[j]))) * 100
            cuplikan = potongan[j][len(d["judul"]) + 2:]
            st.markdown(
                f"""
<div class="card">
<div class="head">
<div class="rank">{rank}</div>
<div><div class="title">{html.escape(d['judul'])}</div><div class="meta">ID {html.escape(str(d['id']))}</div></div>
<div class="badge">{skor[j]:.4f}</div>
</div>
<div class="bar"><div class="fill" style="width:{persen:.0f}%"></div></div>
<div class="snip">{sorot(cuplikan, query)}</div>
</div>
""",
                unsafe_allow_html=True,
            )
            kiri, kanan = st.columns([4, 1])
            with kiri:
                with st.expander("Baca teks lengkap"):
                    st.write(d["teks"])
            with kanan:
                if str(d["url"]).startswith("http"):
                    st.link_button("Sumber asli", d["url"], width="stretch")
        st.markdown(
            '<div class="note">Sistem menghitung kedekatan representasi vektor, bukan memahami makna seperti manusia.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.info("Ketik query atau pilih salah satu contoh di atas.")

with tab_eval:
    st.subheader("Perbandingan metode pada 10 query (K = 5)")
    st.caption("Angka berasal dari eksperimen di notebook. Nilai terbaik per kolom diberi warna biru.")
    kiri, kanan = st.columns(2)
    for kol, judul, data in ((kiri, "Query asli", ASLI), (kanan, "Query parafrasa", PARAFRASA)):
        with kol:
            st.markdown(f"**{judul}**")
            tabel = pd.DataFrame(data, index=KOLOM).T
            st.dataframe(
                tabel.style.highlight_max(axis=0, props="background-color:#2563eb;color:#ffffff;font-weight:700").format("{:.4f}"),
                width="stretch",
            )
    grafik = pd.DataFrame(
        {"Query asli": {m: v[3] for m, v in ASLI.items()}, "Query parafrasa": {m: v[3] for m, v in PARAFRASA.items()}}
    )
    st.markdown("**MAP@5 per metode**")
    st.bar_chart(grafik, color=["#2563eb", "#14b8a6"])
    st.caption(
        "Pada query asli BM25 terbaik. Pada query parafrasa semua metode menurun dan selisih Semantic terhadap BM25 mengecil. "
        "Dengan 10 query, hasil ini belum dapat digeneralisasi."
    )

with tab_info:
    st.subheader("Cara kerja")
    langkah = [
        "Berita dipecah menjadi potongan 60 kata, lalu setiap potongan diubah menjadi vektor 384 dimensi (dihitung sebelumnya).",
        "Query pengguna diubah menjadi vektor dengan model yang sama.",
        "Cosine similarity dihitung antara vektor query dan seluruh potongan.",
        "Skor sebuah berita adalah skor potongan terbaiknya, lalu berita diurutkan dari skor tertinggi.",
    ]
    for n, teks in enumerate(langkah, 1):
        st.markdown(f'<div class="langkah"><b>{n}.</b> {teks}</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
**Model:** `{NAMA_MODEL}`

**Sumber data:** berita olahraga dan sepak bola dari ANTARA News untuk keperluan tugas kuliah Temu Kembali Informasi. Setiap hasil menautkan ke sumber asli.
"""
    )
