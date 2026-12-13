"""Alfagift Customer Voice Analytics - dashboard prototipe penelitian skripsi.

Menu disusun per tahapan kerja analisis (6 grup). Model prediksi: XLM-R (xlm-roberta-base hasil fine-tuning),
dimuat dari Hugging Face Hub sehingga berkas model tidak perlu disimpan di GitHub.
"""
from pathlib import Path
from io import BytesIO
import json
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import page_header, metric_card, info_card, insight_card, section_label

st.set_page_config(page_title="Alfagift Customer Voice", page_icon="🛍️", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = ["Negatif", "Netral", "Positif"]
COLORS = {"Negatif": "#D62728", "Netral": "#F2C000", "Positif": "#2CA02C"}
MAX_LEN = 128
BATCH = 32
MAX_ROWS_UPLOAD = 5000

st.markdown("""
<style>
.stApp { background:#FFF9F7; color:#403635; }
.block-container { max-width:1450px; padding-top:1.15rem; padding-bottom:2.5rem; }
[data-testid="stSidebar"] { background:#fff; border-right:1px solid #F0E3E0; }
h1,h2,h3 { color:#403635; letter-spacing:-.02em; }
.issue { background:#fff; border:1px solid #F0E3E0; border-radius:18px; padding:18px; margin:0 0 12px; }
.issue h4 { margin:0; color:#403635; font-size:1.05rem; }
.meta { color:#8A7E7B; font-size:.78rem; margin-top:3px; }
.body { color:#665B58; font-size:.84rem; line-height:1.6; margin-top:9px; }
.reco { background:#FFF9E8; border:1px solid #F0E2B4; border-radius:13px; padding:11px 13px; margin-top:11px; }
.reco b { color:#806219; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em; }
.reco div { color:#66582E; font-size:.81rem; line-height:1.5; margin-top:3px; }
.quote { border-left:3px solid #F8DFDE; padding-left:10px; color:#665B58; font-size:.8rem; line-height:1.5; margin:8px 0; }
.footer { color:#998E8B; font-size:.72rem; padding-top:18px; }
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ konfigurasi & preprocessing
def read_config():
    cfg = {}
    p = ROOT / "model_config.json"
    if p.exists():
        cfg = json.loads(p.read_text(encoding="utf-8"))
    try:
        if "HF_MODEL_REPO" in st.secrets:
            cfg["hf_repo"] = st.secrets["HF_MODEL_REPO"]
        if "HF_TOKEN" in st.secrets:
            cfg["hf_token"] = st.secrets["HF_TOKEN"]
    except Exception:
        pass
    return cfg


CONFIG = read_config()

SLANG = {"gk": "tidak", "ga": "tidak", "gak": "tidak", "nggak": "tidak", "ngga": "tidak", "yg": "yang", "dgn": "dengan",
         "bgt": "banget", "aja": "saja", "udah": "sudah", "blm": "belum", "krn": "karena"}


def clean_text(t):
    """Preprocessing yang sama dengan notebook penelitian untuk input XLM-R (tanpa stemming)."""
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"[@#]\w+", " ", t)
    t = re.sub(r"[^a-zA-ZÀ-ÿ\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return " ".join(SLANG.get(w, w) for w in t.split())


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Memuat data ulasan...")
def load_reviews():
    for name in ["reviews_dashboard.csv.gz", "reviews_dashboard.csv"]:
        p = DATA / name
        if p.exists():
            df = pd.read_csv(p)
            df["at"] = pd.to_datetime(df["at"], errors="coerce")
            if "appVersion" in df.columns:
                df["appVersion"] = df["appVersion"].fillna("Tidak diketahui").astype(str)
            return df
    return pd.DataFrame()


@st.cache_data
def load_csv(name):
    p = DATA / "model" / name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


DF_ALL = load_reviews()


# ------------------------------------------------------------------ model (Hugging Face)
@st.cache_resource(show_spinner="Memuat model XLM-R dari Hugging Face (sekali saja)...")
def load_model():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    repo = CONFIG.get("hf_repo")
    if not repo:
        raise RuntimeError("Repo model Hugging Face belum diatur (model_config.json atau secrets HF_MODEL_REPO).")
    token = CONFIG.get("hf_token")
    tok = AutoTokenizer.from_pretrained(repo, token=token)
    mdl = AutoModelForSequenceClassification.from_pretrained(repo, token=token)
    mdl.eval()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return tok, mdl


def predict(texts, progress=None):
    """Mengembalikan DataFrame label, confidence, dan probabilitas tiap kelas."""
    import torch
    tok, mdl = load_model()
    id2label = dict(enumerate(LABELS))   # urutan label sama dengan saat pelatihan (Negatif, Netral, Positif)
    clean = [clean_text(t) for t in texts]
    rows = []
    for i in range(0, len(clean), BATCH):
        part = clean[i:i + BATCH]
        enc = tok(part, truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
        with torch.no_grad():
            prob = torch.softmax(mdl(**enc).logits, dim=-1).numpy()
        for p in prob:
            lab = id2label[int(p.argmax())]
            rows.append({"label": lab, "confidence": float(p.max()),
                         **{f"prob_{id2label[j]}": float(p[j]) for j in range(len(p))}})
        if progress is not None:
            progress.progress(min(1.0, (i + len(part)) / len(clean)), text=f"Memprediksi {min(i + len(part), len(clean)):,} dari {len(clean):,} ulasan")
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ kategori keluhan (pencocokan kata kunci)
ISSUES = {
    "Pembayaran": {
        "keywords": ["bayar", "pembayaran", "payment", "transaksi", "qris", "ovo", "gopay", "dana", "saldo", "transfer", "virtual account", "gagal bayar"],
        "description": "Kendala pembayaran, transaksi gagal, pembayaran tertahan, atau metode pembayaran yang tidak berjalan sesuai harapan.",
        "recommendation": "Perjelas status transaksi, perbaiki penanganan transaksi gagal atau tertahan, dan tampilkan pesan galat yang mudah dipahami."},
    "Kurir & Pengiriman": {
        "keywords": ["kurir", "pengiriman", "antar", "diantar", "delivery", "terlambat", "telat", "paket", "tracking", "lacak", "driver", "pickup", "same day", "instant", "ongkir"],
        "description": "Kecepatan pengiriman, pengalaman dengan kurir, pelacakan, ongkos kirim, dan ketepatan status pesanan.",
        "recommendation": "Perbaiki akurasi pelacakan, notifikasi perubahan status, serta pemantauan keterlambatan pengiriman."},
    "Performa Aplikasi": {
        "keywords": ["lemot", "lambat", "loading", "ngelag", "lag", "hang", "crash", "force close", "blank", "freeze", "error", "bug", "tidak bisa dibuka", "respons", "respon"],
        "description": "Aplikasi lambat, galat, berhenti tiba-tiba, halaman kosong, atau tidak responsif.",
        "recommendation": "Prioritaskan stabilitas dan waktu respons pada alur yang paling sering dipakai, serta pantau galat per versi aplikasi."},
    "Promo & Harga": {
        "keywords": ["promo", "diskon", "voucher", "kupon", "cashback", "harga", "potongan", "tebus murah", "gratis ongkir", "kode promo"],
        "description": "Promo, voucher, diskon, harga, dan program penawaran.",
        "recommendation": "Tampilkan syarat promo lebih jelas, validasi voucher sebelum checkout, dan jelaskan harga akhir sebelum pembayaran."},
    "Produk & Stok": {
        "keywords": ["stok", "stock", "barang", "produk", "habis", "kosong", "tidak tersedia", "tidak ada", "katalog", "catalog", "varian"],
        "description": "Ketersediaan produk, akurasi stok, katalog, dan perbedaan informasi produk.",
        "recommendation": "Tingkatkan sinkronisasi stok dan tampilkan ketersediaan produk yang akurat sebelum checkout."},
    "Pesanan & Checkout": {
        "keywords": ["checkout", "pesan", "pesanan", "order", "keranjang", "cart", "batal", "cancel", "pesanan hilang", "pesanan gagal", "tambah keranjang"],
        "description": "Keranjang, checkout, pembuatan pesanan, pembatalan, dan status pesanan.",
        "recommendation": "Perjelas ringkasan pesanan, sederhanakan checkout, dan tampilkan status pesanan yang konsisten."},
    "Customer Service": {
        "keywords": ["cs", "customer service", "admin", "komplain", "complaint", "bantuan", "help", "lapor", "keluhan", "dibalas", "jawaban"],
        "description": "Respons layanan pelanggan, penanganan komplain, dan kemudahan mendapatkan bantuan.",
        "recommendation": "Percepat respons, berikan status penyelesaian komplain, dan sediakan akses bantuan yang mudah ditemukan."},
    "Akun & Membership": {
        "keywords": ["akun", "login", "masuk", "otp", "password", "member", "membership", "poin", "point", "stamp", "registrasi", "daftar", "nomor hp"],
        "description": "Login, OTP, akun pengguna, membership, poin, dan registrasi.",
        "recommendation": "Tingkatkan keandalan login dan OTP serta beri umpan balik jelas saat akun atau benefit membership bermasalah."},
}


def _norm(t):
    t = re.sub(r"[^a-zA-ZÀ-ÿ0-9\s]", " ", str(t).lower())
    return " " + re.sub(r"\s+", " ", t).strip() + " "


def issue_for(text):
    t = _norm(text)
    scores = {n: sum(1 for kw in i["keywords"] if f" {kw} " in t) for n, i in ISSUES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else "Lainnya"


@st.cache_data(show_spinner=False)
def with_issue(df):
    out = df.copy()
    out["kategori"] = np.where(out["pred"] == "Negatif", out["content"].map(issue_for), "")
    return out


# ------------------------------------------------------------------ filter global
def sidebar_filter():
    if DF_ALL.empty:
        return DF_ALL
    st.sidebar.caption("Periode analisis")
    dmin, dmax = DF_ALL["at"].min().date(), DF_ALL["at"].max().date()
    rng = st.sidebar.date_input("Rentang tanggal", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="rentang")
    if isinstance(rng, (list, tuple)) and len(rng) == 2:
        a, b = pd.Timestamp(rng[0]), pd.Timestamp(rng[1]) + pd.Timedelta(days=1)
        return DF_ALL[(DF_ALL["at"] >= a) & (DF_ALL["at"] < b)]
    return DF_ALL


def need_data():
    if DF_ALL.empty:
        st.warning("Data ulasan belum tersedia. Jalankan notebook Siapkan_Dashboard.ipynb untuk membuat data/reviews_dashboard.csv.gz.")
        return True
    return False


def sent_counts(df, col="pred"):
    return df[col].value_counts().reindex(LABELS).fillna(0).astype(int).rename_axis("sentimen").reset_index(name="jumlah")


def to_excel(df):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="Hasil Prediksi")
    return buf.getvalue()


def show_issue(df, category, count, pct):
    info = ISSUES[category]
    st.markdown(f"""
    <div class="issue"><h4>{category}</h4>
    <div class="meta">{count:,} ulasan negatif • {pct:.1f}% dari ulasan negatif</div>
    <div class="body"><b>Yang terlihat dari ulasan</b><br>{info['description']}</div>
    <div class="reco"><b>Rekomendasi perbaikan</b><div>{info['recommendation']}</div></div></div>""", unsafe_allow_html=True)


def issue_table(df):
    d = with_issue(df)
    neg = d[d["pred"] == "Negatif"]
    s = neg[neg["kategori"] != "Lainnya"]["kategori"].value_counts().rename_axis("kategori").reset_index(name="jumlah")
    s["persentase"] = s["jumlah"] / max(len(neg), 1) * 100
    return s, neg


# ================================================================== HALAMAN
def pg_overview():
    df = FILTERED
    page_header("Overview", "Ringkasan kondisi pengalaman pengguna Alfagift berdasarkan prediksi model XLM-R.", "1. RINGKASAN")
    if need_data():
        return
    c = sent_counts(df); total = int(c.jumlah.sum()) or 1
    g = dict(zip(c.sentimen, c.jumlah))
    k = st.columns(5)
    metric_card(k[0], "Total Ulasan", f"{total:,}", f"{df['at'].min():%d %b %Y} – {df['at'].max():%d %b %Y}")
    metric_card(k[1], "Rata-rata Rating", f"{df['score'].mean():.2f}", "skala 1–5")
    for col, lab in zip(k[2:], LABELS):
        metric_card(col, lab, f"{g[lab] / total * 100:.1f}%", f"{g[lab]:,} ulasan")
    st.write("")
    a, b = st.columns([1, 1.35])
    with a:
        section_label("DISTRIBUSI SENTIMEN")
        fig = px.pie(c, names="sentimen", values="jumlah", hole=.62, color="sentimen", color_discrete_map=COLORS)
        fig.update_layout(height=340, margin=dict(l=5, r=5, t=5, b=5), legend_title=None, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        section_label("VOLUME ULASAN PER BULAN")
        m = df.assign(bulan=df["at"].dt.to_period("M").dt.to_timestamp()).groupby("bulan").size().reset_index(name="jumlah")
        fig = px.bar(m, x="bulan", y="jumlah", color_discrete_sequence=["#A0522D"])
        fig.update_layout(height=340, margin=dict(l=5, r=5, t=5, b=5), xaxis_title=None, yaxis_title="Jumlah ulasan", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    insight_card("Cara membaca", "Angka sentimen berasal dari prediksi model XLM-R terhadap isi ulasan, bukan dari rating. Ubah rentang tanggal di sidebar untuk melihat periode tertentu.", "yellow")


def pg_insight():
    df = FILTERED
    page_header("Insight & Rekomendasi", "Area layanan yang paling perlu ditindaklanjuti berdasarkan ulasan negatif.", "1. RINGKASAN")
    if need_data():
        return
    s, neg = issue_table(df)
    k = st.columns(3)
    metric_card(k[0], "Ulasan Negatif", f"{len(neg):,}", "menurut prediksi model")
    metric_card(k[1], "Prioritas Utama", s.iloc[0].kategori if not s.empty else "-", "kategori dengan volume tertinggi")
    metric_card(k[2], "Model", "XLM-R", "xlm-roberta-base (fine-tuned)")
    st.write("")
    for _, r in s.head(5).iterrows():
        show_issue(df, r.kategori, int(r.jumlah), float(r.persentase))
    insight_card("Catatan", "Kategori keluhan berasal dari pencocokan kata kunci pada ulasan negatif, sehingga sebaiknya dicocokkan dengan data operasional perusahaan sebelum diambil tindakan.", "yellow")


def pg_sentimen():
    df = FILTERED
    page_header("Sentimen", "Sebaran sentimen hasil prediksi dan perbandingannya dengan rating pengguna.", "2. ANALISIS SENTIMEN")
    if need_data():
        return
    a, b = st.columns(2)
    with a:
        section_label("PREDIKSI MODEL")
        c = sent_counts(df)
        fig = px.bar(c, x="sentimen", y="jumlah", text="jumlah", color="sentimen", color_discrete_map=COLORS)
        fig.update_layout(height=340, showlegend=False, xaxis_title=None, yaxis_title=None, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    with b:
        section_label("PREDIKSI MODEL vs LABEL RATING")
        ct = pd.crosstab(df["sentiment_rating"], df["pred"]).reindex(index=LABELS, columns=LABELS).fillna(0).astype(int)
        fig = px.imshow(ct, text_auto=True, color_continuous_scale="Oranges", labels=dict(x="Prediksi model", y="Label rating", color="Jumlah"))
        fig.update_layout(height=340, paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Contoh ulasan per sentimen")
    pick = st.selectbox("Pilih sentimen", LABELS, key="filter_sentimen")
    view = df[df["pred"] == pick].sort_values("at", ascending=False)
    st.caption(f"{len(view):,} ulasan berlabel {pick}")
    st.dataframe(view[["at", "content", "score", "pred", "confidence"]].head(100), hide_index=True, use_container_width=True,
                 column_config={"at": "Tanggal", "content": "Ulasan", "score": "Rating", "pred": "Prediksi", "confidence": st.column_config.NumberColumn("Confidence", format="%.2f")})


def pg_tren():
    df = FILTERED
    page_header("Tren", "Perubahan volume dan proporsi sentimen dari waktu ke waktu.", "2. ANALISIS SENTIMEN")
    if need_data():
        return
    gran = st.radio("Satuan waktu", ["Bulanan", "Mingguan"], horizontal=True)
    per = "M" if gran == "Bulanan" else "W"
    w = df.assign(periode=df["at"].dt.to_period(per).dt.to_timestamp()).groupby(["periode", "pred"]).size().reset_index(name="jumlah")
    fig = px.line(w, x="periode", y="jumlah", color="pred", markers=True, color_discrete_map=COLORS)
    fig.update_layout(height=400, legend_title=None, xaxis_title=None, yaxis_title="Jumlah ulasan", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    share = w.pivot(index="periode", columns="pred", values="jumlah").fillna(0)
    share = (share.div(share.sum(axis=1), axis=0) * 100).reset_index().melt(id_vars="periode", var_name="pred", value_name="persen")
    fig = px.area(share, x="periode", y="persen", color="pred", color_discrete_map=COLORS)
    fig.update_layout(height=320, legend_title=None, xaxis_title=None, yaxis_title="Proporsi (%)", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


STOP = set("""yang dan di ke dari untuk dengan ini itu ada saya aku kami kita nya sudah tidak juga bisa jadi karena kalau tapi atau
pada dalam akan lagi aja saja sih dong deh kok ya yg apa ini itu udah belum masih sangat banget lebih sama mau semua
sekali harus buat jd tp krn utk dgn gak ga nggak kalo bgt alfagift aplikasi apk app""".split())


@st.cache_data(show_spinner=False)
def top_words(texts, n=20):
    from collections import Counter
    c = Counter(w for t in texts for w in clean_text(t).split() if len(w) > 2 and w not in STOP)
    return pd.DataFrame(c.most_common(n), columns=["kata", "frekuensi"])


def pg_kata():
    df = FILTERED
    page_header("Kata Kunci", "Kata yang paling sering muncul pada setiap sentimen.", "2. ANALISIS SENTIMEN")
    if need_data():
        return
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        with col:
            section_label(lab.upper())
            t = top_words(tuple(df.loc[df["pred"] == lab, "content"].astype(str)), 15)
            fig = px.bar(t.sort_values("frekuensi"), x="frekuensi", y="kata", orientation="h", color_discrete_sequence=[COLORS[lab]])
            fig.update_layout(height=430, xaxis_title=None, yaxis_title=None, margin=dict(l=5, r=5, t=5, b=5), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)


def pg_masalah():
    df = FILTERED
    page_header("Masalah Pengguna", "Kategori keluhan pada ulasan yang diprediksi negatif.", "3. ANALISIS KELUHAN")
    if need_data():
        return
    s, neg = issue_table(df)
    if s.empty:
        st.info("Belum ada ulasan negatif yang dapat dipetakan pada periode ini.")
        return
    fig = px.bar(s.sort_values("jumlah"), x="jumlah", y="kategori", orientation="h", text=s.sort_values("jumlah")["persentase"].map(lambda v: f"{v:.1f}%"),
                 color_discrete_sequence=[COLORS["Negatif"]])
    fig.update_layout(height=380, xaxis_title="Jumlah ulasan negatif", yaxis_title=None, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    pick = st.selectbox("Pilih kategori untuk melihat contoh ulasan", s["kategori"].tolist(), key="kategori")
    r = s[s.kategori == pick].iloc[0]
    show_issue(df, pick, int(r.jumlah), float(r.persentase))
    d = with_issue(df)
    ex = d[(d["pred"] == "Negatif") & (d["kategori"] == pick)].sort_values("at", ascending=False)
    for v in ex["content"].astype(str).head(8):
        st.markdown(f'<div class="quote">“{v}”</div>', unsafe_allow_html=True)


def pg_versi():
    df = FILTERED
    page_header("Versi Aplikasi", "Volume ulasan dan proporsi ulasan negatif per versi aplikasi.", "3. ANALISIS KELUHAN")
    if need_data():
        return
    if "appVersion" not in df.columns:
        st.info("Informasi versi aplikasi tidak tersedia.")
        return
    n = st.slider("Jumlah versi yang ditampilkan", 5, 30, 15)
    g = df.groupby("appVersion").agg(jumlah=("pred", "size"), negatif=("pred", lambda s: (s == "Negatif").mean() * 100)).reset_index()
    g = g[g.appVersion != "Tidak diketahui"].sort_values("jumlah", ascending=False).head(n)
    fig = go.Figure()
    fig.add_bar(x=g.appVersion, y=g.jumlah, name="Jumlah ulasan", marker_color="#D2B48C")
    fig.add_scatter(x=g.appVersion, y=g.negatif, name="% negatif", yaxis="y2", mode="lines+markers", line=dict(color=COLORS["Negatif"]))
    fig.update_layout(height=440, yaxis=dict(title="Jumlah ulasan"), yaxis2=dict(title="% negatif", overlaying="y", side="right"),
                      xaxis=dict(type="category", title="Versi aplikasi"), legend=dict(orientation="h"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)


def pg_reviews():
    df = FILTERED
    page_header("Reviews", "Cari, saring, dan unduh ulasan pengguna.", "4. DATA ULASAN")
    if need_data():
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    kw = c1.text_input("Cari ulasan", placeholder="contoh: pembayaran, kurir, promo")
    sf = c2.selectbox("Sentimen", ["Semua"] + LABELS)
    rf = c3.selectbox("Rating", ["Semua", 1, 2, 3, 4, 5])
    v = df
    if kw:
        v = v[v["content"].astype(str).str.contains(kw, case=False, na=False, regex=False)]
    if sf != "Semua":
        v = v[v["pred"] == sf]
    if rf != "Semua":
        v = v[v["score"] == rf]
    cols = [c for c in ["at", "content", "score", "pred", "confidence", "appVersion"] if c in v.columns]
    st.caption(f"{len(v):,} ulasan ditemukan (ditampilkan maksimal 500)")
    st.dataframe(v[cols].sort_values("at", ascending=False).head(500), hide_index=True, use_container_width=True)
    st.download_button("Unduh hasil filter (CSV)", v[cols].to_csv(index=False).encode("utf-8-sig"), "ulasan_alfagift_filter.csv", "text/csv")


def pg_prediksi():
    page_header("Prediksi Tunggal", "Masukkan satu ulasan untuk melihat prediksi sentimen dan tingkat keyakinan model.", "5. PREDIKSI & MODEL")
    txt = st.text_area("Teks ulasan", height=130, placeholder="contoh: aplikasi sering error saat checkout")
    if st.button("Prediksi sentimen", type="primary"):
        if not txt.strip():
            st.warning("Teks ulasan masih kosong. Tulis ulasan terlebih dahulu.")
            return
        if not clean_text(txt):
            st.warning("Teks tidak berisi kata yang dapat diproses. Gunakan teks berbahasa Indonesia.")
            return
        try:
            r = predict([txt]).iloc[0]
        except Exception as e:
            st.error(f"Model belum dapat dimuat: {e}")
            return
        k = st.columns(2)
        metric_card(k[0], "Sentimen", r["label"], "hasil prediksi XLM-R")
        metric_card(k[1], "Confidence", f"{r['confidence'] * 100:.1f}%", "probabilitas kelas terpilih")
        p = pd.DataFrame({"sentimen": LABELS, "probabilitas": [r.get(f"prob_{l}", 0) for l in LABELS]})
        fig = px.bar(p, x="probabilitas", y="sentimen", orientation="h", color="sentimen", color_discrete_map=COLORS, text=p.probabilitas.map(lambda v: f"{v:.2f}"))
        fig.update_layout(height=230, showlegend=False, xaxis_range=[0, 1], xaxis_title=None, yaxis_title=None, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Teks setelah preprocessing: {clean_text(txt)}")


TEXT_HINTS = ["content", "ulasan", "review", "text", "teks", "komentar", "comment", "isi"]


def guess_text_col(df):
    for c in df.columns:
        if str(c).strip().lower() in TEXT_HINTS:
            return c
    for c in df.columns:
        if any(h in str(c).lower() for h in TEXT_HINTS):
            return c
    return None


def pg_unggah():
    page_header("Unggah Massal", "Prediksi sentimen banyak ulasan sekaligus dari berkas CSV atau Excel.", "5. PREDIKSI & MODEL")
    st.caption(f"Format: .csv atau .xlsx. Satu baris satu ulasan. Maksimal {MAX_ROWS_UPLOAD:,} baris per unggahan.")
    up = st.file_uploader("Pilih berkas", type=["csv", "xlsx"])
    if up is None:
        return
    try:
        if up.name.lower().endswith(".csv"):
            raw = up.getvalue()
            try:
                data = pd.read_csv(BytesIO(raw), sep=None, engine="python", encoding="utf-8-sig")
            except UnicodeDecodeError:
                data = pd.read_csv(BytesIO(raw), sep=None, engine="python", encoding="latin-1")
        else:
            data = pd.read_excel(up)
    except Exception as e:
        st.warning(f"Berkas tidak dapat dibaca: {e}")
        return
    if data.empty or len(data.columns) == 0:
        st.warning("Berkas kosong. Unggah berkas yang berisi minimal satu baris ulasan.")
        return
    guess = guess_text_col(data)
    if guess is None:
        st.info("Kolom teks ulasan tidak dikenali otomatis. Pilih kolom yang berisi teks ulasan di bawah ini.")
    cols = list(data.columns)
    col = st.selectbox("Kolom teks ulasan", cols, index=cols.index(guess) if guess in cols else 0)
    st.dataframe(data.head(5), hide_index=True, use_container_width=True)
    if len(data) > MAX_ROWS_UPLOAD:
        st.warning(f"Berkas berisi {len(data):,} baris; hanya {MAX_ROWS_UPLOAD:,} baris pertama yang diproses.")
        data = data.head(MAX_ROWS_UPLOAD)
    if st.button("Prediksi seluruh baris", type="primary"):
        texts = data[col].fillna("").astype(str)
        if (texts.str.strip() == "").all():
            st.warning("Kolom yang dipilih tidak berisi teks. Pilih kolom teks ulasan yang benar.")
            return
        bar = st.progress(0.0, text="Menyiapkan model...")
        try:
            res = predict(texts.tolist(), progress=bar)
        except Exception as e:
            st.error(f"Model belum dapat dimuat: {e}")
            return
        bar.empty()
        out = data.copy()
        out["sentimen_prediksi"] = res["label"].values
        out["confidence"] = res["confidence"].round(4).values
        out.loc[texts.str.strip() == "", ["sentimen_prediksi", "confidence"]] = ["(teks kosong)", np.nan]
        st.session_state["hasil_unggah"] = out
        st.session_state["kolom_unggah"] = col
    out = st.session_state.get("hasil_unggah")
    if out is not None:
        st.success(f"{len(out):,} baris selesai diprediksi.")
        c = out["sentimen_prediksi"].value_counts().reindex(LABELS).fillna(0).astype(int)
        k = st.columns(3)
        for kk, lab in zip(k, LABELS):
            metric_card(kk, lab, f"{c[lab]:,}", f"{c[lab] / max(c.sum(), 1) * 100:.1f}%")
        st.dataframe(out[[st.session_state["kolom_unggah"], "sentimen_prediksi", "confidence"]], hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "hasil_prediksi_sentimen.csv", "text/csv")
        d2.download_button("Unduh hasil (Excel)", to_excel(out), "hasil_prediksi_sentimen.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def pct(x):
    return f"{x * 100:.2f}%"


def pg_performa():
    page_header("Performa Model", "Hasil evaluasi tiga model pada 10.520 data uji (Bab IV skripsi).", "5. PREDIKSI & MODEL")
    rs = load_csv("ringkasan_tiga_seed.csv")
    if not rs.empty:
        section_label("RINGKASAN TIGA RANDOM SEED (42, 13, 2024)")
        t = pd.DataFrame({"Model": rs["model"],
                          "Accuracy": [f"{a * 100:.2f}% ± {s * 100:.2f}" for a, s in zip(rs.acc_mean, rs.acc_sd)],
                          "Macro F1": [f"{a * 100:.2f}% ± {s * 100:.2f}" for a, s in zip(rs.f1_mean, rs.f1_sd)],
                          "F1 Netral": [f"{a * 100:.2f}% ± {s * 100:.2f}" for a, s in zip(rs.netral_mean, rs.netral_sd)]})
        st.dataframe(t, hide_index=True, use_container_width=True)
    a, b = st.columns(2)
    with a:
        ev = load_csv("xlmr_eval_train_val_test.csv")
        if not ev.empty:
            section_label("XLM-R (MODEL DASHBOARD): METRIK PER KELAS, DATA UJI")
            r = ev[(ev["class_weight"] == "balanced") & (ev["split"] == "test")].iloc[0]
            per = pd.DataFrame({"Kelas": LABELS,
                                "Precision": [round(r[f"precision_{l}"], 4) for l in LABELS],
                                "Recall": [round(r[f"recall_{l}"], 4) for l in LABELS],
                                "F1-score": [round(r[f"f1_{l}"], 4) for l in LABELS]})
            st.dataframe(per, hide_index=True, use_container_width=True)
    with b:
        p = DATA / "model" / "cm_xlmr.json"
        if p.exists():
            section_label("CONFUSION MATRIX XLM-R, DATA UJI")
            cm = json.loads(p.read_text())
            fig = px.imshow(np.array(cm["cm_xlmr"]), x=LABELS, y=LABELS, text_auto=True, color_continuous_scale="Oranges",
                            labels=dict(x="Prediksi", y="Label rating", color="Jumlah"))
            fig.update_layout(height=320, paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
    mc = load_csv("mcnemar_holm.csv")
    if not mc.empty:
        section_label("UJI McNEMAR DENGAN KOREKSI HOLM")
        st.dataframe(mc.rename(columns={"pasangan": "Pasangan", "chi2": "χ²", "p_value": "p-value", "p_holm": "p-value Holm", "keputusan": "Keputusan"}).round(4),
                     hide_index=True, use_container_width=True)
    info_card("Tentang model", "Dashboard memakai XLM-R (xlm-roberta-base) yang di-fine-tune dengan learning rate 2 × 10⁻⁵, panjang maksimum 128 token, "
              "dan bobot kelas. XLM-R dipilih karena Macro F1 rata-ratanya tertinggi; perbedaannya dengan SVM tidak signifikan menurut uji McNemar.", "yellow")


def pg_tentang():
    page_header("Tentang Alfagift", "Konteks layanan Alfagift sebagai informasi pendukung.", "6. INFORMASI")
    info_card("Belanja kebutuhan sehari-hari", "Alfagift adalah kanal digital untuk mencari dan membeli kebutuhan harian serta melihat penawaran yang tersedia.", "pink")
    a, b = st.columns(2)
    with a:
        section_label("PENGALAMAN BELANJA")
        info_card("Katalog & Produk", "Pengguna mencari produk, memilih item, memasukkan barang ke keranjang, lalu melanjutkan ke checkout.")
        info_card("Promo & Benefit", "Promo, voucher, diskon, dan program membership menjadi bagian dari pengalaman belanja.", "yellow")
        info_card("Pesanan & Pembayaran", "Pengguna menyelesaikan pembelian melalui alur checkout dan metode pembayaran yang tersedia.")
    with b:
        section_label("SETELAH PESANAN")
        info_card("Pengiriman", "Pesanan diproses untuk dikirim sesuai layanan dan ketersediaan yang dipilih.", "pink")
        info_card("Pelacakan", "Status pesanan membantu pengguna mengetahui perkembangan pesanan.", "yellow")
        info_card("Customer Service", "Jalur bantuan diperlukan ketika pengguna mengalami kendala.")
    st.caption("Data: ulasan Google Play Store aplikasi Alfagift periode 2024–2026, diolah untuk penelitian skripsi.")


# ================================================================== navigasi
st.sidebar.markdown("<div style='font-size:1.55rem;font-weight:850;'>ALFAGIFT</div>", unsafe_allow_html=True)
st.sidebar.caption("Customer Voice Analytics")
FILTERED = sidebar_filter()

nav = st.navigation({
    "1. Ringkasan": [st.Page(pg_overview, title="Overview", icon="🏠", url_path="overview", default=True),
                     st.Page(pg_insight, title="Insight & Rekomendasi", icon="💡", url_path="insight")],
    "2. Analisis Sentimen": [st.Page(pg_sentimen, title="Sentimen", icon="😊", url_path="sentimen"),
                             st.Page(pg_tren, title="Tren", icon="📈", url_path="tren"),
                             st.Page(pg_kata, title="Kata Kunci", icon="🔤", url_path="kata-kunci")],
    "3. Analisis Keluhan": [st.Page(pg_masalah, title="Masalah Pengguna", icon="⚠️", url_path="masalah"),
                            st.Page(pg_versi, title="Versi Aplikasi", icon="📱", url_path="versi")],
    "4. Data Ulasan": [st.Page(pg_reviews, title="Reviews", icon="🗂️", url_path="reviews")],
    "5. Prediksi & Model": [st.Page(pg_prediksi, title="Prediksi Tunggal", icon="🔎", url_path="prediksi"),
                            st.Page(pg_unggah, title="Unggah Massal (CSV/Excel)", icon="📤", url_path="unggah"),
                            st.Page(pg_performa, title="Performa Model", icon="📊", url_path="performa")],
    "6. Informasi": [st.Page(pg_tentang, title="Tentang Alfagift", icon="ℹ️", url_path="tentang")],
})
nav.run()
st.markdown("<div class='footer'>Alfagift Customer Voice Analytics • Prototipe penelitian skripsi • 2024–2026</div>", unsafe_allow_html=True)
