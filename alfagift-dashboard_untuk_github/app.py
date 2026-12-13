"""Alfagift Customer Voice Analytics - dashboard prototipe penelitian skripsi.

Dashboard untuk tim Consumer Marketing: ringkasan suara pelanggan, analisis sentimen, keluhan,
promo & membership, data ulasan, serta prediksi sentimen dengan model XLM-R (xlm-roberta-base hasil
fine-tuning) yang dimuat dari Hugging Face Hub sehingga berkas model tidak perlu disimpan di GitHub.
Logo resmi Alfagift diletakkan di folder assets/ dengan nama logo_alfagift.png.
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

from components import (page_header, hero, metric_card, info_card, insight_card, section_label, quote, sidebar_brand,
                        logo_path, icon_path, RED, RED_DARK, BLUE, YELLOW, INK, MUTED, LINE)

st.set_page_config(page_title="Alfagift Customer Voice", page_icon=str(icon_path()) if icon_path() else "🎁", layout="wide")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
LABELS = ["Negatif", "Netral", "Positif"]
COLORS = {"Negatif": "#D62728", "Netral": "#F2C000", "Positif": "#2CA02C"}
NEUTRAL_UI = BLUE          # warna elemen grafik yang bukan kelas sentimen
MAX_LEN = 128
BATCH = 32
MAX_ROWS_UPLOAD = 5000
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

st.markdown(f"""
<style>
.stApp {{ background:#FFF9F7; color:{INK}; }}
.block-container {{ max-width:1450px; padding-top:1.1rem; padding-bottom:2.5rem; }}
[data-testid="stSidebar"] {{ background:#fff; border-right:1px solid {LINE}; }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background:#FCE8E6; border-radius:10px; }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color:{RED_DARK}; font-weight:800; }}
h1,h2,h3 {{ color:{INK}; letter-spacing:-.02em; }}
.stButton > button[kind="primary"], .stDownloadButton > button {{ background:{RED}; border:none; color:#fff; border-radius:10px; }}
.stButton > button[kind="primary"]:hover, .stDownloadButton > button:hover {{ background:{RED_DARK}; color:#fff; }}
div[data-testid="stPlotlyChart"] {{ background:#fff; border:1px solid {LINE}; border-radius:16px; padding:6px 8px; }}
.issue {{ background:#fff; border:1px solid {LINE}; border-radius:18px; padding:18px; margin:0 0 12px; }}
.issue h4 {{ margin:0; color:{INK}; font-size:1.05rem; }}
.meta {{ color:#8A7E7B; font-size:.78rem; margin-top:3px; }}
.body {{ color:#665B58; font-size:.84rem; line-height:1.6; margin-top:9px; }}
.reco {{ background:#FFF9E8; border:1px solid #F0E2B4; border-radius:13px; padding:11px 13px; margin-top:11px; }}
.reco b {{ color:#806219; font-size:.76rem; text-transform:uppercase; letter-spacing:.04em; }}
.reco div {{ color:#66582E; font-size:.81rem; line-height:1.5; margin-top:3px; }}
.rank {{ display:inline-block; background:{RED}; color:#fff; border-radius:8px; padding:1px 8px; font-size:.75rem; font-weight:800; margin-right:6px; }}
.footer {{ color:#998E8B; font-size:.72rem; padding-top:18px; text-align:center; }}
</style>
""", unsafe_allow_html=True)


def style(fig, h=340, legend=True):
    """Tampilan grafik seragam."""
    fig.update_layout(height=h, margin=dict(l=8, r=8, t=10, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color=INK, size=12), legend_title=None, showlegend=legend,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    fig.update_xaxes(showgrid=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="#F3ECEA", zeroline=False)
    return fig


def chart(fig, h=340, legend=True):
    st.plotly_chart(style(fig, h, legend), use_container_width=True, config={"displaylogo": False})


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
    """Membaca data/reviews_dashboard.csv (atau .csv.gz). Tahan terhadap berkas .gz yang terekstrak menjadi folder."""
    cands = []
    for p in [DATA / n for n in ["reviews_dashboard.csv", "reviews_dashboard.csv.gz"]] + \
             [ROOT / n for n in ["reviews_dashboard.csv", "reviews_dashboard.csv.gz"]]:
        if p.is_file():
            cands.append(p)
        elif p.is_dir():
            cands += sorted(q for q in p.rglob("*") if q.is_file() and q.name.startswith("reviews_dashboard"))
    for p in cands:
        try:
            df = pd.read_csv(p, compression="gzip" if p.suffix == ".gz" else None)
        except Exception:
            continue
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


# ------------------------------------------------------------------ kata kunci promo & membership (halaman Consumer Marketing)
PROMO_TOPICS = {
    "Voucher & Kode Promo": ["voucher", "kupon", "kode promo", "kode voucher", "promo code"],
    "Diskon & Harga Promo": ["diskon", "potongan", "harga promo", "promo", "murah", "flash sale", "tebus murah"],
    "Cashback": ["cashback", "cash back"],
    "Gratis Ongkir": ["gratis ongkir", "free ongkir", "ongkir"],
    "Poin & Membership": ["poin", "point", "member", "membership", "stamp", "star", "level"],
    "Hadiah & Undian": ["hadiah", "undian", "gift", "reward", "bonus", "kado"],
}


def promo_topic(text):
    t = _norm(text)
    hits = [n for n, kws in PROMO_TOPICS.items() if any(f" {k} " in t for k in kws)]
    return hits[0] if hits else ""


@st.cache_data(show_spinner=False)
def with_promo(df):
    out = df.copy()
    out["topik_promo"] = out["content"].map(promo_topic)
    return out[out["topik_promo"] != ""]


# ------------------------------------------------------------------ filter global
def sidebar_filter():
    """Mengembalikan (data periode terpilih, data periode sebelumnya dengan panjang sama)."""
    if DF_ALL.empty:
        return DF_ALL, DF_ALL
    st.sidebar.markdown("**Filter**")
    dmin, dmax = DF_ALL["at"].min().date(), DF_ALL["at"].max().date()
    preset = st.sidebar.selectbox("Periode cepat", ["Semua data", "30 hari terakhir", "90 hari terakhir", "6 bulan terakhir", "12 bulan terakhir", "Pilih sendiri"], key="preset")
    days = {"30 hari terakhir": 30, "90 hari terakhir": 90, "6 bulan terakhir": 182, "12 bulan terakhir": 365}
    if preset == "Pilih sendiri":
        rng = st.sidebar.date_input("Rentang tanggal", value=(dmin, dmax), min_value=dmin, max_value=dmax, key="rentang")
        a, b = (rng if isinstance(rng, (list, tuple)) and len(rng) == 2 else (dmin, dmax))
    elif preset in days:
        a, b = max(dmin, (pd.Timestamp(dmax) - pd.Timedelta(days=days[preset] - 1)).date()), dmax
    else:
        a, b = dmin, dmax
    rating = st.sidebar.multiselect("Rating bintang", [1, 2, 3, 4, 5], default=[1, 2, 3, 4, 5], key="rating")
    a, b = pd.Timestamp(a), pd.Timestamp(b) + pd.Timedelta(days=1)
    base = DF_ALL[DF_ALL["score"].isin(rating or [1, 2, 3, 4, 5])]
    cur = base[(base["at"] >= a) & (base["at"] < b)]
    prev = base[(base["at"] >= a - (b - a)) & (base["at"] < a)]
    st.sidebar.caption(f"{len(cur):,} ulasan • {a:%d %b %Y} – {(b - pd.Timedelta(days=1)):%d %b %Y}")
    return cur, prev


def need_data(df=None):
    if DF_ALL.empty:
        st.warning("Data ulasan belum tersedia. Pastikan berkas data/reviews_dashboard.csv ikut terunggah ke GitHub.")
        return True
    if df is not None and df.empty:
        st.info("Tidak ada ulasan pada filter ini. Ubah periode atau rating di sidebar.")
        return True
    return False


def sent_counts(df, col="pred"):
    return df[col].value_counts().reindex(LABELS).fillna(0).astype(int).rename_axis("sentimen").reset_index(name="jumlah")


def share(df, lab):
    return (df["pred"] == lab).mean() * 100 if len(df) else np.nan


def nss(df):
    """Net Sentiment Score = % positif - % negatif (rentang -100 sampai 100)."""
    return share(df, "Positif") - share(df, "Negatif") if len(df) else np.nan


def monthly(df):
    return df["at"].dt.to_period("M").dt.to_timestamp()


def to_excel(df):
    buf = BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        df.to_excel(w, index=False, sheet_name="Hasil Prediksi")
    return buf.getvalue()


def show_issue(category, count, pct, rank=None, change=None):
    info = ISSUES[category]
    r = f"<span class='rank'>#{rank}</span>" if rank else ""
    ch = "" if change is None or change != change else f" • {'▲' if change >= 0 else '▼'} {abs(change):.0f}% dibanding periode sebelumnya"
    st.markdown(f"""
    <div class="issue"><h4>{r}{category}</h4>
    <div class="meta">{count:,} ulasan negatif • {pct:.1f}% dari ulasan negatif{ch}</div>
    <div class="body"><b>Yang terlihat dari ulasan</b><br>{info['description']}</div>
    <div class="reco"><b>Rekomendasi perbaikan</b><div>{info['recommendation']}</div></div></div>""", unsafe_allow_html=True)


def issue_table(df, prev=None):
    d = with_issue(df)
    neg = d[d["pred"] == "Negatif"]
    s = neg[neg["kategori"] != "Lainnya"]["kategori"].value_counts().rename_axis("kategori").reset_index(name="jumlah")
    s["persentase"] = s["jumlah"] / max(len(neg), 1) * 100
    s["perubahan"] = np.nan
    if prev is not None and len(prev):
        p = with_issue(prev)
        pc = p[p["pred"] == "Negatif"]["kategori"].value_counts()
        s["perubahan"] = [((j - pc.get(k, 0)) / pc[k] * 100) if pc.get(k, 0) else np.nan for k, j in zip(s.kategori, s.jumlah)]
    return s, neg


STOP = set("""yang dan di ke dari untuk dengan ini itu ada saya aku kami kita nya sudah tidak juga bisa jadi karena kalau tapi atau
pada dalam akan lagi aja saja sih dong deh kok ya yg apa ini itu udah belum masih sangat banget lebih sama mau semua
sekali harus buat jd tp krn utk dgn gak ga nggak kalo bgt alfagift aplikasi apk app tolong terus kenapa gimana gitu
min kak mohon kasih pas jadi bikin malah cuma hanya trus lg kalau sdh sy dr pa tdk""".split())


@st.cache_data(show_spinner=False)
def top_words(texts, n=20):
    from collections import Counter
    c = Counter(w for t in texts for w in clean_text(t).split() if len(w) > 2 and w not in STOP)
    return pd.DataFrame(c.most_common(n), columns=["kata", "frekuensi"])


@st.cache_data(show_spinner=False)
def top_phrases(texts, n=15):
    """Frasa dua kata yang paling sering muncul (tanpa kata umum)."""
    from collections import Counter
    c = Counter()
    for t in texts:
        w = [x for x in clean_text(t).split() if len(x) > 2 and x not in STOP]
        c.update(f"{a} {b}" for a, b in zip(w, w[1:]) if a != b)
    return pd.DataFrame(c.most_common(n), columns=["frasa", "frekuensi"])


def stacked_month(df, h=330):
    m = df.assign(bulan=monthly(df)).groupby(["bulan", "pred"]).size().reset_index(name="jumlah")
    fig = px.bar(m, x="bulan", y="jumlah", color="pred", color_discrete_map=COLORS, category_orders={"pred": LABELS})
    fig.update_layout(barmode="stack", xaxis_title=None, yaxis_title="Jumlah ulasan")
    chart(fig, h)


def examples(df, n=6, meta_cols=True):
    for _, r in df.head(n).iterrows():
        meta = f"{r['at']:%d %b %Y} • ★{int(r['score'])} • {r['pred']}" if meta_cols else ""
        quote(r["content"], meta)


# ================================================================== HALAMAN
def pg_overview():
    df, prev = FILTERED, PREVIOUS
    hero("Suara Pelanggan Alfagift", "Ringkasan pengalaman pengguna dari ulasan Google Play, dianalisis otomatis dengan model XLM-R. "
         "Gunakan filter di sidebar untuk melihat periode tertentu.", "CUSTOMER VOICE • CONSUMER MARKETING")
    if need_data(df):
        return
    has_prev = len(prev) > 0
    k = st.columns(5)
    metric_card(k[0], "Total Ulasan", f"{len(df):,}", f"{df['at'].min():%d %b %Y} – {df['at'].max():%d %b %Y}", accent=BLUE,
                delta=(len(df) / len(prev) - 1) * 100 if has_prev else None)
    metric_card(k[1], "Rata-rata Rating", f"{df['score'].mean():.2f} ★", "skala 1–5", accent=YELLOW,
                delta=(df['score'].mean() - prev['score'].mean()) if has_prev else None)
    metric_card(k[2], "Net Sentiment Score", f"{nss(df):+.1f}", "% positif − % negatif", accent=RED,
                delta=(nss(df) - nss(prev)) if has_prev else None)
    metric_card(k[3], "Ulasan Positif", f"{share(df, 'Positif'):.1f}%", f"{(df.pred == 'Positif').sum():,} ulasan", accent=COLORS["Positif"],
                delta=(share(df, 'Positif') - share(prev, 'Positif')) if has_prev else None)
    metric_card(k[4], "Ulasan Negatif", f"{share(df, 'Negatif'):.1f}%", f"{(df.pred == 'Negatif').sum():,} ulasan", accent=COLORS["Negatif"],
                delta=(share(df, 'Negatif') - share(prev, 'Negatif')) if has_prev else None, delta_good_up=False)
    if has_prev:
        st.caption("▲▼ = perubahan dibanding periode sebelumnya dengan panjang yang sama (poin persen untuk proporsi, % untuk total ulasan).")

    st.write("")
    a, b = st.columns([1, 1.6])
    with a:
        section_label("DISTRIBUSI SENTIMEN")
        c = sent_counts(df)
        fig = px.pie(c, names="sentimen", values="jumlah", hole=.62, color="sentimen", color_discrete_map=COLORS)
        fig.update_traces(textinfo="percent", sort=False)
        fig.add_annotation(text=f"<b>{len(df):,}</b><br>ulasan", showarrow=False, font=dict(size=15, color=INK))
        chart(fig, 330)
    with b:
        section_label("SENTIMEN PER BULAN")
        stacked_month(df)

    a, b, c3 = st.columns([1, 1, 1.15])
    with a:
        section_label("DISTRIBUSI RATING BINTANG")
        r = df["score"].value_counts().reindex([1, 2, 3, 4, 5]).fillna(0).reset_index()
        r.columns = ["rating", "jumlah"]
        r["rating"] = r["rating"].map(lambda x: f"★{x}")
        fig = px.bar(r, x="rating", y="jumlah", text="jumlah", color_discrete_sequence=[YELLOW])
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        chart(fig, 300, False)
    with b:
        section_label("TOP 5 KELUHAN")
        s, _ = issue_table(df, prev)
        if s.empty:
            st.info("Belum ada keluhan yang terpetakan.")
        else:
            t = s.head(5).sort_values("jumlah")
            fig = px.bar(t, x="jumlah", y="kategori", orientation="h", text=t["persentase"].map(lambda v: f"{v:.0f}%"),
                         color_discrete_sequence=[COLORS["Negatif"]])
            fig.update_layout(xaxis_title=None, yaxis_title=None)
            chart(fig, 300, False)
    with c3:
        section_label("KAPAN ULASAN NEGATIF MUNCUL (HARI × JAM)")
        n = df[df.pred == "Negatif"]
        hm = pd.crosstab(n["at"].dt.dayofweek, n["at"].dt.hour).reindex(index=range(7), columns=range(24), fill_value=0)
        fig = px.imshow(hm.values, x=[f"{h:02d}" for h in range(24)], y=HARI, color_continuous_scale=["#FFF5F4", COLORS["Negatif"]], aspect="auto",
                        labels=dict(x="Jam", y="", color="Jumlah"))
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 300, False)

    section_label("RINGKASAN OTOMATIS")
    pts = [f"Dari <b>{len(df):,}</b> ulasan, <b>{share(df, 'Positif'):.1f}%</b> bernada positif dan <b>{share(df, 'Negatif'):.1f}%</b> negatif "
           f"(Net Sentiment Score <b>{nss(df):+.1f}</b>)."]
    if has_prev:
        d = share(df, "Negatif") - share(prev, "Negatif")
        pts.append(f"Proporsi ulasan negatif <b>{'naik' if d > 0 else 'turun'} {abs(d):.1f} poin</b> dibanding periode sebelumnya.")
    if not s.empty:
        pts.append(f"Keluhan terbanyak: <b>{s.iloc[0].kategori}</b> ({s.iloc[0].persentase:.1f}% dari ulasan negatif)"
                   + (f", disusul <b>{s.iloc[1].kategori}</b>." if len(s) > 1 else "."))
    mm = df.assign(bulan=monthly(df)).groupby("bulan")["pred"].apply(lambda x: (x == "Negatif").mean() * 100)
    if len(mm) > 1:
        pts.append(f"Bulan dengan proporsi negatif tertinggi: <b>{mm.idxmax():%B %Y}</b> ({mm.max():.1f}%).")
    insight_card("Poin penting periode ini", "<br>".join("• " + p for p in pts), "yellow")


def pg_insight():
    df, prev = FILTERED, PREVIOUS
    page_header("Insight & Rekomendasi", "Area layanan yang paling perlu ditindaklanjuti, diurutkan dari volume keluhan terbanyak.", "1. RINGKASAN")
    if need_data(df):
        return
    s, neg = issue_table(df, prev)
    k = st.columns(4)
    metric_card(k[0], "Ulasan Negatif", f"{len(neg):,}", "menurut prediksi model", accent=COLORS["Negatif"])
    metric_card(k[1], "Prioritas Utama", s.iloc[0].kategori if not s.empty else "-", "volume tertinggi", accent=RED)
    naik = s.dropna(subset=["perubahan"]).sort_values("perubahan", ascending=False)
    metric_card(k[2], "Kenaikan Tercepat", naik.iloc[0].kategori if not naik.empty else "-",
                f"▲ {naik.iloc[0].perubahan:.0f}% vs periode sebelumnya" if not naik.empty else "butuh periode pembanding", accent=YELLOW)
    metric_card(k[3], "Model", "XLM-R", "xlm-roberta-base (fine-tuned)", accent=BLUE)
    if s.empty:
        return
    st.write("")
    a, b = st.columns([1.1, 1])
    with a:
        section_label("PETA PRIORITAS: VOLUME vs PERUBAHAN")
        m = s.copy()
        m["perubahan"] = m["perubahan"].fillna(0)
        fig = px.scatter(m, x="jumlah", y="perubahan", size="jumlah", text="kategori", size_max=48,
                         color_discrete_sequence=[COLORS["Negatif"]])
        fig.update_traces(textposition="top center", marker=dict(opacity=.7, line=dict(width=1, color="#fff")))
        fig.add_hline(y=0, line_dash="dot", line_color=MUTED)
        fig.update_layout(xaxis_title="Jumlah ulasan negatif", yaxis_title="Perubahan vs periode sebelumnya (%)")
        chart(fig, 380, False)
        st.caption("Kanan atas = volume besar dan sedang naik → paling mendesak. Perubahan 0 bila periode pembanding tidak tersedia.")
    with b:
        section_label("PROPORSI KELUHAN")
        fig = px.treemap(s, path=["kategori"], values="jumlah", color="jumlah", color_continuous_scale=["#FBD5D5", COLORS["Negatif"]])
        fig.update_traces(texttemplate="<b>%{label}</b><br>%{value:,}")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 380, False)
    section_label("REKOMENDASI PER KATEGORI")
    d = with_issue(df)
    for i, (_, r) in enumerate(s.head(5).iterrows(), 1):
        show_issue(r.kategori, int(r.jumlah), float(r.persentase), i, r.perubahan)
        with st.expander(f"Lihat contoh ulasan: {r.kategori}"):
            examples(d[(d.pred == "Negatif") & (d.kategori == r.kategori)].sort_values("at", ascending=False), 5)
    insight_card("Catatan", "Kategori keluhan berasal dari pencocokan kata kunci pada ulasan negatif, sehingga sebaiknya dicocokkan dengan data operasional perusahaan sebelum diambil tindakan.", "yellow")


def pg_sentimen():
    df = FILTERED
    page_header("Sentimen", "Sebaran sentimen hasil prediksi, hubungannya dengan rating, dan tingkat keyakinan model.", "2. ANALISIS SENTIMEN")
    if need_data(df):
        return
    a, b = st.columns(2)
    with a:
        section_label("JUMLAH ULASAN PER SENTIMEN")
        c = sent_counts(df)
        fig = px.bar(c, x="sentimen", y="jumlah", text="jumlah", color="sentimen", color_discrete_map=COLORS)
        fig.update_layout(xaxis_title=None, yaxis_title=None)
        chart(fig, 330, False)
    with b:
        section_label("SENTIMEN PADA SETIAP RATING BINTANG")
        ct = pd.crosstab(df["score"], df["pred"], normalize="index").reindex(columns=LABELS).fillna(0) * 100
        ct = ct.reset_index().melt(id_vars="score", var_name="pred", value_name="persen")
        ct["score"] = ct["score"].map(lambda x: f"★{x}")
        fig = px.bar(ct, x="persen", y="score", color="pred", orientation="h", color_discrete_map=COLORS,
                     text=ct["persen"].map(lambda v: f"{v:.0f}%" if v >= 6 else ""), category_orders={"pred": LABELS})
        fig.update_layout(barmode="stack", xaxis_title="Proporsi (%)", yaxis_title=None)
        chart(fig, 330)
    a, b = st.columns(2)
    with a:
        section_label("PREDIKSI MODEL vs LABEL DARI RATING")
        ct = pd.crosstab(df["sentiment_rating"], df["pred"]).reindex(index=LABELS, columns=LABELS).fillna(0).astype(int)
        fig = px.imshow(ct, text_auto=",", color_continuous_scale=["#FFF5F4", RED], labels=dict(x="Prediksi model", y="Label rating", color="Jumlah"))
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, 320, False)
    with b:
        section_label("TINGKAT KEYAKINAN (CONFIDENCE) MODEL")
        fig = px.histogram(df, x="confidence", color="pred", nbins=30, color_discrete_map=COLORS, category_orders={"pred": LABELS}, opacity=.8)
        fig.update_layout(barmode="overlay", xaxis_title="Confidence", yaxis_title="Jumlah ulasan")
        chart(fig, 320)
    st.caption("Ulasan dengan confidence rendah (misalnya < 0,6) layak dibaca manual karena model kurang yakin.")
    section_label("CONTOH ULASAN")
    c1, c2 = st.columns([1, 1])
    pick = c1.selectbox("Sentimen", LABELS, key="filter_sentimen")
    urut = c2.selectbox("Urutkan", ["Terbaru", "Paling yakin", "Paling ragu", "Paling banyak disukai"], key="urut_sentimen")
    view = df[df["pred"] == pick]
    key = {"Terbaru": ("at", False), "Paling yakin": ("confidence", False), "Paling ragu": ("confidence", True),
           "Paling banyak disukai": ("thumbsUpCount" if "thumbsUpCount" in df.columns else "at", False)}[urut]
    view = view.sort_values(key[0], ascending=key[1])
    st.caption(f"{len(view):,} ulasan berlabel {pick}")
    examples(view, 8)


def pg_tren():
    df = FILTERED
    page_header("Tren", "Perubahan volume, proporsi, dan skor sentimen dari waktu ke waktu.", "2. ANALISIS SENTIMEN")
    if need_data(df):
        return
    gran = st.radio("Satuan waktu", ["Bulanan", "Mingguan"], horizontal=True)
    per = "M" if gran == "Bulanan" else "W"
    g = df.assign(periode=df["at"].dt.to_period(per).dt.to_timestamp())
    w = g.groupby(["periode", "pred"]).size().reset_index(name="jumlah")
    section_label("VOLUME ULASAN PER SENTIMEN")
    fig = px.line(w, x="periode", y="jumlah", color="pred", markers=True, color_discrete_map=COLORS, category_orders={"pred": LABELS})
    fig.update_layout(xaxis_title=None, yaxis_title="Jumlah ulasan")
    chart(fig, 360)
    a, b = st.columns(2)
    with a:
        section_label("PROPORSI SENTIMEN (%)")
        sh = w.pivot(index="periode", columns="pred", values="jumlah").reindex(columns=LABELS).fillna(0)
        sh = (sh.div(sh.sum(axis=1), axis=0) * 100).reset_index().melt(id_vars="periode", var_name="pred", value_name="persen")
        fig = px.area(sh, x="periode", y="persen", color="pred", color_discrete_map=COLORS, category_orders={"pred": LABELS})
        fig.update_layout(xaxis_title=None, yaxis_title="Proporsi (%)")
        chart(fig, 320)
    with b:
        section_label("NET SENTIMENT SCORE & RATING RATA-RATA")
        t = g.groupby("periode").agg(nss=("pred", lambda x: ((x == "Positif").mean() - (x == "Negatif").mean()) * 100),
                                     rating=("score", "mean")).reset_index()
        fig = go.Figure()
        fig.add_bar(x=t.periode, y=t.nss, name="Net Sentiment Score",
                    marker_color=[COLORS["Positif"] if v >= 0 else COLORS["Negatif"] for v in t.nss])
        fig.add_scatter(x=t.periode, y=t.rating, name="Rating rata-rata", yaxis="y2", mode="lines+markers", line=dict(color=BLUE, width=2))
        fig.update_layout(yaxis=dict(title="NSS"), yaxis2=dict(title="Rating", overlaying="y", side="right", range=[1, 5], showgrid=False))
        chart(fig, 320)


def bar_words(t, col, color, h=420):
    if t.empty:
        st.caption("Tidak ada data.")
        return
    fig = px.bar(t.sort_values("frekuensi"), x="frekuensi", y=col, orientation="h", color_discrete_sequence=[color])
    fig.update_layout(xaxis_title=None, yaxis_title=None)
    chart(fig, h, False)


def pg_kata():
    df = FILTERED
    page_header("Kata Kunci", "Kata dan frasa yang paling sering muncul pada setiap sentimen.", "2. ANALISIS SENTIMEN")
    if need_data(df):
        return
    mode = st.radio("Tampilkan", ["Kata tunggal", "Frasa dua kata"], horizontal=True)
    cols = st.columns(3)
    for col, lab in zip(cols, LABELS):
        with col:
            section_label(lab.upper())
            texts = tuple(df.loc[df["pred"] == lab, "content"].astype(str))
            if mode == "Kata tunggal":
                bar_words(top_words(texts, 15), "kata", COLORS[lab])
            else:
                bar_words(top_phrases(texts, 15), "frasa", COLORS[lab])
    section_label("CARI KATA")
    kw = st.text_input("Ketik kata untuk melihat sentimen ulasan yang memuatnya", placeholder="contoh: voucher, kurir, poin")
    if kw:
        v = df[df["content"].astype(str).str.contains(kw, case=False, na=False, regex=False)]
        if v.empty:
            st.info("Kata tidak ditemukan pada periode ini.")
        else:
            a, b = st.columns([1, 1.6])
            with a:
                fig = px.pie(sent_counts(v), names="sentimen", values="jumlah", hole=.6, color="sentimen", color_discrete_map=COLORS)
                fig.add_annotation(text=f"<b>{len(v):,}</b><br>ulasan", showarrow=False)
                chart(fig, 280)
            with b:
                examples(v.sort_values("at", ascending=False), 4)


def pg_masalah():
    df, prev = FILTERED, PREVIOUS
    page_header("Masalah Pengguna", "Kategori keluhan pada ulasan yang diprediksi negatif dan perkembangannya.", "3. ANALISIS KELUHAN")
    if need_data(df):
        return
    s, neg = issue_table(df, prev)
    if s.empty:
        st.info("Belum ada ulasan negatif yang dapat dipetakan pada periode ini.")
        return
    a, b = st.columns([1, 1])
    with a:
        section_label("JUMLAH KELUHAN PER KATEGORI")
        t = s.sort_values("jumlah")
        fig = px.bar(t, x="jumlah", y="kategori", orientation="h", text=t["persentase"].map(lambda v: f"{v:.1f}%"),
                     color_discrete_sequence=[COLORS["Negatif"]])
        fig.update_layout(xaxis_title="Jumlah ulasan negatif", yaxis_title=None)
        chart(fig, 380, False)
    with b:
        section_label("KELUHAN PER BULAN")
        d = with_issue(df)
        n = d[(d.pred == "Negatif") & (d.kategori != "Lainnya")]
        hm = pd.crosstab(n["kategori"], monthly(n)).reindex(s["kategori"])
        hm.columns = [f"{c:%b %y}" for c in hm.columns]
        fig = px.imshow(hm, color_continuous_scale=["#FFF5F4", COLORS["Negatif"]], aspect="auto", labels=dict(x="", y="", color="Jumlah"))
        chart(fig, 380, False)
    section_label("TREN KATEGORI TERPILIH")
    pilih = st.multiselect("Bandingkan kategori", s["kategori"].tolist(), default=s["kategori"].head(3).tolist())
    if pilih:
        tr = n[n.kategori.isin(pilih)].assign(bulan=lambda x: monthly(x)).groupby(["bulan", "kategori"]).size().reset_index(name="jumlah")
        fig = px.line(tr, x="bulan", y="jumlah", color="kategori", markers=True,
                      color_discrete_sequence=[RED, BLUE, YELLOW, "#7E0B10", "#5B8DD6", "#B08900", "#8C564B", "#555555"])
        fig.update_layout(xaxis_title=None, yaxis_title="Ulasan negatif")
        chart(fig, 320)
    section_label("DETAIL KATEGORI")
    pick = st.selectbox("Pilih kategori", s["kategori"].tolist(), key="kategori")
    r = s[s.kategori == pick].iloc[0]
    show_issue(pick, int(r.jumlah), float(r.persentase), int(s.index[s.kategori == pick][0]) + 1, r.perubahan)
    examples(d[(d["pred"] == "Negatif") & (d["kategori"] == pick)].sort_values("at", ascending=False), 8)


def pg_versi():
    df = FILTERED
    page_header("Versi Aplikasi", "Volume ulasan, proporsi negatif, dan rating per versi aplikasi.", "3. ANALISIS KELUHAN")
    if need_data(df):
        return
    if "appVersion" not in df.columns:
        st.info("Informasi versi aplikasi tidak tersedia.")
        return
    n = st.slider("Jumlah versi yang ditampilkan (paling banyak diulas)", 5, 30, 15)
    g = df[df.appVersion != "Tidak diketahui"].groupby("appVersion").agg(
        jumlah=("pred", "size"), negatif=("pred", lambda x: (x == "Negatif").mean() * 100), rating=("score", "mean"),
        rilis=("at", "min")).reset_index()
    g = g.sort_values("jumlah", ascending=False).head(n).sort_values("rilis")
    if g.empty:
        st.info("Tidak ada versi aplikasi pada periode ini.")
        return
    k = st.columns(3)
    w = g.sort_values("negatif", ascending=False).iloc[0]
    bst = g.sort_values("negatif").iloc[0]
    metric_card(k[0], "Versi Diulas Terbanyak", g.sort_values("jumlah").iloc[-1].appVersion, f"{int(g.jumlah.max()):,} ulasan", accent=BLUE)
    metric_card(k[1], "% Negatif Tertinggi", w.appVersion, f"{w.negatif:.1f}% negatif", accent=COLORS["Negatif"])
    metric_card(k[2], "% Negatif Terendah", bst.appVersion, f"{bst.negatif:.1f}% negatif", accent=COLORS["Positif"])
    st.write("")
    section_label("JUMLAH ULASAN DAN % NEGATIF PER VERSI (URUT WAKTU RILIS)")
    fig = go.Figure()
    fig.add_bar(x=g.appVersion, y=g.jumlah, name="Jumlah ulasan", marker_color="#C9D8EE")
    fig.add_scatter(x=g.appVersion, y=g.negatif, name="% negatif", yaxis="y2", mode="lines+markers", line=dict(color=COLORS["Negatif"], width=2))
    fig.update_layout(yaxis=dict(title="Jumlah ulasan"), yaxis2=dict(title="% negatif", overlaying="y", side="right", showgrid=False),
                      xaxis=dict(type="category", title="Versi aplikasi"))
    chart(fig, 420)
    section_label("KOMPOSISI SENTIMEN PER VERSI")
    v = df[df.appVersion.isin(g.appVersion)]
    ct = (pd.crosstab(v.appVersion, v.pred, normalize="index").reindex(index=g.appVersion, columns=LABELS).fillna(0) * 100).reset_index()
    ct = ct.melt(id_vars="appVersion", var_name="pred", value_name="persen")
    fig = px.bar(ct, x="appVersion", y="persen", color="pred", color_discrete_map=COLORS, category_orders={"pred": LABELS})
    fig.update_layout(barmode="stack", xaxis=dict(type="category", title=None), yaxis_title="Proporsi (%)")
    chart(fig, 340)


def pg_promo():
    df = FILTERED
    page_header("Promo & Membership", "Bagaimana pengguna membicarakan promo, voucher, cashback, ongkir, poin, dan membership.", "4. CONSUMER MARKETING")
    if need_data(df):
        return
    p = with_promo(df)
    if p.empty:
        st.info("Tidak ada ulasan tentang promo atau membership pada periode ini.")
        return
    k = st.columns(4)
    metric_card(k[0], "Ulasan Promo & Membership", f"{len(p):,}", f"{len(p) / len(df) * 100:.1f}% dari semua ulasan", accent=BLUE)
    metric_card(k[1], "Positif", f"{share(p, 'Positif'):.1f}%", f"{(p.pred == 'Positif').sum():,} ulasan", accent=COLORS["Positif"])
    metric_card(k[2], "Negatif", f"{share(p, 'Negatif'):.1f}%", f"{(p.pred == 'Negatif').sum():,} ulasan", accent=COLORS["Negatif"])
    metric_card(k[3], "Net Sentiment Score", f"{nss(p):+.1f}", f"semua ulasan: {nss(df):+.1f}", accent=YELLOW)
    st.write("")
    a, b = st.columns([1.3, 1])
    with a:
        section_label("SENTIMEN PER TOPIK")
        ct = pd.crosstab(p.topik_promo, p.pred).reindex(columns=LABELS).fillna(0)
        ct = ct.loc[ct.sum(axis=1).sort_values().index].reset_index().melt(id_vars="topik_promo", var_name="pred", value_name="jumlah")
        fig = px.bar(ct, x="jumlah", y="topik_promo", color="pred", orientation="h", color_discrete_map=COLORS, category_orders={"pred": LABELS})
        fig.update_layout(barmode="stack", xaxis_title="Jumlah ulasan", yaxis_title=None)
        chart(fig, 360)
    with b:
        section_label("NET SENTIMENT SCORE PER TOPIK")
        t = p.groupby("topik_promo")["pred"].apply(lambda x: ((x == "Positif").mean() - (x == "Negatif").mean()) * 100).sort_values().reset_index(name="nss")
        fig = px.bar(t, x="nss", y="topik_promo", orientation="h", text=t.nss.map(lambda v: f"{v:+.0f}"))
        fig.update_traces(marker_color=[COLORS["Positif"] if v >= 0 else COLORS["Negatif"] for v in t.nss])
        fig.update_layout(xaxis_title="NSS", yaxis_title=None)
        chart(fig, 360, False)
    section_label("TREN BULANAN ULASAN PROMO & MEMBERSHIP")
    stacked_month(p, 320)
    a, b = st.columns(2)
    with a:
        section_label("YANG DISUKAI (KATA TERSERING, POSITIF)")
        bar_words(top_phrases(tuple(p.loc[p.pred == "Positif", "content"].astype(str)), 12), "frasa", COLORS["Positif"], 380)
    with b:
        section_label("YANG DIKELUHKAN (KATA TERSERING, NEGATIF)")
        bar_words(top_phrases(tuple(p.loc[p.pred == "Negatif", "content"].astype(str)), 12), "frasa", COLORS["Negatif"], 380)
    section_label("CONTOH ULASAN PER TOPIK")
    c1, c2 = st.columns(2)
    topik = c1.selectbox("Topik", sorted(p.topik_promo.unique()), key="topik_promo")
    sen = c2.selectbox("Sentimen", ["Semua"] + LABELS, key="sen_promo")
    v = p[p.topik_promo == topik]
    if sen != "Semua":
        v = v[v.pred == sen]
    examples(v.sort_values("at", ascending=False), 6)
    insight_card("Cara memakai halaman ini", "Topik dengan NSS negatif menandakan program yang lebih banyak dikeluhkan daripada dipuji. "
                 "Bandingkan tren bulanan dengan kalender kampanye untuk melihat dampak setiap program.", "blue")


def pg_reviews():
    df = FILTERED
    page_header("Reviews", "Cari, saring, dan unduh ulasan pengguna.", "5. DATA ULASAN")
    if need_data(df):
        return
    c1, c2, c3 = st.columns([2, 1, 1])
    kw = c1.text_input("Cari ulasan", placeholder="contoh: pembayaran, kurir, promo")
    sf = c2.selectbox("Sentimen", ["Semua"] + LABELS)
    kat = c3.selectbox("Kategori keluhan", ["Semua"] + list(ISSUES))
    v = df
    if kw:
        v = v[v["content"].astype(str).str.contains(kw, case=False, na=False, regex=False)]
    if sf != "Semua":
        v = v[v["pred"] == sf]
    if kat != "Semua":
        d = with_issue(v)
        v = d[d["kategori"] == kat]
    k = st.columns(4)
    metric_card(k[0], "Ditemukan", f"{len(v):,}", "ulasan", accent=BLUE)
    for col, lab in zip(k[1:], LABELS):
        metric_card(col, lab, f"{(v.pred == lab).sum():,}", f"{share(v, lab):.1f}%" if len(v) else "-", accent=COLORS[lab])
    st.write("")
    cols = [c for c in ["at", "content", "score", "pred", "confidence", "appVersion", "thumbsUpCount"] if c in v.columns]
    st.dataframe(v[cols].sort_values("at", ascending=False).head(1000), hide_index=True, use_container_width=True, height=460,
                 column_config={"at": st.column_config.DatetimeColumn("Tanggal", format="DD MMM YYYY"), "content": st.column_config.TextColumn("Ulasan", width="large"),
                                "score": "Rating", "pred": "Sentimen", "confidence": st.column_config.ProgressColumn("Confidence", min_value=0, max_value=1, format="%.2f"),
                                "appVersion": "Versi", "thumbsUpCount": "Disukai"})
    st.caption("Ditampilkan maksimal 1.000 ulasan terbaru; unduhan berisi semua hasil filter.")
    d1, d2 = st.columns(2)
    d1.download_button("Unduh hasil filter (CSV)", v[cols].to_csv(index=False).encode("utf-8-sig"), "ulasan_alfagift_filter.csv", "text/csv")
    d2.download_button("Unduh hasil filter (Excel)", to_excel(v[cols]), "ulasan_alfagift_filter.xlsx",
                       "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def pg_prediksi():
    page_header("Prediksi Tunggal", "Masukkan satu ulasan untuk melihat prediksi sentimen dan tingkat keyakinan model.", "6. PREDIKSI & MODEL")
    contoh = {"(tulis sendiri)": "", "Contoh positif": "belanja di alfagift gampang banget, promonya banyak dan kurirnya ramah",
              "Contoh negatif": "aplikasi sering error saat checkout, voucher tidak bisa dipakai",
              "Contoh netral": "semoga ke depannya pilihan produknya ditambah lagi"}
    pilih = st.selectbox("Gunakan contoh", list(contoh))
    txt = st.text_area("Teks ulasan", value=contoh[pilih], height=130, placeholder="contoh: aplikasi sering error saat checkout")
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
        a, b = st.columns([1, 1.4])
        with a:
            metric_card(st, "Sentimen", r["label"], "hasil prediksi XLM-R", accent=COLORS[r["label"]])
            st.write("")
            fig = go.Figure(go.Indicator(mode="gauge+number", value=r["confidence"] * 100, number={"suffix": "%"},
                                         title={"text": "Confidence"},
                                         gauge={"axis": {"range": [0, 100]}, "bar": {"color": COLORS[r["label"]]},
                                                "steps": [{"range": [0, 60], "color": "#F6EFED"}, {"range": [60, 100], "color": "#FFF9E8"}]}))
            chart(fig, 230, False)
        with b:
            section_label("PROBABILITAS TIAP KELAS")
            p = pd.DataFrame({"sentimen": LABELS, "probabilitas": [r.get(f"prob_{l}", 0) for l in LABELS]})
            fig = px.bar(p, x="probabilitas", y="sentimen", orientation="h", color="sentimen", color_discrete_map=COLORS,
                         text=p.probabilitas.map(lambda v: f"{v:.2f}"))
            fig.update_layout(xaxis_range=[0, 1], xaxis_title=None, yaxis_title=None)
            chart(fig, 230, False)
            kat = issue_for(txt) if r["label"] == "Negatif" else ""
            if kat and kat != "Lainnya":
                info_card(f"Kategori keluhan: {kat}", ISSUES[kat]["recommendation"], "yellow")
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
    page_header("Unggah Massal", "Prediksi sentimen banyak ulasan sekaligus dari berkas CSV atau Excel.", "6. PREDIKSI & MODEL")
    info_card("Langkah", f"1. Siapkan berkas .csv atau .xlsx, satu baris satu ulasan (maksimal {MAX_ROWS_UPLOAD:,} baris).<br>"
              "2. Unggah berkas, lalu pastikan kolom teks ulasan sudah benar.<br>3. Klik <b>Prediksi seluruh baris</b>, lalu unduh hasilnya.", "blue")
    up = st.file_uploader("Pilih berkas", type=["csv", "xlsx"])
    if up is None:
        st.session_state.pop("hasil_unggah", None)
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
        out["kategori_keluhan"] = [issue_for(t) if l == "Negatif" else "" for t, l in zip(texts, out["sentimen_prediksi"])]
        out.loc[texts.str.strip() == "", ["sentimen_prediksi", "confidence", "kategori_keluhan"]] = ["(teks kosong)", np.nan, ""]
        st.session_state["hasil_unggah"] = out
        st.session_state["kolom_unggah"] = col
    out = st.session_state.get("hasil_unggah")
    if out is not None:
        st.success(f"{len(out):,} baris selesai diprediksi.")
        c = out["sentimen_prediksi"].value_counts().reindex(LABELS).fillna(0).astype(int)
        k = st.columns(3)
        for kk, lab in zip(k, LABELS):
            metric_card(kk, lab, f"{c[lab]:,}", f"{c[lab] / max(c.sum(), 1) * 100:.1f}%", accent=COLORS[lab])
        st.write("")
        a, b = st.columns(2)
        with a:
            section_label("DISTRIBUSI SENTIMEN HASIL UNGGAHAN")
            fig = px.pie(c.rename_axis("sentimen").reset_index(name="jumlah"), names="sentimen", values="jumlah", hole=.6,
                         color="sentimen", color_discrete_map=COLORS)
            chart(fig, 300)
        with b:
            section_label("KATEGORI KELUHAN (ULASAN NEGATIF)")
            kc = out.loc[out.kategori_keluhan.isin(list(ISSUES)), "kategori_keluhan"].value_counts().sort_values().reset_index()
            kc.columns = ["kategori", "jumlah"]
            if kc.empty:
                st.caption("Tidak ada keluhan yang terpetakan.")
            else:
                fig = px.bar(kc, x="jumlah", y="kategori", orientation="h", color_discrete_sequence=[COLORS["Negatif"]])
                fig.update_layout(xaxis_title=None, yaxis_title=None)
                chart(fig, 300, False)
        st.dataframe(out[[st.session_state["kolom_unggah"], "sentimen_prediksi", "confidence", "kategori_keluhan"]], hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8-sig"), "hasil_prediksi_sentimen.csv", "text/csv")
        d2.download_button("Unduh hasil (Excel)", to_excel(out), "hasil_prediksi_sentimen.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


def pg_performa():
    page_header("Performa Model", "Hasil evaluasi tiga model pada 10.520 data uji (Bab IV skripsi).", "6. PREDIKSI & MODEL")
    rs = load_csv("ringkasan_tiga_seed.csv")
    if not rs.empty:
        k = st.columns(len(rs))
        for col, (_, r) in zip(k, rs.iterrows()):
            metric_card(col, f"{r['model']} • Macro F1", f"{r.f1_mean * 100:.2f}%", f"± {r.f1_sd * 100:.2f} • akurasi {r.acc_mean * 100:.2f}%",
                        accent=RED if "XLM" in str(r["model"]) else BLUE)
        st.write("")
        a, b = st.columns([1.2, 1])
        with a:
            section_label("PERBANDINGAN TIGA MODEL (RATA-RATA TIGA SEED)")
            m = rs.melt(id_vars="model", value_vars=["acc_mean", "f1_mean", "netral_mean"], var_name="metrik", value_name="nilai")
            sd = rs.melt(id_vars="model", value_vars=["acc_sd", "f1_sd", "netral_sd"], var_name="metrik", value_name="sd")["sd"]
            m["sd"] = sd.values * 100
            m["nilai"] = m["nilai"] * 100
            m["metrik"] = m["metrik"].map({"acc_mean": "Accuracy", "f1_mean": "Macro F1", "netral_mean": "F1 Netral"})
            fig = px.bar(m, x="metrik", y="nilai", color="model", barmode="group", error_y="sd", text=m["nilai"].map(lambda v: f"{v:.1f}"),
                         color_discrete_sequence=[BLUE, YELLOW, RED])
            fig.update_layout(xaxis_title=None, yaxis_title="%")
            chart(fig, 360)
        with b:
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
            per = pd.DataFrame({"Kelas": LABELS * 3, "Metrik": ["Precision"] * 3 + ["Recall"] * 3 + ["F1-score"] * 3,
                                "Nilai": [r[f"{m}_{l}"] for m in ["precision", "recall", "f1"] for l in LABELS]})
            fig = px.bar(per, x="Metrik", y="Nilai", color="Kelas", barmode="group", color_discrete_map=COLORS, text=per["Nilai"].map(lambda v: f"{v:.2f}"))
            fig.update_layout(xaxis_title=None, yaxis_title=None, yaxis_range=[0, 1.05])
            chart(fig, 330)
    with b:
        p = DATA / "model" / "cm_xlmr.json"
        if p.exists():
            section_label("CONFUSION MATRIX XLM-R, DATA UJI")
            cm = json.loads(p.read_text())
            fig = px.imshow(np.array(cm["cm_xlmr"]), x=LABELS, y=LABELS, text_auto=",", color_continuous_scale=["#FFF5F4", RED],
                            labels=dict(x="Prediksi", y="Label rating", color="Jumlah"))
            fig.update_layout(coloraxis_showscale=False)
            chart(fig, 330, False)
    mc = load_csv("mcnemar_holm.csv")
    if not mc.empty:
        section_label("UJI McNEMAR DENGAN KOREKSI HOLM")
        st.dataframe(mc.rename(columns={"pasangan": "Pasangan", "chi2": "χ²", "p_value": "p-value", "p_holm": "p-value Holm", "keputusan": "Keputusan"}).round(4),
                     hide_index=True, use_container_width=True)
    info_card("Tentang model", "Dashboard memakai XLM-R (xlm-roberta-base) yang di-fine-tune dengan learning rate 2 × 10⁻⁵, panjang maksimum 128 token, "
              "dan bobot kelas. XLM-R dipilih karena Macro F1 rata-ratanya tertinggi; perbedaannya dengan SVM tidak signifikan menurut uji McNemar.", "yellow")


def pg_tentang():
    page_header("Tentang Alfagift", "Konteks layanan Alfagift dan istilah yang dipakai di dashboard.", "7. INFORMASI")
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
    section_label("ISTILAH")
    info_card("Net Sentiment Score (NSS)", "Persentase ulasan positif dikurangi persentase ulasan negatif. Nilai di atas 0 berarti ulasan positif lebih banyak.", "blue")
    info_card("Confidence", "Probabilitas kelas yang dipilih model. Semakin mendekati 1, model semakin yakin dengan prediksinya.", "blue")
    info_card("Kategori keluhan & topik promo", "Ditentukan dari kata kunci pada isi ulasan, sehingga bersifat indikatif dan perlu dicocokkan dengan data operasional.", "blue")
    st.caption("Data: 10.520 ulasan data uji (Google Play Store aplikasi Alfagift, 2024–2026) beserta prediksi model XLM-R yang dilaporkan pada Bab IV skripsi.")


# ================================================================== navigasi
sidebar_brand()
FILTERED, PREVIOUS = sidebar_filter()

nav = st.navigation({
    "1. Ringkasan": [st.Page(pg_overview, title="Overview", icon="🏠", url_path="overview", default=True),
                     st.Page(pg_insight, title="Insight & Rekomendasi", icon="💡", url_path="insight")],
    "2. Analisis Sentimen": [st.Page(pg_sentimen, title="Sentimen", icon="😊", url_path="sentimen"),
                             st.Page(pg_tren, title="Tren", icon="📈", url_path="tren"),
                             st.Page(pg_kata, title="Kata Kunci", icon="🔤", url_path="kata-kunci")],
    "3. Analisis Keluhan": [st.Page(pg_masalah, title="Masalah Pengguna", icon="⚠️", url_path="masalah"),
                            st.Page(pg_versi, title="Versi Aplikasi", icon="📱", url_path="versi")],
    "4. Consumer Marketing": [st.Page(pg_promo, title="Promo & Membership", icon="🎁", url_path="promo")],
    "5. Data Ulasan": [st.Page(pg_reviews, title="Reviews", icon="🗂️", url_path="reviews")],
    "6. Prediksi & Model": [st.Page(pg_prediksi, title="Prediksi Tunggal", icon="🔎", url_path="prediksi"),
                            st.Page(pg_unggah, title="Unggah Massal (CSV/Excel)", icon="📤", url_path="unggah"),
                            st.Page(pg_performa, title="Performa Model", icon="📊", url_path="performa")],
    "7. Informasi": [st.Page(pg_tentang, title="Tentang Alfagift", icon="ℹ️", url_path="tentang")],
})
nav.run()
st.markdown("<div class='footer'>Alfagift Customer Voice Analytics • Prototipe penelitian skripsi • 2024–2026</div>", unsafe_allow_html=True)
