"""Komponen tampilan dashboard Alfagift Customer Voice (kartu, banner, label)."""
import base64
import html
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"

# warna identitas (antarmuka); warna kelas sentimen ada di app.py
RED = "#D7141A"
RED_DARK = "#A50F14"
BLUE = "#0B4EA2"
YELLOW = "#FFC20E"
INK = "#2F2A2A"
MUTED = "#7C716E"
LINE = "#F0E3E0"
BG = "#FFF9F7"


def logo_path():
    """Logo Alfagift resmi diletakkan pengguna di folder assets/ (logo_alfagift.png/.jpg/.svg)."""
    for name in ["logo_alfagift.png", "logo_alfagift.svg", "logo_alfagift.jpg", "logo_alfagift.jpeg", "logo.png"]:
        p = ASSETS / name
        if p.exists():
            return p
    return None


def _logo_img(height=46):
    p = logo_path()
    if p is None:
        return (f"<span style='font-size:{height * 0.62:.0f}px;font-weight:900;letter-spacing:-.03em;color:{RED};'>alfa"
                f"<span style='color:{BLUE};'>gift</span></span>")
    mime = "image/svg+xml" if p.suffix == ".svg" else f"image/{'jpeg' if p.suffix in ('.jpg', '.jpeg') else 'png'}"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return f"<img src='data:{mime};base64,{b64}' style='height:{height}px;'>"


def sidebar_brand():
    p = logo_path()
    if p is not None:
        try:
            st.logo(str(p), size="large")
        except Exception:
            pass
    st.sidebar.markdown(f"""
    <div style="padding:2px 0 6px;">
      {_logo_img(40)}
      <div style="color:{MUTED};font-size:.78rem;margin-top:4px;">Customer Voice Analytics</div>
    </div>
    <div style="height:3px;border-radius:3px;background:linear-gradient(90deg,{RED} 0%,{RED} 55%,{YELLOW} 55%,{YELLOW} 78%,{BLUE} 78%);margin:6px 0 12px;"></div>
    """, unsafe_allow_html=True)


def hero(title, subtitle, badge=""):
    """Banner utama dengan logo, dipakai di halaman Overview."""
    st.markdown(f"""
    <div style="background:linear-gradient(120deg,{RED} 0%,{RED_DARK} 62%,#7E0B10 100%);border-radius:24px;padding:24px 28px;
                margin-bottom:18px;color:#fff;position:relative;overflow:hidden;">
      <div style="position:absolute;right:-60px;top:-60px;width:230px;height:230px;border-radius:50%;background:rgba(255,194,14,.20);"></div>
      <div style="position:absolute;right:90px;bottom:-90px;width:200px;height:200px;border-radius:50%;background:rgba(255,255,255,.08);"></div>
      <div style="display:flex;align-items:center;gap:16px;position:relative;">
        <div style="background:#fff;border-radius:16px;padding:8px 14px;line-height:1;">{_logo_img(42)}</div>
        <div style="display:inline-block;background:{YELLOW};color:#5A4300;border-radius:999px;padding:5px 11px;font-size:.7rem;font-weight:800;letter-spacing:.08em;">{badge}</div>
      </div>
      <div style="margin-top:14px;font-size:2rem;font-weight:850;line-height:1.1;position:relative;">{title}</div>
      <div style="margin-top:6px;color:#FFE3E1;font-size:.93rem;max-width:820px;position:relative;">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def page_header(title, subtitle, badge=""):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#FFFFFF 0%,#FFF3F1 70%,#FFF9DF 100%);border:1px solid {LINE};border-left:6px solid {RED};
                border-radius:20px;padding:18px 24px;margin-bottom:18px;">
        <div style="display:inline-block;background:#FCE8E6;color:{RED_DARK};border-radius:999px;padding:5px 10px;font-size:.69rem;font-weight:800;letter-spacing:.08em;">{badge}</div>
        <div style="margin-top:7px;font-size:1.75rem;font-weight:850;color:{INK};line-height:1.08;">{title}</div>
        <div style="margin-top:6px;color:{MUTED};font-size:.89rem;">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)


def section_label(text):
    st.markdown(f"<div style='color:{RED_DARK};font-size:.72rem;font-weight:850;letter-spacing:.11em;margin:6px 0 8px;'>{text}</div>",
                unsafe_allow_html=True)


def metric_card(column, label, value, note="", accent=None, delta=None, delta_good_up=True):
    """Kartu angka. delta (float, poin persen atau persen) ditampilkan sebagai panah naik/turun."""
    accent = accent or RED
    dhtml = ""
    if delta is not None and delta == delta:
        up = delta >= 0
        good = up if delta_good_up else not up
        col = "#2CA02C" if good else "#D62728"
        dhtml = f"<span style='color:{col};font-weight:800;font-size:.74rem;margin-left:6px;'>{'▲' if up else '▼'} {abs(delta):.1f}</span>"
    column.markdown(f"""
    <div style="background:#FFF;border:1px solid {LINE};border-top:4px solid {accent};border-radius:16px;padding:14px 17px;min-height:112px;">
        <div style="color:#8A7E7B;font-size:.78rem;font-weight:600;">{label}</div>
        <div style="color:{INK};font-size:1.6rem;font-weight:850;margin-top:6px;line-height:1.1;">{value}{dhtml}</div>
        <div style="color:#9A8E8B;font-size:.72rem;margin-top:5px;">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def info_card(title, body, tone="plain"):
    palettes = {"pink": ("#FFF3F1", "#F1D8D4"), "yellow": ("#FFF9E8", "#F0E2B4"), "blue": ("#EEF4FC", "#CFDDF2"), "plain": ("#FFFFFF", LINE)}
    bg, border = palettes.get(tone, palettes["plain"])
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:15px;padding:13px 15px;margin-bottom:10px;">
        <div style="font-size:.9rem;font-weight:800;color:{INK};">{title}</div>
        <div style="margin-top:5px;color:#766B69;font-size:.81rem;line-height:1.52;">{body}</div>
    </div>
    """, unsafe_allow_html=True)


def insight_card(title, body, tone="plain"):
    palettes = {"pink": ("#FFF3F1", "#F1D8D4", RED_DARK), "yellow": ("#FFF9E8", "#F0E2B4", "#7E631B"),
                "blue": ("#EEF4FC", "#CFDDF2", BLUE), "plain": ("#FFFFFF", LINE, INK)}
    bg, border, color = palettes.get(tone, palettes["plain"])
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:16px;padding:15px 18px;margin-bottom:12px;">
        <div style="color:{color};font-size:.9rem;font-weight:850;">{title}</div>
        <div style="margin-top:6px;color:#655B58;font-size:.82rem;line-height:1.55;">{body}</div>
    </div>
    """, unsafe_allow_html=True)


def quote(text, meta=""):
    st.markdown(f"""<div style="background:#fff;border:1px solid {LINE};border-left:4px solid {YELLOW};border-radius:12px;
    padding:10px 13px;margin-bottom:8px;color:#5E5452;font-size:.82rem;line-height:1.5;">“{html.escape(str(text))}”
    <div style="color:#A0948F;font-size:.7rem;margin-top:4px;">{html.escape(str(meta))}</div></div>""", unsafe_allow_html=True)
