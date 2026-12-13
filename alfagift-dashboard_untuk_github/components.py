import streamlit as st

def page_header(title, subtitle, badge=""):
    st.markdown(f"""
    <div style="background:linear-gradient(135deg,#FFFFFF 0%,#FFF3F1 70%,#FFF9DF 100%);border:1px solid #F0E3E0;border-radius:22px;padding:20px 24px;margin-bottom:18px;">
        <div style="display:inline-block;background:#FCE8E6;color:#A84B50;border-radius:999px;padding:5px 10px;font-size:.69rem;font-weight:800;letter-spacing:.08em;">{badge}</div>
        <div style="margin-top:7px;font-size:1.82rem;font-weight:850;color:#403635;line-height:1.08;">{title}</div>
        <div style="margin-top:6px;color:#7C716E;font-size:.89rem;">{subtitle}</div>
    </div>
    """, unsafe_allow_html=True)

def section_label(text):
    st.markdown(f"<div style='color:#A84B50;font-size:.7rem;font-weight:850;letter-spacing:.11em;margin:3px 0 8px;'>{text}</div>", unsafe_allow_html=True)

def metric_card(column, label, value, note=""):
    column.markdown(f"""
    <div style="background:#FFF;border:1px solid #F0E3E0;border-radius:17px;padding:16px 18px;min-height:106px;">
        <div style="color:#8A7E7B;font-size:.78rem;">{label}</div>
        <div style="color:#403635;font-size:1.65rem;font-weight:850;margin-top:6px;line-height:1.1;">{value}</div>
        <div style="color:#9A8E8B;font-size:.72rem;margin-top:5px;">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def info_card(title, body, tone="plain"):
    palettes={"pink":("#FFF3F1","#F1D8D4"),"yellow":("#FFF9E8","#F0E2B4"),"plain":("#FFFFFF","#F0E3E0")}
    bg,border=palettes.get(tone,palettes["plain"])
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:15px;padding:13px 15px;margin-bottom:10px;">
        <div style="font-size:.89rem;font-weight:800;color:#403635;">{title}</div>
        <div style="margin-top:5px;color:#766B69;font-size:.8rem;line-height:1.52;">{body}</div>
    </div>
    """, unsafe_allow_html=True)

def insight_card(title, body, tone="plain"):
    palettes={"pink":("#FFF3F1","#F1D8D4","#A84B50"),"yellow":("#FFF9E8","#F0E2B4","#7E631B"),"plain":("#FFFFFF","#F0E3E0","#403635")}
    bg,border,color=palettes.get(tone,palettes["plain"])
    st.markdown(f"""
    <div style="background:{bg};border:1px solid {border};border-radius:17px;padding:16px 18px;margin-bottom:12px;">
        <div style="color:{color};font-size:.9rem;font-weight:850;">{title}</div>
        <div style="margin-top:6px;color:#655B58;font-size:.81rem;line-height:1.55;">{body}</div>
    </div>
    """, unsafe_allow_html=True)
