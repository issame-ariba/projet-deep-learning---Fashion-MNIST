"""Thème et composants visuels du dashboard Streamlit."""

import streamlit as st

from config import AUTHOR_NAME

NAV_ITEMS = [
    ("Home", "Accueil", "🏠"),
    ("Prediction", "Prédiction", "🔮"),
    ("Comparaison", "Comparaison", "📊"),
    ("Confusion Matrix", "Matrice de confusion", "🎯"),
    ("Modèles", "Modèles", "🧩"),
    ("About", "À propos", "ℹ️"),
]

NAV_KEYS = [item[0] for item in NAV_ITEMS]


def inject_theme() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --accent: #6366f1;
            --accent-dark: #4f46e5;
            --accent-soft: #eef2ff;
            --surface: #ffffff;
            --bg: #f1f5f9;
            --text: #0f172a;
            --muted: #64748b;
            --border: #e2e8f0;
            --success: #059669;
            --warning: #d97706;
            --sidebar-from: #1e1b4b;
            --sidebar-to: #312e81;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background: linear-gradient(180deg, var(--bg) 0%, #e2e8f0 100%);
        }

        .block-container {
            padding-top: 2rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }

        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--sidebar-from) 0%, var(--sidebar-to) 100%);
            border-right: 1px solid rgba(255, 255, 255, 0.08);
        }

        section[data-testid="stSidebar"] > div {
            background: transparent;
        }

        section[data-testid="stSidebar"] [data-testid="stMarkdown"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdown"] h1,
        section[data-testid="stSidebar"] [data-testid="stMarkdown"] h2,
        section[data-testid="stSidebar"] [data-testid="stMarkdown"] h3,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] .stRadio label,
        section[data-testid="stSidebar"] .stRadio label span {
            color: #e2e8f0 !important;
        }

        section[data-testid="stSidebar"] .stRadio > div {
            gap: 0.35rem;
        }

        section[data-testid="stSidebar"] .stRadio label {
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            transition: all 0.2s ease;
        }

        section[data-testid="stSidebar"] .stRadio label:hover {
            background: rgba(255, 255, 255, 0.12);
            border-color: rgba(255, 255, 255, 0.2);
        }

        section[data-testid="stSidebar"] .stRadio label[data-checked="true"],
        section[data-testid="stSidebar"] .stRadio div[aria-checked="true"] label {
            background: rgba(99, 102, 241, 0.35) !important;
            border-color: rgba(165, 180, 252, 0.6) !important;
        }

        .sidebar-brand {
            padding: 0.5rem 0 1.25rem;
            margin-bottom: 0.5rem;
            border-bottom: 1px solid rgba(255, 255, 255, 0.12);
        }

        .sidebar-brand h1 {
            font-size: 1.35rem;
            font-weight: 700;
            color: #ffffff !important;
            margin: 0;
            letter-spacing: -0.02em;
        }

        .sidebar-brand p {
            font-size: 0.8rem;
            color: #c7d2fe !important;
            margin: 0.35rem 0 0;
        }

        .sidebar-badge {
            display: inline-block;
            margin-top: 0.75rem;
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.25);
            border: 1px solid rgba(165, 180, 252, 0.35);
            color: #e0e7ff;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }

        .page-hero {
            background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%);
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.75rem;
            box-shadow: 0 4px 24px rgba(15, 23, 42, 0.06);
        }

        .page-hero h1 {
            font-size: 2rem;
            font-weight: 700;
            color: var(--text);
            margin: 0 0 0.5rem;
            letter-spacing: -0.03em;
        }

        .page-hero p {
            color: var(--muted);
            font-size: 1rem;
            line-height: 1.6;
            margin: 0;
        }

        .page-hero .hero-badge {
            display: inline-block;
            margin-bottom: 0.75rem;
            padding: 0.3rem 0.75rem;
            border-radius: 999px;
            background: var(--accent-soft);
            color: var(--accent-dark);
            font-size: 0.78rem;
            font-weight: 600;
        }

        .section-title {
            font-size: 1.1rem;
            font-weight: 600;
            color: var(--text);
            margin: 1.5rem 0 0.75rem;
            padding-bottom: 0.5rem;
            border-bottom: 2px solid var(--accent-soft);
        }

        div[data-testid="stMetric"] {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 1rem 1.1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }

        div[data-testid="stMetric"] label {
            color: var(--muted) !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
        }

        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: var(--text) !important;
            font-weight: 700 !important;
        }

        .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, var(--accent) 0%, var(--accent-dark) 100%);
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.55rem 1.25rem;
            box-shadow: 0 4px 14px rgba(99, 102, 241, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }

        .stButton > button[kind="primary"]:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.45);
        }

        .stButton > button[kind="secondary"] {
            border-radius: 10px;
            border-color: var(--border);
        }

        div[data-testid="stDataFrame"],
        .stAlert {
            border-radius: 12px;
        }

        .sample-card img {
            border-radius: 12px;
            border: 1px solid var(--border);
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.08);
        }

        .footer-note {
            margin-top: 2.5rem;
            padding-top: 1rem;
            border-top: 1px solid var(--border);
            color: var(--muted);
            font-size: 0.82rem;
            text-align: center;
        }

        #MainMenu, footer, header[data-testid="stHeader"] {
            visibility: hidden;
        }

        header[data-testid="stHeader"] {
            background: transparent;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> str:
    st.sidebar.markdown(
        """
        <div class="sidebar-brand">
            <h1>🧠 Deep Learning</h1>
            <p>Fashion-MNIST · EMSI</p>
            <span class="sidebar-badge">Dashboard interactif</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    labels = [f"{icon}  {label}" for _, label, icon in NAV_ITEMS]
    choice = st.sidebar.radio(
        "Navigation",
        labels,
        label_visibility="collapsed",
    )

    index = labels.index(choice)
    return NAV_KEYS[index]


def page_header(title: str, subtitle: str | None = None, badge: str | None = None) -> None:
    badge_html = f'<span class="hero-badge">{badge}</span>' if badge else ""
    subtitle_html = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f"""
        <div class="page-hero">
            {badge_html}
            <h1>{title}</h1>
            {subtitle_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str) -> None:
    st.markdown(f'<p class="section-title">{title}</p>', unsafe_allow_html=True)


def render_footer() -> None:
    st.markdown(
        f'<p class="footer-note">Projet Deep Learning EMSI · PyTorch & Streamlit · '
        f'Réalisé par {AUTHOR_NAME}</p>',
        unsafe_allow_html=True,
    )
