"""
Dashboard Streamlit – point d'entrée du projet Fashion-MNIST.
Exécuter depuis la racine du projet : streamlit run app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import torch  # noqa: F401 — doit être chargé avant matplotlib sous Windows

import streamlit as st

from dashboard.pages import render_page
from dashboard.theme import inject_theme, render_footer, render_sidebar

st.set_page_config(
    page_title="Dashboard Deep Learning EMSI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
menu = render_sidebar()
render_page(menu)
render_footer()
