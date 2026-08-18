"""Streamlit entrypoint.

Two pages, matching the two capabilities: generate a synthetic dataset from a
DDL file, then ask questions about it in natural language. Both are views over
one application — they share the schema model, the dataset registry, and the
Gemini client.

This module owns navigation and startup diagnostics only. All behaviour lives in
``app.ui.pages``.
"""

from __future__ import annotations

import logging

import streamlit as st

from app.config import get_settings

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


def _render_status_sidebar() -> None:
    """Show which subsystems are configured, so a demo never fails mysteriously."""
    settings = get_settings()

    st.sidebar.divider()
    st.sidebar.caption("System status")

    if settings.vertex_configured:
        st.sidebar.write(f":green[●] Vertex AI · `{settings.gemini_model}`")
    else:
        st.sidebar.write(":orange[●] Vertex AI · not configured")
        st.sidebar.caption("Set GOOGLE_CLOUD_PROJECT to enable Gemini features.")

    if settings.langfuse_configured:
        st.sidebar.write(":green[●] Langfuse · tracing on")
    else:
        st.sidebar.write(":grey[●] Langfuse · tracing off")

    st.sidebar.write(f":grey[●] PostgreSQL · `{settings.postgres_host}:{settings.postgres_port}`")


def main() -> None:
    settings = get_settings()
    _configure_logging(settings.log_level)

    st.set_page_config(
        page_title="Data Assistant",
        page_icon=":material/database:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    pages = [
        st.Page(
            "ui/pages/generation.py",
            title="Data Generation",
            icon=":material/dataset:",
            default=True,
        ),
        st.Page(
            "ui/pages/talk.py",
            title="Talk to your data",
            icon=":material/forum:",
        ),
    ]

    st.sidebar.title("Data Assistant")
    st.sidebar.caption("Synthetic relational data, and questions about it.")

    navigation = st.navigation(pages)
    _render_status_sidebar()
    navigation.run()


main()
