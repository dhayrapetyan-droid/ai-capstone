"""Friendly error rendering. Stack traces never reach the main UI.

An ``AppError`` is expected and gets its message, hint, and optional technical
detail. Anything else is a bug: the user sees a generic apology, and the full
traceback goes to the log and the tracer only.
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import streamlit as st

from app.errors import AppError

logger = logging.getLogger(__name__)


def render_error(error: Exception) -> None:
    """Show an exception to the user without leaking internals."""
    if isinstance(error, AppError):
        st.error(error.message, icon=":material/error:")
        if error.hint:
            st.info(error.hint, icon=":material/lightbulb:")
        if error.detail:
            with st.expander("Technical detail"):
                st.code(error.detail, language="text")
        return

    logger.exception("Unhandled error in the UI", exc_info=error)
    st.error(
        "Something went wrong while handling that request. "
        "The details have been logged.",
        icon=":material/error:",
    )
    with st.expander("Technical detail"):
        st.code(f"{type(error).__name__}: {error}", language="text")


def render_warnings(warnings: list[str], *, title: str = "Parser notes") -> None:
    """Non-blocking notes, e.g. DDL constructs that were skipped or rewritten."""
    if not warnings:
        return
    with st.expander(f"{title} ({len(warnings)})"):
        for warning in warnings:
            st.write(f"- {warning}")


@contextmanager
def error_boundary(*, on_error: Callable[[Exception], None] | None = None) -> Iterator[None]:
    """Wrap a UI action so no exception escapes to Streamlit's default handler."""
    try:
        yield
    except Exception as error:  # noqa: BLE001 - this is the boundary
        render_error(error)
        if on_error is not None:
            on_error(error)


def guarded[T](func: Callable[..., T]) -> Callable[..., T | None]:
    """Decorator form of :func:`error_boundary`."""

    def wrapper(*args: Any, **kwargs: Any) -> T | None:
        try:
            return func(*args, **kwargs)
        except Exception as error:  # noqa: BLE001
            render_error(error)
            logger.debug("guarded call failed:\n%s", traceback.format_exc())
            return None

    wrapper.__name__ = func.__name__
    wrapper.__doc__ = func.__doc__
    return wrapper
