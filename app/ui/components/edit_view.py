"""Renders the audit trail of a natural-language edit.

Same job as :mod:`app.ui.components.plan_view`, one layer down: show exactly what
the model asked for, and exactly what deterministic code refused to do about it.
Partial success is the interesting case, so applied and refused changes appear
side by side rather than a refusal replacing the result.

This is also the only module that reads ``EditOutcome``'s field names, so the
backend contract has one consumer in the UI.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
import streamlit as st

from app.generation.editor import EditOutcome


def render_edit_result(outcome: EditOutcome, instruction: str = "") -> None:
    """Banner, interpretation, and the applied-versus-refused table for one round."""
    applied = len(outcome.changed)
    refused = len(outcome.rejections)

    if not outcome.changed_anything:
        st.warning(
            "Nothing changed: none of the requested edits could be applied.",
            icon=":material/rule:",
        )
    elif refused or outcome.unexpressed:
        st.warning(
            f"Applied {applied} change(s) to {outcome.rows_changed:,} row(s); "
            f"{refused + len(outcome.unexpressed)} request(s) were not applied.",
            icon=":material/rule:",
        )
    else:
        st.success(
            f"Applied {applied} change(s) to {outcome.rows_changed:,} row(s), "
            f"recomputed {len(outcome.recomputed)} dependent column(s), and "
            f"re-validated every constraint in {outcome.duration_ms} ms.",
            icon=":material/edit:",
        )

    interpretation = outcome.planning.edit.interpretation
    if interpretation:
        st.caption(f"Understood as: “{interpretation}”")

    if outcome.planning.used_fallback:
        st.info(
            outcome.planning.fallback_reason
            or "Gemini was unavailable, so the instruction was parsed offline.",
            icon=":material/cloud_off:",
        )

    _render_changes(outcome)

    if outcome.warnings:
        with st.expander(f"Notes ({len(outcome.warnings)})"):
            for warning in outcome.warnings:
                st.write(f"- {warning}")


def _render_changes(outcome: EditOutcome) -> None:
    """What was written, what was recomputed, and what was refused, in one table."""
    rows: list[dict[str, str]] = []

    for target in outcome.changed:
        table, _, column = target.partition(".")
        rows.append(
            {
                "Status": "changed",
                "Table": table,
                "Column": column or "—",
                "Detail": "rewritten as requested",
            }
        )

    for target in outcome.recomputed:
        table, _, column = target.partition(".")
        rows.append(
            {
                "Status": "recomputed",
                "Table": table,
                "Column": column or "—",
                "Detail": "depends on a column that changed",
            }
        )

    for rejection in outcome.rejections:
        rows.append(
            {
                "Status": "refused",
                "Table": rejection.table,
                "Column": rejection.column or "—",
                "Detail": f"{rejection.reason}. {rejection.hint}".strip(),
            }
        )

    for gap in outcome.unexpressed:
        rows.append(
            {
                "Status": "not expressible",
                "Table": "—",
                "Column": "—",
                "Detail": f"“{gap.request}” — {gap.reason}",
            }
        )

    if not rows:
        return

    label = (
        f"What the edit did — {len(outcome.changed)} changed, "
        f"{len(outcome.recomputed)} recomputed, "
        f"{len(outcome.rejections) + len(outcome.unexpressed)} not applied"
    )
    with st.expander(label, expanded=bool(outcome.rejections or outcome.unexpressed)):
        st.caption(
            "Deterministic code owns relational integrity. Anything that would have "
            "broken the schema was refused, with a reason — and every column that "
            "depends on one that changed was recomputed, so the arithmetic still adds up."
        )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_edit_history(results: Sequence[tuple[str, EditOutcome]]) -> None:
    """Successive rounds, each applied to the output of the one before it."""
    if len(results) < 2:
        return

    with st.expander(f"Edit history ({len(results)})"):
        st.caption("Each round was applied to the result of the round above it.")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "#": number,
                        "Request": instruction,
                        "Changed": len(outcome.changed),
                        "Recomputed": len(outcome.recomputed),
                        "Not applied": len(outcome.rejections) + len(outcome.unexpressed),
                        "Rows": outcome.rows_changed,
                    }
                    for number, (instruction, outcome) in enumerate(results, start=1)
                ]
            ),
            width="stretch",
            hide_index=True,
        )
