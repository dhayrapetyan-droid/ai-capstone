"""Smoke tests: every page must render without raising, even with no configuration.

The app has to boot with no `.env` at all — that is an M0 acceptance criterion and
what makes an offline demo possible.
"""

from __future__ import annotations

import pytest
from streamlit.testing.v1 import AppTest

from .conftest import REPO_ROOT

PAGE_DIR = REPO_ROOT / "app" / "ui" / "pages"
GENERATION_PAGE = str(PAGE_DIR / "generation.py")
PAGES = [GENERATION_PAGE, str(PAGE_DIR / "talk.py")]


@pytest.mark.parametrize("page", PAGES, ids=["generation", "talk"])
def test_page_renders_without_exception(page: str) -> None:
    app = AppTest.from_file(page, default_timeout=30).run()
    assert not app.exception, [e.value for e in app.exception]


def test_generation_page_offers_the_expected_controls() -> None:
    app = AppTest.from_file(GENERATION_PAGE, default_timeout=30).run()
    assert not app.exception

    assert app.text_area("generation_prompt") is not None
    assert app.slider, "temperature slider is missing"
    assert app.number_input, "rows-per-table input is missing"
    # Before a schema is uploaded the page still shows every step, with the
    # actions disabled rather than absent; it just asks for a schema first.
    assert any("Upload a schema" in caption.value for caption in app.caption)


def test_cold_page_shows_every_step_of_the_flow() -> None:
    """The regression guard for a reviewer's first impression.

    With nothing uploaded, the Generate button, the preview area and the refine
    input must all be on the page — disabled where they cannot be used yet, but
    never absent. This test exists because a reviewer concluded they were
    missing; they were present, but hidden until a schema was uploaded.
    """
    app = AppTest.from_file(GENERATION_PAGE, default_timeout=30).run()
    assert not app.exception, [e.value for e in app.exception]

    generate = app.button("generate_data")
    assert generate.label == "Generate data"
    assert generate.disabled, "renders before a schema exists, just not clickable"
    assert "Upload" in generate.help

    headers = {header.value for header in app.subheader}
    assert {"Generate", "Data preview", "Refine this data", "Save to database"} <= headers

    assert app.text_area("refine_instructions") is not None
    assert app.button("apply_changes").disabled
    assert app.button("save_dataset").disabled


def test_generate_is_the_only_enabled_primary_action() -> None:
    """One obvious next step. Building a plan first is optional and secondary."""
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=30)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))
    app.run()
    assert not app.exception, [e.value for e in app.exception]

    enabled_primaries = [
        button.label
        for button in app.button
        if button.proto.type == "primary" and not button.disabled
    ]
    assert enabled_primaries == ["Generate data"]
    assert app.button("build_plan").proto.type == "secondary"


def test_building_a_plan_works_without_credentials() -> None:
    """The full M2 flow, offline: schema in, reconciled plan rendered."""
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=60)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "library_mgm_schema.ddl"))
    app.run()
    assert not app.exception

    build = next(b for b in app.button if b.label == "Build generation plan")
    build.click().run()
    assert not app.exception, [e.value for e in app.exception]

    result = app.session_state["planning_result"]
    assert result.used_fallback, "no credentials, so the heuristic planner is expected"
    assert len(result.plan.tables) == 9
    assert result.reconciliation.corrections == []
    assert {"Row counts", "Column plans"} <= {s.value for s in app.subheader}


def test_generating_data_works_without_credentials() -> None:
    """The full M3 flow through the real page: plan, generate, validate, preview."""
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=120)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))
    app.run()
    assert not app.exception

    # Keep the demo test quick; the generator is covered at full size elsewhere.
    app.number_input[0].set_value(100).run()

    next(b for b in app.button if b.label == "Generate data").click().run()
    assert not app.exception, [e.value for e in app.exception]

    outcome = app.session_state["outcome"]
    assert outcome.is_valid, outcome.report.summary()
    assert set(outcome.frames) == set(app.session_state["schema"].table_names)
    assert any("Data preview" in header.value for header in app.subheader)


def test_refining_data_works_without_credentials() -> None:
    """The full M6 flow through the real page: generate, refine, undo.

    Uses the offline instruction parser, so it exercises the whole loop — edit
    planning, the cascade, re-validation and the audit — with no credentials.
    """
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=180)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))
    app.run()
    app.number_input[0].set_value(60).run()
    app.button("generate_data").click().run()
    assert not app.exception, [e.value for e in app.exception]

    before = app.session_state["outcome"]
    assert not app.button("apply_changes").disabled, "data exists, so refining is available"

    app.text_area("refine_instructions").set_value("menu.price between 200 and 400").run()
    app.button("apply_changes").click().run()
    assert not app.exception, [e.value for e in app.exception]

    after = app.session_state["outcome"]
    assert after is not before, "Streamlit diffing needs the identity to change"
    assert after.is_valid, after.report.summary()

    edits = app.session_state["edit_results"]
    assert len(edits) == 1
    instruction, edit = edits[0]
    assert instruction == "menu.price between 200 and 400"
    assert edit.changed == ["menu.price"]
    # The cascade ran, so the rollups still reconcile.
    assert edit.recomputed == ["order_items.subtotal", "orders.total_amount"]

    meta = app.session_state["dataset_meta"]
    # Proves the meta was rebuilt: downloads and metrics cannot drift from the
    # edited frames.
    assert meta.total_rows == after.total_rows
    assert "Refinement 1" in meta.user_prompt
    # The preview opens on the table that changed rather than leaving the user
    # to hunt for it.
    assert app.session_state["preview_table"] == "menu"

    app.button("undo_edit").click().run()
    assert not app.exception, [e.value for e in app.exception]
    # Restored by identity, not by regenerating an approximation of it.
    assert app.session_state["outcome"] is before
    assert app.session_state["edit_results"] == []
    assert app.session_state["outcome_history"] == []


def test_an_unusable_refinement_is_reported_without_touching_the_data() -> None:
    """A refusal must leave the dataset exactly as it was."""
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=180)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))
    app.run()
    app.number_input[0].set_value(60).run()
    app.button("generate_data").click().run()
    before = app.session_state["outcome"]

    app.text_area("refine_instructions").set_value("regenerate menu.menu_id").run()
    app.button("apply_changes").click().run()
    assert not app.exception, [e.value for e in app.exception]

    _, edit = app.session_state["edit_results"][0]
    assert edit.changed == []
    assert "primary key" in edit.rejections[0].reason
    for name, frame in before.frames.items():
        assert frame.equals(app.session_state["outcome"].frames[name])


def test_a_new_run_clears_the_previous_edit_stack() -> None:
    """Stale edit history must never outlive the data it described."""
    from app.ddlparse import parse_ddl

    from .conftest import DDL_DIR, load_ddl

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=180)
    app.session_state["schema"] = parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))
    app.run()
    app.number_input[0].set_value(60).run()
    app.button("generate_data").click().run()

    app.text_area("refine_instructions").set_value("menu.price between 200 and 400").run()
    app.button("apply_changes").click().run()
    assert len(app.session_state["edit_results"]) == 1

    app.button("generate_data").click().run()
    assert not app.exception, [e.value for e in app.exception]
    assert app.session_state["edit_results"] == []
    assert app.session_state["outcome_history"] == []


def test_generation_page_boots_with_no_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """No GCP project, no Langfuse keys, no database — the page still renders."""
    for name in (
        "GOOGLE_CLOUD_PROJECT",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "POSTGRES_HOST",
    ):
        monkeypatch.delenv(name, raising=False)

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=30).run()
    assert not app.exception
