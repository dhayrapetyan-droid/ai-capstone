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

    assert any("Prompt" in area.label for area in app.text_area)
    assert app.slider, "temperature slider is missing"
    assert app.number_input, "rows-per-table input is missing"
    # Before a schema is uploaded the page prompts for one and shows no actions.
    assert any("Upload a schema" in caption.value for caption in app.caption)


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
