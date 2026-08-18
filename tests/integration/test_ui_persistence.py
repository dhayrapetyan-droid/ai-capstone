"""The generation and Talk-to-your-data pages, driven against a real database.

These exercise the flow a demo actually follows: upload, generate, download,
save, then find the dataset on the other page.

The container is wired in through environment variables rather than by patching
functions, so the pages resolve their settings and engines exactly as they do in
production — including creating and using the read-only role.
"""

from __future__ import annotations

import io
import os
import zipfile

import pytest
from streamlit.testing.v1 import AppTest
from testcontainers.community.postgres import PostgresContainer

from app.config import get_settings
from app.db.engine import get_database, reset_database_cache
from app.db.export import zip_filename
from app.db.service import export_outcome_zip
from app.ddlparse import parse_ddl

from ..conftest import DDL_DIR, REPO_ROOT, load_ddl

pytestmark = pytest.mark.integration

PAGE_DIR = REPO_ROOT / "app" / "ui" / "pages"
GENERATION_PAGE = str(PAGE_DIR / "generation.py")
TALK_PAGE = str(PAGE_DIR / "talk.py")


@pytest.fixture(scope="module")
def live_database():
    """Point the application's real configuration at a throwaway PostgreSQL."""
    with PostgresContainer("postgres:16-alpine", driver="psycopg") as container:
        overrides = {
            "POSTGRES_HOST": container.get_container_host_ip(),
            "POSTGRES_PORT": str(container.get_exposed_port(5432)),
            "POSTGRES_DB": container.dbname,
            "POSTGRES_USER": container.username,
            "POSTGRES_PASSWORD": container.password,
            "POSTGRES_RO_USER": "app_ro",
            "POSTGRES_RO_PASSWORD": "readonly_secret",
        }
        previous = {key: os.environ.get(key) for key in overrides}
        os.environ.update(overrides)

        get_settings.cache_clear()
        reset_database_cache()

        # Creating the service bootstraps the metadata schema and the read-only
        # role, exactly as the app does on first use.
        from app.db.service import DatasetService

        DatasetService()

        yield

        get_database().dispose()
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        get_settings.cache_clear()
        reset_database_cache()


def test_generate_download_and_save(live_database) -> None:
    """Upload -> generate -> download -> save, through the real page."""
    source = load_ddl(DDL_DIR / "restrurants_schema.ddl")

    app = AppTest.from_file(GENERATION_PAGE, default_timeout=180)
    app.session_state["schema"] = parse_ddl(source)
    app.session_state["source_ddl"] = source
    app.session_state["source_filename"] = "restrurants_schema.ddl"
    app.run()
    assert not app.exception

    app.number_input[0].set_value(80).run()
    next(b for b in app.button if b.label == "Generate data").click().run()
    assert not app.exception, [e.value for e in app.exception]

    outcome = app.session_state["outcome"]
    assert outcome.is_valid, outcome.report.summary()

    # Downloads are offered before saving, straight from the frames in memory.
    meta = app.session_state["dataset_meta"]
    labels = [b.label for b in app.download_button]
    assert any("ZIP" in label for label in labels)
    assert any(label.endswith(".csv") for label in labels)

    with zipfile.ZipFile(io.BytesIO(export_outcome_zip(meta, outcome))) as archive:
        names = set(archive.namelist())
        assert {"manifest.json", "schema.sql", "schema_normalized.sql"} <= names
        assert {f"{t}.csv" for t in outcome.row_counts} <= names
    assert zip_filename(meta).endswith(".zip")

    # Saving persists the dataset and its metadata.
    next(b for b in app.button if b.label == "Save dataset").click().run()
    assert not app.exception, [e.value for e in app.exception]

    saved = app.session_state["saved"]
    assert saved.meta.status.value == "ready"
    assert saved.constraint_count > 0
    assert sum(saved.row_counts.values()) == outcome.total_rows
    assert saved.readonly_granted, "the read-only role should have been granted access"


def test_saved_dataset_appears_on_the_talk_page(live_database) -> None:
    """The dataset saved above must be selectable for querying."""
    app = AppTest.from_file(TALK_PAGE, default_timeout=120).run()
    assert not app.exception, [e.value for e in app.exception]

    assert app.selectbox, "the dataset picker is missing"
    # AppTest's session_state proxy has no .get(), so index it directly.
    assert app.session_state["selected_dataset_id"].startswith("ds_")
    assert any("Tables in this dataset" in header.value for header in app.subheader)
