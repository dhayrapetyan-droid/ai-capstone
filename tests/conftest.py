"""Shared fixtures, plus a hard guarantee that unit tests never touch the network.

Gemini-facing components are injected as interfaces, so no test should ever open
a socket. The autouse guard below turns an accidental live call into an immediate,
obvious failure rather than a slow, flaky, billable one.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from app.ddlparse import parse_ddl
from app.models.schema import SchemaModel

REPO_ROOT = Path(__file__).resolve().parent.parent
DDL_DIR = REPO_ROOT / "ddls"
FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

#: The three schemas shipped with the project, used as acceptance fixtures.
SAMPLE_DDL_FILES = [
    DDL_DIR / "company_employee_schema.ddl",
    DDL_DIR / "restrurants_schema.ddl",
    DDL_DIR / "library_mgm_schema.ddl",
]


class NetworkAccessDeniedError(RuntimeError):
    """Raised when a unit test attempts to open a network connection."""


@pytest.fixture(autouse=True)
def _no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Block outbound sockets for every test not marked ``live`` or ``integration``."""
    if request.node.get_closest_marker("live") or request.node.get_closest_marker("integration"):
        return

    def _denied(*args: object, **kwargs: object) -> None:
        raise NetworkAccessDeniedError(
            "Unit tests must not make network calls. Inject a fake client instead."
        )

    monkeypatch.setattr(socket.socket, "connect", _denied)
    monkeypatch.setattr(socket, "create_connection", _denied)


# --------------------------------------------------------------------------- #
# DDL fixtures
# --------------------------------------------------------------------------- #


def load_ddl(path: Path) -> str:
    return path.read_text(encoding="utf-8")


@pytest.fixture(scope="session")
def company_schema() -> SchemaModel:
    return parse_ddl(load_ddl(DDL_DIR / "company_employee_schema.ddl"))


@pytest.fixture(scope="session")
def restaurant_schema() -> SchemaModel:
    return parse_ddl(load_ddl(DDL_DIR / "restrurants_schema.ddl"))


@pytest.fixture(scope="session")
def library_schema() -> SchemaModel:
    return parse_ddl(load_ddl(DDL_DIR / "library_mgm_schema.ddl"))


@pytest.fixture(scope="session")
def postgres_native_schema() -> SchemaModel:
    return parse_ddl(load_ddl(FIXTURE_DIR / "postgres_native.sql"))


@pytest.fixture(params=SAMPLE_DDL_FILES, ids=lambda p: p.stem)
def sample_schema(request: pytest.FixtureRequest) -> SchemaModel:
    """Parametrised over all three shipped schemas."""
    return parse_ddl(load_ddl(request.param))
