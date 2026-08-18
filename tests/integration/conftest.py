"""Integration-test setup.

Ryuk is testcontainers' reaper container. It bind-mounts the Docker socket, which
Docker Desktop on macOS refuses, so it is disabled here — containers are cleaned
up by the fixtures' own context managers instead.
"""

from __future__ import annotations

import os

os.environ.setdefault("TESTCONTAINERS_RYUK_DISABLED", "true")

from testcontainers.core.config import testcontainers_config  # noqa: E402

testcontainers_config.ryuk_disabled = True
