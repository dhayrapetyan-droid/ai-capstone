#!/bin/sh
# PostgreSQL bootstrap, executed once on first container start.
#
# Creates:
#   * app_rw  — owns app_meta and every generated dataset schema
#   * app_ro  — read-only role used ONLY by Talk-to-your-data to run
#               Gemini-authored SQL. This is the last line of defence behind the
#               SQL guard, so it deliberately has no access to app_meta.
#   * app_meta schema — dataset registry and run history
#   * langfuse database — the self-hosted Langfuse stack reuses this server
#                         rather than running a sixth container
#
# A shell script rather than plain .sql so passwords come from the environment
# and are never committed. POSIX sh, because postgres:16-alpine has no bash.

set -eu

: "${POSTGRES_USER:?POSTGRES_USER must be set}"
: "${POSTGRES_DB:?POSTGRES_DB must be set}"
: "${APP_RW_PASSWORD:?APP_RW_PASSWORD must be set}"
: "${APP_RO_PASSWORD:?APP_RO_PASSWORD must be set}"
LANGFUSE_DB_PASSWORD="${LANGFUSE_DB_PASSWORD:-langfuse}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<EOSQL
-- ------------------------------------------------------------------- roles --
CREATE ROLE app_rw LOGIN PASSWORD '${APP_RW_PASSWORD}';
CREATE ROLE app_ro LOGIN PASSWORD '${APP_RO_PASSWORD}'
    NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT;

GRANT CREATE, CONNECT ON DATABASE ${POSTGRES_DB} TO app_rw;
GRANT CONNECT ON DATABASE ${POSTGRES_DB} TO app_ro;

-- ---------------------------------------------------------- metadata schema --
CREATE SCHEMA IF NOT EXISTS app_meta AUTHORIZATION app_rw;

-- app_ro must never read the dataset registry or run history. It is granted
-- USAGE + SELECT on individual dataset schemas at generation time instead.
REVOKE ALL ON SCHEMA app_meta FROM PUBLIC;
REVOKE ALL ON SCHEMA app_meta FROM app_ro;

-- Nothing should be creatable in public by default.
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON SCHEMA public FROM app_ro;

-- Generated dataset schemas are owned by app_rw. Default privileges make every
-- future table in them readable by app_ro without a per-table GRANT.
ALTER DEFAULT PRIVILEGES FOR ROLE app_rw GRANT SELECT ON TABLES TO app_ro;
EOSQL

# Langfuse keeps its own database on the same server.
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<EOSQL
CREATE ROLE langfuse LOGIN PASSWORD '${LANGFUSE_DB_PASSWORD}';
CREATE DATABASE langfuse OWNER langfuse;
EOSQL

echo "init_db: roles app_rw / app_ro / langfuse and schema app_meta created."
