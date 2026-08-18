-- Native PostgreSQL constructs absent from the MySQL sample schemas.
-- Exercises: CREATE TYPE ENUM, UUID, SERIAL/BIGSERIAL, TIMESTAMPTZ, JSONB,
-- composite primary keys, table-level UNIQUE, ON DELETE CASCADE, BETWEEN and
-- IN CHECK constraints, and a self-referencing foreign key.

CREATE TYPE account_tier AS ENUM ('free', 'pro', 'enterprise');

CREATE TABLE accounts (
    account_id   UUID PRIMARY KEY,
    parent_id    UUID REFERENCES accounts(account_id),
    slug         VARCHAR(64) NOT NULL UNIQUE,
    tier         account_tier NOT NULL,
    seat_count   INTEGER NOT NULL CHECK (seat_count BETWEEN 1 AND 500),
    balance      NUMERIC(12, 2) DEFAULT 0 NOT NULL,
    metadata     JSONB,
    is_active    BOOLEAN NOT NULL DEFAULT TRUE,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE regions (
    region_id    SERIAL PRIMARY KEY,
    code         CHAR(2) NOT NULL,
    name         TEXT NOT NULL,
    UNIQUE (code, name)
);

CREATE TABLE subscriptions (
    subscription_id BIGSERIAL PRIMARY KEY,
    account_id      UUID NOT NULL,
    region_id       INTEGER NOT NULL,
    status          VARCHAR(16) NOT NULL CHECK (status IN ('active', 'paused', 'cancelled')),
    started_on      DATE NOT NULL,
    ends_on         DATE,
    monthly_price   NUMERIC(8, 2) NOT NULL CHECK (monthly_price >= 0),
    FOREIGN KEY (account_id) REFERENCES accounts (account_id) ON DELETE CASCADE,
    FOREIGN KEY (region_id) REFERENCES regions (region_id)
);

CREATE TABLE subscription_addons (
    subscription_id BIGINT NOT NULL,
    addon_code      VARCHAR(32) NOT NULL,
    quantity        SMALLINT NOT NULL DEFAULT 1,
    PRIMARY KEY (subscription_id, addon_code),
    FOREIGN KEY (subscription_id) REFERENCES subscriptions (subscription_id)
);
