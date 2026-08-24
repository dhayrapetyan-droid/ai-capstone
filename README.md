# Data Assistant

A conversational application that does two things with one relational schema:

1. **Generate synthetic data** from a SQL DDL file, guided by natural-language instructions.
2. **Talk to that data** — ask analytical questions in plain English and get text, tables, and charts.

Built with Python, Gemini on Vertex AI (Google GenAI SDK), Streamlit, PostgreSQL, Docker, and Langfuse.

---

## The core idea

> **Deterministic code owns relational integrity. Gemini owns semantic reasoning.**

Asking a language model to emit 7,000 rows of JSON is slow, expensive, and cannot guarantee that a
foreign key points at a row that exists. So it doesn't do that.

Instead, Gemini reads the *schema* and your *instructions* and returns a **generation plan** — a
validated, structured description of what each column should contain (`salary` is a
`SALARY`, log-normal, €45k–€120k; `city` is weighted toward Yerevan and Berlin). Application code
then executes that plan: it walks the foreign-key graph in topological order, allocates primary
keys, samples foreign keys from parent tables that already exist, enforces uniqueness and CHECK
constraints, and validates the result before anything is written.

Gemini stays meaningfully involved in *realism* — it generates pools of plausible restaurant names,
book titles, and job titles that Faker cannot produce — but it never has a say in whether the data
is relationally valid.

```
DDL ─► parser ─► SchemaModel ─► Gemini planner ─► GenerationPlan ─► generator ─► validator ─► PostgreSQL
      (deterministic)            (structured output)                (deterministic)
```

---

## Quick start

### With Docker (recommended)

```bash
cp .env.example .env          # then fill in GOOGLE_CLOUD_PROJECT
gcloud auth application-default login

docker compose up -d          # app + postgres + langfuse   (~2.5 GB, ~60s cold start)
# or, for a fast lean run without the tracing backend:
docker compose up -d app postgres
```

Open <http://localhost:8501>. Langfuse, when running, is at <http://localhost:3000> — create an
account and project there, paste its API keys into `.env`, and restart the app container.

### Locally

```bash
make install                  # installs Python 3.12 and dependencies via uv
make run                      # streamlit on http://localhost:8501
```

The app boots with **no `.env` at all**. Gemini features are simply disabled and tracing is a no-op,
which keeps development and testing possible without credentials.

---

## Configuration

Everything is environment-driven; see [`.env.example`](.env.example) for the documented list.

Vertex AI uses **Application Default Credentials** — there is no service-account key file to manage
or leak. The Docker image mounts `~/.config/gcloud` read-only so the container reuses your host
credentials.

Two PostgreSQL roles exist by design:

| Role | Purpose |
| --- | --- |
| `app_rw` | Owns `app_meta` and every generated dataset schema. |
| `app_ro` | Read-only. Used *only* to execute Gemini-authored SQL. No access to `app_meta`. |

`app_ro` is the last line of defence behind the SQL guard: even if a malicious query slipped past
AST inspection, the role cannot write.

---

## Development

```bash
make test              # unit + generator tests — offline, no DB, no network
make test-integration  # database tests via testcontainers
make test-live         # real Vertex AI round-trips (opt-in, needs credentials)
make lint typecheck
```

Unit tests **cannot** make network calls: `tests/conftest.py` installs an autouse socket guard that
turns an accidental live API call into an immediate failure. Gemini-facing components are injected
as interfaces, so they are mocked rather than patched.

---

## Sample schemas

Three schemas ship in [`ddls/`](ddls/) and double as acceptance-test fixtures.

| File | Tables | Why it is interesting |
| --- | --- | --- |
| `company_employee_schema.ddl` | 7 | Two foreign keys into the same parent (`employee_id` and `reviewer_id` both → `Employees`); a `CHECK (rating >= 1 AND rating <= 5)`. |
| `restrurants_schema.ddl` | 7 | `Order_Items.subtotal` is derived across a foreign key; `Orders.total_amount` is a rollup of its children. `rating NUMERIC(3,2)` physically permits 9.99, so the 5-star cap must come from semantics, not the type. |
| `library_mgm_schema.ddl` | 9 | A forward reference (`Employees` → `Departments`, declared later), a foreign key added by a trailing `ALTER TABLE`, and **a genuine foreign-key cycle**. |

> **Note:** despite the assignment describing them as PostgreSQL, all three are **MySQL** DDL —
> `INT PRIMARY KEY AUTO_INCREMENT`, inline `ENUM(...)`, `DATETIME`. The parser accepts both dialects
> and normalizes to PostgreSQL.

### How cycles are handled

`library_mgm_schema.ddl` contains a real cycle:

```
employees.department_id  ──►  departments.department_id
departments.manager_id   ──►  employees.employee_id

employees.branch_id          ──►  library_branches.branch_id
library_branches.manager_id  ──►  employees.employee_id     (added via ALTER TABLE)
```

Those three tables form one strongly connected component, so no topological order exists. Because
every foreign key in the cycle is **nullable**, the graph builder removes the minimum number of
nullable edges needed to make it acyclic (here, two), generates in the resulting order with those
columns left `NULL`, and fills them in a second pass once both tables are populated.

If a cycle contained no nullable foreign key, the app raises a clear error naming the exact cycle
rather than guessing.

---

## Project layout

```
app/
  models/       Pydantic models — schema, generation plan, edit plan
  ddlparse/     sqlglot -> SchemaModel -> dependency graph -> normalized PostgreSQL
  llm/          The only module that imports google.genai; Protocol-typed and mockable
  generation/   Planner, value providers, generator, validator, repair, editor
  db/           Engines, dataset registry, bulk loader, CSV/ZIP export
  chat/         Function-calling agent and SQL safety guard (M7, not yet built)
  obs/          Langfuse facade with a no-op fallback
  ui/           Streamlit pages and components
ddls/           Sample schemas (also test fixtures)
tests/          Unit, generator-integration, database, and live-API tests
scripts/        Database bootstrap
```

---

## Status

| Milestone | Scope | State |
| --- | --- | --- |
| M0 | Skeleton, Docker, PostgreSQL, config, tracing facade | ✅ done |
| M1 | DDL parsing, schema model, dependency graph | ✅ done |
| M2 | Gemini structured `GenerationPlan` | ✅ done |
| M3 | Constraint-aware generator, validation, repair | ✅ done |
| M4 | Persistence, CSV/ZIP export | ✅ done |
| M5 | Streamlit Data Generation UI | ✅ done |
| M6 | Natural-language table editing | ✅ done |
| M7 | Talk-to-your-data: function calling, safe SQL | planned |
| M8 | Streaming answers, tables, charts | planned |
| M9 | Langfuse backend, full test suite, polish | planned |

Today the Data Generation page parses an uploaded schema, shows its tables, types, constraints,
relationships, generation order, and normalized PostgreSQL DDL, builds the **generation plan** —
including an audit trail of every place the schema overrode the model — executes it, validates the
result, previews every table, **refines that data from a plain-English instruction**, exports
CSV/ZIP, and saves the dataset to PostgreSQL. The Talk to your data page lists saved datasets and
previews them; asking questions arrives in M7.

The whole flow is visible on a cold page: Generate, Data preview, Refine and Save all render before
anything is uploaded, with their actions disabled and a tooltip explaining what is missing. A
*missing capability* — no Vertex credentials, no database — is never a disabled button; it raises and
the error boundary shows the reason. That is what keeps an offline demo fully clickable.

### How a dataset is stored

Each dataset gets its **own PostgreSQL schema** (`ds_<name>_<hex>`), registered in `app_meta`
alongside the DDL it came from, the prompt, the parameters, and per-table row counts. Datasets never
share a schema, so cross-contamination is structurally impossible, and deleting one is a
`DROP SCHEMA ... CASCADE` plus a single metadata delete.

The load order is the point:

```
CREATE SCHEMA → create bare tables → COPY every row → add PK/UNIQUE/CHECK → add FOREIGN KEYs
```

Constraints are applied **after** the bulk load, so PostgreSQL validates the finished dataset rather
than each row as it arrives. A successful save is therefore independent proof that the data is
relationally valid — and it is roughly 7,300 rows in under 100 ms.

### Exports

Download a single table as CSV, or the whole dataset as a ZIP containing one CSV per table, the
original `schema.sql`, the `schema_normalized.sql` actually executed, and a `manifest.json` recording
the prompt, parameters, row counts and column relationships. Exports build from the frames in memory,
so they work before a dataset is saved and without a database.

### How integrity is guaranteed

Generation walks the foreign-key graph in topological order, so a child's foreign key is drawn from
parent rows that already exist — dangling references are impossible by construction rather than
detected afterwards. An independent validator then re-derives every constraint *from the schema*
(not from the plan) and checks the data: types, NOT NULL, primary-key and unique constraints,
foreign keys, CHECK predicates, enum domains, text widths, and numeric ranges.

Anything it finds is repaired deterministically — a duplicate email gets a suffix, a dangling key is
repointed at a real parent, a rating of 7 is clamped to 5 — in bounded passes, never by asking a
model to try again. Violations that survive are reported, not hidden.

The strongest evidence is in `tests/integration/`: generated data is loaded into a real PostgreSQL
and **all constraints are added afterwards**, so the database itself rejects the load if anything is
wrong. Those tests also assert that `Orders.total_amount` equals the sum of its line items in SQL.

### Refining data in plain English

Once a dataset exists, **Refine this data** takes an instruction like *"raise menu prices by about
30%"* or *"mark every order placed in December as cancelled"* and changes the rows that are already
there. It does not regenerate the dataset, and it is the same division of labour one layer down:
Gemini returns a typed **edit plan** — never rows, never SQL, never an expression — and deterministic
code decides whether each operation is legal, applies it, and re-validates everything.

An edit is a **typed diff against the stored generation plan**. Every operation writes exactly one
field group that already exists on a column plan, so once the diff is applied the whole plan goes
back through the same reconciler the generator uses. Ask for ratings from 1 to 10 and you get 1 to 5,
with the override recorded — the edit vocabulary cannot express anything the reconciler does not
already know how to clamp.

**Some columns are refused, with a reason and a way forward.** A primary key children already point
at, a foreign key whose values must stay a subset of its parent's, a rollup that *is* the sum of its
children. Asking to edit `orders.total_amount` is answered with *"it is the SUM of
`order_items.subtotal`; edit that instead and this column is recomputed for you"* — which is exactly
what happens. Refusals are reported next to what did apply, because partial success is the normal
case.

**Untouched data comes back byte-identical.** That is the whole difference between editing and
regenerating, and it takes two things. The generator draws every table from one shared random stream,
so a naive re-run would shift every column produced after the one you changed; the editor instead
gives each column its own stream keyed on `(seed, table, column, revision)`. Because the key is
content rather than draw order, editing `menu.price` cannot perturb `customers.email` — and applying
two edits in either order produces the same data. Bumping `revision` re-rolls the same column
differently, which is what makes *"no, generate that differently"* work.

**Everything downstream is recomputed, and nothing else is.** Editing `menu.price` in the restaurant
schema moves `order_items.subtotal` (derived across a foreign key) and then `orders.total_amount` (a
rollup of those subtotals), in dependency order, so the arithmetic still reconciles in SQL.
Reachability is read off the dependency graph and the plan's own rules, and derived expressions are
matched by parsing them — `price` occurs inside `unit_price`, and a substring test would recompute
columns that read neither.

Row filters are a closed set of eight operators over literal values, same table only: no joins, no
OR, no computed comparisons, and therefore no parser and no SQL surface. Filtering *by* a key is
allowed — reading a key to select rows is safe — while only the column being changed is restricted.
Anything the vocabulary cannot say, including changing how many rows a table has, is reported rather
than approximated.

Each round applies to the result of the last, **Undo** restores the previous version, and saving
refined data creates a *new* dataset with every refinement recorded against it — so the original
stays queryable and PostgreSQL re-proves the edited data by applying every constraint after the bulk
load.

### Offline mode

Without `GOOGLE_CLOUD_PROJECT`, the app does not break — it swaps in a heuristic planner that infers
column semantics from names, types, and table context, with no network call at all. The same
component patches individual columns when Gemini's plan is wrong, so a single bad field never costs
a whole re-prompt. It is also what lets the entire test suite run offline.
