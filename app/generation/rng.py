"""Derived random substreams, so one column can be regenerated in isolation.

The main generator draws every table from a single shared ``Generator``
(``engine._Generator.__init__``), advancing it table by table in topological
order. That is correct for whole-dataset generation and useless for editing: a
column's values there depend on how many draws every *earlier* column and table
made, so re-running the generator with an edited plan changes data the user never
asked about.

A substream is keyed by *content* — ``(seed, table, column, revision)`` — never
by draw order. Two consequences worth stating:

* Editing ``menu.price`` cannot perturb ``customers.email``, because the two
  streams were never related in the first place.
* ``SeedSequence.spawn`` is deliberately **not** used. Spawn order matters, which
  is exactly the coupling this module exists to remove.

Nothing here is imported by the generator, so the whole-dataset draw sequence is
untouched and reproducibility of ``pipeline.generate`` is unaffected.
"""

from __future__ import annotations

import hashlib

import numpy as np

#: ASCII unit separator. Joining with a character that cannot occur in a SQL
#: identifier means ("a", "b_c") and ("a_b", "c") cannot collide.
_SEPARATOR = "\x1f"

_FAKER_SEED_LIMIT = 2**31 - 1


def stable_key(*parts: str) -> int:
    """A process-stable 64-bit key from identifier parts. Case-insensitive.

    blake2b, never the builtin ``hash()``: Python salts string hashing per
    process (``PYTHONHASHSEED``), so ``hash("menu")`` differs between runs and an
    edit would produce different data after a restart. Identifiers are lowercased
    because the rest of the codebase treats table and column names
    case-insensitively.
    """
    payload = _SEPARATOR.join(part.lower() for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


def column_rng(*, seed: int, table: str, column: str, revision: int = 0) -> np.random.Generator:
    """An independent, reproducible stream for one column at one revision.

    ``revision`` is the dataset's edit counter. Bumping it re-rolls the same
    column with the same seed, which is what makes "no, generate that
    differently" work without touching anything else.
    """
    return np.random.default_rng([seed, stable_key(table, column), revision])


def column_faker_seed(*, seed: int, table: str, column: str, revision: int = 0) -> int:
    """A Faker seed derived the same way as the column's numpy stream.

    The generator caches one Faker per locale and seeds it once, so reusing that
    instance would make a column's values depend on how many Faker calls earlier
    columns made — the same ordering coupling this module removes for numpy.
    """
    stream = column_rng(seed=seed, table=table, column=column, revision=revision)
    return int(stream.integers(0, _FAKER_SEED_LIMIT))
