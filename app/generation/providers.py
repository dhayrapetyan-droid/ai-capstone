"""Semantic type -> concrete values, backed by a seeded Faker.

Two performance and realism decisions shape this module:

**Pool-and-sample.** Real data repeats: a thousand employees do not have a
thousand distinct first names. So for non-unique columns we generate a pool of
distinct values once and sample from it, which is both faster than calling Faker
per row and more realistic than forcing variety.

**Uniqueness by construction, not by retry.** Faker will happily collide long
before a thousand rows — there are only so many first names. Columns that must be
unique get a deterministic counter woven into the value (``ana.petrosyan42@…``)
so uniqueness is guaranteed rather than hoped for and then repaired.

Everything is seeded. The same seed and plan produce byte-identical output.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from faker import Faker

from app.models.plan import ColumnGenerationPlan, SemanticType

#: Locales we are willing to hand to Faker. Anything else falls back to en_US
#: rather than raising — a bad locale hint should not fail a generation run.
_KNOWN_LOCALES = frozenset(
    {
        "en_US", "en_GB", "hy_AM", "de_DE", "fr_FR", "es_ES", "it_IT", "pt_BR",
        "nl_NL", "pl_PL", "ru_RU", "uk_UA", "cs_CZ", "sv_SE", "da_DK", "fi_FI",
        "no_NO", "tr_TR", "el_GR", "ja_JP", "zh_CN", "ko_KR", "hi_IN", "ar_AA",
        "he_IL", "th_TH", "id_ID", "ro_RO", "hu_HU", "bg_BG", "sk_SK", "et_EE",
        "lt_LT", "lv_LV", "sl_SI", "hr_HR", "ka_GE", "fa_IR", "en_CA", "en_AU",
    }
)

_DEFAULT_LOCALE = "en_US"

#: Sizes of the sampled pools. Large enough to look varied, small enough to be
#: fast and to produce the natural repetition real data has.
_POOL_SIZES: dict[SemanticType, int] = {
    SemanticType.PERSON_FIRST_NAME: 400,
    SemanticType.PERSON_LAST_NAME: 600,
    SemanticType.PERSON_FULL_NAME: 800,
    SemanticType.CITY: 150,
    SemanticType.STATE: 50,
    SemanticType.COUNTRY: 60,
    SemanticType.STREET_ADDRESS: 800,
    SemanticType.JOB_TITLE: 120,
    SemanticType.COMPANY_NAME: 300,
    SemanticType.DEPARTMENT_NAME: 40,
    SemanticType.INDUSTRY: 40,
    SemanticType.GENRE: 25,
    SemanticType.LANGUAGE: 20,
    SemanticType.PRODUCT_NAME: 250,
    SemanticType.TITLE: 400,
    SemanticType.DESCRIPTION: 200,
    SemanticType.PARAGRAPH: 150,
    SemanticType.SHORT_TEXT: 200,
}

_DEFAULT_POOL_SIZE = 250

#: Small closed vocabularies Faker does not model well.
_DEPARTMENTS = [
    "Engineering", "Sales", "Marketing", "Human Resources", "Finance",
    "Operations", "Customer Support", "Research and Development", "Legal",
    "Product Management", "Quality Assurance", "IT Infrastructure",
    "Business Development", "Procurement", "Facilities",
]

_GENRES = [
    "Fiction", "Non-fiction", "Mystery", "Science Fiction", "Fantasy",
    "Biography", "History", "Poetry", "Romance", "Thriller", "Self-help",
    "Philosophy", "Travel", "Science", "Children's",
]

_LANGUAGES = [
    "English", "Armenian", "German", "French", "Spanish", "Russian",
    "Italian", "Portuguese", "Japanese", "Chinese", "Arabic", "Hindi",
]

_INDUSTRIES = [
    "Software", "Financial Services", "Healthcare", "Manufacturing", "Retail",
    "Education", "Telecommunications", "Energy", "Transportation", "Hospitality",
    "Construction", "Media", "Agriculture", "Pharmaceuticals", "Consulting",
]

_GENDERS = ["Male", "Female", "Other"]


@dataclass(slots=True)
class ProviderContext:
    """Everything a provider needs to produce values."""

    rng: np.random.Generator
    faker: Faker
    plan: ColumnGenerationPlan
    #: Distinct values required? Drives counter-suffixing rather than retrying.
    unique: bool = False
    #: Maximum characters, from a VARCHAR(n) column.
    max_length: int | None = None


Provider = Callable[[ProviderContext, int], list[Any]]


def resolve_locale(hint: str | None) -> str:
    """Map a plan's locale hint onto a locale Faker actually has."""
    if not hint:
        return _DEFAULT_LOCALE
    candidate = hint.strip().replace("-", "_")
    if candidate in _KNOWN_LOCALES:
        return candidate
    # Accept a bare language code such as "de" or "hy".
    language = candidate.split("_")[0].lower()
    for known in sorted(_KNOWN_LOCALES):
        if known.lower().startswith(f"{language}_"):
            return known
    return _DEFAULT_LOCALE


def build_faker(locale: str | list[str], seed: int) -> Faker:
    """A Faker seeded for reproducibility."""
    faker = Faker(locale)
    faker.seed_instance(seed)
    return faker


def _sample_pool(context: ProviderContext, n: int, make: Callable[[], str], size: int) -> list[str]:
    """Build a pool of distinct values, then sample from it with replacement."""
    target = min(size, max(n, 1))
    pool: list[str] = []
    seen: set[str] = set()
    # Bounded attempts: Faker's vocabulary for some providers is small, and
    # exhausting it is normal rather than an error.
    for _ in range(target * 6):
        if len(pool) >= target:
            break
        value = make()
        if value not in seen:
            seen.add(value)
            pool.append(value)
    if not pool:
        pool = [make()]

    indices = context.rng.integers(0, len(pool), size=n)
    return [pool[i] for i in indices]


def _distinct(context: ProviderContext, n: int, make: Callable[[int], str]) -> list[str]:
    """Generate exactly ``n`` distinct values, using the index to guarantee it."""
    values: list[str] = []
    seen: set[str] = set()
    for index in range(n):
        value = make(index)
        if value in seen:
            # Deterministic disambiguation rather than a retry loop.
            suffix = 1
            candidate = f"{value}{suffix}"
            while candidate in seen:
                suffix += 1
                candidate = f"{value}{suffix}"
            value = candidate
        seen.add(value)
        values.append(value)
    return values


def _slug(text: str) -> str:
    """ASCII-ish token suitable for an email local part."""
    cleaned = "".join(c if c.isalnum() else "" for c in text.lower())
    return cleaned or "user"


# --------------------------------------------------------------------------- #
# Individual providers
# --------------------------------------------------------------------------- #


def _first_name(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(
        context, n, context.faker.first_name, _POOL_SIZES[SemanticType.PERSON_FIRST_NAME]
    )


def _last_name(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(
        context, n, context.faker.last_name, _POOL_SIZES[SemanticType.PERSON_LAST_NAME]
    )


def _full_name(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.name, _POOL_SIZES[SemanticType.PERSON_FULL_NAME])


def _email(context: ProviderContext, n: int) -> list[str]:
    """Emails are almost always unique, so build them to be so by construction."""
    faker = context.faker
    domains = ["example.com", "example.org", "mail.example.com", "corp.example.net"]

    def make(index: int) -> str:
        local = f"{_slug(faker.first_name())}.{_slug(faker.last_name())}"
        domain = domains[index % len(domains)]
        return f"{local}{index}@{domain}" if context.unique else f"{local}@{domain}"

    if context.unique:
        return _distinct(context, n, make)
    return _sample_pool(context, n, lambda: make(0), _DEFAULT_POOL_SIZE)


def _username(context: ProviderContext, n: int) -> list[str]:
    faker = context.faker
    if context.unique:
        return _distinct(context, n, lambda i: f"{_slug(faker.first_name())}{i}")
    return _sample_pool(context, n, faker.user_name, _DEFAULT_POOL_SIZE)


def _phone(context: ProviderContext, n: int) -> list[str]:
    """Built directly rather than via Faker, whose formats often exceed VARCHAR(20)."""
    limit = context.max_length or 20
    digits = context.rng.integers(0, 10, size=(n, 9))

    values: list[str] = []
    for row in digits:
        body = "".join(str(d) for d in row)
        candidate = f"+{body[:3]}-{body[3:6]}-{body[6:9]}"
        values.append(candidate[:limit])
    return values


def _street_address(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(
        context,
        n,
        lambda: context.faker.street_address().replace("\n", ", "),
        _POOL_SIZES[SemanticType.STREET_ADDRESS],
    )


def _city(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.city, _POOL_SIZES[SemanticType.CITY])


def _state(context: ProviderContext, n: int) -> list[str]:
    faker = context.faker

    def make() -> str:
        for attribute in ("state", "administrative_unit", "region"):
            method = getattr(faker, attribute, None)
            if method is not None:
                try:
                    return str(method())
                except Exception:  # noqa: BLE001 - locale lacks the provider
                    continue
        return faker.city()

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.STATE])


def _country(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.country, _POOL_SIZES[SemanticType.COUNTRY])


def _postal_code(context: ProviderContext, n: int) -> list[str]:
    limit = context.max_length or 10
    return [str(context.faker.postcode())[:limit] for _ in range(n)]


def _company_name(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.company, _POOL_SIZES[SemanticType.COMPANY_NAME])


def _job_title(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.job, _POOL_SIZES[SemanticType.JOB_TITLE])


def _from_vocabulary(vocabulary: list[str]) -> Provider:
    def provider(context: ProviderContext, n: int) -> list[str]:
        indices = context.rng.integers(0, len(vocabulary), size=n)
        return [vocabulary[i] for i in indices]

    return provider


def _url(context: ProviderContext, n: int) -> list[str]:
    return _sample_pool(context, n, context.faker.url, _DEFAULT_POOL_SIZE)


def _title(context: ProviderContext, n: int) -> list[str]:
    def make() -> str:
        return context.faker.sentence(nb_words=4).rstrip(".")

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.TITLE])


def _product_name(context: ProviderContext, n: int) -> list[str]:
    def make() -> str:
        return context.faker.sentence(nb_words=3).rstrip(".")

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.PRODUCT_NAME])


def _short_text(context: ProviderContext, n: int) -> list[str]:
    def make() -> str:
        return context.faker.sentence(nb_words=6).rstrip(".")

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.SHORT_TEXT])


def _description(context: ProviderContext, n: int) -> list[str]:
    def make() -> str:
        return context.faker.paragraph(nb_sentences=2)

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.DESCRIPTION])


def _paragraph(context: ProviderContext, n: int) -> list[str]:
    def make() -> str:
        return context.faker.paragraph(nb_sentences=4)

    return _sample_pool(context, n, make, _POOL_SIZES[SemanticType.PARAGRAPH])


def _uuid_value(context: ProviderContext, n: int) -> list[str]:
    """UUID4 from the seeded generator, so runs stay reproducible."""
    raw = context.rng.integers(0, 2**32, size=(n, 4), dtype=np.uint32)
    values: list[str] = []
    for row in raw:
        as_int = int(row[0]) << 96 | int(row[1]) << 64 | int(row[2]) << 32 | int(row[3])
        values.append(str(uuid.UUID(int=as_int, version=4)))
    return values


def _isbn(context: ProviderContext, n: int) -> list[str]:
    """ISBN-13-shaped and unique by construction; 1000 rows would collide otherwise."""
    limit = context.max_length or 20

    def make(index: int) -> str:
        registrant = 10_000 + (index % 90_000)
        publication = context.rng.integers(0, 1000)
        checksum = (index * 7) % 10
        return f"978-{index % 10}-{registrant}-{publication:03d}-{checksum}"[:limit]

    return _distinct(context, n, make) if context.unique else [make(i) for i in range(n)]


def _license_number(context: ProviderContext, n: int) -> list[str]:
    limit = context.max_length or 20
    letters = np.array(list("ABCDEFGHJKLMNPRSTUVWXYZ"))

    def make(index: int) -> str:
        picks = context.rng.choice(letters, size=4)
        return f"{picks[0]}{picks[1]}-{index:05d}-{picks[2]}{picks[3]}"[:limit]

    return _distinct(context, n, make) if context.unique else [make(i) for i in range(n)]


def _code(context: ProviderContext, n: int) -> list[str]:
    limit = context.max_length or 8

    def make(index: int) -> str:
        return f"{index:0{min(limit, 8)}d}"[:limit]

    if context.unique:
        return _distinct(context, n, make)
    values = context.rng.integers(0, 10 ** min(limit, 8), size=n)
    return [f"{v:0{min(limit, 8)}d}"[:limit] for v in values]


def _time_range_text(context: ProviderContext, n: int) -> list[str]:
    """Formatted opening hours such as "11:00 AM - 10:00 PM"."""
    opens = context.rng.integers(6, 12, size=n)
    closes = context.rng.integers(17, 24, size=n)

    def fmt(hour: int) -> str:
        suffix = "AM" if hour < 12 else "PM"
        display = hour if 1 <= hour <= 12 else abs(hour - 12) or 12
        return f"{display}:00 {suffix}"

    return [f"{fmt(int(o))} - {fmt(int(c))}" for o, c in zip(opens, closes, strict=True)]


#: Semantic type -> provider. Anything absent falls back to short text.
PROVIDERS: dict[SemanticType, Provider] = {
    SemanticType.PERSON_FIRST_NAME: _first_name,
    SemanticType.PERSON_LAST_NAME: _last_name,
    SemanticType.PERSON_FULL_NAME: _full_name,
    SemanticType.EMAIL: _email,
    SemanticType.USERNAME: _username,
    SemanticType.PHONE: _phone,
    SemanticType.GENDER: _from_vocabulary(_GENDERS),
    SemanticType.STREET_ADDRESS: _street_address,
    SemanticType.CITY: _city,
    SemanticType.STATE: _state,
    SemanticType.COUNTRY: _country,
    SemanticType.POSTAL_CODE: _postal_code,
    SemanticType.COMPANY_NAME: _company_name,
    SemanticType.DEPARTMENT_NAME: _from_vocabulary(_DEPARTMENTS),
    SemanticType.JOB_TITLE: _job_title,
    SemanticType.INDUSTRY: _from_vocabulary(_INDUSTRIES),
    SemanticType.URL: _url,
    SemanticType.GENRE: _from_vocabulary(_GENRES),
    SemanticType.LANGUAGE: _from_vocabulary(_LANGUAGES),
    SemanticType.PRODUCT_NAME: _product_name,
    SemanticType.TITLE: _title,
    SemanticType.DESCRIPTION: _description,
    SemanticType.PARAGRAPH: _paragraph,
    SemanticType.SHORT_TEXT: _short_text,
    SemanticType.UUID_VALUE: _uuid_value,
    SemanticType.ISBN: _isbn,
    SemanticType.LICENSE_NUMBER: _license_number,
    SemanticType.CODE: _code,
    SemanticType.TIME_RANGE_TEXT: _time_range_text,
}


def generate_values(context: ProviderContext, n: int) -> list[Any]:
    """Produce ``n`` values for a column, by semantic type."""
    provider = PROVIDERS.get(context.plan.semantic_type, _short_text)
    values = provider(context, n)

    # A VARCHAR(n) column is a hard limit; truncate rather than fail validation.
    if context.max_length is not None:
        values = [
            v[: context.max_length] if isinstance(v, str) and len(v) > context.max_length else v
            for v in values
        ]
    return values
