"""CSV and ZIP export, and the dataset metadata models. No database required."""

from __future__ import annotations

import datetime as dt
import io
import json
import zipfile
from decimal import Decimal

import pandas as pd
import pytest

from app.db.export import (
    MANIFEST_NAME,
    NORMALIZED_DDL_NAME,
    ORIGINAL_DDL_NAME,
    build_manifest,
    build_zip,
    csv_filename,
    frame_to_csv,
    zip_filename,
)
from app.models.dataset import (
    ColumnMeta,
    DatasetMeta,
    DatasetStatus,
    TableMeta,
    new_dataset_id,
    slugify,
)


@pytest.fixture
def dataset() -> DatasetMeta:
    return DatasetMeta(
        dataset_id="ds_shop_abc12345",
        display_name="A small shop",
        schema_name="ds_shop_abc12345",
        domain="retail",
        source_filename="shop.ddl",
        source_ddl="CREATE TABLE customers (id INT);",
        normalized_ddl='CREATE TABLE "ds_shop_abc12345"."customers" ("id" INTEGER);',
        source_dialect="mysql",
        user_prompt="Generate realistic shop data.",
        parameters={"base_rows": 100, "seed": 42},
        status=DatasetStatus.READY,
        created_at=dt.datetime(2026, 1, 2, 3, 4, 5),
        tables=[
            TableMeta(
                table_name="customers",
                ordinal=0,
                row_count=2,
                columns=[
                    ColumnMeta(
                        name="id",
                        pg_type="INTEGER",
                        nullable=False,
                        is_primary_key=True,
                    ),
                    ColumnMeta(
                        name="name",
                        pg_type="VARCHAR(50)",
                        semantic_type="PERSON_FULL_NAME",
                    ),
                ],
            ),
            TableMeta(
                table_name="orders",
                ordinal=1,
                row_count=3,
                columns=[
                    ColumnMeta(name="id", pg_type="INTEGER", is_primary_key=True),
                    ColumnMeta(
                        name="customer_id",
                        pg_type="INTEGER",
                        references="customers.id",
                    ),
                ],
            ),
        ],
    )


@pytest.fixture
def frames() -> dict[str, pd.DataFrame]:
    return {
        "customers": pd.DataFrame(
            {"id": [1, 2], "name": ["Ana Petrosyan", None]}, dtype=object
        ),
        "orders": pd.DataFrame(
            {
                "id": [1, 2, 3],
                "customer_id": [1, 1, 2],
                "total": [Decimal("10.50"), Decimal("3.00"), None],
            },
            dtype=object,
        ),
    }


# --------------------------------------------------------------------------- #
# Identifiers
# --------------------------------------------------------------------------- #


def test_slugify_produces_identifier_safe_text() -> None:
    assert slugify("Restaurant Orders!") == "restaurant_orders"
    assert slugify("  hr  ") == "hr"
    assert slugify("!!!") == ""
    assert len(slugify("x" * 100)) <= 24


def test_dataset_ids_are_readable_and_unique() -> None:
    first = new_dataset_id(domain="library")
    second = new_dataset_id(domain="library")

    assert first.startswith("ds_library_")
    assert first != second
    # Must be a legal PostgreSQL identifier: no leading digit, within 63 bytes.
    assert not first[0].isdigit()
    assert len(first) <= 63


def test_dataset_id_falls_back_to_the_filename() -> None:
    assert new_dataset_id(domain="", filename="company_employee_schema.ddl").startswith(
        "ds_company_employee_sche"
    )


def test_dataset_id_has_a_last_resort_name() -> None:
    assert new_dataset_id(domain="", filename="").startswith("ds_dataset_")


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #


def test_csv_round_trips_through_pandas(frames) -> None:
    data = frame_to_csv(frames["customers"])
    restored = pd.read_csv(io.BytesIO(data))

    assert list(restored.columns) == ["id", "name"]
    assert len(restored) == 2
    assert restored["name"].iloc[0] == "Ana Petrosyan"


def test_nulls_export_as_empty_not_as_the_word_nan(frames) -> None:
    text = frame_to_csv(frames["customers"]).decode()
    assert "nan" not in text.lower()
    assert text.strip().splitlines()[-1] == "2,"


def test_decimals_keep_their_exact_value(frames) -> None:
    text = frame_to_csv(frames["orders"]).decode()
    assert "10.50" in text
    assert "3.00" in text


def test_csv_is_utf8(frames) -> None:
    frame = pd.DataFrame({"name": ["Երևան", "Köln"]})
    assert frame_to_csv(frame).decode("utf-8").count("Երևան") == 1


# --------------------------------------------------------------------------- #
# ZIP
# --------------------------------------------------------------------------- #


def _archive(dataset: DatasetMeta, frames: dict[str, pd.DataFrame]) -> zipfile.ZipFile:
    payload = build_zip(dataset, [(name, frames[name]) for name in ("customers", "orders")])
    return zipfile.ZipFile(io.BytesIO(payload))


def test_zip_contains_a_csv_per_table_plus_schemas_and_manifest(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        assert sorted(archive.namelist()) == sorted(
            [
                "customers.csv",
                "orders.csv",
                ORIGINAL_DDL_NAME,
                NORMALIZED_DDL_NAME,
                MANIFEST_NAME,
            ]
        )


def test_zip_preserves_the_original_and_normalized_ddl(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        assert archive.read(ORIGINAL_DDL_NAME).decode() == dataset.source_ddl
        assert archive.read(NORMALIZED_DDL_NAME).decode() == dataset.normalized_ddl


def test_zip_csvs_hold_every_row(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        customers = pd.read_csv(io.BytesIO(archive.read("customers.csv")))
        orders = pd.read_csv(io.BytesIO(archive.read("orders.csv")))
    assert len(customers) == 2
    assert len(orders) == 3


def test_manifest_describes_the_dataset(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        manifest = json.loads(archive.read(MANIFEST_NAME))

    assert manifest["dataset_id"] == "ds_shop_abc12345"
    assert manifest["user_prompt"] == "Generate realistic shop data."
    assert manifest["parameters"]["base_rows"] == 100
    assert manifest["source_dialect"] == "mysql"
    assert manifest["total_rows"] == 5
    assert [t["name"] for t in manifest["tables"]] == ["customers", "orders"]
    assert manifest["tables"][0]["rows"] == 2
    assert manifest["tables"][0]["file"] == "customers.csv"


def test_manifest_records_relationships_and_semantics(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        manifest = json.loads(archive.read(MANIFEST_NAME))

    customers = manifest["tables"][0]["columns"]
    assert customers[0]["primary_key"] is True
    assert customers[1]["semantic_type"] == "PERSON_FULL_NAME"

    orders = manifest["tables"][1]["columns"]
    assert orders[1]["references"] == "customers.id"


def test_manifest_uses_actual_row_counts_not_recorded_ones(dataset) -> None:
    """Exporting a truncated frame must report what the archive really holds."""
    manifest = json.loads(build_manifest(dataset, {"customers": 1, "orders": 0}))
    assert manifest["total_rows"] == 1
    assert manifest["tables"][0]["rows"] == 1


def test_tables_are_exported_in_generation_order(dataset, frames) -> None:
    with _archive(dataset, frames) as archive:
        manifest = json.loads(archive.read(MANIFEST_NAME))
    assert [t["name"] for t in manifest["tables"]] == ["customers", "orders"]


def test_zip_omits_missing_schemas_gracefully(frames) -> None:
    bare = DatasetMeta(
        dataset_id="ds_x_1", display_name="x", schema_name="ds_x_1", tables=[]
    )
    payload = build_zip(bare, [("customers", frames["customers"])])
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert ORIGINAL_DDL_NAME not in archive.namelist()
        assert MANIFEST_NAME in archive.namelist()


def test_filenames_are_derived_from_the_dataset(dataset) -> None:
    assert zip_filename(dataset) == "ds_shop_abc12345.zip"
    assert csv_filename(dataset, "orders") == "ds_shop_abc12345_orders.csv"


# --------------------------------------------------------------------------- #
# Metadata model
# --------------------------------------------------------------------------- #


def test_total_rows_sums_the_tables(dataset) -> None:
    assert dataset.total_rows == 5


def test_table_lookup_is_case_insensitive(dataset) -> None:
    assert dataset.table("CUSTOMERS") is not None
    assert dataset.table("missing") is None


def test_label_is_human_readable(dataset) -> None:
    label = dataset.label()
    assert "A small shop" in label
    assert "2 tables" in label
    assert "5 rows" in label
    assert "2026-01-02" in label
