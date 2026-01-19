import sqlite3
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ecoperceiver.constants import EC_PREDICTORS, EC_TARGETS


def _table_exists(conn: sqlite3.Connection, table_name: str) -> bool:
    query = "SELECT name FROM sqlite_master WHERE type='table' AND name=?;"
    return conn.execute(query, (table_name,)).fetchone() is not None


def _safe_read_sql(conn: sqlite3.Connection, query: str) -> pd.DataFrame:
    return pd.read_sql_query(query, conn)


def collect_dataset_metrics(
    data_dir: Path,
    sample_limit: Optional[int] = None,
) -> Dict[str, object]:
    data_dir = Path(data_dir)
    db_path = data_dir / "carbonsense_v2.sql"
    if not db_path.exists():
        raise FileNotFoundError(f"Missing database: {db_path}")

    with sqlite3.connect(db_path) as conn:
        tables = {
            "ec_data": _table_exists(conn, "ec_data"),
            "modis_data": _table_exists(conn, "modis_data"),
            "phenocam_data": _table_exists(conn, "phenocam_data"),
            "site_data": _table_exists(conn, "site_data"),
        }
        if not tables["ec_data"]:
            raise ValueError("Database is missing required table: ec_data")

        limit_clause = f"LIMIT {int(sample_limit)}" if sample_limit else ""
        ec_df = _safe_read_sql(
            conn,
            f"SELECT id, site, timestamp, {', '.join(EC_PREDICTORS + EC_TARGETS)} FROM ec_data {limit_clause};",
        )

        metrics: Dict[str, object] = {
            "tables": tables,
            "num_rows": int(ec_df.shape[0]),
            "num_sites": int(ec_df["site"].nunique()),
            "sites": sorted(ec_df["site"].unique().tolist()),
        }

        rows_per_site = ec_df["site"].value_counts().rename_axis("site").reset_index(name="rows")
        metrics["rows_per_site"] = rows_per_site

        predictors = list(EC_PREDICTORS)
        targets = list(EC_TARGETS)
        metrics["predictor_missing_ratio"] = ec_df[predictors].isna().mean().sort_values(ascending=False)
        metrics["target_missing_ratio"] = ec_df[targets].isna().mean().sort_values(ascending=False)

        target_stats = ec_df[targets].describe(percentiles=[0.25, 0.5, 0.75]).T
        metrics["target_stats"] = target_stats

        try:
            ts = pd.to_datetime(ec_df["timestamp"], errors="coerce")
            metrics["time_range"] = (ts.min(), ts.max())
        except Exception:
            metrics["time_range"] = (None, None)

        if tables["modis_data"]:
            modis_rows = conn.execute("SELECT COUNT(*) FROM modis_data;").fetchone()[0]
            metrics["modis_rows"] = int(modis_rows)
            metrics["modis_coverage"] = float(modis_rows / max(metrics["num_rows"], 1))
        else:
            metrics["modis_rows"] = 0
            metrics["modis_coverage"] = 0.0

        if tables["phenocam_data"]:
            phenocam_rows = conn.execute("SELECT COUNT(*) FROM phenocam_data;").fetchone()[0]
            phenocam_with_files = conn.execute(
                "SELECT COUNT(*) FROM phenocam_data WHERE files IS NOT NULL AND TRIM(files) <> '';"
            ).fetchone()[0]
            metrics["phenocam_rows"] = int(phenocam_rows)
            metrics["phenocam_with_files"] = int(phenocam_with_files)
            metrics["phenocam_coverage"] = float(phenocam_with_files / max(metrics["num_rows"], 1))
        else:
            metrics["phenocam_rows"] = 0
            metrics["phenocam_with_files"] = 0
            metrics["phenocam_coverage"] = 0.0

        return metrics


def validate_modality_availability(
    data_dir: Path,
    use_modis: bool,
    use_phenocam: bool,
) -> Tuple[bool, bool, Dict[str, str]]:
    data_dir = Path(data_dir)
    db_path = data_dir / "carbonsense_v2.sql"
    warnings: Dict[str, str] = {}

    if not db_path.exists():
        warnings["db"] = f"Missing database: {db_path}"
        return False, False, warnings

    with sqlite3.connect(db_path) as conn:
        has_modis = _table_exists(conn, "modis_data")
        has_pheno = _table_exists(conn, "phenocam_data")

        if use_modis and not has_modis:
            warnings["modis"] = "modis_data table is missing, disabling MODIS."
            use_modis = False

        if use_phenocam and not has_pheno:
            warnings["phenocam"] = "phenocam_data table is missing, disabling phenocam."
            use_phenocam = False

        if use_phenocam:
            missing_files = conn.execute(
                "SELECT COUNT(*) FROM phenocam_data WHERE files IS NULL OR TRIM(files) = '';"
            ).fetchone()[0]
            if missing_files > 0:
                warnings["phenocam_files"] = "Found empty phenocam file entries, disabling phenocam."
                use_phenocam = False

    return use_modis, use_phenocam, warnings
