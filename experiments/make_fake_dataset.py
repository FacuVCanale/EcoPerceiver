import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image

from ecoperceiver.constants import EC_PREDICTORS, EC_TARGETS, IGBP_CODES


def _create_tables(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    predictor_cols = ", ".join([f"{col} REAL" for col in EC_PREDICTORS])
    target_cols = ", ".join([f"{col} REAL" for col in EC_TARGETS])
    cur.execute(
        f"""
        CREATE TABLE IF NOT EXISTS ec_data (
            id INTEGER PRIMARY KEY,
            site TEXT,
            timestamp TEXT,
            {predictor_cols},
            {target_cols}
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS modis_data (
            row_id INTEGER,
            data BLOB
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS phenocam_data (
            row_id INTEGER,
            files TEXT
        );
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS site_data (
            site TEXT PRIMARY KEY,
            lat REAL,
            lon REAL,
            elev REAL,
            igbp TEXT
        );
        """
    )
    conn.commit()


def _make_image(path: Path, size: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    img = (rng.random((size, size, 3)) * 255).astype(np.uint8)
    Image.fromarray(img, mode="RGB").save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a fake CarbonSense-like dataset.")
    parser.add_argument("--output_dir", default="data/fake_carbonsense", type=str)
    parser.add_argument("--num_sites", default=2, type=int)
    parser.add_argument("--rows_per_site", default=40, type=int)
    parser.add_argument("--with_images", action="store_true")
    parser.add_argument("--image_size", default=32, type=int)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "phenocam").mkdir(parents=True, exist_ok=True)

    db_path = output_dir / "carbonsense_v2.sql"
    if db_path.exists():
        db_path.unlink()

    with sqlite3.connect(db_path) as conn:
        _create_tables(conn)
        cur = conn.cursor()

        site_names = [f"FAKE-{i:02d}" for i in range(args.num_sites)]
        site_rows = []
        for site in site_names:
            lat = rng.uniform(-70, 70)
            lon = rng.uniform(-160, 160)
            elev = rng.uniform(0, 3000)
            igbp = rng.choice(IGBP_CODES)
            site_rows.append((site, float(lat), float(lon), float(elev), igbp))
        cur.executemany(
            "INSERT INTO site_data (site, lat, lon, elev, igbp) VALUES (?, ?, ?, ?, ?);",
            site_rows,
        )

        row_id = 1
        base_time = datetime(2020, 1, 1)
        ec_rows = []
        modis_rows = []
        phenocam_rows = []

        for site in site_names:
            for i in range(args.rows_per_site):
                ts = (base_time + timedelta(hours=i)).isoformat()
                predictors = rng.normal(size=len(EC_PREDICTORS)).astype(float)
                targets = rng.normal(size=len(EC_TARGETS)).astype(float)
                ec_rows.append((row_id, site, ts, *predictors, *targets))

                modis = rng.normal(size=(9, 8, 8)).astype(np.float32)
                modis_rows.append((row_id, modis.tobytes()))

                if args.with_images:
                    rgb_name = f"{site}_id{row_id}_RGB.png"
                    ir_name = f"{site}_id{row_id}_IR_.png"
                    _make_image(output_dir / "phenocam" / rgb_name, args.image_size, row_id)
                    _make_image(output_dir / "phenocam" / ir_name, args.image_size, row_id + 100000)
                    phenocam_rows.append((row_id, f"{rgb_name},{ir_name}"))

                row_id += 1

        predictor_cols = ", ".join(["id", "site", "timestamp", *EC_PREDICTORS, *EC_TARGETS])
        placeholders = ", ".join(["?"] * (3 + len(EC_PREDICTORS) + len(EC_TARGETS)))
        cur.executemany(
            f"INSERT INTO ec_data ({predictor_cols}) VALUES ({placeholders});",
            ec_rows,
        )
        cur.executemany("INSERT INTO modis_data (row_id, data) VALUES (?, ?);", modis_rows)
        if phenocam_rows:
            cur.executemany("INSERT INTO phenocam_data (row_id, files) VALUES (?, ?);", phenocam_rows)
        conn.commit()

    print(f"Fake dataset created at: {output_dir}")


if __name__ == "__main__":
    main()
