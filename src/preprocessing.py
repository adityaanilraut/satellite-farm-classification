"""
Scan the raw dataset directory tree and produce data/metadata.csv.

Directory layout expected:
    {class_label}/{location_id}/{farm_id}_{year}_{month}_{seq}.tif
    {class_label}/{location_id}/unknown_farm_{number}.tif

Outputs one row per image with columns:
    class_label, location_id, farm_id, year, month, seq, image_path, is_unknown
"""

import re
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

from config import CLASS_NAMES, DATA_DIR, RAW_DATA_DIR

KNOWN_PATTERN = re.compile(
    r"^(?P<farm_id>\d+)_(?P<year>\d{4})_(?P<month>\d{2})_(?P<seq>\d+)\.tif$"
)
UNKNOWN_PATTERN = re.compile(r"^unknown_farm_(?P<number>\d+)\.tif$")


def build_metadata() -> pd.DataFrame:
    rows: list[dict] = []

    for class_name in CLASS_NAMES:
        class_dir = RAW_DATA_DIR / class_name
        if not class_dir.is_dir():
            print(f"WARNING: class directory not found: {class_dir}")
            continue

        for loc_dir in sorted(class_dir.iterdir()):
            if not loc_dir.is_dir():
                continue
            location_id = loc_dir.name

            for tif in sorted(loc_dir.glob("*.tif")):
                fname = tif.name
                m_known = KNOWN_PATTERN.match(fname)
                m_unknown = UNKNOWN_PATTERN.match(fname)

                if m_known:
                    rows.append(
                        {
                            "class_label": class_name,
                            "location_id": location_id,
                            "farm_id": m_known.group("farm_id"),
                            "year": int(m_known.group("year")),
                            "month": int(m_known.group("month")),
                            "seq": int(m_known.group("seq")),
                            "image_path": str(tif.relative_to(RAW_DATA_DIR)),
                            "is_unknown": False,
                        }
                    )
                elif m_unknown:
                    rows.append(
                        {
                            "class_label": class_name,
                            "location_id": location_id,
                            "farm_id": f"unknown_{m_unknown.group('number')}",
                            "year": -1,
                            "month": -1,
                            "seq": -1,
                            "image_path": str(tif.relative_to(RAW_DATA_DIR)),
                            "is_unknown": True,
                        }
                    )
                else:
                    print(f"WARNING: unrecognised filename: {tif}")

    df = pd.DataFrame(rows)
    return df


def add_image_dimensions(df: pd.DataFrame) -> pd.DataFrame:
    """Add width / height from a single image per location (all same size)."""
    dims: dict[str, tuple[int, int]] = {}
    for loc_id in df["location_id"].unique():
        sample_path = df.loc[df["location_id"] == loc_id, "image_path"].iloc[0]
        img = Image.open(RAW_DATA_DIR / sample_path)
        dims[loc_id] = img.size  # (width, height)

    df["img_width"] = df["location_id"].map(lambda x: dims[x][0])
    df["img_height"] = df["location_id"].map(lambda x: dims[x][1])
    return df


def validate(df: pd.DataFrame) -> None:
    known = df[~df["is_unknown"]]
    n_images = len(df)
    n_known = len(known)
    n_unknown = df["is_unknown"].sum()
    n_farm_ids = known["farm_id"].nunique()
    n_locations = df["location_id"].nunique()

    print(f"Total images:      {n_images:,}")
    print(f"  known:           {n_known:,}")
    print(f"  unknown:         {n_unknown:,}")
    print(f"Unique farm_ids:   {n_farm_ids:,}")
    print(f"Unique locations:  {n_locations:,}")
    print(f"\nClass distribution (known images):")
    print(known["class_label"].value_counts().to_string())

    print(f"\nClass distribution (unique farm_id × location × class):")
    samples = (
        known.groupby(["class_label", "location_id", "farm_id"])
        .size()
        .reset_index(name="n_images")
    )
    print(samples["class_label"].value_counts().to_string())
    print(f"\nTotal samples (farm_id groups): {len(samples):,}")

    dups = known.duplicated(subset=["class_label", "location_id", "farm_id", "year", "month"], keep=False)
    if dups.any():
        print(f"\nWARNING: {dups.sum()} duplicate (farm_id, year, month) entries found")
    else:
        print("\nNo duplicate (farm_id, year, month) entries — good.")

    overlap = (
        df.groupby("location_id")["class_label"]
        .nunique()
        .reset_index(name="n_classes")
    )
    multi = overlap[overlap["n_classes"] > 1]
    print(f"\nLocations appearing in multiple classes: {len(multi)}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Scanning dataset …")
    df = build_metadata()
    print("Adding image dimensions …")
    df = add_image_dimensions(df)
    print("Validating …\n")
    validate(df)

    df.to_csv(DATA_DIR / "metadata.csv", index=False)
    print(f"\nSaved → {DATA_DIR / 'metadata.csv'}")


if __name__ == "__main__":
    main()
