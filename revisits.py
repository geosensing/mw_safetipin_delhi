"""Compare archive frames across periods, before linking any audit outcomes."""

import csv
import math
import sys
from datetime import date
from pathlib import Path

import pyarrow.parquet as pq
from pyproj import Geod

from inventory import DEFAULT, inventory, period

EARTH = Geod(ellps="WGS84")


def enrich(root):
    records = {r["uuid"]: r for r in inventory(root)}
    for table, fields in [
        ("metadata_common_attributes", ["lat", "lon", "heading"]),
        ("osm", ["osmid", "name", "snap_dist"]),
        ("segmentation", ["Total", "Road", "Sidewalk", "Street-Light"]),
    ]:
        rows = pq.read_table(
            root / f"{table}.parquet",
            columns=["uuid", *fields],
            filters=[("uuid", "in", list(records))],
        ).to_pylist()
        if len(rows) != len(records) or {r["uuid"] for r in rows} != records.keys():
            raise ValueError(f"Expected one {table} record per photo")
        for row in rows:
            records[row["uuid"]].update(row)
    return list(records.values())


def aligned(a, b):
    angles = [a["heading"], b["heading"]]
    if any(h is None or not 0 <= h <= 360 for h in angles):
        return False
    return abs((angles[0] - angles[1] + 180) % 360 - 180) <= 30


def same_road(a, b):
    return bool(a["osmid"]) and a["osmid"] == b["osmid"]


def candidates(rows):
    late = [r for r in rows if period(r) == "after"]
    if not late:
        return
    for a in rows:
        if period(a) in ("after", "before", "unknown"):
            continue
        _, _, distances = EARTH.inv(
            [a["lon"]] * len(late),
            [a["lat"]] * len(late),
            [b["lon"] for b in late],
            [b["lat"] for b in late],
        )
        for b, distance in zip(late, distances):
            if distance <= 50:
                yield distance, a, b


def nearest(pairs, radius):
    best = {}
    for distance, a, b in pairs:
        if distance <= radius and aligned(a, b) and same_road(a, b):
            key = a["uuid"]
            if key not in best or (distance, b["uuid"]) < best[key][:2]:
                best[key] = (distance, b["uuid"], a, b)
    for key in sorted(best):
        distance, _, a, b = best[key]
        yield distance, a, b


def features(row):
    total = row["Total"]
    if not total or not math.isfinite(total) or total < 0:
        raise ValueError("Invalid frame total")
    result = {}
    for field in ["Road", "Sidewalk", "Street-Light"]:
        count = row[field]
        if count is None or not 0 <= count <= total:
            raise ValueError(f"Invalid {field} pixel count")
        result[field] = round(100 * count / total, 5)
    return result


def describe(distance, a, b):
    record = dict(road=a["name"], osmid=a["osmid"], meters=round(distance, 2))
    for prefix, row in [("early", a), ("late", b)]:
        values = dict(
            id=row["uuid"],
            source=row["source"],
            sequence=row["sequence_id"],
            date=date(row["year"], row["month"], row["day"]),
            heading=row["heading"],
            snap_m=row["snap_dist"],
            **features(row),
        )
        record.update({f"{prefix}_{k}": v for k, v in values.items()})
    return record


if __name__ == "__main__":
    rows = enrich(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT)
    for year in sorted({r["year"] for r in rows if period(r) != "unknown"}):
        group = [r for r in rows if r["year"] == year]
        print(
            year,
            len(group),
            "frames,",
            sum(r["Road"] == 0 for r in group),
            "without detected road",
            file=sys.stderr,
        )
    pairs = list(candidates(rows))
    for radius in (10, 25, 50):
        nearby = {a["uuid"] for d, a, b in pairs if d <= radius}
        matches = list(nearest(pairs, radius))
        print(
            radius,
            "m:",
            len(nearby),
            "nearby,",
            len(matches),
            "aligned on same road",
            file=sys.stderr,
        )
    output = [describe(*pair) for pair in nearest(pairs, 25)]
    if output:
        writer = csv.DictWriter(
            sys.stdout, fieldnames=list(output[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(output)
