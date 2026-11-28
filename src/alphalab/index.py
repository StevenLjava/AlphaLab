"""Index constituent and weight store.

The loader accepts exported constituent/weight tables:

* ``constituents/p03473_{index}_{start}_{end}.csv``  date / code / name / index_code
* ``constituents/p03473_all_2026-11-26.csv``        current snapshot, 4 indices
* ``weights/p03563_{start}_{end}.csv``              index weights
* ``qc/p03473_in_out_counts.csv``                   in/out counts per rebalance
* ``derived/p03473_all_2016-06-30_2026-11-26.csv``  concatenated members (rebuildable)

The membership panel is a **date x asset boolean mask**, forward-filled from
semi-annual snapshots (index changes only happen twice a year).  We never
back-fill before the first snapshot, so there is no look-ahead.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from alphalab.config import CURATED_DIR, IFIND_SOURCE, LEGACY_DIR
from alphalab.data.store import read_table, write_table

INDEX_NAMES = {
    "000016.SH": "上证50",
    "000300.SH": "沪深300",
    "000905.SH": "中证500",
    "000852.SH": "中证1000",
}
INDEX_CODES = list(INDEX_NAMES)


def _normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["code"] = df["code"].astype(str)
    df["asset"] = df["code"]
    return df.dropna(subset=["date", "code"])


def load_members(source: Path = IFIND_SOURCE) -> pd.DataFrame:
    """Load p03473 long table (prefer the concatenated derived file)."""
    source = Path(source)
    derived = source / "derived" / "p03473_all_2016-06-30_2026-11-26.csv"
    if derived.exists():
        df = pd.read_csv(derived, encoding="utf-8-sig")
    else:
        frames = []
        for f in sorted((source / "constituents").glob("p03473_0*.csv")):
            frames.append(pd.read_csv(f, encoding="utf-8-sig"))
        snap = source / "constituents" / "p03473_all_2026-11-26.csv"
        if snap.exists():
            frames.append(pd.read_csv(snap, encoding="utf-8-sig"))
        if not frames:
            return pd.DataFrame(columns=["index_code", "date", "asset", "name"])
        df = pd.concat(frames, ignore_index=True)
    df = _normalise(df)
    df = df[df["index_code"].isin(INDEX_CODES)]
    df = df.drop_duplicates(["index_code", "date", "asset"]).sort_values(["index_code", "date", "asset"])
    return df[["index_code", "date", "asset", "name"]].reset_index(drop=True)


WEIGHT_FILES = (
    "weights/p03563_2026-06-30_2026-11-26.csv",
    "weights/p03563_2016-06-30_2025-12-31.csv",
)


def load_weights(source: Path = IFIND_SOURCE) -> pd.DataFrame:
    """Merge the two weight exports into one long table."""
    frames = []
    for filename in WEIGHT_FILES:
        path = Path(source) / filename
        if not path.exists():
            continue
        df = pd.read_csv(path, encoding="utf-8-sig")
        if "thscode" in df.columns and "code" not in df.columns:
            df = df.rename(columns={"thscode": "code"})
        if "code" not in df.columns and "asset" in df.columns:
            df["code"] = df["asset"]
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["asset"] = df["code"].astype(str)
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce")
        if "name" not in df.columns:
            df["name"] = None
        frames.append(df[["index_code", "date", "asset", "name", "weight"]])

    if not frames:
        return pd.DataFrame(columns=["index_code", "date", "asset", "name", "weight"])
    out = pd.concat(frames, ignore_index=True)
    out = out[out["index_code"].isin(INDEX_CODES)].dropna(subset=["date", "asset", "weight"])
    out = out.sort_values(["index_code", "date", "asset"]).drop_duplicates(
        ["index_code", "date", "asset"], keep="last"
    )

    # fill names from the local stock table when the export omitted them
    try:
        names = read_table(LEGACY_DIR / "stocks.parquet").set_index("asset")["name"]
        out["name"] = out["name"].fillna(out["asset"].map(names))
    except Exception:  # noqa: BLE001
        pass
    return out.reset_index(drop=True)


def _members_frame() -> pd.DataFrame:
    """Prefer the repaired parquet store; fall back to raw CSV."""
    path = CURATED_DIR / "index_members.parquet"
    if path.exists():
        return read_table(path)
    return load_members()


def load_qc(source: Path = IFIND_SOURCE) -> pd.DataFrame:
    path = Path(source) / "qc" / "p03473_in_out_counts.csv"
    if not path.exists():
        return pd.DataFrame(columns=["index_code", "date", "in", "out"])
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df.sort_values(["index_code", "date"]).reset_index(drop=True)


def membership_mask(index_code: str, calendar: pd.DatetimeIndex, assets: list[str]) -> pd.DataFrame:
    """Date x asset boolean mask, ffilled from semi-annual snapshots."""
    members = _members_frame()
    sub = members[members["index_code"] == index_code]
    if sub.empty:
        return pd.DataFrame(False, index=calendar, columns=assets)

    snapshots = sorted(sub["date"].unique())
    wide = pd.DataFrame(False, index=pd.DatetimeIndex(snapshots), columns=assets)
    for dt, grp in sub.groupby("date"):
        cols = [a for a in grp["asset"].unique() if a in wide.columns]
        if cols:
            wide.loc[dt, cols] = True

    full_index = wide.index.union(calendar)
    wide = wide.reindex(index=full_index).ffill().reindex(calendar)
    return wide.fillna(False).astype(bool)


def index_union_assets(index_code: str) -> list[str]:
    members = _members_frame()
    sub = members[members["index_code"] == index_code]
    return sorted(sub["asset"].unique())


def first_snapshot(index_code: str) -> pd.Timestamp:
    members = _members_frame()
    sub = members[members["index_code"] == index_code]
    return pd.Timestamp(sub["date"].min()) if len(sub) else pd.Timestamp("1900-01-01")


def build_store(source: Path = IFIND_SOURCE, out: Path = CURATED_DIR) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    members = load_members(source)
    weights = load_weights(source)
    qc = load_qc(source)

    # repair the one missing 000905 row on 2018-12-28 using the weight export
    name_map = read_table(LEGACY_DIR / "stocks.parquet").set_index("asset")["name"].to_dict()
    extra = []
    for (idx, dt), grp in weights.groupby(["index_code", "date"]):
        have = set(members[(members["index_code"] == idx) & (members["date"] == dt)]["asset"])
        for code in set(grp["asset"]) - have:
            extra.append({"index_code": idx, "date": dt, "asset": code, "name": name_map.get(code, code)})
    if extra:
        members = pd.concat([members, pd.DataFrame(extra)], ignore_index=True)
        members = members.drop_duplicates(["index_code", "date", "asset"]).sort_values(
            ["index_code", "date", "asset"]
        ).reset_index(drop=True)

    write_table(members, out / "index_members.parquet")
    write_table(weights, out / "index_weights.parquet")
    write_table(qc, out / "index_constituent_changes.parquet")
    manifest = {
        "source": str(source),
        "indices": INDEX_NAMES,
        "members_rows": int(len(members)),
        "dates": int(members["date"].nunique()),
        "assets": int(members["asset"].nunique()),
        "weights_rows": int(len(weights)),
        "weights_dates": [str(d.date()) for d in sorted(weights["date"].unique())] if len(weights) else [],
        "qc_rows": int(len(qc)),
        "repaired_members": int(len(extra)),
    }
    (out / "index_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def validate(source: Path = IFIND_SOURCE) -> dict:
    members = _members_frame()
    weights = load_weights(source)
    qc = load_qc(source)
    local = set(read_table(LEGACY_DIR / "stocks.parquet")["asset"])
    codes = set(members["asset"])
    out = {
        "rows": int(len(members)),
        "assets": int(len(codes)),
        "missing_in_local": sorted(codes - local),
        "per_index": {},
        "weights": {},
        "qc_mismatch": {},
        "duplicates": int(members.duplicated(["index_code", "date", "asset"]).sum()),
    }
    for idx in INDEX_CODES:
        sub = members[members["index_code"] == idx]
        counts = sub.groupby("date").size()
        out["per_index"][idx] = {
            "dates": int(sub["date"].nunique()),
            "min": int(counts.min()) if len(counts) else 0,
            "max": int(counts.max()) if len(counts) else 0,
            "bad_dates": {str(k.date()): int(v) for k, v in counts.items() if v != counts.mode().iloc[0]},
        }

    for idx in INDEX_CODES:
        for dt in sorted(weights["date"].unique()) if len(weights) else []:
            mem = set(members[(members["index_code"] == idx) & (members["date"] == dt)]["asset"])
            w = weights[(weights["index_code"] == idx) & (weights["date"] == dt)]
            out["weights"][f"{idx}@{pd.Timestamp(dt).date()}"] = {
                "members": len(mem),
                "weights": int(len(w)),
                "weight_sum": round(float(w["weight"].sum()), 3) if len(w) else None,
                "not_in_members": len(set(w["asset"]) - mem),
            }

    for idx in INDEX_CODES:
        sub = members[members["index_code"] == idx].sort_values("date")
        dates = sorted(sub["date"].unique())
        rows = []
        for prev, cur in zip(dates[:-1], dates[1:]):
            a = set(sub[sub["date"] == prev]["asset"])
            b = set(sub[sub["date"] == cur]["asset"])
            rows.append({"date": cur, "in_calc": len(b - a), "out_calc": len(a - b)})
        calc = pd.DataFrame(rows)
        q = qc[qc["index_code"] == idx][["date", "in", "out"]]
        merged = calc.merge(q, on="date", suffixes=("_calc", "_qc"))
        bad = merged[(merged["in_calc"] != merged["in"]) | (merged["out_calc"] != merged["out"])]
        out["qc_mismatch"][idx] = int(len(bad))
    return out
