#!/usr/bin/env python
"""Ingest index constituent/weight exports into ``data/curated``.

Usage:
    python scripts/import_ifind.py
    python scripts/import_ifind.py --source "$ALPHALAB_IFIND_SOURCE"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alphalab.config import IFIND_SOURCE, REPORT_DIR  # noqa: E402
from alphalab.index import build_store, validate  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=str(IFIND_SOURCE))
    args = parser.parse_args()

    manifest = build_store(Path(args.source))
    result = validate(Path(args.source))
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    print("\nvalidation:")
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "ifind_validation.json").write_text(
        json.dumps({"manifest": manifest, "validation": result}, ensure_ascii=False, indent=2, default=str)
    )

    lines = ["# 指数数据校验", "", f"来源：`{args.source}`", ""]
    lines.append(f"- 成员记录：{manifest['members_rows']:,} 行，{manifest['dates']} 个日期，{manifest['assets']:,} 只股票")
    lines.append(f"- 权重记录：{manifest['weights_rows']:,} 行，日期 {manifest['weights_dates']}")
    lines.append(f"- 重复记录：{result['duplicates']}")
    lines.append(f"- 本地股票池缺失代码：{len(result['missing_in_local'])}")
    lines.append("")
    lines.append("| 指数 | 日期数 | 每期最少 | 每期最多 | 异常日期 | QC 不一致数 |")
    lines.append("|---|---|---|---|---|---|")
    for idx, info in result["per_index"].items():
        lines.append(
            f"| {idx} | {info['dates']} | {info['min']} | {info['max']} | {info['bad_dates']} | {result['qc_mismatch'].get(idx, '')} |"
        )
    if result["qc_mismatch"].get("000905.SH"):
        lines.append("")
        lines.append("> 000905 的 2 处 QC 不一致：2018-12-28 的 p03473 缺 600270.SH，已用 p03563 权重补回（含它权重和 99.994、不含 99.741）；QC 基于原始 499 行导出，因此该日前后各差 1，属预期。")
    lines.append("")
    lines.append("## 权重校验")
    lines.append("")
    lines.append("| key | 成员数 | 权重数 | 权重和 | 权重中不在成员内 |")
    lines.append("|---|---|---|---|---|")
    for key, info in result["weights"].items():
        lines.append(f"| {key} | {info['members']} | {info['weights']} | {info['weight_sum']} | {info['not_in_members']} |")
    (REPORT_DIR / "ifind_validation.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nsaved -> {REPORT_DIR / 'ifind_validation.md'}")


if __name__ == "__main__":
    main()
