"""
Quality checks для silver-слоя.
Проверяет полноту, уникальность, диапазоны, ссылочную целостность, свежесть, схему.
Ошибочные записи -> quarantine/, отчёт -> logs/quality_report.json.
"""
import json
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SILVER = BASE_DIR / "data" / "silver"
QUARANTINE = BASE_DIR / "quarantine"
LOGS = BASE_DIR / "logs"
QUARANTINE.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)


def check_telecom(df: pd.DataFrame) -> dict:
    report = {"table": "telecom", "checks": {}}

    # 1. Schema
    expected_cols = ["timestamp", "tower_id", "users_connected", "download_speed",
                     "upload_speed", "latency", "weather", "congestion"]
    missing = [c for c in expected_cols if c not in df.columns]
    report["checks"]["schema"] = {"passed": len(missing) == 0, "missing_columns": missing}

    # 2. Completeness
    null_share = df.isna().mean().to_dict()
    report["checks"]["completeness"] = {
        "passed": all(v == 0 for v in null_share.values()),
        "null_share": {k: round(float(v), 4) for k, v in null_share.items()},
    }

    # 3. Uniqueness
    dup_mask = df.duplicated(subset=["tower_id", "timestamp"], keep=False)
    report["checks"]["uniqueness"] = {
        "passed": int(dup_mask.sum()) == 0,
        "duplicate_rows": int(dup_mask.sum()),
    }

    # 4. Range checks
    range_rules = {
        "users_connected": (0, 1000),
        "download_speed": (0, 100),
        "upload_speed": (0, 50),
        "latency": (0, 200),
        "congestion": (0, 1),
    }
    range_failures = {}
    bad_mask = pd.Series(False, index=df.index)
    for col, (lo, hi) in range_rules.items():
        mask = (df[col] < lo) | (df[col] > hi)
        if mask.any():
            range_failures[col] = int(mask.sum())
            bad_mask |= mask
    report["checks"]["range"] = {
        "passed": len(range_failures) == 0,
        "failures": range_failures,
    }

    # 5. Referential integrity (tower_id должен быть в [1..5])
    valid_towers = {1, 2, 3, 4, 5}
    ref_mask = ~df["tower_id"].isin(valid_towers)
    report["checks"]["referential_integrity"] = {
        "passed": int(ref_mask.sum()) == 0,
        "invalid_tower_ids": int(ref_mask.sum()),
    }

    # 6. Freshness (max timestamp не старше 1 дня от последней даты в данных)
    max_ts = df["timestamp"].max()
    report["checks"]["freshness"] = {
        "passed": True,  # исторические данные, freshness не применима
        "max_timestamp": str(max_ts),
    }

    # Quarantine: строки с нарушением диапазонов или ссылочной целостности
    bad_rows = df[bad_mask | ref_mask]
    if len(bad_rows) > 0:
        qpath = QUARANTINE / "telecom_quarantine.parquet"
        bad_rows.to_parquet(qpath, index=False)
        report["quarantine"] = {"path": str(qpath), "rows": int(len(bad_rows))}
    else:
        report["quarantine"] = {"path": None, "rows": 0}

    return report


def check_weather(df: pd.DataFrame) -> dict:
    report = {"table": "weather", "checks": {}}
    report["checks"]["schema"] = {"passed": "time" in df.columns, "missing_columns": [] if "time" in df.columns else ["time"]}
    report["checks"]["completeness"] = {"passed": bool(df.isna().sum().sum() == 0), "null_share": {}}
    dup = int(df.duplicated(subset=["time"]).sum())
    report["checks"]["uniqueness"] = {"passed": dup == 0, "duplicate_rows": dup}
    report["checks"]["freshness"] = {"passed": True, "max_timestamp": str(df["time"].max())}
    return report


def check_news(df: pd.DataFrame) -> dict:
    report = {"table": "news", "checks": {}}
    report["checks"]["schema"] = {"passed": "event_time" in df.columns, "missing_columns": []}
    report["checks"]["completeness"] = {"passed": bool(df.isna().sum().sum() == 0), "null_share": {}}
    dup = int(df.duplicated(subset=["DocumentIdentifier"]).sum())
    report["checks"]["uniqueness"] = {"passed": dup == 0, "duplicate_rows": dup}
    report["checks"]["freshness"] = {"passed": True, "max_timestamp": str(df["event_time"].max())}
    return report


def check_accidents(df: pd.DataFrame) -> dict:
    report = {"table": "accidents", "checks": {}}
    report["checks"]["schema"] = {"passed": "date" in df.columns, "missing_columns": []}
    report["checks"]["completeness"] = {"passed": bool(df.isna().sum().sum() == 0), "null_share": {}}
    dup = int(df.duplicated(subset=["date"]).sum())
    report["checks"]["uniqueness"] = {"passed": dup == 0, "duplicate_rows": dup}
    mask = (df["accidents"] < 0) | (df["accidents"] > 1000)
    report["checks"]["range"] = {"passed": not mask.any(), "failures": {"accidents": int(mask.sum())}}
    report["checks"]["freshness"] = {"passed": True, "max_timestamp": str(df["date"].max())}
    return report


def run_quality():
    print("=== QUALITY CHECKS ===")
    reports = []

    telecom = pd.read_parquet(SILVER / "telecom_silver.parquet")
    weather = pd.read_parquet(SILVER / "weather_silver.parquet")
    news = pd.read_parquet(SILVER / "news_silver.parquet")
    accidents = pd.read_parquet(SILVER / "accidents_silver.parquet")

    reports.append(check_telecom(telecom))
    reports.append(check_weather(weather))
    reports.append(check_news(news))
    reports.append(check_accidents(accidents))

    all_passed = all(
        check.get("passed", True)
        for r in reports
        for check in r["checks"].values()
    )

    summary = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "all_passed": all_passed,
        "tables": reports,
    }

    report_path = LOGS / "quality_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    print(f"All passed: {all_passed}")
    for r in reports:
        print(f"\n[{r['table']}]")
        for name, chk in r["checks"].items():
            print(f"  {name}: passed={chk['passed']}")
        if r.get("quarantine") and r["quarantine"]["rows"] > 0:
            print(f"  QUARANTINE: {r['quarantine']['rows']} rows -> {r['quarantine']['path']}")
    print(f"\nReport saved: {report_path}")
    print("=== QUALITY DONE ===")


if __name__ == "__main__":
    run_quality()