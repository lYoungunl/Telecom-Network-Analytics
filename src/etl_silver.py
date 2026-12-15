"""
ETL Silver Layer: очистка и нормализация всех источников.
Читает bronze/raw, пишет Parquet в data/silver/.
"""
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
BRONZE = BASE_DIR / "data" / "bronze"
RAW = BASE_DIR / "data" / "raw"
SILVER = BASE_DIR / "data" / "silver"
SILVER.mkdir(parents=True, exist_ok=True)


def process_telecom() -> pd.DataFrame:
    """Телеком-данные: timestamp -> datetime, проверка типов."""
    df = pd.read_csv(RAW / "Telecom_Network_Data_Data_Engineer.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["tower_id"] = df["tower_id"].astype(int)
    df["users_connected"] = df["users_connected"].astype(int)
    df["congestion"] = df["congestion"].astype(int)
    df["weather"] = df["weather"].astype(str).str.strip()
    # Удаляем полные дубликаты
    df = df.drop_duplicates()
    df = df.sort_values(["tower_id", "timestamp"]).reset_index(drop=True)
    out = SILVER / "telecom_silver.parquet"
    df.to_parquet(out, index=False)
    print(f"[telecom] {len(df)} строк -> {out.name}")
    return df


def process_weather() -> pd.DataFrame:
    """Погода: JSON -> DataFrame, time -> datetime."""
    with open(BRONZE / "weather_moscow_2025_01.json", encoding="utf-8") as f:
        data = json.load(f)
    hourly = data["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.drop_duplicates(subset=["time"])
    df = df.sort_values("time").reset_index(drop=True)
    out = SILVER / "weather_silver.parquet"
    df.to_parquet(out, index=False)
    print(f"[weather] {len(df)} строк -> {out.name}")
    return df


def process_news() -> pd.DataFrame:
    """Новости GDELT: парсим DATE и V2Tone (6 чисел через запятую)."""
    df = pd.read_csv(BRONZE / "news_moscow_2025_01.csv")
    # DATE в формате YYYYMMDDHHMMSS
    df["event_time"] = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d%H%M%S", errors="coerce")
    # V2Tone: "tone,positive,negative,polarity,activity,selfref"
    tone_cols = ["tone", "positive", "negative", "polarity", "activity", "selfref"]
    tone_split = df["V2Tone"].astype(str).str.split(",", expand=True)
    for i, col in enumerate(tone_cols):
        df[col] = pd.to_numeric(tone_split[i], errors="coerce")
    df["date"] = df["event_time"].dt.date.astype(str)
    # Оставляем нужные колонки
    keep = ["event_time", "date", "SourceCommonName", "DocumentIdentifier", "tone", "positive", "negative", "polarity"]
    df = df[keep].drop_duplicates(subset=["DocumentIdentifier"])
    df = df.sort_values("event_time").reset_index(drop=True)
    out = SILVER / "news_silver.parquet"
    df.to_parquet(out, index=False)
    print(f"[news] {len(df)} строк -> {out.name}")
    return df


def process_accidents() -> pd.DataFrame:
    """ДТП: JSON -> DataFrame, date -> datetime."""
    with open(BRONZE / "traffic_accidents_moscow_2025_01.json", encoding="utf-8") as f:
        records = json.load(f)
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    out = SILVER / "accidents_silver.parquet"
    df.to_parquet(out, index=False)
    print(f"[accidents] {len(df)} строк -> {out.name}")
    return df


def run_silver():
    print("=== SILVER LAYER ===")
    process_telecom()
    process_weather()
    process_news()
    process_accidents()
    print("=== SILVER DONE ===")


if __name__ == "__main__":
    run_silver()