"""
ETL Gold Layer: аналитические витрины.
Строит 3 витрины из silver-слоя и сохраняет в data/gold/.
"""
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
SILVER = BASE_DIR / "data" / "silver"
GOLD = BASE_DIR / "data" / "gold"
GOLD.mkdir(parents=True, exist_ok=True)


def build_mart_kpi_hourly(telecom: pd.DataFrame) -> pd.DataFrame:
    """Витрина 1: KPI по вышке и часу."""
    df = telecom.copy()
    df["hour"] = df["timestamp"].dt.floor("h")

    agg = df.groupby(["tower_id", "hour"]).agg(
        avg_users=("users_connected", "mean"),
        max_users=("users_connected", "max"),
        avg_download=("download_speed", "mean"),
        avg_upload=("upload_speed", "mean"),
        avg_latency=("latency", "mean"),
        max_latency=("latency", "max"),
        congestion_share=("congestion", "mean"),
        records=("timestamp", "count"),
    ).reset_index()

    num_cols = agg.select_dtypes(include="number").columns
    agg[num_cols] = agg[num_cols].round(3)
    out = GOLD / "mart_kpi_hourly.parquet"
    agg.to_parquet(out, index=False)
    print(f"[mart_kpi_hourly] {len(agg)} строк -> {out.name}")
    return agg


def build_mart_daily_external(telecom: pd.DataFrame, weather: pd.DataFrame,
                              news: pd.DataFrame, accidents: pd.DataFrame) -> pd.DataFrame:
    """Витрина 2: дневные агрегаты + внешние факторы."""
    # Телеком по дням
    t = telecom.copy()
    t["date"] = t["timestamp"].dt.date.astype(str)
    t_daily = t.groupby("date").agg(
        avg_users=("users_connected", "mean"),
        avg_download=("download_speed", "mean"),
        avg_upload=("upload_speed", "mean"),
        avg_latency=("latency", "mean"),
        congestion_share=("congestion", "mean"),
    ).reset_index()

    # Погода по дням
    w = weather.copy()
    w["date"] = w["time"].dt.date.astype(str)
    w_daily = w.groupby("date").agg(
        avg_temp=("temperature_2m", "mean"),
        total_precip=("precipitation", "sum"),
        total_snow=("snowfall", "sum"),
        avg_wind=("wind_speed_10m", "mean"),
        avg_humidity=("relative_humidity_2m", "mean"),
    ).reset_index()

    # Новости по дням
    n = news.copy()
    n["date"] = n["event_time"].dt.date.astype(str)
    n_daily = n.groupby("date").agg(
        news_count=("DocumentIdentifier", "count"),
        avg_tone=("tone", "mean"),
        avg_polarity=("polarity", "mean"),
    ).reset_index()

    # ДТП
    a = accidents.copy()
    a["date"] = a["date"].dt.date.astype(str)
    a_daily = a[["date", "accidents"]]

    # Джойним всё по date
    mart = t_daily.merge(w_daily, on="date", how="left")
    mart = mart.merge(a_daily, on="date", how="left")
    mart = mart.merge(n_daily, on="date", how="left")

    mart = mart.round(3)
    out = GOLD / "mart_daily_external.parquet"
    mart.to_parquet(out, index=False)
    print(f"[mart_daily_external] {len(mart)} строк -> {out.name}")
    return mart


def build_mart_incidents(telecom: pd.DataFrame) -> pd.DataFrame:
    """Витрина 3: журнал инцидентов (congestion=1 или latency>150)."""
    df = telecom.copy()
    df["hour"] = df["timestamp"].dt.floor("h")
    incidents = df[(df["congestion"] == 1) | (df["latency"] > 150)].copy()
    incidents["incident_type"] = "congestion_or_high_latency"
    incidents = incidents[["hour", "tower_id", "users_connected", "latency",
                           "download_speed", "weather", "congestion", "incident_type"]]
    incidents = incidents.sort_values(["hour", "tower_id"]).reset_index(drop=True)

    out = GOLD / "mart_incidents.parquet"
    incidents.to_parquet(out, index=False)
    print(f"[mart_incidents] {len(incidents)} строк -> {out.name}")
    return incidents


def run_gold():
    print("=== GOLD LAYER ===")
    telecom = pd.read_parquet(SILVER / "telecom_silver.parquet")
    weather = pd.read_parquet(SILVER / "weather_silver.parquet")
    news = pd.read_parquet(SILVER / "news_silver.parquet")
    accidents = pd.read_parquet(SILVER / "accidents_silver.parquet")

    build_mart_kpi_hourly(telecom)
    build_mart_daily_external(telecom, weather, news, accidents)
    build_mart_incidents(telecom)
    print("=== GOLD DONE ===")


if __name__ == "__main__":
    run_gold()