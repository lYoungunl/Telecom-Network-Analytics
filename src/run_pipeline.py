"""
Оркестратор pipeline: silver -> quality -> gold.
Запуск одной командой: python src/run_pipeline.py
Логирование в logs/pipeline.log.
"""
import logging
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
LOGS = BASE_DIR / "logs"
LOGS.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(LOGS / "pipeline.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)

# Импортируем модули
sys.path.insert(0, str(BASE_DIR / "src"))
from etl_silver import run_silver
from quality_checks import run_quality
from etl_gold import run_gold


def main():
    logging.info("=== PIPELINE START ===")
    t0 = time.time()

    stages = [
        ("SILVER", run_silver),
        ("QUALITY", run_quality),
        ("GOLD", run_gold),
    ]

    for name, func in stages:
        logging.info(f"--- Stage: {name} ---")
        try:
            func()
            logging.info(f"Stage {name} OK")
        except Exception as e:
            logging.error(f"Stage {name} FAILED: {e}", exc_info=True)
            sys.exit(1)

    elapsed = time.time() - t0
    logging.info(f"=== PIPELINE DONE in {elapsed:.2f}s ===")


if __name__ == "__main__":
    main()