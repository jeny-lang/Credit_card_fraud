"""Command-line arguments and logging for the fraud detection experiment."""
import argparse
import logging
import sys
from pathlib import Path
import yaml
from src.utils import load_config, run_experiment

ROOT = Path(__file__).resolve().parent


def setup_logging(level, log_file):
    Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=getattr(logging, level.upper()),
                        format="%(asctime)s %(levelname)s %(message)s", force=True,
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, mode="w", encoding="utf-8")])


def main(argv=None):
    parser = argparse.ArgumentParser(description="Credit Card Fraud: DE, Grid и Random для LightGBM")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/de_lgbm.yaml")
    parser.add_argument("--method", choices=["de", "grid", "random", "all"], default="all")
    parser.add_argument("--output", type=Path, help="Отдельная папка артефактов")
    parser.add_argument("--download-data", action="store_true", help="Скачать открытый датасет из зеркала TensorFlow, если CSV отсутствует")
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
        output = args.output.resolve() if args.output else (ROOT / config["logging"]["file"]).parent
        setup_logging(config["logging"]["level"], output / "run.log")
        run_experiment(config, args.method, output, args.download_data)
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.exit(2, f"Ошибка: {exc}\n")


if __name__ == "__main__":
    main()
