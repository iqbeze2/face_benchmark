import argparse
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import config
from benchmark.detection import prepare_faces
from benchmark.embeddings import compute_embeddings
from benchmark.evaluation import evaluate
from benchmark.paths import embeddings_file, model_name
from benchmark.report import build_report, load_metrics, save_metrics


def pending_models(rerun):
    df = load_metrics()
    done = set() if df.empty else set(zip(df["model"], df["dataset"], df["detector"]))
    return [m for m in config.MODELS
            if model_name(m) in rerun
            or any((model_name(m), d, config.DETECTOR) not in done for d in config.DATASETS)]


def run_model(model, rerun):
    name = model_name(model)
    if name in rerun:
        for dataset in config.DATASETS:
            path = embeddings_file(dataset, model, config.DETECTOR)
            if os.path.exists(path):
                os.remove(path)

    print(f"\n{name}: computing embeddings")
    for dataset in config.DATASETS:
        compute_embeddings(dataset, model, config.DETECTOR, config.BATCH_SIZE)

    print(f"{name}: evaluating")
    rows = [evaluate(dataset, model, config.DETECTOR) for dataset in config.DATASETS]
    save_metrics(rows, name, config.DETECTOR)
    for row in rows:
        print(f"  {row['dataset']:>9}: {row['accuracy']:.2f}%")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rerun", nargs="*", default=[], help="models to run again")
    parser.add_argument("--report-only", action="store_true", help="only rebuild table and chart")
    args = parser.parse_args()

    if not args.report_only:
        models = pending_models(args.rerun)
        if not models:
            print("No new models to run. Add a model to MODELS in config.py.")
        else:
            print("Preparing faces")
            for dataset in config.DATASETS:
                prepare_faces(dataset, config.DETECTOR)
            for model in models:
                run_model(model, args.rerun)

    build_report(config.DATASETS)
    print("\nResults: results/metrics.csv, results/table.md, results/accuracy.png")


if __name__ == "__main__":
    main()
