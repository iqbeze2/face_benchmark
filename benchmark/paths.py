import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "datasets", "raw")
PREPARED_DIR = os.path.join(ROOT, "datasets", "prepared")
EMBEDDINGS_DIR = os.path.join(ROOT, "cache", "embeddings")
RESULTS_DIR = os.path.join(ROOT, "results")


def model_name(model):
    return model if isinstance(model, str) else model["name"]


def faces_dir(dataset, detector):
    return os.path.join(PREPARED_DIR, detector, dataset)


def embeddings_file(dataset, model, detector):
    return os.path.join(EMBEDDINGS_DIR, f"{detector}_{dataset}_{model_name(model)}.npz")
