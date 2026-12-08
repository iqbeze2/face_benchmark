import csv
import os

import numpy as np

from .paths import RAW_DIR, faces_dir


def load_pairs(dataset):
    with open(os.path.join(RAW_DIR, dataset, "pairs.csv")) as f:
        rows = list(csv.DictReader(f))
    image1 = [r["image1"] for r in rows]
    image2 = [r["image2"] for r in rows]
    same_person = np.array([int(r["same_person"]) for r in rows])
    fold = np.array([int(r["fold"]) for r in rows])
    return image1, image2, same_person, fold


def list_images(dataset):
    image1, image2, _, _ = load_pairs(dataset)
    return sorted(set(image1) | set(image2))


def load_failed_detections(dataset, detector):
    path = os.path.join(faces_dir(dataset, detector), "failed_detections.txt")
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return set(f.read().split())
