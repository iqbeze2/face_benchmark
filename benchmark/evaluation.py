import numpy as np

from .data import load_failed_detections, load_pairs
from .paths import embeddings_file, model_name


def cosine_distance(a, b):
    a = a / np.linalg.norm(a, axis=1, keepdims=True)
    b = b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1.0 - np.sum(a * b, axis=1)


def best_threshold(distances, labels):
    candidates = np.unique(distances)
    accuracies = [((distances <= t) == labels).mean() for t in candidates]
    return candidates[int(np.argmax(accuracies))]


def ten_fold_accuracy(distances, labels, folds):
    accuracies = []
    for k in np.unique(folds):
        train, test = folds != k, folds == k
        threshold = best_threshold(distances[train], labels[train])
        accuracies.append(((distances[test] <= threshold) == labels[test]).mean())
    return float(np.mean(accuracies)), float(np.std(accuracies))


# Etapa 3: cálculo da taxa de acerto
def evaluate(dataset, model, detector):
    data = np.load(embeddings_file(dataset, model, detector))
    index = {name: i for i, name in enumerate(data["images"])}
    image1, image2, labels, folds = load_pairs(dataset)
    vectors = data["embeddings"]
    distances = cosine_distance(vectors[[index[x] for x in image1]], vectors[[index[x] for x in image2]])

    failed = load_failed_detections(dataset, detector)
    detected = np.array([a not in failed and b not in failed for a, b in zip(image1, image2)])

    accuracy, std = ten_fold_accuracy(distances[detected], labels[detected], folds[detected])
    accuracy_all, _ = ten_fold_accuracy(distances, labels, folds)

    return {
        "model": model_name(model),
        "dataset": dataset,
        "detector": detector,
        "pairs": len(labels),
        "pairs_detected": int(detected.sum()),
        "accuracy": round(100 * accuracy, 2),
        "accuracy_std": round(100 * std, 2),
        "accuracy_all_pairs": round(100 * accuracy_all, 2),
        "ms_per_image": round(float(data["ms_per_image"]), 1),
    }
