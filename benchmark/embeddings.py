import os
import time

import cv2
import numpy as np

from .data import list_images
from .paths import embeddings_file, faces_dir, model_name


# Etapa 2: geração dos vetores de cada rosto
def compute_embeddings(dataset, model, detector, batch_size):
    out_file = embeddings_file(dataset, model, detector)
    if os.path.exists(out_file):
        return

    images = list_images(dataset)
    face_dir = faces_dir(dataset, detector)
    load = lambda name: cv2.imread(os.path.join(face_dir, name + ".webp"))

    start = time.perf_counter()
    if isinstance(model, str):
        embeddings = _deepface_embeddings(images, load, model, batch_size, dataset)
    else:
        embeddings = _custom_embeddings(images, load, model, dataset)
    ms_per_image = 1000 * (time.perf_counter() - start) / len(images)

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    np.savez(out_file, images=np.array(images), embeddings=np.array(embeddings, np.float32),
             ms_per_image=ms_per_image)


def _deepface_embeddings(images, load, name, batch_size, dataset):
    from deepface import DeepFace

    embeddings = []
    for i in range(0, len(images), batch_size):
        batch = [load(n) for n in images[i:i + batch_size]]
        result = DeepFace.represent(batch, model_name=name, detector_backend="skip", enforce_detection=False)
        result = [r[0] if isinstance(r, list) else r for r in result]
        embeddings += [r["embedding"] for r in result]
        if (i // batch_size) % 25 == 0:
            print(f"  {dataset}/{name}: {i + len(batch)}/{len(images)}")
    return embeddings


def _custom_embeddings(images, load, model, dataset):
    embeddings = []
    for i, name in enumerate(images):
        embeddings.append(np.asarray(model["function"](load(name)), np.float32).flatten())
        if i % 2000 == 0:
            print(f"  {dataset}/{model_name(model)}: {i}/{len(images)}")
    return embeddings
