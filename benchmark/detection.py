import os

import cv2
import numpy as np
from deepface import DeepFace

from .data import list_images
from .paths import RAW_DIR, faces_dir


# Etapa 1: detecção e alinhamento dos rostos
def prepare_faces(dataset, detector):
    out_dir = faces_dir(dataset, detector)
    failed_file = os.path.join(out_dir, "failed_detections.txt")
    if os.path.exists(failed_file):
        return

    os.makedirs(out_dir, exist_ok=True)
    images = list_images(dataset)
    failed = []
    for i, name in enumerate(images):
        faces = DeepFace.extract_faces(
            os.path.join(RAW_DIR, dataset, "images", name + ".jpg"),
            detector_backend=detector,
            align=True,
            enforce_detection=False,
        )
        largest = max(faces, key=lambda f: f["facial_area"]["w"] * f["facial_area"]["h"])
        if not largest.get("confidence"):
            failed.append(name)
        face = np.clip(largest["face"] * 255, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(out_dir, name + ".webp"), face[:, :, ::-1], [cv2.IMWRITE_WEBP_QUALITY, 101])
        if i % 1000 == 0:
            print(f"  {dataset}: {i}/{len(images)}")

    with open(failed_file, "w") as f:
        f.writelines(name + "\n" for name in failed)
