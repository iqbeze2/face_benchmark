import os

import cv2

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

_sface = None


# Exemplo de modelo próprio: recebe um rosto (imagem BGR) e devolve o vetor
def sface_opencv(face):
    global _sface
    if _sface is None:
        _sface = cv2.FaceRecognizerSF.create(os.path.join(MODELS_DIR, "face_recognition_sface_2021dec.onnx"), "")
    face = cv2.resize(face, (112, 112))
    return _sface.feature(face).flatten()


# Coloque seu modelo aqui
# def my_model(face):
#     face = cv2.resize(face, (112, 112))
#     embedding = ...
#     return embedding
