from custom_models import sface_opencv

# Coloque seu modelo aqui
# Modelo da DeepFace: o nome, por exemplo "VGG-Face"
# Modelo próprio: {"name": "MyModel", "function": my_function}, definido em custom_models.py
MODELS = [
    # Modelos do artigo
    # "ArcFace",
    # "Facenet512",
    # "SFace",
    # "Dlib",

    # Exemplo de modelo próprio
    # {"name": "SFace-OpenCV", "function": sface_opencv},
]

DATASETS = ["lfw", "cfp_ff", "celeba", "vggface2"]

# Detector da etapa 1
DETECTOR = "yunet"

BATCH_SIZE = 64
