# Face Benchmark

Mede a taxa de acerto de um modelo de verificação facial em três bases semelhantes ao LFW (CFP-FF, CelebA e VGGFace2), com o LFW como referência, usando os mesmos pares e as mesmas etapas para todos os modelos, e adiciona o resultado a uma tabela e a um gráfico ao lado dos modelos já testados.

## Instalação

Python 3.10 a 3.13.

```
pip install -r requirements.txt
```

## Como rodar

```
python run.py
```

Os resultados ficam em:

- `results/metrics.csv`: uma linha por modelo e base
- `results/table.md`: tabela de taxa de acerto, com a diferença em relação ao LFW
- `results/accuracy.png`: gráfico com todos os modelos

Outros comandos:

```
python run.py --rerun ArcFace     # roda um modelo de novo
python run.py --report-only       # refaz só a tabela e o gráfico a partir do metrics.csv
```

Modelos que já têm resultado no `metrics.csv` não são rodados de novo.

## Como adicionar ou trocar o modelo

Edite a lista `MODELS` no `config.py`.

**Modelo da DeepFace**: coloque o nome.

```python
MODELS = [
    "VGG-Face",
]
```

Nomes disponíveis: `VGG-Face`, `Facenet`, `Facenet512`, `OpenFace`, `DeepFace`, `DeepID`, `ArcFace`, `Dlib`, `SFace`, `GhostFaceNet`, `Buffalo_L`. A DeepFace baixa os pesos na primeira vez que o modelo é usado.

**Modelo próprio**: escreva no `custom_models.py` uma função que recebe um rosto (imagem BGR, como o `cv2.imread` devolve) e devolve o vetor dele. Depois, adicione a função em `MODELS`.

```python
# custom_models.py
def my_model(face):
    face = cv2.resize(face, (112, 112))
    embedding = ...
    return embedding

# config.py
from custom_models import my_model

MODELS = [
    {"name": "MyModel", "function": my_model},
]
```

## Modelos de exemplo

O `config.py` traz os quatro modelos do artigo, comentados. Os resultados deles já estão em `results/metrics.csv`.

| Modelo | Tipo | Referência |
|---|---|---|
| ArcFace | DeepFace | https://github.com/deepinsight/insightface |
| Facenet512 | DeepFace | https://github.com/davidsandberg/facenet |
| SFace | DeepFace | https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface |
| Dlib | DeepFace | https://github.com/davisking/dlib-models |
| SFace-OpenCV | próprio (`custom_models.py`) | mesmos pesos do SFace, na pasta `models/` |

DeepFace: https://github.com/serengil/deepface

## Bases

Todas as bases já estão incluídas, então não é preciso baixar nada.

```
datasets/
  raw/<base>/images/       imagens originais usadas nos pares
  raw/<base>/pairs.csv     image1, image2, same_person (1 ou 0), fold (0 a 9)
  prepared/yunet/<base>/   rostos detectados e alinhados, e failed_detections.txt
```

| Base | Pessoas | Pares | Origem dos pares |
|---|---|---|---|
| LFW (referência) | 5.749 | 6.000 | protocolo oficial |
| CFP-FF | 500 | 7.000 | protocolo oficial frontal x frontal |
| CelebA (partição de teste) | 1.000 | 6.000 | protocolo LFW, semente 42 |
| VGGFace2 (conjunto de teste) | 500 | 6.000 | protocolo LFW, semente 42 |

Fontes originais, só para referência:

- LFW: https://vis-www.cs.umass.edu/lfw/
- CFP: http://www.cfpw.io/
- CelebA: https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
- VGGFace2: https://huggingface.co/datasets/RichardErkhov/VGGFace2

## Como funciona

1. **Detecção do rosto** (`benchmark/detection.py`): YuNet com alinhamento pelos olhos, pela DeepFace. Já vem feita para as bases incluídas e só roda de novo se o `DETECTOR` do `config.py` for trocado.
2. **Vetores** (`benchmark/embeddings.py`): cada rosto passa pelo modelo. Os vetores ficam salvos em `cache/`.
3. **Avaliação** (`benchmark/evaluation.py`): distância cosseno de cada par e taxa de acerto em 10 grupos, como no protocolo do LFW (limiar escolhido em 9 grupos e testado no grupo restante). A taxa principal usa só os pares em que o rosto foi detectado nas duas imagens.
4. **Relatório** (`benchmark/report.py`): tabela e gráfico.
