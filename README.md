[README.md](https://github.com/user-attachments/files/35778751/README.md)
# Clasificacion-de-galaxias
Proyecto final de Deep Learning

# Clasificación morfológica de galaxias (Galaxy10 DECaLS)

Proyecto final individual de Deep Learning. Se clasifican imágenes de galaxias en 10 clases morfológicas con Keras / TensorFlow y se comparan una CNN propia y una ResNet50 preentrenada, más dos ablaciones.

- **Problema:** clasificación multiclase de imágenes con desbalance y ruido de etiquetas.
- **Métrica principal:** F1 macro (promedia el F1 de las 10 clases con el mismo peso, por eso no la oculta el desbalance). También se reportan accuracy, precisión y recall por clase y la matriz de confusión.

## Dataset

**Galaxy10 DECaLS**: 17,736 imágenes RGB de 256×256 px del DESI Legacy Imaging Surveys, con etiquetas de voluntarios de Galaxy Zoo, distribuidas por astroNN.

El archivo `Galaxy10_DECals.h5` (varios GB) **no está en este repositorio**. El notebook lo descarga solo desde uno de estos enlaces y valida que sea un HDF5 completo:

- https://zenodo.org/records/10845026/files/Galaxy10_DECals.h5
- https://www.astro.utoronto.ca/~hleung/shared/Galaxy10/Galaxy10_DECals.h5

Limpieza: se eliminan imágenes duplicadas con etiquetas contradictorias → 17,615 imágenes. Partición estratificada 70/15/15 con semilla 42: 12,330 entrenamiento, 2,642 validación y 2,643 prueba. La prueba se reserva para una única evaluación final.

## Modelos

| Modelo | Descripción | Entrada | Parámetros (total / entrenables) |
|---|---|---|---|
| A | CNN desde cero: 5 bloques (2 × Conv 3×3 + BatchNorm + ReLU, MaxPool) con 32, 64, 128, 256, 256 filtros, pooling global, Dropout 0.4 | 128×128 | 2,359,402 / 2,356,458 |
| B | ResNet50 (ImageNet) + Dropout 0.3 + softmax. Fase 1: solo la capa nueva (lr 1e-3). Fase 2: toda la red (lr 1e-4) | 256×256 | 23,608,202 / 20,490 (fase 1) y 23,555,082 (fase 2) |
| C | Como A, sin aumento de datos | 128×128 | igual que A |
| D | Como A, sin pesos de clase | 128×128 | igual que A |

Entrenamiento común: AdamW (weight decay 1e-4), entropía cruzada, precisión mixta (`mixed_float16`), tasa de aprendizaje reducida a la mitad si el F1 de validación se estanca, y parada anticipada sobre el F1 macro de validación (sin número fijo de épocas; tope 300). Lote: 64 en las CNN y 32 en ResNet50. Aumento de datos: volteos, rotación de cualquier ángulo y zoom ±10 %.

## Resultados (validación, una corrida por modelo)

| Modelo | Épocas | Entrenamiento (min) | Inferencia (ms/imagen) | Accuracy | F1 macro | F1 mínimo (clase) |
|---|---|---|---|---|---|---|
| A: CNN desde cero | 82 | 19.3 | 0.26 | 0.846 | 0.833 | 0.529 |
| B: ResNet50 fine-tuning | 54 | 61.0 | 1.87 | 0.859 | 0.847 | 0.592 |
| C: CNN sin aumento | 68 | 8.9 | 0.33 | 0.798 | 0.780 | 0.432 |
| D: CNN sin pesos de clase | 68 | 16.4 | 0.26 | 0.853 | 0.837 | 0.500 |

ResNet50 lidera por ≈ 1 punto de F1 macro, una diferencia comparable con la variación entre corridas (A y B cambiaron 0.004 y 0.007 entre dos corridas del notebook). El aumento de datos es lo que más pesa. La clase más difícil es *Disturbed* (F1 0.59 en ResNet50) y los espirales sin barra rondan 0.75 a 0.79. Casi la mitad de los errores de ResNet50 (183 de 372) tienen confianza mayor a 0.8. Tiempos de inferencia (lote de 256 en las CNN y de 64 en ResNet50) y confianza por clase salen de la sección 9b (`tiempos_inferencia.csv`, `confianza_por_clase_*`).

**Conjunto de prueba (evaluado una sola vez, solo ResNet50):** accuracy 0.858 y F1 macro 0.834 (2,643 imágenes), frente a 0.859 y 0.847 en validación. Disturbed obtiene F1 0.55 y Cigar Round Smooth 0.73 (solo 50 imágenes). El resto de las cifras de este README son de validación.

## Contenido del repositorio

| Archivo | Qué es |
|---|---|
| `exploracion_galaxy10.ipynb` | Primer avance: exploración y limpieza del dataset |
| `avance.ipynb` | Segundo avance: primer prueba de modelos |
| `avance_final.ipynb` | Notebook final ejecutado: datos, modelos, experimentos, análisis de errores, tiempos de inferencia, confianza por clase, efecto de lote y tasa, conclusiones y evaluación en prueba |
| `presentacion_final.pdf` | Presentación de la exposición (exporta la presentación a PDF y súbela con este nombre) |
| `README.md` | Este archivo |

Al ejecutar el notebook se generan, junto a él: `splits.npz` (índices de la partición), `checkpoints/` (mejores pesos de cada modelo), `resumen_final.csv`, `tiempos_inferencia.csv` y las figuras de confianza por clase.

## Cómo reproducir

Requiere una GPU NVIDIA con driver instalado (probado con una RTX 4070 Ti, 12 GB) y Linux. El entrenamiento completo tarda ≈ 1.7 horas en esa GPU (ResNet50 ≈ 61 min).

1. Entorno (Python 3.12; con Python 3.14 TensorFlow no instala):
   ```bash
   uv venv --python 3.12 .venv && source .venv/bin/activate
   uv pip install "tensorflow[and-cuda]" keras numpy pandas scikit-learn matplotlib seaborn h5py jupyter ipykernel
   python -m ipykernel install --user --name galaxias --display-name "Python (galaxias)"
   ```
2. Comprueba la GPU:
   ```bash
   python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
   ```
   Si la lista sale vacía con un aviso sobre `libcusolver.so.11`, exporta las bibliotecas CUDA del entorno antes de abrir Jupyter:
   ```bash
   export LD_LIBRARY_PATH=$(find "$VIRTUAL_ENV" -type d -path "*nvidia/*/lib" | paste -sd:):$LD_LIBRARY_PATH
   ```
3. Abre el notebook con el kernel `Python (galaxias)` y ejecuta todas las celdas en orden. El dataset se descarga automáticamente en la primera ejecución (necesita varios GB de disco y unos 4 GB de RAM solo para las imágenes en memoria).
4. La sección 9b lee los pesos guardados en `checkpoints/`; la 9c entrena configuraciones cortas de la CNN (≈ 3.6 min cada una).
5. La sección 11 evalúa en el conjunto de prueba: está desactivada por omisión; cámbiala a `EVALUAR_EN_PRUEBA = True` **una sola vez**, con el modelo final ya elegido.

Las semillas están fijadas (42), pero el entrenamiento en GPU no es completamente determinista, así que las cifras pueden variar un poco entre corridas.

## Limitaciones

- Una corrida por modelo, sin intervalos de confianza; la diferencia entre A, B y D es pequeña y comparable con la variación entre corridas.
- El experimento de lote y tasa (sección 9c) dura solo 15 épocas y no converge, así que es indicativo.
- Los hiperparámetros se fijaron por criterio, sin búsqueda sistemática.
- Hay ruido en las etiquetas de Galaxy Zoo (60 grupos de duplicados contradictorios eliminados), que limita sobre todo a *Disturbed* y a los espirales.
- La ResNet50 sobreajusta de forma moderada y la CNN sin aumento, de forma severa.

## Autor

ObliviousL, proyecto individual del curso de Deep Learning.
