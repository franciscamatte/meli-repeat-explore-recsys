# Repetición, exploración y búsquedas en la recomendación de la próxima compra (Mercado Libre)

Proyecto del curso IIC3633 Sistemas Recomendadores (PUC Chile, 2026-2). Grupo 3: Francisca Matte y Arturo Pacheco.

Con los datos del [MercadoLibre Data Challenge 2020](https://www.kaggle.com/datasets/marlesson/meli-data-challenge-2020) predecimos qué ítem compra un usuario a partir de lo que vio y buscó. Cada modelo recomienda 10 ítems de más de 2 millones, y medimos Recall@10, MRR@10 y nDCG@10.

La idea central es que solo el 29,4 % de los usuarios compra algo que ya había visto. Por eso separamos la **repetición** (S-POP) de la **exploración** (Item-KNN secuencial, GRU4Rec, SASRec), probamos una compuerta que decide cuánto repetir, usamos las **búsquedas** de tres formas, y medimos el **costo** de los modelos.

## Resultados principales (test, 41.317 usuarios)

| Modelo | Recall@10 | MRR@10 | nDCG@10 |
| --- | --- | --- | --- |
| S-POP | 0,2800 | 0,1992 | 0,2188 |
| Item-KNN secuencial | 0,2802 | 0,2033 | 0,2220 |
| GRU4Rec | 0,2428 | 0,1991 | 0,2096 |
| SASRec | 0,2780 | 0,2247 | 0,2376 |
| S-POP + Item-KNN | 0,3080 | 0,2051 | 0,2298 |
| S-POP + Item-KNN + compuerta | 0,3085 | 0,2051 | 0,2299 |
| SASRec con búsquedas | 0,2667 | 0,2150 | 0,2275 |
| S-POP + búsqueda/dominio + Item-KNN | 0,3121 | 0,2064 | 0,2317 |
| SASRec; sin vistas: búsqueda/dominio | 0,2813 | 0,2263 | 0,2396 |

La tabla completa (con Random, Most Popular, el oráculo y las demás variantes) está en el paper y en la sección «Tablas finales» del notebook.

## Estructura del repositorio

```text
.
├── README.md                    Este archivo
├── proyecto_g3.ipynb            Notebook con todos los experimentos (código de todos los métodos)
├── docs/
│   ├── paper_G3.pdf             Paper final
│   └── poster_G3.pdf            Póster
├── figuras/
│   ├── figuras_paper.py         Genera las figuras del paper
│   ├── figuras_poster.py        Genera las figuras del póster
│   └── *.pdf                    Figuras usadas en el paper y en el póster
└── resultados/
    └── estudio_costo.csv        Tabla del estudio de costo (la genera el notebook)
```

Todos los resultados del paper y del póster salen del notebook. Los scripts de `figuras/` tienen escritos los números tal como los imprime el notebook (cada bloque indica la celda de origen), así que cada figura se puede regenerar sin volver a entrenar nada.

Los modelos entrenados (archivos `.pt`) no están en el repositorio porque pesan cientos de MB. Están en una [carpeta pública de Drive](https://drive.google.com/drive/folders/1zZyfQIu0ECQQjoutJrsM3X60cTy7ewQc?usp=sharing) y el notebook los descarga solo.

## Cómo está organizado el notebook

| Sección | Qué hace |
| --- | --- |
| Carga de datos y análisis | Descarga el dataset, explora una muestra de 100.000 usuarios |
| División de datos | Separa a los usuarios 80/10/10 (`random_state=42`) y define el vocabulario (`min_freq=5`, 183.140 ítems) |
| Métricas | Recall@10, MRR@10, nDCG@10, total y por grupo (ya visto, nuevo, sin vistas) |
| Modelos | Random, Most Popular, S-POP, Item-KNN secuencial |
| Híbrido | Oráculo, S-POP + Item-KNN, compuerta (regresión logística) |
| GRU4Rec y SASRec | Entrenamiento, ajuste en validación, evaluación en test e híbridos con S-POP |
| SASRec con búsquedas de texto | Búsquedas dentro de la secuencia de SASRec |
| Recomendar por búsqueda | TF-IDF, modelo de lenguaje, popularidad, dominio |
| Evaluación final en test | Una sola vez, con las variantes elegidas en validación |
| Estudio de costo | Frecuencia mínima y largo de la secuencia, guarda `estudio_costo.csv` |

## Cómo replicar los experimentos

### 1. Entorno

Usamos Google Colab con GPU. Las librerías que importa el notebook son `kagglehub`, `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `torch`, `gdown` y `sentence-transformers` (esta última se instala en el propio notebook). No fijamos versiones: usamos las que trae Colab.

### 2. Datos

El notebook descarga el dataset con `kagglehub.dataset_download("marlesson/meli-data-challenge-2020")`. Usa `train_dataset.jl` y `item_data.jl`. El archivo `test_dataset.jl` no se usa porque no trae las respuestas: el test sale de dividir el train por usuario.

### 3. Orden de ejecución

1. Abrir `proyecto_g3.ipynb` en Colab y activar la GPU.
2. Correr las celdas de carga de datos, división, vocabulario, métricas y baselines (S-POP, Item-KNN, híbrido, compuerta). No necesitan GPU.
3. Correr la definición de los modelos secuenciales (`SeqRec`).
4. **Para solo evaluar**, saltar la sección de entrenamiento e ir a «EVALUACIÓN EN TEST». La celda de esa sección descarga los modelos ya entrenados de una [carpeta pública de Drive](https://drive.google.com/drive/folders/1zZyfQIu0ECQQjoutJrsM3X60cTy7ewQc?usp=sharing) con `gdown`.
5. Correr las celdas de SASRec con búsquedas, de búsqueda por texto y la evaluación final en test.
6. Correr el estudio de costo.

### 4. Detalles que conviene saber

- **Reentrenar tarda.** La sección de entrenamiento de GRU4Rec y SASRec demora más de una hora. El estudio de costo tarda unos 45 minutos. SASRec con búsquedas tarda unos 10 minutos.
- **Carpeta `CARPETA`.** Las celdas del estudio de costo guardan `estudio_costo.csv` en una carpeta definida con `CARPETA`. En el notebook es una carpeta de Google Drive (se monta con `drive.mount`). Si no montas Drive, define antes `CARPETA = "/content"`.
- **Modelo de SASRec con búsquedas.** Si el archivo `sasrec_search_d128_best.pt` no está en `CARPETA`, el notebook lo entrena desde cero (unos 10 minutos). Con la semilla fija el resultado debería ser parecido, pero no necesariamente idéntico, porque cambia el hardware.
- **Semillas.** La división usa `random_state=42` y los modelos usan `torch.manual_seed(42)`. Las corridas en GPU pueden variar un poco entre ejecuciones.
- **Una sola corrida.** Cada configuración se corrió una vez, así que no hay intervalos de confianza. Los tiempos del estudio de costo son de esa corrida y pueden variar, entre otras cosas, por la parada temprana.

### 5. Figuras, paper y póster

En el repositorio quedan el paper y el póster en PDF (`docs/`), las figuras que usan y el código que las genera (`figuras/`). Para regenerar las figuras:

```bash
cd figuras
python3 figuras_paper.py     # fig_groups.pdf, fig_search.pdf, fig_cost.pdf
python3 figuras_poster.py    # figuras del póster
```

Solo se necesita `matplotlib`. Los scripts no leen datos: usan los números del notebook.

## Protocolo de evaluación

- Los usuarios se dividen al azar: 330.530 para entrenar, 41.316 para validación y 41.317 para test.
- Todo lo que se elige (parámetros, variantes, época) se decide en validación. Test se usa solo para las tablas finales.
- Las tablas del paper usan **todos** los usuarios del conjunto. Quien no tiene datos útiles recibe los ítems más populares.
- El nDCG@10 que imprime el entrenamiento para elegir la época usa solo los 30.761 usuarios de validación con al menos una vista dentro del vocabulario (38.848 en el modelo con búsquedas). No es comparable con las tablas.
- Los resultados por grupo se calculan dentro de cada grupo: compró algo ya visto (29,4 %), algo nuevo (64,1 %), o sin ver ningún ítem (6,5 %).

## Limitaciones

- La división es aleatoria por usuario, no temporal.
- Cada configuración tiene una sola corrida.
- Las cifras del análisis exploratorio vienen de una muestra de 100.000 usuarios.
- El oráculo es una cota solo de combinar S-POP e Item-KNN.
- No usamos la implementación oficial de GRU4Rec.

## Autoras y autores

Francisca Matte y Arturo Pacheco, IIC3633 Sistemas Recomendadores, Pontificia Universidad Católica de Chile.
