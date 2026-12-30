# Las redes

Una red lee una secuencia y la resume en un vector. Hay seis, y todas cumplen el mismo contrato, `Encoder`: entra `[lote, entradas, longitud]` y sale `[lote, anchura]`. Por eso, cambiar de red en un experimento es cambiar una línea de su configuración:

```toml
network = { name = "tcn", params = { channels = 64 } }
```

Las seis sirven en los dos niveles del modelo ([ADR 001](adr/001-dos-niveles.md)), y de uno a otro solo cambian sus parámetros:

- **Registro:** una ventana de 0,1 s de un canal, `[lote, 1, 2560]`. Para esto están pensados los valores por defecto.
- **Tendencia:** dieciséis filas seguidas de un rodamiento, `[lote, columnas, 16]`. Los parámetros que usan las pruebas, con cuarenta columnas, están en [`tests/networks/levels.py`](../tests/networks/levels.py).

## Tamaño y alcance

El **alcance** (en inglés, *receptive field*) dice cuántas muestras pueden cambiar una posición de la última capa. Si dos golpes están más lejos que eso, ninguna posición los ve a la vez.

<!-- written by tests/networks/table.py -->

| Red | Parámetros, registro | Alcance, muestras | Parámetros, tendencia | Alcance, filas |
|---|---:|---:|---:|---:|
| `cnn1d` | 707 360 | 785 | 74 496 | 16 |
| `gru` | 650 368 | 2 560 | 73 536 | 16 |
| `lstm` | 856 192 | 2 560 | 95 296 | 16 |
| `patch_transformer` | 806 784 | 2 560 | 103 744 | 16 |
| `resnet1d` | 876 048 | 1 287 | 87 280 | 16 |
| `tcn` | 882 008 | 2 560 | 80 896 | 16 |

<!-- until here -->

La tabla la escribe `PYTHONPATH=tests uv run --no-sync python -m networks.table`, que cuenta los parámetros de cada red y mide su alcance con el gradiente. La normalización no entra en esa medida: solo lleva de un sitio a otro la media y la varianza de la fila. Una prueba falla si alguien cambia una red y no la tabla.

## Lo que cumplen todas

- **El vector de una fila no depende de las que van con ella en el lote,** tampoco al entrenar. La normalización más usada con convoluciones toma la media y la varianza del lote, y con ella un rodamiento le contaría algo a otro. Aquí son las de la propia fila ([Wu y He](https://arxiv.org/abs/1803.08494), con un solo grupo).
- **Se lee la secuencia entera.** Un trozo que no divide la longitud se rechaza al construir la red, porque dejaría fuera el final, que en una tendencia es el presente.
- **Ninguna lee el valor de un tensor.** Es la condición para grabar el paso de entrenamiento en la GPU y repetirlo, como cuenta [`arquitectura.md`](arquitectura.md#aprender-sin-etiquetas).

## Una por una

Los dibujos son los de los valores por defecto. Entre corchetes va la forma de cada paso, `[canales, posiciones]`.

### `cnn1d`: filtros cortos, uno detrás de otro

```text
[1, 2560]    ventana
    │        filtro de 65 muestras cada 8
[48, 320]
    │        filtro de 7 cada 2
[96, 160]
    │        filtro de 7 cada 2
[192, 80]
    │        filtro de 7 cada 2
[192, 40]
    │        filtro de 7 cada 2
[192, 20]
    │        media de las 20 posiciones y una capa lineal
[128]        vector
```

Un filtro recorre la señal y responde donde encuentra la forma que ha aprendido. Detrás de cada uno van la normalización y una ReLU, que deja a cero lo negativo. El primero es ancho para que no lo confunda el ruido de alta frecuencia, una idea de [Zhang et al.](https://www.mdpi.com/1424-8220/17/2/425).

**Cuándo conviene.** Es la más sencilla y por la que hay que empezar. Ve formas cortas y su ritmo dentro de unas tres centésimas de segundo, que es su alcance. Lo que esté más separado solo se junta en la media, que no guarda el orden.

### `resnet1d`: más capas, con atajos

```text
[1, 2560]    ventana
    │        filtro de 15 muestras cada 4
[20, 640]
    │        2 bloques de 20 canales
[20, 640]
    │        2 bloques de 40; el primero avanza de 2 en 2
[40, 320]
    │        2 bloques de 80, igual
[80, 160]
    │        2 bloques de 160, igual
[160, 80]
    │        media de las 80 posiciones y una capa lineal
[128]        vector

bloque:  entra ─┬─► filtro de 7 ─► ReLU ─► filtro de 7 ─►(+)─► ReLU ─► sale
                └──────────────── atajo ──────────────────┘
```

Cada bloque suma su resultado a lo que le entró, así que solo tiene que aprender la diferencia, y se pueden poner más capas sin que dejen de aprender. Son diecisiete filtros seguidos, frente a los cinco de `cnn1d`.

**Cuándo conviene.** Cuando `cnn1d` se queda corta y hay ejemplos para llenar más capas. Hace el triple de cuentas.

### `tcn`: solo mira hacia atrás

```text
[1, 2560]    ventana
    │        tramos de 8 muestras
[120, 320]
    │        6 niveles; el nivel i junta 5 tramos separados 2^i: 1, 2, 4, 8, 16 y 32
[120, 320]
    │        media de los 320 tramos y una capa lineal
[128]        vector

nivel:   entra ─┬─► filtro hacia atrás ─► ReLU ─► filtro hacia atrás ─► ReLU ─►(+)─► sale
                └─────────────────────────── atajo ─────────────────────────────┘
```

Es la red de [Bai, Kolter y Koltun](https://arxiv.org/abs/1803.01271). Un filtro *dilatado* se salta tramos, y como la separación se dobla en cada nivel, el último tramo ve `1 + 2 (k − 1) (2ⁿ − 1)` con solo `n` niveles y filtros de `k`. Ningún tramo depende de los que vienen después. A diferencia de la original, la señal entra de 8 en 8 muestras y no se normalizan los pesos ni se apagan canales al azar.

**Cuándo conviene.** Cuando importa el orden y hay que ver la secuencia entera. En el registro es la que más cuentas hace, casi nueve veces las de `cnn1d`; en la tendencia le bastan tres niveles.

### `gru` y `lstm`: leen y recuerdan

```text
[1, 2560]    ventana
    │        tramos de 32 muestras
[32, 80]
    │        2 capas de 256 celdas: cada tramo cambia lo que recordaban del anterior
[256, 80]
    │        media de los 80 estados y una capa lineal
[128]        vector
```

Las dos llevan una memoria de tramo en tramo, y unas puertas deciden qué se guarda y qué se olvida. La LSTM tiene tres puertas y dos memorias; la GRU, dos puertas y una memoria, y sus celdas necesitan tres cuartas partes de los parámetros.

**Cuándo conviene.** En la tendencia: son dieciséis pasos en orden y la red sale pequeña, aunque [aplana los niveles muy altos](#el-nivel-en-la-tendencia). En el registro tienen que recorrer ochenta tramos uno detrás de otro, sin poder repartir el trabajo.

### `patch_transformer`: la que puede tapar trozos

```text
[1, 2560]    ventana
    │        trozos de 64 muestras
[64, 40]
    │        una capa lineal para cada trozo, y se le suma su posición
[128, 40]
    │        4 capas: cada trozo mira a todos los demás (4 cabezas) y pasa por una red pequeña
[128, 40]
    │        media de los 40 trozos
[128]        vector
```

Leer una serie a trozos es la idea de [Nie et al.](https://arxiv.org/abs/2211.14730). La *atención* decide, para cada trozo, cuánto cuenta cada uno de los demás, estén cerca o lejos. El orden está solo en la posición que se suma, así que la red acepta cualquier parte de los trozos. Por eso es la única con la que se pueden tapar unos y reconstruirlos a partir del resto, y la que usan todos los objetivos.

**Cuándo conviene.** Siempre que se preentrene sin etiquetas. Con trozos de la mitad de tamaño ve más detalle, pero hace cuatro veces más comparaciones, porque cada uno mira a todos.

## El nivel, en la tendencia

En el registro, la ventana ya llega dividida entre su RMS. En la tendencia, en cambio, lo que ha subido la vibración es lo que dice cuánto se ha gastado el rodamiento, y uno nuevo puede llegar más arriba que todos los que vio la red al entrenar.

- `tcn` responde en proporción a lo que entra, también fuera de lo conocido. `cnn1d` y `resnet1d`, solo con `normalise = false`: su normalización se queda con la forma de la tendencia y pierde el nivel.
- `gru`, `lstm` y `patch_transformer` siempre aplanan los valores muy altos. Las dos primeras, porque sus estados no pasan de 1; el Transformer, porque normaliza el vector al salir.

## Pasarla a ONNX

`export` escribe una red en [ONNX](https://onnx.ai/), un formato que se puede leer sin tener PyTorch:

```python
from neurophm.networks._export import export

sha256 = export(encoder, windows, Path("encoder.onnx"))
```

- Vale para el codificador solo o con su cabeza, y el archivo admite cualquier tamaño de lote.
- Antes de escribir nada, compara ONNX Runtime con PyTorch en el lote que recibe y en otros de 1, 7 y 64 filas. Si algún número se separa más de una diezmilésima del mayor, falla y deja el archivo que hubiera.
- Quita las notas del exportador. Ocupan sitio y llevan las rutas del ordenador en el que se hizo.
- La red que recibe no cambia, así que se puede llamar a mitad de un entrenamiento.
