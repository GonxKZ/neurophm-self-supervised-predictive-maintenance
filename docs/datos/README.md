# Los datos

NeuroPHM lee siete conjuntos públicos. El repositorio no lleva ninguno: lleva el programa que los descarga, la huella de cada archivo y el conversor que los pasa a un formato común.

| Conjunto | Papel en los experimentos | Ensayos | Rodamientos | Registros | Convertido ocupa |
|---|---|---|---|---|---|
| [`ims`](ims.md) | aprender sin etiquetas y contar falsas alarmas | 3 | 12 | 9 464 | 1,9 GB |
| [`femto`](femto.md) | aprender sin etiquetas y vida restante | 17 | 17 | 24 889 | 0,5 GB |
| [`xjtu-sy`](xjtu-sy.md) | vida restante, y pista exterior frente a interior | 15 | 15 | 9 216 | 2,4 GB |
| [`hust`](hust.md) | qué pieza falla en un modelo de rodamiento nuevo | 33 | 33 | 99 | 0,2 GB |
| [`uored`](uored.md) | si eso se sostiene en otro banco | 20 | 20 | 60 | 0,1 GB |
| [`paderborn-ldm`](paderborn-ldm.md) | vida restante, con un giro que cambia | 5 | 5 | 4 283 | 4,8 GB |
| [`cmapss`](cmapss.md) | vida restante con cientos de unidades, en su propia tabla | 8 | 1 416 motores | 265 256 | 0,03 GB |

Qué se publica y qué no de cada uno está en el [ADR 004](../adr/004-que-se-publica.md).

## Descargar y convertir

```bash
uv run neurophm download hust
uv run neurophm convert hust
```

- **`download`** deja los originales en `data/original/<conjunto>`. Si se corta, repite la orden: sigue por donde iba y no vuelve a pedir lo que ya está. Un archivo solo recibe su nombre cuando su SHA-256 es el publicado.
- **`convert`** comprueba antes la huella de todos los originales y no abre ninguno si falla alguno. Escribe cada ensayo de una vez, así que una conversión cortada deja ensayos enteros, y la misma orden hace los que faltan.
- **`convert --from <carpeta>`** lee los originales de otro sitio, sin copiarlos.
- `NEUROPHM_DATA` cambia la carpeta `data` por otra.

Nada de lo descargado se ejecuta. Los textos los leen Polars y NumPy, los `.mat` los lee SciPy, y los ZIP y los RAR se abren en memoria, sin descomprimirlos en el disco. Un archivo comprimido con una ruta que se sale de su carpeta se rechaza.

![Los originales se descargan a original/ o se leen de otra carpeta. Se comprueba el SHA-256 de cada uno, el módulo del conjunto los convierte y quedan las matrices, la tabla de registros y, el último, el manifiesto con sus huellas](../diagramas/datos.svg)

Para probar el formato sin descargar nada están los rodamientos inventados:

```bash
uv run neurophm convert synthetic --param bearings=3
```

## El formato común

```text
data/ims/
  signals/1.npy        [registros, muestras, columnas], a la frecuencia original
  signals/1.parquet    sus filas y de qué se hizo, para poder reanudar
  records.parquet      una fila por rodamiento y registro
  manifest.json        las huellas de lo anterior; sin él no se lee nada
```

Un **ensayo** es una matriz. En IMS lleva los cuatro rodamientos del mismo eje, que van siempre al mismo lado de la partición. En C-MAPSS lleva todos los motores de una parte, y en los demás, un solo rodamiento. Las columnas de `records.parquet` están explicadas una a una en `RecordRow`, en [`contracts/datasets.py`](../../src/neurophm/contracts/datasets.py). Hay cuatro reglas que valen para todos:

- **Vacío quiere decir «no se sabe», nunca «no».** Por eso las columnas de avería están vacías en casi todos los registros de un ensayo de vida: la pieza rota se ve al desmontar la máquina, y solo se apunta en el último registro.
- **El tiempo es de funcionamiento.** Una parada de más de diez minutos cuenta como diez.
- **La vida restante llega a cero en el último registro válido.** `failed` dice si ahí falló ese rodamiento o si solo acabó el ensayo. La excepción son los motores de prueba de C-MAPSS, que se cortaron antes de fallar.
- **`sha256` es la huella del original** de cada registro. Con ella se comprueba que ninguno está repetido.

Desde Python:

```python
from neurophm.datasets._store import Store

store = Store("hust")
signal = store.signal(0)  # el registro de la primera fila de store.table, ya en su unidad
signal.samples.shape  # (canales, muestras)
store.geometry("hust/6205-ball").orders()  # golpes por vuelta de cada pieza
```

## Los golpes de cada pieza

Una pieza dañada golpea un número fijo de veces en cada vuelta del eje, y ese número sale de las medidas del rodamiento. `Store.geometry` las da para cada uno:

| Rodamiento | Elementos | Pista exterior | Pista interior | Bola o rodillo | Jaula |
|---|---|---|---|---|---|
| `ims`, Rexnord ZA-2115 | 16 | 7,092 | 8,908 | 8,395 | 0,443 |
| `femto` | 13 | 5,611 | 7,389 | 7,178 | 0,432 |
| `xjtu-sy`, LDK UER204 | 8 | 3,083 | 4,917 | 4,133 | 0,385 |
| `hust`, 6204 | 8 | 3,093 | 4,907 | 4,181 | 0,387 |
| `hust`, 6205 | 9 | 3,588 | 5,412 | 4,733 | 0,399 |
| `hust`, 6206 | 9 | 3,620 | 5,380 | 4,915 | 0,402 |
| `hust`, 6207 | 9 | 3,575 | 5,425 | 4,658 | 0,397 |
| `hust`, 6208 | 9 | 3,600 | 5,400 | 4,800 | 0,400 |
| `uored`, NSK 6203ZZ y FAFNIR 203KD | 8 | 3,050 | 4,950 | 3,972 | 0,381 |
| `paderborn-ldm`, 61806-2RS | 19 | 8,649 | 10,351 | 11,074 | 0,455 |

Los de la bola cuentan los golpes contra las dos pistas, el doble de lo que se suele publicar.

En la señal no salen justo ahí, porque el contacto cambia con la carga y el giro real no es el nominal. En el 6206 de HUST, la línea de la bola está en 4,70 y no en 4,915. Hay que medir el giro en la propia señal y buscar cada línea con un margen del 5 %.
