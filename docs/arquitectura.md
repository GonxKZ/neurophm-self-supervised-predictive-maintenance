# Arquitectura

Este documento cuenta cómo está hecho NeuroPHM por dentro: las piezas que hay, cómo encajan y por qué. Lo que aún no existe se dice en su sitio.

## El recorrido de un registro

Un **registro** es una fracción de segundo de vibración, grabada por uno o varios sensores a la vez. Un rodamiento deja miles a lo largo de su vida.

```text
registro
  ├─► RMS de cada sensor ─► nivel ─► regla de alarma ─► filas, una por minuto
  │                                     │
  │                                     ├─ antes de la alarma: no se da vida restante
  │                                     └─ después: recta sobre el nivel ─► mediana y cota ─► respuesta
  │
  └─► ventanas de 0,1 s, cada una entre su RMS ─► codificador ─► vector
                                                  (se entrena, pero la respuesta todavía no lo usa)
```

El RMS (valor eficaz) es la raíz de la media de los cuadrados de la señal, una vez quitada su media: cuánto vibra. El **nivel** es el logaritmo decimal de ese RMS dividido entre el de los primeros minutos del rodamiento, así que 0 es estar como al principio.

El desgaste no cabe en una décima de segundo, se ve entre minutos. Por eso el modelo tendrá dos niveles, uno que lee cada registro y otro que lee la evolución. [El ADR 001](adr/001-dos-niveles.md) explica esa decisión y por qué la amplitud viaja aparte.

## Las carpetas

| En `src/neurophm/` | Qué hay hoy |
|---|---|
| `contracts/` | los tipos y protocolos que comparten todos, sin cálculo |
| `config.py`, `components.py`, `cli.py` | configuración con tipos, búsqueda de componentes y línea de órdenes |
| `signal/` | del registro a su nivel y a las ventanas que leen las redes |
| `health/` | reloj de funcionamiento, regla de alarma, inicio del desgaste y filas de cada rodamiento |
| `datasets/` | el almacén en el formato común, las tablas por registro, los casos y los rodamientos inventados |
| `networks/`, `objectives/` | un Transformer de trozos y una GRU; el autoencoder con máscara y la predicción de representaciones |
| `training/` | un paso de entrenamiento, que en GPU se graba una vez y se repite |
| `life/` | modelos de vida restante; de momento, la recta sobre el nivel |
| `uncertainty.py` | la cota inferior calibrada por rodamiento |
| `evaluation/` | las medidas de vida restante |
| `runs.py`, `files.py` | la carpeta de cada ejecución y la escritura de archivos sin dejarlos a medias |
| `experiments/` | un experimento por módulo; de momento, la demostración |
| `serving/` | el modelo exportado y la respuesta para una historia |
| `commands/` | una orden por módulo: `experiment`, `runs` y `components` |
| `classifiers/`, `detectors/`, `trend/` | vacías: esperan a los clasificadores de averías, a los detectores y al segundo nivel |

Tres reglas las mantienen separadas, y `tests/test_architecture.py` comprueba las dos primeras:

- **`signal` y `health` solo dependen de los contratos.** Los usan el entrenamiento y el servicio, y tienen que dar los mismos números en los dos.
- **`serving` no necesita PyTorch, ni Polars, ni el código de entrenamiento.** Quien solo quiera preguntar a un modelo instala el paquete sin extras.
- **`experiments` es quien junta los datos con los modelos.** Un método nuevo no sabe con qué se le va a evaluar.

## Los componentes se encuentran por su nombre

`networks/gru.py` es la red `gru`. Añadir otra es añadir un archivo: no hay lista que editar. [El ADR 002](adr/002-componentes-por-nombre.md) cuenta por qué, y [`desarrollo.md`](desarrollo.md#añadir-un-componente), cómo se hace.

Un archivo de `configs/` nombra un experimento, y sus parámetros pueden nombrar más componentes. Antes de ejecutar nada, el programa comprueba los nombres, las claves y los tipos hasta el último nivel (`"1"` y `true` no son números) y apunta en `run.json` el valor de cada parámetro, también los que nadie escribió. La demostración junta además las piezas una vez antes de crear la ejecución, para que lo que no encaja se sepa enseguida: un trozo más largo que la ventana, por ejemplo.

## La alarma

```text
L_k    = log10(RMS_k)                              de cada sensor
sano   = los primeros 15 minutos, y nunca menos de 15 registros
x_k    = mediana de L en los registros k-4 … k
alarma = el primer k en el que x > mediana(L en sano) + log10(1,5) cinco veces seguidas, en cualquier sensor
```

- **Solo mira hacia atrás.** Una vez acabado el arranque sano, la respuesta de un instante no cambia con lo que llega después. Las pruebas lo comprueban con historias al azar. Con pasos de varios registros se compara al cerrar cada paso, porque la fila que está abierta todavía crece.
- **Una parada no gasta.** Una pausa de más de diez minutos cuenta como diez.
- **Un sensor que falta no se rellena.** Se decide con los demás, y un registro sin ninguno no cuenta.
- **Un arranque inestable no sirve de referencia.** Si en los primeros minutos el nivel llega a doblarse, no hay con qué comparar y la respuesta es `unknown`.

Los valores están en `HealthRule`. Las excepciones por conjunto o por rodamiento, con su motivo, están en [`protocol/health.toml`](../protocol/health.toml).

El **inicio del desgaste** es otra cosa: se calcula mirando el ensayo entero, así que solo sirve para poner etiquetas y puntuar. Está en `health/onset.py` y el servicio no lo usa.

## La vida restante y su cota

La vida restante es el tiempo hasta la parada del ensayo, que es lo que cada banco de pruebas llama fallo. Los modelos aprenden `log(1 + minutos)` y dan tres cuantiles: 0,1, 0,5 y 0,9. Antes de la alarma no contestan, porque la señal todavía no dice cuándo acabará el rodamiento.

La recta tiene dos parámetros y lee solo el nivel. Cada rodamiento pesa lo mismo, dure lo que dure.

Un cuantil no promete nada. La promesa sale de medir cuánto se pasa el modelo con rodamientos que no ha visto:

```text
para cada rodamiento i, con un modelo que no lo ha visto:
    margen_i = lo máximo que su cuantil 0,1 supera a la vida real, mientras queden al menos M minutos
cota = el valor en la posición ⌊α(n + 1)⌋, de menor a mayor, de { cuantil_i - margen_i }
```

Con α = 0,2 y M = 30 minutos, lo que se promete es: **o quedan menos de 30 minutos, o quedan al menos los que dice la cota**. Vale para la vida entera del rodamiento y no para cada instante suelto. Tiene límites:

- Al calibrar dejando fuera un rodamiento cada vez, lo que está demostrado es una cobertura de 1 − 2α y no de 1 − α ([Barber et al.](https://arxiv.org/abs/1905.02928)). Pasar de datos sueltos a trayectorias es una deducción propia.
- Supone que el rodamiento nuevo se parece a los de calibración.
- Con menos de cuatro rodamientos no hay cota: la respuesta trae la mediana y no promete nada.
- Un rodamiento que no llega a tener 30 minutos después de su alarma no calibra.

Todavía no se ha comprobado con datos reales.

## Aprender sin etiquetas

Las redes y los objetivos comparten la forma de la entrada, `[lote, entradas, longitud]`, y por eso valen para los dos niveles. Hoy hay dos objetivos:

- `masked_autoencoder` tapa el 70 % de los trozos de la señal y pide a la red que los reconstruya.
- `latent_forecast` predice la representación de lo que viene después. Esta línea está inspirada en JEPA. Un codificador resume los últimos registros, otro codifica los que llegan más tarde y un predictor estima la segunda representación a partir de la primera y del tiempo que las separa. El error se mide entre representaciones, no entre señales. No es I-JEPA ni V-JEPA: predice el futuro de una vibración en lugar de trozos tapados de una imagen, y evita el colapso de otra manera.

Si la máquina está ocupada, lanzar cada paso desde Python puede tardar más que calcularlo. Por eso, en GPU, `training/step.py` graba el paso una vez y lo repite. A cambio, ni los objetivos ni los muestreadores pueden leer el valor de un tensor, y todo su azar sale del generador que reciben.

## Los datos

Cada conjunto se convierte a un formato común: una matriz por ensayo y una tabla con una fila por rodamiento y registro. `None` quiere decir siempre «no se sabe», nunca «no». El manifiesto se escribe el último, así que una conversión cortada no se confunde con una completa, y cada tabla derivada lleva la huella de los archivos y de la definición de la señal con los que se hizo.

[`protocol/splits.toml`](../protocol/splits.toml) dice qué rodamientos entrenan, validan y prueban. Unas pruebas comprueban que ninguno está a los dos lados y que el archivo no cambia sin que se note.

## Las ejecuciones

`neurophm experiment <archivo>` crea una carpeta en `runs/`:

| Archivo | Qué guarda |
|---|---|
| `run.json` | la orden, el commit y si había cambios sin guardar, la configuración con todos los valores, las semillas, las huellas de los datos, del protocolo y del código, el entorno, el tiempo y la memoria |
| `units/` | las medidas de cada unidad de trabajo, en cuanto se acaba |
| `measures.csv` | todas las medidas juntas, siempre en el mismo orden |
| `metrics.jsonl` | una línea por paso de entrenamiento |

Un experimento es una lista de **unidades de trabajo**. Si la ejecución se corta, queda como `interrupted`; al repetir la misma orden salta las unidades acabadas, y las medidas son las mismas que sin el corte. Solo continúa si no ha cambiado nada de lo que decide las medidas: la configuración, el commit, el código, las dependencias, los archivos de `protocol/`, la definición de la señal, Python, PyTorch, el procesador y el motor de los cálculos. Si ha cambiado algo, empieza otra. La duración de cada turno, `minutes`, no cuenta. Si el proceso muere de golpe, `neurophm runs` lo nota, porque el sistema ha soltado el cerrojo de la carpeta.

El código de salida dice qué hacer después: 0, ha acabado; 75, se acabó el turno que fijaba `minutes` y hay que repetir la orden; 130, alguien la ha parado; 1, hay algo que arreglar, y el mensaje dice qué.

## El modelo exportado

Es una carpeta sin nada que se ejecute: `manifest.json` y los archivos que nombra. El manifiesto lleva la regla de alarma, los coeficientes de las cabezas lineales, los datos con los que se entrenó, el dominio en el que vale y la huella SHA-256 de cada archivo.

Al cargarlo se rechaza si falta un archivo o ha cambiado, si nombra uno de fuera de su carpeta, si se hizo con otra definición de la señal, si trae una parte que esta versión no sabe usar o si no da la respuesta que dio al exportarse. El mensaje dice qué archivo falla y por qué, también cuando está dañado.

El dominio lleva la frecuencia de muestreo, la duración y el giro que vio el modelo. De los tres, hoy solo se compara el giro, que es el único que tiene una historia. Los otros dos son de la señal, y los tendrá que mirar quien la lea.

Cada parte de la respuesta lleva su estado, porque lo normal es poder contestar unas y otras no:

| Estado | Qué quiere decir |
|---|---|
| `learning_baseline` | la máquina se está calentando, o aún se mide su arranque sano |
| `no_degradation_yet` | no ha saltado la alarma, así que no se da vida restante |
| `ok` | hay respuesta |
| `unknown` | no se puede saber: el arranque no fue estable, no hay con qué comparar los sensores que funcionan, o el modelo no trae esa parte |
| `out_of_domain` | el giro queda fuera de lo que vio el modelo, o hace falta y no se conoce |
