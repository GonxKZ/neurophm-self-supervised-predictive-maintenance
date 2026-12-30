# Desarrollo

## Preparar el entorno

Hace falta Linux en x86-64 y [uv](https://docs.astral.sh/uv/getting-started/installation/), que instala también Python 3.12.

| Orden | Qué instala |
|---|---|
| `make setup` | todo, con PyTorch para CPU |
| `uv sync --locked --extra research --extra cuda` | todo, con PyTorch para una GPU de NVIDIA |
| `uv sync --locked --no-dev` | solo lo que hace falta para usar un modelo exportado, sin PyTorch |

Las tres dejan en `.venv` las versiones exactas de `uv.lock`.

## Comprobar un cambio

`make check` pasa el formato, el lint, los tipos y las pruebas, igual que en el CI. Por separado son `make lint`, `make types` y `make test`, y para unas pruebas sueltas, `uv run --no-sync pytest tests/health`.

- Las pruebas de un módulo están en la carpeta con su nombre: las de `datasets/_cases.py`, en `tests/datasets/test_cases.py`.
- `tests/support.py` tiene rodamientos hechos con números y conjuntos pequeños ya convertidos, para no repetirlos.
- Cualquier aviso de una biblioteca hace fallar la prueba en la que sale.
- Ninguna prueba usa GPU, descarga nada ni necesita los conjuntos reales.

Hay comprobaciones que se aplican solas a lo que añadas. `tests/test_components.py` construye cada componente y resuelve cada archivo de `configs/`, y `tests/test_architecture.py` mira qué importa cada carpeta.

## Añadir un componente

1. Crea el módulo en su carpeta. Su nombre es el que usarán los archivos de configuración.
2. Empieza con una frase en inglés que diga qué es.
3. Define `Params`, que hereda de `Strict`, con un valor por defecto en cada parámetro.
4. Define `build` y devuelve algo que cumpla el contrato de la carpeta.

| Carpeta | `build` recibe | Devuelve |
|---|---|---|
| `networks` | `params, inputs, length` | `Encoder` |
| `objectives` | `params, encoder` | `Objective` |
| `life` | `params` | `LifeEstimator` |
| `classifiers` | `params` | `ClassifierEstimator` |
| `detectors` | `params` | `DetectorEstimator` |
| `datasets` | `params` | `DatasetSource` |
| `experiments` | `params` | `Experiment` |

Una orden de `commands` no lleva `Params`: define `HELP`, `configure(parser)` y `run(args)`, que devuelve el código de salida. Las importaciones pesadas van dentro de `run`, para que `neurophm --help` no cargue PyTorch.

Los módulos que empiezan por `_` son ayudas de su carpeta y no se pueden nombrar. `networks/gru.py` y `life/rms_line.py` son buenos ejemplos cortos.

Si lo que falla lo puede arreglar quien ejecuta la orden (una clave mal escrita, unos datos que no están), lanza `UserError` con un mensaje que diga qué pasa y dónde. La línea de órdenes lo enseña sin la traza. Cuanto antes, mejor: los límites de un número van en `Params`, y lo que depende de otra pieza, como un trozo que no cabe en la secuencia, en `build`.

Para leer un archivo están `read_toml` y `read_json`, de `config.py`. Comprueban los tipos sin convertir nada y ponen el nombre del archivo en el mensaje.

## Escribir un experimento

Un experimento se parte en unidades de trabajo que se puedan repetir por separado. Cada una depende solo de la configuración, de los datos y de su semilla:

```python
def run(self, recorder: Recorder) -> None:
    left = [seed for seed in recorder.seeds if not recorder.finished(f"gru/seed-{seed}")]
    for at, seed in enumerate(left):
        if at and recorder.time_is_up():  # el turno se ha acabado: quien repita la orden seguirá por aquí
            return
        recorder.measure(f"gru/seed-{seed}", self._train(seed))
```

- `recorder.uses` apunta la huella de cada conjunto antes de leerlo. Si cambia a mitad de la ejecución, esta se niega a seguir.
- `recorder.measure` escribe las medidas de la unidad de una vez, y con eso queda hecha. Tiene que ser lo último.
- Las medidas salen de `evaluation/scores.py`, para que un nombre signifique lo mismo en todas partes, y hay una fila por rodamiento. Los tiempos no van en `measures.csv`: cambian de una vez a otra.
- En CPU, el número de hilos de PyTorch cambia las últimas cifras. Si las medidas salen de un entrenamiento en CPU, fíjalo, como hace la demostración.
- Para contar lo que pasa se usa `logging`. Solo los módulos de `commands` escriben en la salida.
- `build` junta las piezas una vez. Así, las que no encajan se saben antes de que exista la ejecución.
- Una prueba apunta qué rodamientos llegan a cada cosa que aprende, también al codificador. Si se cuela uno de los reservados no hay ningún error, solo resultados mejores. En [`tests/experiments/test_demo.py`](../tests/experiments/test_demo.py) hay una para el codificador y otra para la recta.

[`experiments/demo.py`](../src/neurophm/experiments/demo.py) hace todo esto.

## Variables de entorno

| Variable | Para qué | Si no se pone |
|---|---|---|
| `NEUROPHM_DATA` | carpeta de los conjuntos convertidos | `data/` |
| `NEUROPHM_RUNS` | carpeta de las ejecuciones | `runs/` |
| `NEUROPHM_BACKEND` | motor de los cálculos pesados. Por ahora solo hay `python`: `native`, el módulo en C++, está por hacer, y pedirlo es un error | `python` |
| `ORT_DISABLE_TELEMETRY` | con `1`, ONNX Runtime no informa de su uso | la pone el paquete |

## Qué hace el CI

| Workflow | Cuándo | Qué comprueba |
|---|---|---|
| `ci.yml` | cada PR y `main` | `make setup`, `make check` y que no quede nada sin guardar. Llama a los dos siguientes |
| `security.yml` | desde `ci.yml` y cada lunes | secretos en todo el historial (gitleaks), el código (Bandit y Semgrep), avisos publicados sobre las dependencias (pip-audit y Trivy), sus licencias y la configuración (Trivy) y los propios workflows (zizmor y actionlint) |
| `integration.yml` | desde `ci.yml` | ejecuta la demostración, instala el paquete sin PyTorch en otro entorno y comprueba que allí el modelo exportado da la misma respuesta |
| `release.yml` | etiquetas `v*` | construye y publica una versión |

El trabajo `required` falla si falla o se cancela cualquiera de los demás, así que es el único que hay que exigir para fusionar un PR.

Para pasar en tu equipo lo que no necesita Docker:

```bash
uv run --isolated --locked --only-group security bandit --quiet --recursive src
uv run --isolated --locked --only-group security zizmor .github
```

`--isolated` las instala aparte y deja `.venv` como está. Las órdenes de gitleaks, Semgrep, Trivy y actionlint están en `security.yml` y solo necesitan Docker.

## Dependencias

Lo que necesita quien usa un modelo va en `dependencies`; lo que solo necesitan los experimentos, en el extra `research`; las herramientas, en los grupos `dev` y `security`. Después de tocar `pyproject.toml`, `uv lock` pone al día `uv.lock`.

El CI falla con una licencia que nadie ha leído y con un aviso de seguridad nuevo. Lo que se acepta se escribe con su motivo en `.github/trivy.yaml` y en `.github/trivyignore.yaml`. Los avisos llevan además una fecha: cuando pasa, hay que volver a mirarlos.

Dependabot propone las novedades cada semana y deja pasar siete días desde que se publica una versión, porque las que traen algo malicioso se suelen descubrir en los primeros.

## Publicar una versión

1. En un PR, cambia `__version__` en `src/neurophm/__init__.py` y pon la versión y la fecha en lugar de «Unreleased» en `CHANGELOG.md`.
2. Cuando esté en `main` y con el CI en verde, crea la etiqueta `v<versión>` y súbela.

`release.yml` construye la rueda y el código fuente, hace la lista de dependencias con sus huellas (en formato CycloneDX) y crea la versión en GitHub con las notas del CHANGELOG. Se niega si la etiqueta y el paquete no dicen la misma versión o si ese commit no ha pasado `required`.

Todavía no se ha publicado ninguna. Los PR que cambian ese workflow lo ensayan entero, menos el último paso.
