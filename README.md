# NeuroPHM

[![CI](https://github.com/GonxKZ/neurophm-self-supervised-predictive-maintenance/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GonxKZ/neurophm-self-supervised-predictive-maintenance/actions/workflows/ci.yml)

Un rodamiento gastado golpea en cada vuelta, y esos golpes se ven en la vibración de la máquina. NeuroPHM lee registros de un acelerómetro para contestar a cuatro preguntas: si el rodamiento se ha apartado de su nivel sano, qué pieza está dañada, cuánto tiempo queda hasta que falle y cuánto hay que fiarse de cada respuesta.

El proyecto es también un experimento. Hay mucha vibración grabada y muy pocos rodamientos llevados hasta el fallo, así que quiere medir cuánto ayuda aprender primero de señales sin etiquetar cuando solo se ha visto fallar a unos pocos.

## Qué funciona hoy

Están hechos la base, los datos y un recorrido completo en pequeño, con rodamientos inventados:

- **Los datos.** Dos órdenes descargan siete conjuntos públicos, comprueban que son los publicados y los pasan a un formato común.
- **La alarma.** Salta cuando el nivel de vibración pasa de una vez y media el de los primeros minutos del rodamiento, cinco registros seguidos.
- **La vida restante.** Después de la alarma, una recta sobre el nivel da una mediana y una cota inferior. La cota se calibra con rodamientos que la recta no ha visto.
- **El modelo exportado.** Es una carpeta con archivos de texto que se puede usar sin PyTorch. Lleva una historia de prueba con su respuesta, y si al cargarlo no sale la misma, se rechaza.
- **Las ejecuciones.** Cada experimento deja una carpeta con su configuración completa, sus medidas y el entorno en el que corrió. Si se corta, se repite la orden y sigue por donde iba.
- **El entrenamiento sin etiquetas.** Hay dos redes y dos objetivos de aprendizaje, uno que rellena trozos tapados de la señal y otro que predice la representación de lo que viene después. Se entrenan, pero la respuesta todavía no los usa.

## Qué falta

- Comprobar la calidad de cada señal y calcular los indicadores que dicen qué pieza está dañada. Hasta entonces la respuesta sobre la avería es siempre `unknown`.
- Entrenar con datos reales y publicar los resultados. **No hay ninguno todavía**, y los números de la demostración no lo son. Las particiones de entrenamiento y prueba ya están fijadas en [`protocol/splits.toml`](protocol/splits.toml).
- El servicio HTTP, su página y el módulo en C++.

## Instalación

Hace falta Linux en x86-64 y [uv](https://docs.astral.sh/uv/getting-started/installation/), que instala también Python 3.12.

```bash
git clone https://github.com/GonxKZ/neurophm-self-supervised-predictive-maintenance.git
cd neurophm-self-supervised-predictive-maintenance
make setup
```

El entorno ocupa unos 2 GB, casi todo por PyTorch, y no necesita GPU. Para usar una de NVIDIA, cambia `make setup` por `uv sync --locked --extra research --extra cuda`.

## La demostración

No descarga nada ni usa GPU:

```bash
make demo
```

Inventa ocho rodamientos que se gastan y se guarda el último. Con los otros siete entrena unos pasos el autoencoder con máscara, ajusta la recta y calibra su cota. Después exporta el modelo y le pregunta por el rodamiento que ha guardado, diez minutos después de su alarma:

```text
inventing 8 bearings that wear out
masked_autoencoder/seed-0: reconstruction of 1.01 on synthetic/8 after 50 steps
rms_line: learnt from 7 bearings, and calibrated with 7
exported to runs/20261228-111436-demo/model, and this is its answer for synthetic/8 at minute 112:
{
  "installation_id": "synthetic/8",
  "acquired_at": "2026-01-01T01:52:00Z",
  "signal_sha256": "c430fbddd2678159a7d1b988fe2f90de54ed30191d6e2014413aa10554c22e3f",
  "quality": {
    "usable": true,
    "issues": []
  },
  "anomaly": {
    "status": "ok",
    "alarm": true,
    "alarm_since": "2026-01-01T01:42:00Z"
  },
  "diagnosis": {
    "status": "unknown",
    "reason": "this model does not diagnose faults",
    "candidates": []
  },
  "remaining_life": {
    "status": "ok",
    "median_h": 1.231996185120146,
    "low_h": 0.6510614260985405,
    "high_h": 1.979023638342831,
    "coverage": 0.8,
    "holds_above_h": 0.5
  },
  "versions": {
    "application": "0.1.0.dev0",
    "model": "demo 1",
    "signal": "3f044c2f0390564fe9ce0f4db120387765bc0dd53cae10d95781f589cf84ec61"
  }
}
what it could not know: synthetic/8 lasted another 0.75 hours
runs/20261228-111436-demo
```

Cómo se lee:

- `median_h` es lo que la recta cree que queda, 1,23 horas. Se equivocó: quedaban 0,75.
- `low_h` es la única cifra con una promesa: o queda menos de media hora (`holds_above_h`), o quedan al menos 0,65 horas. El objetivo es que se cumpla en ocho de cada diez rodamientos nuevos (`coverage`), siempre que se parezcan a los de calibración. Aquí se cumplió. [`docs/arquitectura.md`](docs/arquitectura.md#la-vida-restante-y-su-cota) cuenta los límites de esa promesa.
- `diagnosis` dice `unknown` porque este modelo no sabe de averías.
- El autoencoder acaba con un error de 1,01, y dejar los huecos a cero daría 1. En cincuenta pasos no aprende nada: está ahí para probar que el entrenamiento funciona de principio a fin.

La última línea es la carpeta de la ejecución. `uv run neurophm runs` las enumera todas, y `uv run neurophm components networks` dice qué redes se pueden nombrar en un archivo de configuración. El de la demostración es [`configs/demo.toml`](configs/demo.toml).

## Los datos

El repositorio no lleva datos. Los descarga de quien los publica, comprueba el SHA-256 de cada archivo antes de abrirlo y los convierte:

```bash
uv run neurophm download hust
uv run neurophm convert hust
```

| Conjunto | Qué es | Descarga | Licencia |
|---|---|---|---|
| [`ims`](docs/datos/ims.md) | tres ensayos de días o semanas, con cuatro rodamientos cada uno | 1,06 GB | sin aclarar |
| [`femto`](docs/datos/femto.md) | diecisiete rodamientos gastados en horas | 1,16 GB | ninguna |
| [`xjtu-sy`](docs/datos/xjtu-sy.md) | quince rodamientos hasta el fallo, con la pieza rota | 4,44 GB | ninguna |
| [`hust`](docs/datos/hust.md) | 33 rodamientos de cinco modelos, con cada avería | 0,67 GB | CC BY 4.0 |
| [`uored`](docs/datos/uored.md) | veinte rodamientos, antes y después de dañarse | 0,30 GB | CC BY 4.0 |
| [`paderborn-ldm`](docs/datos/paderborn-ldm.md) | cinco rodamientos con giro y carga que cambian | 7,40 GB | CC BY 4.0 |
| [`cmapss`](docs/datos/cmapss.md) | 1 416 motores de avión simulados | 0,01 GB | ninguna |

Las dos órdenes se pueden cortar y repetir: siguen por donde iban. Los datos quedan en `data/`, o donde diga `NEUROPHM_DATA`. Cada conjunto tiene una ficha con sus condiciones, su cita, sus trampas y para qué no sirve, y [`docs/datos/`](docs/datos/README.md) cuenta el formato común. Los modelos entrenados con los cuatro que no tienen licencia libre no se publican, y el [ADR 004](docs/adr/004-que-se-publica.md) dice por qué.

## Para saber más

- [`docs/arquitectura.md`](docs/arquitectura.md): las piezas, cómo encajan y qué se ha descartado.
- [`docs/datos/`](docs/datos/README.md): los conjuntos, uno a uno, y el formato común.
- [`docs/desarrollo.md`](docs/desarrollo.md): cómo se trabaja en el repositorio y qué comprueba el CI.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) para proponer un cambio y [`SECURITY.md`](SECURITY.md) para avisar de un fallo de seguridad.
- [`CHANGELOG.md`](CHANGELOG.md): qué ha cambiado, en inglés.

## Privacidad

NeuroPHM no manda nada a ningún sitio. Solo `neurophm download` abre conexiones, para pedir los archivos a los servidores de cada conjunto, y no se identifica más que como un programa que descarga datos. ONNX Runtime, una de sus bibliotecas, sí informa a Microsoft de su uso si nadie se lo impide, y por eso el paquete pone `ORT_DISABLE_TELEMETRY=1` en cuanto se importa. Si ya has dado otro valor a esa variable, se respeta el tuyo.

## Licencia

El código se publica con licencia [MIT](LICENSE). Los datos y los modelos de terceros conservan la suya y no se incluyen en el repositorio.
