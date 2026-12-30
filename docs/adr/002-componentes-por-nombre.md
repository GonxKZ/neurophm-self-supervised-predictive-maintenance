# ADR 002: los componentes se encuentran por el nombre de su módulo

Estado: aceptada. Diciembre de 2026.

## El problema

El proyecto compara muchas piezas del mismo tipo: redes, objetivos, modelos de vida restante, conjuntos de datos y experimentos. Las escriben varias personas a la vez, y un archivo de configuración tiene que poder nombrarlas y ajustar sus parámetros. Un registro central, sea una lista o un diccionario, obliga a que todas toquen el mismo archivo.

## La decisión

El nombre de un componente es el de su módulo: `networks/gru.py` es la red `gru`. Cada módulo define `Params`, un modelo de pydantic que rechaza las claves desconocidas, y `build(params, …)`, que lo construye. `components.py` mira qué módulos hay en la carpeta.

Un parámetro que nombra otro componente lo dice en su tipo:

```python
class Params(Strict):
    network: Annotated[Choice, Of("networks")] = Choice(name="patch_transformer")
```

Así el programa puede bajar hasta el último componente, comprobar cada clave antes de ejecutar nada y apuntar en `run.json` los valores por defecto de todos.

## Por qué

- Añadir una pieza es añadir un archivo y sus pruebas. Dos ramas que añaden dos redes no chocan.
- Una sola prueba, `tests/test_components.py`, recorre las carpetas, construye cada componente con sus valores por defecto y comprueba que cumple su contrato. Quien añade uno no tiene que acordarse de apuntarlo en ella.
- Un nombre que viene de un archivo solo se importa si está en la carpeta. No sirve para cargar cualquier módulo de Python.

## Lo que cuesta

- Cambiar el nombre de un módulo cambia el nombre que usan las configuraciones.
- El editor no puede seguir el salto desde el TOML hasta el código.
- `build` recibe argumentos con nombre, y los tipos no comprueban la llamada. Lo compensan la prueba anterior y `create`, que rechaza lo que no cumple el contrato que se le pide.

## Lo que se descartó

- **Un diccionario de nombres.** Es el archivo que todos tendrían que tocar.
- **Decoradores que se apuntan al importar.** Hay que importar todos los módulos para que existan, y con ellos PyTorch, solo para listar los nombres.
- **Rutas de Python en la configuración,** como `paquete.modulo.Clase`. Un archivo podría importar cualquier cosa, y un cambio de sitio rompería las configuraciones guardadas.
- **Puntos de entrada de paquetes instalados.** Sirven para que terceros añadan piezas, y aquí todas viven en el mismo repositorio.
