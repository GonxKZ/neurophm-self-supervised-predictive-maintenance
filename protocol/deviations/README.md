# Cambios en el protocolo

`PROTOCOL.md`, `splits.toml`, `health.toml` y `src/neurophm/evaluation/hypotheses.py` se escribieron antes de medir ninguna red. Se pueden corregir, pero no en silencio: cada cambio deja aquí un archivo que dice qué era, qué es y por qué.

`frozen.toml` no se toca nunca. Guarda las huellas del primer día, y los archivos de esta carpeta cuentan el resto de la historia.

## Cómo se anota uno

1. Cambia el archivo y ejecuta `pytest tests/evaluation/test_protocol.py`. Falla, y su mensaje trae la cabecera ya rellena.
2. Pégala en un archivo nuevo de esta carpeta y escribe debajo el motivo. El nombre empieza por el tema que lo provoca: `labels-regla-de-alarma.md`.
3. Pon en `affects` las carpetas de `results/` cuyas cifras ya no valen. `neurophm report` rechazará sus ejecuciones hasta que se repitan. Si el cambio no altera ninguna medida, como corregir una errata, la lista se queda vacía.

```text
+++
date = "2027-01-15"
file = "protocol/health.toml"
replaces = "la huella que tenía el archivo"
sha256 = "la que tiene ahora"
affects = ["baselines", "labels"]
+++

Qué se ha visto, por qué la regla anterior no servía y qué cifras cambian. Si el cambio se ha hecho después de ver
resultados, se dice cuáles se habían visto.
```

Cada archivo sustituye a la última versión, así que los cambios de un mismo archivo forman una cadena. Si dos ramas cambian lo mismo a la vez, la prueba falla al juntarlas: la segunda tiene que partir de la primera.

Cambiar una hipótesis después de ver su resultado la convierte en exploratoria, y así hay que publicarla.
