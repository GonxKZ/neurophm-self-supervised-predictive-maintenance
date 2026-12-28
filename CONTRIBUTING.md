# Cómo proponer un cambio

Si el cambio es grande o toca una decisión de diseño, abre antes una incidencia y cuenta el problema que quieres resolver. Los fallos de seguridad van por otro camino: [`SECURITY.md`](SECURITY.md).

[`docs/desarrollo.md`](docs/desarrollo.md) explica cómo preparar el entorno, cómo se añade una pieza y qué comprueba el CI.

## Antes de abrir el PR

1. Parte de `main` y crea una rama que diga qué haces: `feat/temporal-convolution`, `fix/lost-sensor`.
2. Escribe primero la prueba que falla y después el código que la hace pasar.
3. Pasa `make check`.
4. Si cambia algo que nota quien usa el paquete, apúntalo en `CHANGELOG.md`, y pon al día la documentación en el mismo PR.

Los commits siguen [Conventional Commits](https://www.conventionalcommits.org/es/v1.0.0/) y cuentan el cambio con un verbo: `fix(health): ignore records without a working sensor`. Cada uno deja las pruebas pasando.

En la descripción del PR cuenta qué faltaba o fallaba, qué has hecho, qué has descartado y qué pruebas has ejecutado, con su resultado.

## Idiomas

El código, sus comentarios, los commits, los PR y el CHANGELOG van en inglés. El README y lo que hay en `docs/`, en español.

## Datos, modelos y resultados

- No subas conjuntos de datos, ni trozos de ellos, ni pesos entrenados con datos cuya licencia no permita publicarlos.
- Las particiones de `protocol/splits.toml` están fijadas antes de entrenar. No se cambian para mejorar un resultado.
- Un número que se publica sale de una ejecución que cualquiera puede repetir. Si un método no mejora al sencillo, se cuenta igual.
