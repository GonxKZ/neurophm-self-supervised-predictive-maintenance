# UORED-VAFCLS

La Universidad de Ottawa quitó las tapas y la grasa a veinte rodamientos, los hizo girar hasta que se dañaron solos y grabó cada uno tres veces: sano, con la avería empezando y con la avería avanzada. Es el único de los siete conjuntos con el mismo rodamiento antes y después.

| Rodamientos | Pieza que se daña | Modelo |
|---|---|---|
| 1 a 5 | pista interior | NSK 6203ZZ |
| 6 a 10 | pista exterior | FAFNIR 203KD |
| 11 a 15 | una bola | FAFNIR 203KD |
| 16 a 20 | jaula | FAFNIR 203KD |

Son sesenta grabaciones de diez segundos a 42 000 Hz. Los rodamientos se llaman `uored/1` a `uored/20`, y cada uno es un ensayo con tres registros en ese orden.

## Condiciones de uso

- **Licencia:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hay que citar a los autores, enlazar la licencia y decir qué se ha cambiado.
- **Aquí:** se pueden publicar los modelos entrenados con ellos ([ADR 004](../adr/004-que-se-publica.md)). El conversor se queda con el acelerómetro, lo pasa a 32 bits y guarda la escala para leerlo en g.
- **Cita:** M. Sehri, P. Dumond. University of Ottawa Rolling-element Dataset - Vibration and Acoustic Faults under Constant Load and Speed conditions (UORED-VAFCLS). Mendeley Data, V5, 2023. [doi:10.17632/y2px5tg92h.5](https://doi.org/10.17632/y2px5tg92h.5)

## Lo que hay que saber

Cuatro cosas delatan la avería sin mirar la vibración. Un clasificador que las use acertará aquí y en ningún otro sitio.

- **La componente continua del acelerómetro**, que es el valor medio de la señal. Con la pista interior dañada está entre 46,6 y 55,6 m/s², y con la exterior o la bola, entre 0,9 y 3,1. En los sanos tampoco es siempre pequeña: en cuatro de los de jaula va de 48 a 113, y en el 2 llega a 164. Se guarda tal cual, porque el conversor no corrige las señales, y se quita al calcular el nivel y las ventanas.
- **La carga.** Las averías de bola se midieron sin carga y lo demás con 400 N. Está en `load_n`, y no puede ser una entrada del modelo.
- **El modelo de rodamiento.** Todos los de pista interior son de una marca y los demás, de otra.
- **La temperatura**, que sube con la avería. No se convierte, como tampoco el micrófono.

Hay una más en la velocidad:

- **La velocidad anotada no es la real.** En los rodamientos de bola apunta unas 1 720 rpm, y en la señal se miden unas 1 783. Quien busque las líneas con la anotada no las encontrará. Como además señala a los de bola, `speed_hz` lleva en todos la nominal, 1 750 rpm.

Y otra confunde a quien sí mira la vibración:

- **Con la pista interior dañada, los picos no salen donde dice la fórmula.** En nueve de las diez grabaciones caen en múltiplos exactos del giro, como un golpe por vuelta. En este rodamiento quedan tan cerca de las frecuencias de avería que es fácil confundirlos.

## Para qué sirve y para qué no

Sirve para comparar un rodamiento consigo mismo y para comprobar si un diagnóstico aprendido en otro banco se sostiene en este.

No sirve para la vida restante: hay tres momentos sueltos y nadie apuntó cuánto trabajo hubo entre ellos. `minute` solo los ordena.
