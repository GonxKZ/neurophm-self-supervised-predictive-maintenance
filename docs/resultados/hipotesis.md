# Las diez hipótesis

Se escribieron antes de medir ninguna red con estos rodamientos, junto con la cuenta que decide cada una. [El protocolo](../../protocol/PROTOCOL.md#las-diez-hipótesis) dice con qué se comparan, qué umbral tienen y por qué.

Un resultado **se cumple** si todo su intervalo pasa el umbral y la *p* corregida es menor que 0,05, **se refuta** si todo el intervalo se queda corto y, si no, **no es concluyente**. Con 22 rodamientos esa tercera salida será frecuente: no encontrar una diferencia no demuestra que no la haya, y por eso se publica el intervalo.

Las cantidades están escritas de manera que más es siempre a favor de la hipótesis.

<!-- table: hypotheses -->

|  | Qué afirma | Se esperaba | Medido | *p* | Resultado |
| --- | --- | --- | --- | --- | --- |
| H1 | Si no se resta el arranque, la predicción de representaciones guarda qué rodamiento es mejor que cuánto se ha gastado | que se cumpla | — | — | sin datos todavía |
| H2 | La predicción de representaciones quita al menos un 10 % del error al autoencoder con máscara, con la misma red | que se refute | — | — | sin datos todavía |
| H3 | Preentrenar quita al menos un 10 % del error cuando hay dos rodamientos etiquetados | que se cumpla con poca ventaja | — | — | sin datos todavía |
| H4 | Con los nueve etiquetados (seis en FEMTO), una red quita al menos un 10 % del error a la recta con el RMS | que ninguna lo consiga | — | — | sin datos todavía |
| H5 | Quitar el nivel de vibración de la entrada empeora la vida restante al menos un 10 % | que se cumpla | — | — | sin datos todavía |
| H6 | Restar la media de cada rodamiento antes de SIGReg quita identidad y conserva el desgaste | no lo sabemos | — | — | sin datos todavía |
| H7 | La cota inferior de la red preentrenada deja aprovechar al menos un tercio de la vida restante en los dos bancos, y se cumple en el 80 % de los rodamientos nuevos mientras quedan 30 minutos o más | que falle la primera parte en FEMTO | — | — | sin datos todavía |
| H8 | El error al predecir la representación avisa antes que el RMS con las mismas falsas alarmas | no lo sabemos | — | — | sin datos todavía |
| H9 | Lo aprendido en un banco quita al menos un 10 % del error en el otro | que no sea concluyente | — | — | sin datos todavía |
| H10 | Antes de la alarma, los árboles de supervivencia ordenan qué rodamiento durará más | que se refute | — | — | sin datos todavía |

<!-- /table -->

La tabla la escribe `neurophm report` con las medidas de `results/`. Nadie la edita a mano, y una prueba falla si no coincide.
