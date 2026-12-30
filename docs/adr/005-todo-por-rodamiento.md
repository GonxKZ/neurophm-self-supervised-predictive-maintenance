# ADR 005: todo se cuenta por rodamiento

Estado: aceptada. Diciembre de 2026.

## El problema

XJTU-SY tiene 9 216 registros y solo quince rodamientos, y el que más duró dejó sesenta veces más registros que el que menos. Dos registros seguidos de uno mismo son casi iguales; dos rodamientos iguales, en la misma máquina y con la misma carga, pueden durar horas distintas.

Si los registros se reparten al azar entre entrenamiento y prueba, el modelo se encuentra en la prueba los vecinos de lo que ya ha visto. Le basta con reconocer el rodamiento. El error sale pequeño y no dice nada del siguiente, que es el único por el que alguien va a preguntar.

## La decisión

La unidad es el rodamiento entero en todas partes:

1. **Repartos.** Son listas de rodamientos escritas en `protocol/splits.toml`. `Fold` rechaza uno que esté a los dos lados, y lo que preentrena no puntúa.
2. **Aprendizaje.** Cada rodamiento pesa lo mismo, dure lo que dure.
3. **Etiquetas.** «Con dos etiquetas» quiere decir que se ha visto el final de dos rodamientos.
4. **Medidas.** Se promedia primero dentro de cada uno. `measures.csv` guarda una línea por rodamiento.
5. **Cota.** Se calibra con un número por rodamiento, lo máximo que se pasó el modelo en él, y promete para su vida entera.
6. **Estadística.** El intervalo sortea rodamientos y las comparaciones los emparejan. Las semillas se promedian antes.

## Por qué

- Es la pregunta que hace quien mantiene una máquina: qué pasará con este rodamiento, que nadie ha visto acabar.
- Las cuentas que tratan cada fila como un dato prometen lo que no cumplen. Con rodamientos inventados, una cota del 80 % calibrada con las filas protege a entre el 58 y el 67 %, y la calibrada por rodamiento, a entre el 80 y el 86 % ([`evaluacion.md`](../evaluacion.md#la-cota-inferior)).
- Con una sola unidad no hay que preguntarse en cada tabla qué se ha promediado con qué.

## Lo que cuesta

- Quedan muy pocos datos. La comparación principal tiene 22 rodamientos, y solo se verán diferencias grandes. Por eso se publica el intervalo y hay una salida que dice «no es concluyente».
- Un ensayo de cuarenta horas aporta lo mismo que uno de una hora.
- Con quince rodamientos no se puede prometer un 95 %: harían falta diecinueve.
- Las cifras salen peores que las de los trabajos que reparten registros sueltos, y no se pueden comparar con ellas.

## Lo que se descartó

- **Repartir registros o ventanas al azar.** Es lo más común, y mide otra cosa.
- **Entrenar con el principio de cada rodamiento y probar con su final.** No hay fuga, pero el modelo ya conoce al rodamiento y nunca ha visto un fallo.
- **Dejar fuera un solo rodamiento cada vez.** Cada uno se predeciría con un modelo distinto, y el orden entre ellos dejaría de significar nada: contestar la media de los demás los ordena al revés. En XJTU-SY se dejan fuera de tres en tres, uno de cada condición. Paderborn sí se reparte así, porque solo tiene cinco ensayos, y de allí no sale ningún orden.
- **Contar las filas y corregir después su parecido** con un modelo de efectos mixtos. Hay que suponer cómo se parecen las filas y estimar cuánto varían los rodamientos con ocho o catorce. La media de cada uno no supone nada y se entiende.
