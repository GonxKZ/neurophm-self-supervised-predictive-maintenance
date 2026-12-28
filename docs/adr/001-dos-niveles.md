# ADR 001: dos niveles, y la predicción de representaciones en el segundo

Estado: aceptada. Diciembre de 2026.

## El problema

Un sensor graba décimas de segundo cada minuto, y un rodamiento se gasta en horas. Hay que decidir qué lee la red, dónde se predice el futuro y qué se hace con la amplitud de la vibración, que es la señal de gravedad y también lo que más distingue a una máquina de otra.

## La decisión

El modelo tiene dos niveles.

1. **El codificador de registro** lee una ventana de 0,1 s de un solo canal, dividida entre su propio RMS, y devuelve un vector. Con varios canales o ventanas se promedian los vectores.
2. **El modelo de tendencia** lee dieciséis filas seguidas del mismo rodamiento, una por minuto. Cada fila trae el nivel de vibración y lo que se ha calculado de sus registros.

La predicción de representaciones vive en el segundo. [`arquitectura.md`](../arquitectura.md#aprender-sin-etiquetas) dice qué es y en qué se diferencia de JEPA, que la inspira.

El nivel de vibración no entra en la ventana: viaja aparte, como una columna más.

## Por qué

- Predecir una décima de segundo a partir de la anterior no enseña nada del desgaste, porque entre las dos no ha pasado nada. Entre minutos, sí.
- Como la ventana se divide entre su propio RMS, el vector de un registro no depende de la historia. Un registro que llega tarde no obliga a recalcular los demás.
- Con un canal por entrada, la misma red sirve para máquinas con uno o con dos sensores. Si falta uno, no entra en el promedio y no hay que inventarlo.
- Los dos niveles comparten la forma de la entrada, `[lote, entradas, longitud]`, así que cada red y cada objetivo se escribe una vez.

## Lo que cuesta

- El codificador no ve la amplitud, y todo lo que use su vector tiene que recibir el nivel por otro lado.
- Hay dos entrenamientos, uno detrás de otro.
- Lo que no cambia en un rodamiento es fácil de predecir, así que el riesgo principal del segundo nivel es que aprenda a reconocer cada rodamiento y no cómo está. Por eso a cada fila se le resta la media del arranque sano.

## Lo que se descartó

- **Un solo nivel que lea la señal de muchos minutos.** Un minuto a 25 600 muestras por segundo son millón y medio de valores.
- **Un codificador que reciba los dos canales a la vez.** No todas las máquinas tienen dos, y perder un sensor cambiaría la red.
- **Dividir la ventana entre el RMS del arranque.** Conserva la amplitud, pero un registro tardío del arranque obligaría a recalcular todos los vectores.
- **Entrenar los dos niveles a la vez.** No cabe en el tiempo de GPU que hay. Queda como trabajo pendiente.

Hoy están el codificador de registro, los objetivos y las filas de cada rodamiento. El modelo de tendencia no se ha escrito.
