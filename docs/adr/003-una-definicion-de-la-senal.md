# ADR 003: la señal se define una sola vez, y los indicadores se calculan una vez y se guardan

Estado: aceptada. Diciembre de 2026.

## El problema

De cada registro salen varios números: la forma de su espectro, su curtosis, las líneas de una avería. Los usan el entrenamiento, el servicio, los métodos sin red neuronal y, más adelante, un motor en C++. Si dos de esas partes entienden una transformada de manera distinta, un modelo recibe en producción algo que no vio al entrenar, y nada avisa.

Pasa con facilidad. La misma llamada a una biblioteca da otro resultado si cambia la longitud de FFT que elige por dentro, el borde que añade o la ventana que toma por defecto.

## La decisión

- **Un solo sitio para los parámetros.** `signal/definition.py` tiene un `dataclass` inmutable por transformada, con todos sus valores. `signal_version` es la huella SHA-256 de todos juntos. Va en cada tabla, en cada ejecución y en cada modelo exportado, y lo que se hizo con otra no se lee.
- **Una sola versión de cada transformada,** con NumPy, SciPy y PyWavelets. Trabaja sobre el último eje, así que vale para un canal y para un lote, y conserva la precisión de la entrada.
- **Una biblioteca nunca decide un parámetro.** La longitud de cada FFT, por ejemplo, la elige `smooth`, y no lo que cada biblioteca considere rápido.
- **Los indicadores se calculan una vez,** con el registro entero, y se guardan en una tabla con una fila por registro y canal: `neurophm features <conjunto>`.
- **Solo `rms` lleva la amplitud.** Los demás no cambian al multiplicar la señal por un número, y los que son un cociente van en logaritmo decimal: restar el arranque sano de un rodamiento dice entonces cuántas veces han crecido.
- **Contar coincidencias para la entropía es la única operación aislada** en una función propia, `match_counts`, porque es la que más tiempo se lleva y la que otro motor puede sustituir sin tocar nada más.

## Por qué

- Con el registro entero, dos frecuencias cercanas se distinguen mejor que en una ventana de 0,1 s, y la línea de una avería destaca más. [`senal.md`](../senal.md) tiene la medida.
- Guardarlos hace que comparar diez modelos no cueste diez veces la entropía.
- Cada `dataclass` lleva una `revision`. Si el código pasa a dar otro número con los mismos parámetros, hay que subirla, y una prueba con valores guardados avisa a quien se olvide.

## Lo que cuesta

- Cambiar un parámetro invalida todas las tablas y todos los modelos, también los que no lo usan. Es más barato volver a calcular que averiguar a cuáles afecta.
- Una columna nueva obliga a calcular la tabla entera otra vez.

## Lo que se descartó

- **Otra versión para la GPU.** Los indicadores se calculan una vez y se guardan, así que no la usaría nadie.
- **Una huella por transformada.** Afinaría más qué tabla sigue valiendo, a cambio de tener que saber de qué depende cada columna.
- **Elegir la banda de la envolvente con el curtograma,** que busca la banda más impulsiva de cada registro. La banda cambiaría de un registro a otro, y la línea de hoy no se podría comparar con la de la semana pasada. Tampoco hace falta elegir: [`senal.md`](../senal.md) compara tres bandas fijas con toda la banda, y ninguna la supera en las dos máquinas.
- **Limpiar la señal antes de medir.** Se llevaría parte de la avería; [`senal.md`](../senal.md) dice cuánta.
- **Exigir que las líneas de las dos pistas sumen el número de bolas.** Es cierto con cualquier ángulo de contacto, pero solo si se conoce el giro exacto, y en IMS casi nunca se ve en la señal. Al probarlo no cambió ningún acierto en HUST, en XJTU-SY ni en IMS, así que solo añadía una condición.
