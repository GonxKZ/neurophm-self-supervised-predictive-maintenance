# Protocolo

Escrito el 30 de diciembre de 2026, antes de medir ninguna red con estos rodamientos. Dice qué se quiere saber, con qué se mide y qué cuenta como respuesta, para que nadie pueda elegir la cuenta después de ver los resultados. Lo que ya se conocía ese día [está más abajo](#lo-que-ya-se-sabía).

Cuatro archivos quedan congelados, y sus huellas SHA-256 están en [`frozen.toml`](frozen.toml):

| Archivo | Qué fija |
|---|---|
| `protocol/PROTOCOL.md` | este texto |
| `protocol/splits.toml` | qué rodamientos entrenan, validan y puntúan en cada tarea |
| `protocol/health.toml` | la regla de la alarma y sus tres excepciones |
| `src/neurophm/evaluation/hypotheses.py` | la decisión de cada hipótesis, en código |

Cambiar uno exige un archivo en [`deviations/`](deviations/README.md) con el motivo y los resultados que hay que volver a medir. Lo comprueba una prueba.

## Palabras que se usan

- **Fila.** El estado de un rodamiento en un minuto; en IMS, en diez, que es cada cuánto se grabó.
- **Alarma.** El primer momento en que el nivel de vibración supera 1,5 veces el del arranque sano durante cinco filas seguidas. Se calcula sobre la marcha y no se apaga.
- **Inicio del desgaste.** Se calcula con el ensayo entero, así que solo sirve para poner etiquetas y para puntuar. Ningún conjunto dice cuándo empezó el daño, y por eso hay dos definiciones: la última vez que el nivel salió del intervalo sano y el corte que mejor separa un tramo llano de otro que sube.
- **Vida restante.** Los minutos que faltan para el último registro del ensayo.
- **Rodamiento con aviso.** El que tiene al menos tres filas después de su alarma, con algo de vida por delante y 256 minutos o menos. Son 14 de los 15 de XJTU-SY y 8 de los 11 de prueba de FEMTO. Los otros cuatro (XJTU-SY 1_4 y FEMTO 2_4, 2_6 y 2_7) fallaron sin alarma o casi a la vez: su error no diría nada, y las tablas los cuentan aparte.
- **Banco.** La máquina de cada conjunto de datos.

## Las diez hipótesis

Cada una tiene tres salidas.

- **Se cumple** si todo el intervalo del 95 % queda por encima del umbral y la p corregida es menor que 0,05.
- **Se refuta** si todo el intervalo queda en el umbral o por debajo.
- **No es concluyente** en los demás casos.

Una hipótesis con varias partes necesita que se cumplan todas, su p es la mayor de ellas y basta con que una se refute. Dos partes están marcadas como *solo refutan*: no tienen p y no cuentan a favor.

Las diez se corrigen juntas con el método de Holm, que ordena las p y multiplica la menor por diez, la siguiente por nueve, y así hasta la mayor. Mientras falten hipótesis por medir, cada p se multiplica por diez, que es el caso peor de esa corrección. Lo que no esté en esta lista se publica como exploratorio, sin p.

**H1.** Si no se resta el arranque, la predicción de representaciones guarda qué rodamiento es mejor que cuánto se ha gastado.

- Se compara la representación (`latent_forecast`) con sus propias entradas (`inputs`, las mismas 16 filas puestas en un vector), las dos con `start=kept`.
- Primera parte: la sonda de identidad acierta más con la representación. Segunda parte: la sonda de estado acierta menos. El umbral de las dos diferencias es cero.
- Esperamos que se cumpla.

**H2.** La predicción de representaciones quita al menos un 10 % del error al autoencoder con máscara, con la misma red.

- `latent_forecast` frente a `masked_autoencoder`, con dos rodamientos etiquetados.
- Esperamos que se refute: en el trabajo publicado que más se le parece ganó la reconstrucción.

**H3.** Preentrenar quita al menos un 10 % del error cuando hay dos rodamientos etiquetados.

- `masked_autoencoder` frente a la misma red desde cero (`scratch`), con dos rodamientos etiquetados. Se publican también las cifras con uno, cuatro, ocho y nueve, que no deciden.
- Esperamos que se cumpla con poca ventaja.

**H4.** Con los nueve etiquetados (seis en FEMTO), una red quita al menos un 10 % del error a la recta con el RMS.

- `chosen_network` frente a `rms_line`. La tabla enseña también el mejor método sencillo.
- Esperamos que ninguna lo consiga.

**H5.** Quitar el nivel de vibración de la entrada empeora la vida restante al menos un 10 %.

- `scratch` sin la columna del nivel (`without=level`) frente a `scratch` con ella, con todos los etiquetados.
- Esperamos que se cumpla.

**H6.** Restar la media de cada rodamiento antes de SIGReg quita identidad y conserva el desgaste.

- `latent_forecast_centred` frente a `latent_forecast`. SIGReg es el término que evita que todas las representaciones acaben siendo iguales.
- Primera parte: la sonda de identidad acierta menos, con umbral cero. Segunda parte: la sonda de estado no pierde más de 0,05 de AUROC.
- No lo sabemos.

**H7.** La cota inferior de la red preentrenada deja aprovechar al menos un tercio de la vida restante en los dos bancos, y se cumple en el 80 % de los rodamientos nuevos mientras quedan 30 minutos o más.

- `masked_autoencoder_ensemble`: la media de los cuantiles de las tres semillas, con α = 0,2.
- Primera parte: la vida aprovechada, en XJTU-SY y en FEMTO por separado, con umbral de un tercio. Las dos tienen que cumplirse.
- Segunda parte, *solo refuta*: la proporción de rodamientos en los que la cota no falla nunca, con su intervalo exacto. La promesa está en juego en 16 rodamientos, y ni acertando en los 16 llega el intervalo a quedar por encima del 80 %. Fallando en ocho o más queda entero por debajo.
- Esperamos que falle la primera parte en FEMTO.

**H8.** El error al predecir la representación avisa antes que el RMS con las mismas falsas alarmas.

- `latent_forecast` frente a `tuned_rms`, en los 26 rodamientos de prueba, los dos con el umbral fijado en entrenamiento con el mismo criterio. Se comparan los minutos de adelanto respecto al fallo; el que no avisa tiene cero.
- Condición que *solo refuta*: de todas las falsas alarmas que dan los dos en esos rodamientos, la parte que es del RMS. Si su intervalo exacto queda en la mitad o por debajo, el detector avisa antes porque salta más veces. La tasa por hora que se publica es la del ensayo 3 de IMS, que ninguno de los dos ha visto.
- No lo sabemos.

**H9.** Lo aprendido en un banco quita al menos un 10 % del error en el otro.

- De XJTU-SY a FEMTO y al revés, juntando los rodamientos de las dos direcciones: `masked_autoencoder` con los datos del primer banco y dos rodamientos etiquetados del segundo, frente a `scratch` solo con esos dos (`source=none`).
- Esperamos que no sea concluyente.

**H10.** Antes de la alarma, los árboles de supervivencia ordenan qué rodamiento durará más.

- `survival_trees`, entrenados con `rows=before_alarm`. Se comparan parejas de rodamientos del mismo grupo de prueba, a la misma edad y antes de su alarma, y se cuenta cuántas ordena bien. Umbral: 0,6. Al azar saldría 0,5.
- Esperamos que se refute.

### Qué lee cada una

Estos son los nombres con los que los experimentos escriben sus medidas en `measures.csv`:

| | `method` | Frente a | `metric` | `labels` | `setting` | Repartos |
|---|---|---|---|---|---|---|
| H1 | `latent_forecast` | `inputs` | `identity`, `state_auroc` | 0 | `start=kept` | `xjtu-life/group-1`, `femto-life` |
| H2 | `latent_forecast` | `masked_autoencoder` | `mae_256` | 2 | | `xjtu-life`, `femto-life` |
| H3 | `masked_autoencoder` | `scratch` | `mae_256` | 2 | | `xjtu-life`, `femto-life` |
| H4 | `chosen_network` | `rms_line` | `mae_256` | todas | | `xjtu-life`, `femto-life` |
| H5 | `scratch` | `scratch` | `mae_256` | todas | vacío y `without=level` | `xjtu-life`, `femto-life` |
| H6 | `latent_forecast_centred` | `latent_forecast` | `identity`, `state_auroc` | 0 | | `xjtu-life`, `femto-life` |
| H7 | `masked_autoencoder_ensemble` | un tercio y el 80 % | `usable_life`, `bound_broken` | todas | | `xjtu-life`, `femto-life` |
| H8 | `latent_forecast` | `tuned_rms` | `lead_minutes`, `episodes` | 0 | | `xjtu-life`, `femto-life` |
| H9 | `masked_autoencoder` | `scratch` con `source=none` | `mae_256` | 2 del segundo banco | | `xjtu-to-femto`, `femto-to-xjtu` |
| H10 | `survival_trees` | 0,6 | `ordered_age`, `pairs_age` | todas | `rows=before_alarm` | `xjtu-life`, `femto-life` |

«Todas» son nueve etiquetas en XJTU-SY y seis en FEMTO. Lo que se mide en validación lleva `side=validation`, y ninguna hipótesis lo lee.

## Lo que se decide de antemano

- **Entradas.** La principal del modelo de tendencia es el nivel de vibración más los indicadores que no dependen de la amplitud ni son entropías. Los vectores del codificador de registro son una prueba aparte, exploratoria. La entrada principal de ese codificador es la ventana de 0,1 s.
- **Variantes.** La predicción de representaciones usa SIGReg sin centrar. El preentrenamiento de H3, H7 y H9 es el autoencoder con máscara.
- **Qué puntúan las sondas.** Todos los rodamientos de cada banco, 15 y 17, y cada uno es una pareja.
- **La red de H4.** Se elige en cada reparto con sus rodamientos de validación. FEMTO no tiene: usa la que más veces se eligió en XJTU-SY.
- **Las etiquetas se cuentan en rodamientos enteros.** Con dos, el modelo ve el final de los dos primeros de cada orden de `label_orders`, y hay cinco órdenes fijos. Un rodamiento sin etiqueta se corta antes de fallar, donde dice `cuts`. El codificador de registro es la excepción: ve enteros los ensayos con los que se preentrena, y ninguno de ellos puntúa.
- **Los pasos del ajuste.** Se eligen entre 100, 200, 400 y 800 una vez por reparto y por forma de empezar, con todas las etiquetas y los rodamientos de validación, y valen para cualquier número de etiquetas. FEMTO usa la mediana de los cinco repartos de XJTU-SY. No hay parada temprana.
- **La cota.** α = 0,2 y un margen de treinta minutos, lo que se supone que necesita quien tiene que reaccionar. Se calibra con los rodamientos de entrenamiento, cada uno predicho por una red que no lo ha visto, tampoco en su preentrenamiento. Lo único que esas redes comparten con la principal es cuántos pasos dura el ajuste.
- **El umbral de los detectores.** Sale de los rodamientos de entrenamiento: se baja desde la puntuación más alta de sus horas sanas y se para antes de pasar de un episodio de falsa alarma por cada 24 horas sanas sin alarma. En FEMTO los seis de entrenamiento suman unas diez horas sanas, así que allí no se admite ninguna.

## Lo que ya se sabía

Los rodamientos son públicos, y para diseñar el proyecto se habían medido con ellos varios métodos sencillos. También se llegaron a entrenar algunas redes, para saber cuánto tardan y como ensayo de H1 y H6, pero no se puntuó ninguna. Los umbrales no se han elegido a ciegas:

- **La alarma** se escogió entre siete reglas mirando estos mismos ensayos, también los que puntúan. Se buscó la que menos cambia al mover sus ajustes, no la que da menos error, pero lo que consiga aquí será algo optimista.
- **H1.** Una versión lineal de la predicción de representaciones, que se resuelve sin entrenar, guardaba más identidad si no se restaba el arranque.
- **H4.** La recta con el RMS ya se había comparado con una constante, con una recta de seis columnas y con árboles de decisión. Es la referencia porque ninguno la superaba con claridad.
- **H7.** Una cota hecha con una recta dejaba aprovechar cerca de un tercio de la vida en XJTU-SY y la mitad de eso en FEMTO. De ahí salen el umbral y lo que esperamos.
- **H10.** El nivel de los primeros minutos ordenaba la duración poco mejor que el azar en un banco, y al revés en el otro.

Esas cuentas se repetirán con el código de este repositorio y tendrán su tabla. Ninguna decide una hipótesis.

## Particiones

Son listas de rodamientos enteros, nunca semillas. Los nombres están en `splits.toml`.

| Tarea | Reparto |
|---|---|
| `pretraining` | el codificador de registro aprende con IMS 1 y 2 y tres rodamientos de FEMTO, y valida con otros tres. Ninguno de ellos puntúa |
| `xjtu-life` | cinco grupos de tres rodamientos, uno por condición de trabajo: prueba uno, valida el siguiente y entrenan los otros nueve |
| `xjtu-condition` | tres repartos; cada uno deja fuera una condición de velocidad y carga completa |
| `xjtu-fault` | los mismos cinco grupos, con los once rodamientos a los que se les rompió una sola pista, ocho la exterior y tres la interior, y solo los registros de después de la alarma. Se puntúan juntos |
| `femto-life` | el reparto oficial, con seis para aprender y once de prueba, seguidos hasta el fallo |
| `xjtu-to-femto`, `femto-to-xjtu` | aprende en un banco y prueba en el otro, con cero, uno y dos rodamientos etiquetados del segundo |
| `hust-fault` | cinco repartos; cada uno deja fuera un modelo de rodamiento entero. Se puntúan juntos, porque a un modelo le faltan clases |
| `uored-fault`, `hust-to-xjtu` | control con otra máquina y paso de una a otra |
| `ims-detection` | entrena el ensayo 1, valida el 2 y prueba el 3, del que salen las falsas alarmas por hora |
| `paderborn-life` | deja fuera uno de los cinco ensayos cada vez |

C-MAPSS son motores y no rodamientos: su reparto va en su archivo de configuración y su tabla es exploratoria.

## Medidas principales

| Tarea | La que manda | Siempre al lado |
|---|---|---|
| Vida restante | `mae_256`: error absoluto medio en minutos, después de la alarma y con 256 minutos o menos por delante. Primero la media de cada rodamiento y luego la de los rodamientos con aviso | cero, constante, «queda lo que ha pasado desde la alarma» y recta con el RMS |
| Incertidumbre | rodamientos cuya cota no falla nunca mientras quedan 30 minutos o más, junto a la vida que deja aprovechar | cota cero y cota sin calibrar |
| Averías | Macro-F1 por registro | clase mayoritaria, percentil 95 con las etiquetas barajadas y la regla de las líneas de avería |
| Detección temprana | minutos de adelanto respecto al fallo, a una tasa fija de falsas alarmas | regla del RMS y autoencoder sin entrenar |
| Probabilidades | logaritmo de la verosimilitud, por rodamiento | la proporción de cada clase en entrenamiento |
| Representación | sonda lineal con pocos rodamientos etiquetados | codificador sin entrenar e indicadores |

[`docs/evaluacion.md`](../docs/evaluacion.md) las define todas y dice dónde engaña cada una. Estas cuatro las leen las hipótesis:

- **Sonda de identidad.** Una regresión logística aprende de qué rodamiento es cada fila con la primera mitad de las filas anteriores al inicio del desgaste, y se puntúa con la segunda. Entre las dos se dejan 16 minutos, porque la representación lee 16 filas. Al azar acertaría una de cada quince o de cada diecisiete.
- **Sonda de estado.** Separa el primer quinto de la vida del último en un rodamiento que no ha visto. La etiqueta sale del reloj. Con el nivel o con la alarma, la sonda acertaría por construcción. Se mide con la AUROC, la probabilidad de que una fila del final puntúe más que una del principio.
- **Vida aprovechada.** En cada rodamiento, la mediana de lo que promete la cota entre lo que quedaba de verdad, sin pasar de 1.
- **Adelanto.** Los minutos que van desde la primera alarma del detector hasta el fallo. Una alarma anterior a los dos inicios del desgaste es falsa y no cuenta como adelanto.

## Estadística

- **La muestra es el rodamiento.** Las semillas, los órdenes de etiquetado y los repartos se promedian antes.
- **Semillas.** 0, 1, 2, 3 y 4 en los preentrenamientos y sus sondas y en el detector de H8. 0, 1 y 2 en lo que se ajusta con etiquetas. 0 en lo que no tiene azar. Las hipótesis leen esas y ninguna más: añadir semillas después no cambia la respuesta.
- **Una mejora del error.** En cada rodamiento, `d = log((error de la referencia + 0,5) / (error del método + 0,5))`, en minutos, y la mejora es `1 − exp(−media de d)`. El medio minuto evita que un error casi nulo mande sobre los demás. Para H5, el aumento es `r / (1 − r)`, donde `r` es la mejora de la red que ve el nivel sobre la que no lo ve.
- **Parejas.** La comparación principal junta los 22 rodamientos con aviso de los dos bancos. Cada banco se publica además por separado.
- **Intervalo del 95 %.** Se sortean 10 000 muestras de rodamientos con reemplazo, dentro de cada banco, y se toman los percentiles 2,5 y 97,5 (*bootstrap*). Las proporciones de rodamientos llevan el intervalo exacto de Clopper y Pearson, y las falsas alarmas por hora, el exacto de Poisson.
- **La p.** Wilcoxon por parejas, de una cola y exacta también con empates, sobre las diferencias menos el umbral; en H10, sobre las parejas bien ordenadas de cada rodamiento menos el 60 % de las suyas. En H7 es la t de Student de una cola, porque con los cinco rodamientos de FEMTO la p de Wilcoxon no puede bajar de 1/32 y, corregida por diez, nunca pasaría.
- **Averías.** Permutación exacta: se reparten las etiquetas entre los rodamientos de todas las formas posibles y se mira en qué lugar queda el resultado verdadero.
- **Instantes.** Dos métodos solo se comparan si se han puntuado en las mismas filas. Si no, el programa falla.

## Cuándo cuenta un resultado

1. Ningún rodamiento está a los dos lados, tampoco en el preentrenamiento.
2. Nada mira el futuro, y cada modelo y cada detector pasa `check_prefix`.
3. El umbral, los pasos, los ajustes y el método elegido salen de entrenamiento o de validación. La prueba se mira una vez, al final.
4. Con las etiquetas barajadas entre rodamientos, el resultado cae en la banda del azar.
5. Las cifras salen de ejecuciones terminadas, sin cambios fuera de Git y con las huellas de estos archivos. Si falta una semilla, la tabla lo dice en lugar de promediar las que hay.
6. Cada tabla lleva sus métodos sencillos, aunque ganen.

Que ninguna red gane es un resultado, y se publica igual.
