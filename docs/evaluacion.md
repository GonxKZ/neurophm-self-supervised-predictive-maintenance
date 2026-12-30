# Cómo se evalúa

Aquí está con qué se mide cada cosa, cómo se calcula y cuándo la medida da una impresión equivocada. [El protocolo](../protocol/PROTOCOL.md) dice qué se quiere saber y qué cuenta como respuesta, y se escribió antes de medir ninguna red.

Cada fórmula está escrita una sola vez, en `src/neurophm/evaluation/` o en `src/neurophm/uncertainty.py`. Los experimentos llaman a las funciones de `scores.py`, que dejan en `measures.csv` una línea por rodamiento con los nombres que aquí van en `letra de código`.

Tres cosas valen para todas las medidas:

- **El dato es el rodamiento.** Primero se promedia dentro de cada uno y después entre ellos. Las semillas y los órdenes de etiquetado se promedian antes. [El ADR 005](adr/005-todo-por-rodamiento.md) explica por qué.
- **Cada tabla lleva sus métodos sencillos,** en cursiva y aunque ganen. Una cifra sola no dice si es buena.
- **Los métodos de una tabla se puntúan en los mismos instantes.** Si uno responde en menos filas que otro, `neurophm report` se para y dice en qué rodamiento.

## Vida restante

`r` son los minutos que quedaban, `r̂` los que dijo el modelo (su mediana) y `T` lo que duró el rodamiento. Se puntúa desde la alarma. El último instante no cuenta, porque ya no queda nada.

| `metric` | Cómo se calcula |
|---|---|
| `mae_256` | media de `\|r̂ − r\|` en los instantes con `r ≤ 256`. Es la que manda |
| `rmse_256` | raíz de la media de `(r̂ − r)²` en los mismos instantes |
| `mae_log_256` | media de `\|log(1 + r̂) − log(1 + r)\|` en los mismos instantes |
| `mae_all` | la de `mae_256`, en todos los instantes desde la alarma |
| `quantile_loss_256` | media de `máx(q·e, (q − 1)·e)`, con `e = log(1 + r) − log(1 + r̂_q)`, para los cuantiles `q` 0,1, 0,5 y 0,9 |
| `width_256` | media de los minutos que hay entre el cuantil 0,9 y el 0,1 |
| `horizon` | lo que quedaba cuando la predicción entró para siempre en la banda `\|r̂ − r\| ≤ 0,2·T`; 0 si la última cae fuera |
| `alpha_lambda` | 1 si `\|r̂ − r\| ≤ 0,2·r` a mitad de camino entre la alarma y el fallo |
| `ordered_age`, `ordered_alarm` | de las parejas que forma cada rodamiento con los demás, cuántas ordena bien el modelo |
| `instants_256`, `pairs_age`, `pairs_alarm` | cuántos instantes o parejas hay detrás de las anteriores |

**El error en minutos** trata igual equivocarse en media hora cuando quedan cuatro horas que cuando quedan cuarenta minutos. `mae_log_256` sí las distingue. Y como `r` nunca pasa de 256, contestar siempre lo mismo ya da un error moderado: por eso la constante está en todas las tablas.

**Los cuantiles.** `quantile_loss_256` mezcla los tres, y un buen valor central tapa unos extremos malos. Un `width_256` pequeño solo es bueno si además se acierta.

**El horizonte** parece medir con cuánta antelación se acierta, pero su banda mide lo mismo toda la vida y cualquier respuesta acaba entrando en ella. Contestar siempre `0,2·T` da un horizonte de `0,4·T`, el 40 % de la vida, sin mirar ningún sensor. Acompaña y no manda.

**α-λ** mira un solo instante y pide un error del 20 % como mucho. Con pocos rodamientos es fácil que varios métodos empaten a cero.

**El orden** se publica como C-index: las parejas bien ordenadas entre todas las parejas, contando como media las que quedan empatadas. `c_index_age` compara dos rodamientos a la misma edad y antes de su alarma; `c_index_alarm`, cuando ha pasado el mismo tiempo desde la de cada uno. Tiene dos trampas:

- No mide el error. Decir siempre el doble de lo que queda lo deja intacto ([Lillelund et al.](https://arxiv.org/abs/2506.02075)).
- Solo vale entre rodamientos distintos del mismo grupo de prueba, que comparten modelo. Dentro de una misma trayectoria, un reloj acierta todas las parejas. Y si cada rodamiento se predice con un modelo que aprendió de los demás, contestar la media ordena al revés: al dejar fuera uno que dura mucho, la media del resto baja. Dentro del grupo, una constante saca 0,5 exacto.

`life.py` tiene tres medidas más, para comparar con otros trabajos. Ninguna decide nada aquí:

| Función | Cómo se calcula | Dónde engaña |
|---|---|---|
| `relative_accuracy` | `1 − \|r − r̂\| / r` | cerca del final divide entre muy poco, y unos minutos hunden la media |
| `convergence` | distancia desde el inicio de la curva de error hasta su centro de masas | solo dice algo si el error baja, y suma minutos de vida con minutos de error |
| `phm2012` | con `E = 100·(r − r̂)/r`, `0,5^(E/20)` si `E > 0` y `0,5^(−E/5)` si no | es la puntuación del [reto de FEMTO](https://raw.githubusercontent.com/wkzs111/phm-ieee-2012-data-challenge-dataset/master/IEEEPHM2012-Challenge-Details.pdf): un solo instante de cada uno de sus once rodamientos |

Las definiciones del horizonte, α-λ, la exactitud relativa y la convergencia son de [Saxena et al.](https://ntrs.nasa.gov/api/citations/20100039169/downloads/20100039169.pdf).

## La cota inferior

La mediana no dice cuánto se puede confiar en ella. Para decidir una parada hace falta otra frase: «o quedan menos de 30 minutos, o quedan al menos los que dice la cota». Tiene que ser verdad durante toda la vida del rodamiento, no de media. Por debajo de 30 minutos no promete nada, porque ya no da tiempo a reaccionar.

```text
s_i     = máximo de  log(1 + cuantil bajo) − log(1 + r)  en los instantes con r ≥ 30
          de cada rodamiento i, con un modelo que no lo ha visto
cota(t) = de las curvas  cuantil_bajo_i(t) − s_i , ordenadas de menor a mayor en cada instante,
          la que ocupa el puesto ⌊α · (n + 1)⌋
```

Es calibración conforme cruzada: mide cuánto se pasó cada modelo en el rodamiento que no vio y lo descuenta. `cross_bound` la calcula. `single_bound` hace lo mismo con un solo modelo, cuando sobran rodamientos para apartarlos.

La garantía demostrada es de `1 − 2α` ([Barber et al.](https://arxiv.org/abs/1905.02928)), y el artículo la prueba con un dato por unidad. Llevarla a una vida entera es deducción nuestra, y por eso se comprueba con rodamientos inventados, en los que se sabe la respuesta. Estos son los que quedan protegidos toda la vida, en 4 000 repeticiones de `tests/test_uncertainty.py`:

| Rodamientos para calibrar | Cota cruzada, α = 0,1 | Con minutos sueltos, α = 0,1 | Cota cruzada, α = 0,2 | Con minutos sueltos, α = 0,2 |
|---|---|---|---|---|
| 9 | 90 % | 75 % | 80 % | 59 % |
| 13 | 93 % | 73 % | 86 % | 59 % |
| 16 | 94 % | 74 % | 82 % | 58 % |

Calibrar con los minutos de todos los rodamientos juntos no cumple lo que promete, y añadir rodamientos no lo arregla. Los errores de esta tabla siguen una normal. Con colas más pesadas, la cota cruzada protege lo mismo y la de los minutos sueltos, entre el 65 y el 83 %.

| `metric` | Cómo se calcula, en los instantes con `r ≥ 30` |
|---|---|
| `bound_broken` | 1 si la cota supera a `r` en alguno |
| `usable_life` | mediana de `mín(cota, r) / r`: la parte de la vida que deja aprovechar |
| `bound_held` | en qué parte de los instantes no lo supera |
| `bound_instants` | cuántos hay. Si no hay ninguno, el rodamiento no cuenta como acierto |

- **Una cota de cero no falla nunca** y no sirve para nada. Se publica siempre junto a la vida que deja aprovechar.
- **`bound_held` engaña** a quien lo lea como la garantía: puede ser del 95 % con la mitad de los rodamientos desprotegidos.
- **Pocos rodamientos dicen poco.** Acertar en 16 de 16 deja un intervalo que empieza en el 79 %.
- La promesa es para el conjunto, no para cada condición de trabajo, y supone que el rodamiento nuevo se parece a los de calibración. En otro banco hay que volver a medirla.

Con las averías se hace lo mismo. `fault_threshold` y `fault_set` dan, en lugar de una etiqueta, todas las que no se pueden descartar, y la verdadera está en el conjunto en todos los registros de un rodamiento nuevo con la probabilidad pedida. Un conjunto con todas las etiquetas también acierta siempre, así que al lado tiene que ir cuántas lleva de media.

## Averías

Los cálculos salen de contar registros: `C[i][j]` son los de la clase `i` a los que se respondió `j`, con todos los rodamientos de prueba juntos. La probabilidad de un registro es la media de la de sus ventanas.

| `metric` | Cómo se calcula |
|---|---|
| `count_<real>_as_<respuesta>` | los registros de cada rodamiento. De ahí salen las dos siguientes y la matriz de confusión |
| `macro_f1` | media, entre las clases, de `2·C[i][i] / (fila i + columna i)`. Es la que manda |
| `balanced_accuracy` | media, entre las clases, de `C[i][i] / fila i` |
| `pr_auc_<clase>` | área bajo la curva de precisión y exhaustividad: `Σ (R_n − R_{n−1})·P_n` |
| `positives_<clase>` | la proporción de registros de esa clase, que es lo que sacaría el azar en la anterior |
| `log_loss` | media de `−log` de la probabilidad que se dio a la clase verdadera, sin bajar de 10⁻⁶ |

- **Hay dos fórmulas con el nombre de Macro-F1.** La otra calcula el F1 de la precisión y la exhaustividad medias, y puede separarse de esta hasta 0,5 ([Opitz y Burst](https://arxiv.org/abs/1911.03347)). Al comparar con otro trabajo hay que mirar cuál usa.
- **La exactitud equilibrada** no ve cuántos registros de las demás clases se cuelan en una pequeña.
- **La PR-AUC depende de cuántos positivos haya.** Un 0,9 es malo si lo son el 95 %. Tampoco se unen sus puntos con rectas, que [sale demasiado optimista](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html).
- **Los registros de un rodamiento se parecen mucho.** Mil registros de once rodamientos son once datos. El intervalo sortea rodamientos y la p reparte las etiquetas entre ellos de todas las formas posibles: con ocho de una clase y tres de otra hay 165, así que no puede bajar de 0,006.

## Detección temprana

Ningún conjunto dice cuándo empezó el daño. Se usan dos inicios, calculados con el ensayo entero y solo para puntuar: la última vez que el nivel salió del intervalo sano y el corte que mejor separa un tramo llano de otro que sube. Lo que hay antes del primero es sano; lo que hay después del segundo, desgastado; y lo de en medio no se cuenta en ninguno de los dos lados.

| `metric` | Cómo se calcula |
|---|---|
| `lead_minutes` | minutos desde la primera alarma que no es falsa hasta el fallo; 0 si no avisa. Es la que manda |
| `undetected` | 1 si no da ninguna alarma, o solo falsas |
| `episodes` | alarmas en las horas sanas. Las separadas por 5 minutos o menos son la misma |
| `healthy_hours`, `alarm_hours` | horas sanas en las que el detector ya respondía, y cuántas de ellas pasó en alarma |
| `delay_last_exit`, `delay_two_segments` | minutos desde cada inicio hasta la alarma |
| `pr_auc_worn` | la PR-AUC de separar las filas desgastadas de las sanas |

Las falsas alarmas por hora son `episodios / horas`, con el intervalo exacto de Poisson.

- **Cero falsas alarmas no es una tasa de cero.** Con ninguna en `H` horas, lo más que se puede afirmar es que hay menos de `3/H`. Entre el arranque y el inicio del desgaste, XJTU-SY tiene unas 100 horas y FEMTO unas 50. El tercer ensayo de IMS tiene unas 990, pero es una sola máquina: sus cuatro rodamientos comparten eje y sus horas se cuentan una vez.
- **Un detector que no se calla nunca** tiene un solo episodio por rodamiento y el mayor adelanto posible. Por eso el umbral se elige contando solo las horas sin alarma (`false_alarm_threshold`), una alarma anterior a los dos inicios nunca cuenta como adelanto y `alarm_hours` va al lado.
- **El umbral promete una tasa en entrenamiento, no en la prueba.** Un solo rodamiento cuyo nivel ronde el umbral puede dar casi todas las falsas alarmas de un banco. Por eso se publican las de la prueba, y no las que se pidieron.
- **El retraso solo existe si hubo aviso.** Quien detecta únicamente los casos fáciles parece rápido, así que se lee junto a `undetected`. Además depende de cuál de los dos inicios se crea, y el adelanto no.
- **En `pr_auc_worn` los rodamientos largos pesan más,** porque ponen más filas.
- **El ajuste por puntos no se usa.** Da por detectado un tramo entero si salta una sola ventana, y con él una puntuación al azar [parece de las mejores](https://arxiv.org/abs/2109.05257).

## Probabilidades

`calibrate` convierte una puntuación en probabilidad con la regresión logística de Platt, `P = 1 / (1 + e^−(a·s + b))`, ajustada en rodamientos que el modelo no ha visto. Como son pocos, no aprende que un caso dañado vale 1: con tres rodamientos dañados aprende que vale cuatro quintos.

`with_prevalence` la traslada a una planta donde el daño es más o menos frecuente: `P' = P·π'/π / (P·π'/π + (1 − P)·(1 − π')/(1 − π))`, con `π` la proporción de casos dañados al calibrar y `π'` la de la planta.

- **La frecuencia lo cambia todo.** Un 0,9 calibrado con la mitad de los casos dañados es un 0,08 donde solo lo está uno de cada cien.
- **Una probabilidad puede estar bien calibrada y no servir.** Contestar siempre la proporción de casos dañados está perfectamente calibrado y no separa nada. Por eso la calibración se publica con una medida de acierto.
- **`log_loss` castiga sin medida estar seguro y equivocarse.** Un solo registro puede decidir la media de un rodamiento.

## Representaciones

Dicen qué sabe un codificador antes de ajustarlo. Los vectores no se tocan: lo que aprende es una sonda, un modelo pequeño que los lee.

| `metric` o función | Cómo se calcula |
|---|---|
| `linear_probe` | regresión logística sobre los vectores, con el mismo peso total para cada rodamiento |
| `nearest_probe` | proporción de cada clase entre los `k` vectores de entrenamiento más parecidos en dirección (coseno) |
| `state_auroc` | en un rodamiento que la sonda no ha visto, la probabilidad de que una fila del último quinto de su vida puntúe más que una del primero |
| `identity` | una sonda aprende de qué rodamiento es cada fila con la primera mitad del tramo sano, y se cuenta en qué parte de la segunda acierta |
| `effective_rank` | `exp(−Σ p·log p)`, con `p` cada valor singular entre la suma de todos: cuántas direcciones se usan de verdad |
| `within_bearing` | `dentro / (dentro + entre)`, con la varianza dentro de los rodamientos y la que hay entre sus medias |
| `cka` | `⟨K, L⟩ / (‖K‖·‖L‖)`, con `K` y `L` los productos entre filas de cada red, centrados sin sesgo y quitada la media de cada rodamiento |

- **La sonda de estado** toma sus etiquetas del reloj. Con el nivel o con la alarma, cualquier vector que lleve el nivel acertaría por construcción.
- **La de identidad** alta no es buena ni mala por sí sola. Lo es cuando la de estado es baja: el vector sabe quién es el rodamiento y no cómo está.
- **El rango efectivo** no mide utilidad. Un ruido con muchas dimensiones lo tiene altísimo.
- **La CKA** dice si dos redes colocan igual los mismos registros, no cuál es mejor. La versión habitual tiende a 1 entre matrices al azar si hay más columnas que filas ([Murphy et al.](https://arxiv.org/abs/2405.01012)). Corregirlo no basta: dos redes que solo distinguen los rodamientos también se parecen, y por eso se resta la media de cada uno. Las filas tienen que estar separadas en el tiempo, porque todo lo que cambia despacio se parece, y al lado va la de dos redes sin entrenar.

## Comparar dos métodos

De cada rodamiento sale una diferencia, `d = log((error de la referencia + 0,5) / (error del método + 0,5))`, y la mejora es `1 − exp(−media de d)`: 0,3 es un 30 % menos de error en un rodamiento típico. Los que duran mucho no mandan sobre los demás, y el medio minuto evita que un error casi nulo lo haga.

El intervalo del 95 % sortea 10 000 veces los rodamientos, dentro de cada banco. La p es la de Wilcoxon por parejas, exacta. `holm` corrige varias a la vez, y `permutation_test` da la p de una clasificación.

- **La mejora y la diferencia de las medias pueden llevarse la contraria.** En la media en minutos mandan los rodamientos con más error; en la mejora pesan todos lo mismo. Un método puede tener peor media y quitar error en la mayoría.
- **«No es concluyente» no es «son iguales».** Hay que mirar hasta dónde llega el intervalo. Con los 22 rodamientos de la comparación principal, un umbral del 10 % y la p multiplicada por diez, una hipótesis se cumple ocho de cada diez veces si la mejora real ronda el 20 % y es casi igual en todos (una desviación de 0,15 en `d`). Si cambia mucho de uno a otro (0,7), tiene que ser del 50 %. Está medido con muestras inventadas de una normal.
- **Con pocos rodamientos el intervalo se queda corto.** Con 4 000 muestras sacadas de una normal, el del 95 % contiene la media verdadera el 84 % de las veces con 5 rodamientos, el 88 % con 8, el 92 % con 14 y el 93 % con 22. Una hipótesis necesita además una p corregida, y las tablas de un solo banco se leen con esto en la cabeza.
- **Las semillas no son datos nuevos.** Entrenar cien veces con los mismos nueve rodamientos no acerca el resultado a lo que pasará con el décimo.

## Que nada mire el futuro

Una media calculada con el ensayo entero, o un filtro centrado, dejan que una fila sepa cómo acabó el rodamiento. El programa no se queja: solo salen resultados mejores que los que se verán después.

```python
check_prefix(model.predict, trajectory)
```

Repite la predicción con la trayectoria cortada en veinte sitios, y también en la alarma, y falla si cambia algo de lo que ya se había dicho. Dentro del arranque sano no corta, porque un modelo puede usarlo entero para restarlo. Sirve también con el `score` de un detector. Cada modelo y cada detector tiene que pasarlo en sus pruebas.

Solo ve lo que se calcula a partir de la trayectoria. Si una columna de `inputs` ya venía mal, hay que cortar los registros con `History.until` y volver a construirla.

## De una ejecución a una tabla

1. Ejecuta el experimento sin cambios pendientes en Git: `neurophm experiment configs/<archivo>.toml`.
2. Copia sus medidas al repositorio: `neurophm runs publish <id> results/<tema>`. Los pesos y las predicciones no se copian.
3. Declara la tabla en `results/<tema>/tables.toml`.
4. Pon su marca en la página, sola en una línea: `<!-- table: <tema>/<nombre> -->`.
5. Ejecuta `neurophm report`, que escribe la tabla debajo de la marca.

`neurophm report --check` no escribe nada y falla si una página no coincide con sus medidas. Se ejecuta como una prueba más.

Los pasos 2 y 5 rechazan una ejecución sin terminar, con cambios que no estén en Git o hecha con otra versión del protocolo o de las particiones. Si falta una semilla, la celda dice cuál en lugar de promediar las demás.

```toml
[life]
runs = ["20270110-101500-life-baselines"]
corner = "Método"
one_seed = ["constant", "rms_line"]      # los que no tienen azar; a los demás se les piden todas las semillas
metric = "mae_256"
splits = ["xjtu-life"]                   # los cinco grupos; "xjtu-life/group-1" es solo uno
labels = "all"                           # si no se dice, ninguna
rows = [
  { text = "Constante", method = "constant", simple = true },
  { text = "Recta con el RMS", method = "rms_line", simple = true },
  { text = "Red", method = "scratch" },
]
columns = [
  { text = "Error (min)" },
  { text = "Frente a la recta", against = { method = "rms_line" } },
  { text = "Sin aviso", metric = "no_warning" },
]
```

La tabla dice lo común, y cada fila y cada columna, lo suyo: `method`, `metric`, `splits`, `labels`, `setting`, `bearing` (uno solo en vez de la media), `against`, `show` y `digits`. `show` puede ser `interval`, que es lo normal, `value` o `seeds`, con la desviación y el valor de cada semilla. Al menos una línea tiene que llevar `simple = true`.

`against` compara. En un error en minutos da la mejora del apartado anterior, y en cualquier otra medida, la diferencia. Además de las que hay en `measures.csv`, una celda puede pedir estas, que salen de ellas:

| `metric` | Qué enseña |
|---|---|
| `macro_f1`, `balanced_accuracy`, `answered_<clase>` | se calculan de los recuentos. La última es la parte de los registros que recibió esa respuesta |
| `c_index_age`, `c_index_alarm` | con todas las parejas de los repartos pedidos y su intervalo |
| `bound_kept` | en cuántos rodamientos no falló la cota, de los que la ponían a prueba |
| `undetected`, `no_warning` | cuántos rodamientos se quedaron sin avisar, y cuántos no tienen tres instantes que puntuar |
| `false_alarms_per_hour` | todos los episodios entre todas las horas |

La tabla `hypotheses` no se declara: sale del protocolo y de todas las ejecuciones publicadas.
