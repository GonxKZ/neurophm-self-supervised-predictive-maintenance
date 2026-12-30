# XJTU-SY

La Universidad Jiaotong de Xi'an y la empresa Changxing Sumyoung llevaron quince rodamientos LDK UER204 hasta el fallo, en tres condiciones, y apuntaron qué pieza se rompió en cada uno. Cada minuto guardaron 1,28 segundos de dos acelerómetros, uno horizontal y otro vertical.

| Condición | Exterior | Interior | Jaula | Varias |
|---|---|---|---|---|
| 35 Hz, 12 kN | 1_1, 1_2, 1_3 | | 1_4 | 1_5: interior y exterior |
| 37,5 Hz, 11 kN | 2_2, 2_4, 2_5 | 2_1 | 2_3 | |
| 40 Hz, 10 kN | 3_1, 3_5 | 3_3, 3_4 | | 3_2: las cuatro piezas |

Son 9 216 registros de 32 768 muestras a 25 600 Hz. El que menos dura es el 2_4, con 42 minutos, y el que más, el 3_1, con 2 538. Los rodamientos se llaman `xjtu-sy/1_1`, `xjtu-sy/1_2`…

## Condiciones de uso

- **Licencia:** ninguna. La [página de los autores](https://biaowang.tech/xjtu-sy-bearing-datasets/) dice que cualquiera puede usarlos para validar algoritmos de pronóstico y pide citar el artículo.
- **Aquí:** ni los datos ni los modelos entrenados con ellos se publican ([ADR 004](../adr/004-que-se-publica.md)).
- **Cita:** B. Wang, Y. Lei, N. Li, N. Li. A Hybrid Prognostics Approach for Estimating Remaining Useful Life of Rolling Element Bearings. IEEE Transactions on Reliability 69(1), 401-412, 2020. [doi:10.1109/TR.2018.2882682](https://doi.org/10.1109/TR.2018.2882682)

Los originales son un RAR de seis partes en MediaFire. El programa saca la dirección de cada parte de su página web, y es lo primero que se romperá si MediaFire la cambia. Entonces `download` da la dirección de la página para bajar la parte a mano, y la carpeta donde dejarla.

## Lo que hay que saber

- **Los archivos se llaman `1.csv`, `2.csv`… `10.csv`.** Por orden alfabético, el 10 iría detrás del 1. El conversor los ordena por número.
- **La jaula no se ve en la vibración.** El 1_4 no enseña ninguna línea de avería, y el 2_3, apuntado como jaula, enseña la de la pista exterior. Lo que se puede evaluar es exterior frente a interior.
- **El 1_4 se rompe sin avisar.** Un minuto antes del final vibra poco más que al principio, 0,75 g frente a 0,63, y en el último registro da golpes de 54 g.
- **El 3_5 no tiene un arranque sano.** Entre los minutos 5 y 12 su nivel se multiplica por más de tres, así que lleva su propia excepción en [`protocol/health.toml`](../../protocol/health.toml).
- **El giro real es entre un 0,8 y un 2,3 % más lento que el nominal.** Las líneas de avería hay que buscarlas con el giro medido en la señal.
- **La avería solo se apunta en el último registro**, que es cuando desmontaron el rodamiento.

## Para qué sirve y para qué no

Es el conjunto principal de la vida restante, y el único de los siete que tiene vidas enteras con la pieza rota en cada una.

No sirve para evaluar averías de jaula ni de bola: hay tres de jaula y ninguna se ve, y bola solo hay en el 3_2, mezclada con las demás.
