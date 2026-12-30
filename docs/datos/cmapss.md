# C-MAPSS

No son rodamientos ni vibración. La NASA simuló motores de avión que se degradan vuelo a vuelo, y de cada vuelo guardó tres ajustes de operación y veintiuna medidas. Está aquí para probar los modelos de vida restante en un problema con cientos de unidades y con muchos resultados publicados.

| Parte | Motores de entrenamiento | Motores de prueba | Regímenes de vuelo | Modos de fallo |
|---|---|---|---|---|
| FD001 | 100 | 100 | 1 | 1 |
| FD002 | 260 | 259 | 6 | 1 |
| FD003 | 100 | 100 | 1 | 2 |
| FD004 | 249 | 248 | 6 | 2 |

Son 709 motores de entrenamiento y 707 de prueba, con 265 256 vuelos. Se llaman `cmapss/FD001-train-1`, `cmapss/FD001-test-1`… y cada parte es un ensayo.

## Condiciones de uso

- **Licencia:** ninguna. El [catálogo de la NASA](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) dice que no está especificada.
- **Aquí:** ni los datos ni los modelos entrenados con ellos se publican ([ADR 004](../adr/004-que-se-publica.md)).
- **Cita:** A. Saxena, K. Goebel, D. Simon, N. Eklund. Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation. 1st International Conference on Prognostics and Health Management (PHM08), Denver, CO, 2008.

## Lo que hay que saber

- **Un vuelo es un registro de una sola muestra y 24 canales**, de `setting_1` a `sensor_21`, y cuenta como un minuto. Donde ponga minutos, son vuelos.
- **Los motores de prueba se cortaron antes de fallar.** En su último registro `remaining_minutes` no vale cero, sino los vuelos que les quedaban según la NASA: entre 6 y 195.
- **El documento que lo acompaña cambia de sitio los motores de FD004.** Dice 248 de entrenamiento y 249 de prueba, y es al revés. También habla de 26 medidas, y hay 21.
- **En FD002 y FD004 manda el régimen de vuelo.** Las medidas cambian más con él que con la degradación, así que hay que normalizar dentro de cada régimen.
- **`sha256` no cuenta ni el motor ni el vuelo**, solo las 24 medidas. Una copia con otro número se notaría.

## Para qué sirve y para qué no

Sirve para comprobar que un modelo de tendencia está bien programado, y para ver qué pasa con pocas etiquetas o con sensores que faltan.

No sirve para decir nada de los rodamientos. No tiene señal que pasar por el codificador, y una mejora aquí no es una mejora allí. Sus resultados van en una tabla aparte.
