# FEMTO (PRONOSTIA)

El instituto FEMTO-ST gastó diecisiete rodamientos en pocas horas, cargándolos mucho más de lo normal, para el reto de la conferencia PHM de 2012. Cada diez segundos guardó una décima de segundo de dos acelerómetros, uno horizontal y otro vertical.

| Condición | Rodamientos de aprendizaje | Rodamientos de prueba |
|---|---|---|
| 1 800 rpm, 4 000 N | 1_1, 1_2 | 1_3 a 1_7 |
| 1 650 rpm, 4 200 N | 2_1, 2_2 | 2_3 a 2_7 |
| 1 500 rpm, 5 000 N | 3_1, 3_2 | 3_3 |

Son 7 534 registros de aprendizaje y 17 355 de prueba, de 2 560 muestras a 25 600 Hz: unas tres vueltas del eje. Los rodamientos se llaman `femto/1_1`, `femto/1_2`…

## Condiciones de uso

- **Licencia:** ninguna. La página original decía que los datos se ponían a disposición de todos y pedía citar el artículo.
- **Aquí:** ni los datos ni los modelos entrenados con ellos se publican ([ADR 004](../adr/004-que-se-publica.md)).
- **Cita:** P. Nectoux, R. Gouriveau, K. Medjaher, E. Ramasso, B. Morello, N. Zerhouni, C. Varnier. PRONOSTIA: An Experimental Platform for Bearings Accelerated Life Test. IEEE International Conference on Prognostics and Health Management, Denver, CO, USA, 2012.

## Dos sitios de donde bajarlo

La NASA ya no sirve este archivo, y queda una copia suya en el Internet Archive. Es la que se usa si no se dice otra cosa, y va despacio: en diciembre de 2026 daba entre 50 y 130 KB/s, o sea, de dos horas y media a seis y media. Hay otra copia en GitHub, que ese mismo mes bajó en dos minutos y medio. Esa no se puede continuar, porque su servidor siempre la manda entera: si se corta, empieza de cero.

```bash
uv run neurophm download femto --param source=github
uv run neurophm convert femto --param source=github
```

Las dos dan los mismos archivos convertidos. La de GitHub la prepara su servidor al pedirla, así que algún día podría cambiar de huella sin que cambie lo de dentro. Entonces `download` la rechazaría.

## Lo que hay que saber

- **La vida restante que publicó el reto cuadra en diez de los once rodamientos de prueba.** El reto enseñó el principio de cada uno y preguntó cuánto quedaba. La respuesta coincide con los registros que faltan, a diez segundos cada uno, salvo en el **1_4**: los datos dicen 2 890 s y el reto publicó 339. Varios trabajos copian el 339 y no se sabe de dónde sale. Aquí se usan los datos.

  | Rodamiento | Registros que enseñó el reto | Total | Quedan, según los datos | Publicado |
  |---|---|---|---|---|
  | 1_3 | 1 802 | 2 375 | 5 730 s | 5 730 s |
  | 1_4 | 1 139 | 1 428 | **2 890 s** | **339 s** |
  | 1_5 | 2 302 | 2 463 | 1 610 s | 1 610 s |
  | 1_6 | 2 302 | 2 448 | 1 460 s | 1 460 s |
  | 1_7 | 1 502 | 2 259 | 7 570 s | 7 570 s |
  | 2_3 | 1 202 | 1 955 | 7 530 s | 7 530 s |
  | 2_4 | 612 | 751 | 1 390 s | 1 390 s |
  | 2_5 | 2 002 | 2 311 | 3 090 s | 3 090 s |
  | 2_6 | 572 | 701 | 1 290 s | 1 290 s |
  | 2_7 | 172 | 230 | 580 s | 580 s |
  | 3_3 | 352 | 434 | 820 s | 820 s |

- **La carpeta `Test_set` repite el principio de `Full_Test_Set`.** El conversor no la lee: habría registros copiados.
- **Un rodamiento usa otro separador.** Los CSV separan con comas, menos los del 1_4, que usan punto y coma.
- **Hay horas mal escritas**, en los registros 2 121 y 2 122 del 1_1. El tiempo sale del número del registro.
- **El final no es siempre el mismo.** El reto definió el fallo como pasar de 20 g, pero cuatro rodamientos no llegan nunca y otros siguen girando mucho después.
- **Cuatro rodamientos tocan el tope del acelerómetro**, 48,15 g: el 1_1, el 1_3, el 1_4 y el 2_3. Ahí el golpe de verdad fue más fuerte.
- **Nadie dice qué se rompió.** Sus autores avisan de que las frecuencias teóricas no encajan con lo que midieron.
- **La temperatura no se convierte.** Falta en cuatro rodamientos y en otros dos da lecturas imposibles.

## Para qué sirve y para qué no

Sirve para la vida restante: son diecisiete vidas enteras, con un reparto oficial entre aprendizaje y prueba que permite comparar con otros trabajos.

No sirve para el diagnóstico, porque no trae la avería, ni para buscar líneas en el espectro: en una décima de segundo no se separan bien.
