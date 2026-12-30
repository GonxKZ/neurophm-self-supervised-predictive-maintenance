# HUST

La Universidad de Ciencia y Tecnología de Hanói cortó con hilo una muesca de 0,2 mm en la pista interior, en la exterior, en una bola o en dos piezas a la vez, y grabó cada rodamiento a 51 200 Hz con tres cargas. Son 33 rodamientos de cinco modelos, del 6204 al 6208, y 99 grabaciones.

| | sano | interior | exterior | bola | interior y bola | interior y exterior | exterior y bola |
|---|---|---|---|---|---|---|---|
| 6204 | sí | sí | sí | | | sí | sí |
| 6205 a 6208 | sí | sí | sí | sí | sí | sí | sí |

Los rodamientos se llaman `hust/6205-healthy`, `hust/6205-inner`, `hust/6205-inner-ball`… Cada uno es un ensayo con tres registros: 0, 200 y 400 W de carga.

## Condiciones de uso

- **Licencia:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hay que citar a los autores, enlazar la licencia y decir qué se ha cambiado.
- **Aquí:** se pueden publicar los modelos entrenados con ellos ([ADR 004](../adr/004-que-se-publica.md)). El conversor pasa la señal a 32 bits y no cambia nada más.
- **Cita:** N. D. Thuan, H. S. Hong. HUST bearing: a practical dataset for ball bearing fault diagnosis. Mendeley Data, V3, 2023. [doi:10.17632/cbv7jyx4p9.3](https://doi.org/10.17632/cbv7jyx4p9.3)

## Lo que hay que saber

- **La variable `fs` de los archivos no es la frecuencia de muestreo.** Es el giro del eje en Hz, entre 22,5 y 25. Aquí está en `speed_hz`.
- **Las grabaciones no duran lo mismo.** Casi todas tienen diez segundos, pero nueve no llegan (la más corta, `OB402`, dura 2,4), ocho traen una muestra de más e `IB600` dura casi once. En la matriz, las cortas se rellenan con ceros hasta la más larga de su ensayo, y `samples` dice cuántas muestras son de verdad. `Store.signal` ya devuelve solo esas.
- **Saber si hay avería es trivial.** El RMS mayor de los sanos es 0,28 y el menor de los averiados, 0,40. El conjunto sirve para decir qué pieza falla, no para probar un detector.
- **Hay 29 grabaciones recortadas.** Tocan un tope de 51,15, y todas tienen dañada una bola o la pista interior. Sus golpes de verdad fueron más fuertes.
- **Un rodamiento sano también enseña líneas.** El 6205 sano tiene la de la pista interior.
- **La unidad no está escrita** ni en los archivos ni en el [artículo](https://pmc.ncbi.nlm.nih.gov/articles/PMC10327369/), que además cuenta dos rodamientos sanos y uno averiado menos de los que hay.
- **No son vidas.** `minute` solo ordena las tres grabaciones, y `remaining_minutes` y `failed` están vacíos.

## Para qué sirve y para qué no

Sirve para el diagnóstico entre modelos de rodamiento: entrenar con unos y probar con otro que no se ha visto. Los cinco tienen geometrías distintas, y `Store.geometry` da la de cada uno.

No sirve para la vida restante ni para la alarma. Y las averías son cortes de hilo: se parecen poco a un desgaste que ha crecido solo.
