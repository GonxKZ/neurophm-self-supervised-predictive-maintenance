# ADR 004: qué se publica de los datos de otros

Estado: aceptada. Diciembre de 2026.

## El problema

NeuroPHM necesita siete conjuntos que han hecho otros. Tres llevan una licencia libre, CC BY 4.0: HUST, UORED y Paderborn LDM. Los otros cuatro se pueden descargar y sus autores piden que se cite su trabajo, pero nadie dice si se pueden volver a repartir, ni qué pasa con un modelo entrenado con ellos:

| Conjunto | Qué dice su fuente |
|---|---|
| IMS | el [catálogo de la NASA](https://data.nasa.gov/dataset/ims-bearings) marca «otra licencia» y enlaza a las obras del Gobierno de Estados Unidos, pero los datos los hizo una universidad con una empresa |
| FEMTO | nada sobre la licencia; que se ponen a disposición de todos y que se cite el artículo |
| XJTU-SY | que [cualquiera puede usarlos](https://biaowang.tech/xjtu-sy-bearing-datasets/) para validar algoritmos de pronóstico y que se cite el artículo |
| C-MAPSS | el [catálogo de la NASA](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) pone que la licencia no está especificada |

Esos cuatro tienen casi todas las vidas enteras que hay. Sin ellos no hay experimento.

## La decisión

- **Los datos no se publican, de ningún conjunto.** El repositorio lleva la dirección, el tamaño y el SHA-256 de cada archivo, y el programa que los descarga y los convierte en el equipo de quien lo ejecuta.
- **Las medidas y las figuras se publican**, de los siete, con la cita que piden sus autores.
- **Los pesos se publican solo si todo lo que han visto es CC BY 4.0**, con la atribución que esa licencia pide.

`DatasetInfo.publishable` lo dice en el código: es falso en IMS, FEMTO, XJTU-SY y C-MAPSS. `neurophm download` enseña la licencia y la cita antes de empezar.

## Por qué

- Que algo se pueda descargar no quiere decir que se pueda volver a repartir. Ante la duda, decide quien lo hizo.
- Un modelo aprende de los datos y puede guardar parte de ellos. Se trata como lo más restrictivo que ha visto.
- Una medida no contiene los datos, y publicarla con su cita es para lo que se ofrecieron.
- Con la huella de cada archivo, dos personas saben que han usado lo mismo sin que nadie reparta nada.

## Lo que cuesta

- Quien quiera repetir los experimentos descarga unos 15 GB. Algunos servidores van despacio y otros fallan a ratos.
- Las direcciones se rompen. La de FEMTO ya lo hizo, y hoy depende de una copia en el Internet Archive y de otra en GitHub.
- El modelo de demostración no puede aprender de las mejores vidas que hay. Sale solo de HUST, UORED y Paderborn LDM, y tendrá sus propios resultados, no los de los experimentos.

## Lo que se descartó

- **Guardar una copia de los datos en una versión del repositorio.** Resolvería las direcciones rotas y repartiría lo que cuatro autores no han dicho que se pueda repartir.
- **Quedarse solo con los tres conjuntos libres.** Entre los tres hay cinco vidas enteras, y en una de ellas el rodamiento no llegó a fallar.
- **Tratar lo de la NASA como dominio público.** La NASA aloja esos datos, pero los de IMS no los hizo ella, y en el de C-MAPSS su catálogo no lo dice.
- **Publicar los pesos con un aviso.** Un aviso no da un permiso que nadie ha dado.
