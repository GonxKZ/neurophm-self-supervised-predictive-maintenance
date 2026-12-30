# IMS

El centro IMS de la Universidad de Cincinnati montó cuatro rodamientos Rexnord ZA-2115 en el mismo eje, a 2 000 rpm y con 6 000 libras de carga, y los dejó girar hasta que alguno se rompió. Lo hizo tres veces. Cada diez minutos guardó alrededor de un segundo de vibración.

| Ensayo | Registros | Columnas | Fechas | Qué se rompió |
|---|---|---|---|---|
| 1 | 2 156 | ocho, dos por rodamiento | 22-10 a 25-11-2003 | el 3, por la pista interior; el 4, por un rodillo |
| 2 | 984 | cuatro | 12-2 a 19-2-2004 | el 1, por la pista exterior |
| 3 | 6 324 | cuatro | 4-3 a 18-4-2004 | el 3, por la pista exterior |

Los rodamientos se llaman `ims/<ensayo>-<número>`, de `ims/1-1` a `ims/3-4`. Cada registro tiene 20 480 muestras por columna.

## Condiciones de uso

- **Licencia:** sin aclarar. El [catálogo de la NASA](https://data.nasa.gov/dataset/ims-bearings) marca «otra licencia» y enlaza a las obras del Gobierno de Estados Unidos, pero los datos los hizo una universidad con una empresa.
- **Aquí:** ni los datos ni los modelos entrenados con ellos se publican ([ADR 004](../adr/004-que-se-publica.md)).
- **Cita:** J. Lee, H. Qiu, G. Yu, J. Lin, and Rexnord Technical Services (2007). IMS, University of Cincinnati. Bearing Data Set, NASA Prognostics Data Repository, NASA Ames Research Center.

El servidor de la NASA falla a ratos. Si `download` se rinde, repite la orden.

## Lo que hay que saber

- **El tercer ensayo dura más de lo que dice su documento, y la avería está en esa parte.** El documento habla de 4 448 archivos hasta el 4 de abril. Hay 6 324, hasta el 18, y la línea de la pista exterior no destaca hasta los 224 últimos.
- **Los archivos no están guardados en orden.** El último del tercer ensayo está en la posición 4 448. El conversor los ordena por su nombre, que es la fecha.
- **Los últimos registros son de la máquina parada**: dos en el ensayo 2 y uno en el 3. Su RMS es de 0,001 V, y con la máquina en marcha no baja de 0,04. Van con `valid = false`, y la vida acaba en el registro anterior.
- **Hubo paradas largas.** El ensayo 1 tiene 24, de hasta seis días. El tiempo que se guarda es el de funcionamiento.
- **La avería de uno se oye en todos**, porque comparten el eje. Los cuatro van siempre al mismo lado de la partición, y los que no se rompieron no sirven como ejemplos sanos al final del ensayo.
- **La unidad es el voltio.** Nadie dice cuántos g son. Los valores son pasos de un conversor de 12 bits y se guardan como enteros, sin perder nada.
- **La frecuencia de muestreo está en duda.** El documento dice 20 kHz, y también que cada archivo es un segundo, y tiene 20 480 muestras. Aquí se usan 20 480 Hz. Si fueran 20 000, las líneas de avería saldrían un 2,4 % corridas.
- **`failed` es falso en ocho de los doce rodamientos.** El ensayo se paró por otro, así que lo que se sabe de ellos es que aguantaron al menos hasta ahí.

## Para qué sirve y para qué no

Sirve para contar falsas alarmas durante semanas de trabajo sano y para ver una avería que tarda días en crecer.

No sirve para clasificar averías, porque solo hay cuatro, ni para comparar amplitudes con las de otra máquina, que estarían en otra unidad.
