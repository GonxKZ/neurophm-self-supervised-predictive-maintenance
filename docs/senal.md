# De la vibración a los indicadores

Cuando una bola pasa por una grieta, el rodamiento recibe un golpe y lo que lo sujeta suena un instante, como una campana. El acelerómetro graba ese sonido miles de veces por segundo. El tono de la campana depende de la máquina y no dice nada de la avería. Lo que la delata es cuántas veces suena en cada vuelta, porque cada pieza golpea un número distinto.

Aquí se cuenta qué se calcula con cada registro, con qué fórmula, y qué ayuda a ver una avería o la tapa. Los parámetros están todos en [`signal/definition.py`](../src/neurophm/signal/definition.py), y [el ADR 003](adr/003-una-definicion-de-la-senal.md) explica por qué.

## El orden

1. **Leer** el registro entero, a su frecuencia de muestreo y con todos sus canales.
2. **Revisarlo.** `check` avisa de lo que está mal y no corrige nada. [Más abajo](#la-revisión-de-cada-registro) está lo que mira.
3. **Quitar la media** de cada canal y dividirlo entre su valor eficaz (RMS), la raíz de la media de los cuadrados. La amplitud queda aparte, en la columna `rms`.
4. **Calcular los indicadores** con el registro entero y a su frecuencia.
5. **Remuestrear** a 25 600 Hz y **cortar** ventanas de 0,1 s, cada una dividida entre su RMS. Es lo que leen las redes.

Los indicadores van antes de cortar porque en un trozo de T segundos no se distinguen dos frecuencias que se separen menos de 1/T hercios. En una ventana de 0,1 s son 10 Hz, la tercera parte del giro de una máquina a 30 vueltas por segundo.

## Las transformadas

En las fórmulas, x son las N muestras de un canal sin su media, f la frecuencia de muestreo y w la ventana de Hann, que lleva la señal a cero en los dos extremos para que el corte no parezca un golpe: w[n] = ½ − ½ cos(2πn/N). Todas trabajan sobre un lote de registros a la vez y dan lo mismo que uno a uno.

### Espectro y densidad espectral

La transformada de Fourier reparte la señal en senos. `spectrum` da la amplitud de cada uno, de modo que un seno de amplitud 1 da un pico de altura 1:

$$A_k = \frac{4}{N}\left|\sum_n x_n\,w_n\,e^{-2\pi i k n/N}\right|$$

`welch` corta el registro en ventanas de 1024 muestras que se montan a medias (de 512 si no pasa de 2560 muestras), quita la media de cada una y promedia sus espectros. El resultado es la potencia por hercio:

$$P_k = \frac{2}{f\sum_n w_n^2}\;\overline{|X_k|^2}$$

Promediar calma el ruido, a cambio de detalle: solo hay un valor cada 20 o 25 Hz. Sirve para ver en qué zona del espectro está la energía, y de él salen las bandas, el centro y la planitud. No sirve para buscar una avería, porque sus líneas son mucho más finas.

### Espectro en el tiempo y curtosis espectral

`stft_power` calcula un espectro cada 64 muestras, con ventanas de 256 (transformada de Fourier de tiempo corto). Con ellos se ve si la energía de una frecuencia llega repartida o a golpes. `spectral_kurtosis` lo mide:

$$K_k = \frac{\langle|X_k|^4\rangle}{\langle|X_k|^2\rangle^2} - 2$$

Las medias son en el tiempo. En ruido vale 0; en un tono, que suena siempre igual, −1, y crece cuanto más juntos en el tiempo están los momentos de energía. Encuentra los golpes que suenan en una frecuencia estrecha aunque sean débiles al lado del resto. No sabe cada cuánto se repiten: un solo golpe suelto también la sube.

### La envolvente y su espectro

Es la que dice qué pieza está rota. La envolvente es la curva que toca los picos de la señal: lo fuerte que suena la campana en cada momento, sin su tono. Se queda con las frecuencias positivas de una banda (es lo que hace la transformada de Hilbert) y toma el cuadrado del módulo:

$$z_n = \frac{2}{N}\sum_{k\,\in\,\text{banda}} X_k\,e^{2\pi i k n/N}\qquad E_n = |z_n|^2$$

`envelope_spectrum` da el espectro de E. Si la estructura suena f veces por segundo, ahí hay una línea en f y otras en sus múltiplos, suene al tono que suene. En el espectro del registro manda el tono, y esa línea solo asoma si el daño es grande.

La banda es toda la del registro. [La comparación](#qué-ayuda-a-ver-una-avería-y-qué-la-tapa) dice qué pasa con otras.

### Escalograma

Compara la señal con ondas que se encienden y se apagan (wavelets de Morlet), cada una de una frecuencia. Las agudas son cortas y las graves largas, así que sitúa bien en el tiempo un golpe agudo y separa bien dos tonos graves. Para la escala s, con ω₀ = 6:

$$W(s,b) = \frac{\sqrt{2\pi s f}}{M}\sum_{k>0} X_k\,\pi^{-1/4}e^{-(s\,\omega_k-\omega_0)^2/2}\,e^{i\omega_k b}$$

X es aquí el espectro del registro con otras tantas muestras a cero detrás, M = 2N en total, para que el final no toque el principio.

`scalogram` da 64 frecuencias, entre el 1 % y el 45 % de la de muestreo, y en cada una el valor eficaz de W en 256 trozos de tiempo. Cada fila solo toca una parte del espectro, y se calcula con las muestras que esa parte necesita y no con todas. El resultado se aparta menos de un 0,5 % del completo. Ningún indicador lo usa: está para dibujar un registro y para compararse con otras entradas.

### Paquetes wavelet

Un par de filtros (db8) parte la señal en la mitad grave y la mitad aguda de su espectro, y cada mitad se vuelve a partir, tres veces. Quedan ocho bandas iguales de 1600 Hz. `packet_energies` da la energía de cada una, y las ocho suman la de la señal.

Dicen lo mismo que unas bandas del espectro, con otro reparto: los filtros se solapan, y de un tono en el centro de una banda queda en ella más del 75 %. Se calculan a 25 600 Hz, también si el registro viene a otra frecuencia. A la suya, el paquete 4 de IMS y el de XJTU-SY serían bandas distintas con el mismo nombre.

### Paso banda

`band_pass` deja las frecuencias entre dos límites, con un filtro de Butterworth de orden 4 aplicado hacia delante y hacia atrás. Así nada se retrasa, y en los límites queda la mitad de la amplitud. Ir hacia atrás es mirar al futuro, y se puede porque el registro ya ha terminado.

### Quitar ruido

`clean` pone a cero los coeficientes wavelet que no pasan de un umbral, y a los demás se lo resta (Donoho y Johnstone). El umbral sale del nivel de ruido, que se estima con los coeficientes d más agudos:

$$\lambda = \sigma\sqrt{2\ln N}\qquad \sigma = \frac{\operatorname{mediana}|d|}{0{,}6745}$$

`hampel` mira cada muestra con las diez que la rodean. Si se aparta de la mediana de las once más de tres desviaciones, la cambia por esa mediana.

Los dos están para compararse. Ningún indicador usa lo que dejan, y [la comparación](#qué-ayuda-a-ver-una-avería-y-qué-la-tapa) dice por qué.

### Entropía muestral a varias escalas

Mide cuánto cuesta adivinar la muestra siguiente. Busca todas las parejas de sitios en los que dos muestras seguidas se parecen (difieren en menos de 0,2 desviaciones típicas) y mira en cuántas de ellas se parece también la tercera:

$$S = -\ln\frac{\text{parejas que coinciden en tres}}{\text{parejas que coinciden en dos}}$$

Un tono da casi cero y el ruido, el valor más alto. Se repite con las medias de cada 2, 3, 4 y 5 muestras, que es mirar la señal desde más lejos, siempre con la misma tolerancia. Solo se usan las 2560 primeras muestras, porque el trabajo crece con el cuadrado.

## Las líneas de una avería

La geometría dice cuántas veces por vuelta golpea cada pieza. Con Z bolas de diámetro d, D el diámetro del círculo que forman, φ el ángulo de contacto y r = d/D · cos φ:

| Pieza dañada | Golpes por vuelta | Líneas que la acompañan |
|---|---|---|
| Pista exterior | Z/2 · (1 − r) | sus múltiplos 2 y 3 |
| Pista interior | Z/2 · (1 + r) | a una vuelta a cada lado, porque el daño entra y sale de la zona cargada, y su múltiplo 2 |
| Bola | D/d · (1 − r²) | a una vuelta de la jaula a cada lado, ½ · (1 − r), y su múltiplo 2 |

La fórmula sola no basta. El motor gira algo por debajo de su velocidad nominal y el ángulo de contacto cambia con la carga. `read_lines` lo hace en tres pasos:

1. **Mide el giro.** Busca, en un margen del 5 % alrededor del nominal, el pico de la primera y la segunda vuelta en el espectro del registro y en el de su envolvente. Si ninguno llega a tres veces lo que tiene alrededor, usa el nominal.
2. **Busca cada pieza** en un margen del 5 % alrededor de su fórmula. Se salta lo que cae al lado de un múltiplo entero del giro, porque un eje torcido o un acoplamiento también dan línea ahí.
3. **Puntúa.** La altura de una línea es el logaritmo decimal de cuántas veces supera a la mediana de sus alrededores. La de una pieza es la media de la suya y sus acompañantes.

La pieza señalada es la de la línea más alta. Los nombres de las columnas son `outer`, `inner` y `ball`.

### Cuánto acierta

Donde se sabe qué pieza está rota, la línea más alta la señala en:

| Conjunto | Pista exterior | Pista interior | Bola |
| --- | ---: | ---: | ---: |
| HUST, grabaciones | 14 de 15 | 15 de 15 | 12 de 12 |
| XJTU-SY, registros | 80 de 80 | 30 de 30 | — |
| IMS, registros | 20 de 20 | 9 de 10 | — |

HUST son grabaciones de rodamientos con un daño hecho a propósito, y aquí cuentan las 42 que tienen una sola pieza dañada. Falla en una, `O800`: dice pista interior y es la exterior. En XJTU-SY y en IMS el daño lo hizo el uso, y se miran diez registros del final de cada rodamiento.

Lo que esta regla no sabe hacer:

- **Registros cortos.** En menos de 20 vueltas, el pico de cada línea es tan ancho que se confunde con los múltiplos del giro. Los de FEMTO duran 0,1 s, tres vueltas: sus líneas quedan vacías.
- **Decir que no hay avería.** Un rodamiento sano también tiene líneas pequeñas. Por eso cada modelo resta a cada rodamiento su arranque.
- **Dos piezas a la vez.** Señala una sola.
- **Sin geometría o sin velocidad nominal** no hay fórmula, y las columnas quedan vacías.

## Qué ayuda a ver una avería y qué la tapa

Se ha buscado la línea de la pista dañada en 14 rodamientos (los once de XJTU-SY con daño en una pista y tres de IMS), en diez registros del principio y diez del final, de ocho maneras. En IMS, el principio es a partir del registro 200, porque los ensayos empiezan con horas de ajustes. Las dos columnas del centro son cuántas veces supera la línea a sus alrededores, la mediana de los catorce. La última cuenta en cuántos la mediana del final queda por encima de los diez registros del principio.

| Dónde se busca la línea | Al principio | Al final | Rodamientos en los que el final supera a todo el principio |
| --- | ---: | ---: | ---: |
| Envolvente de toda la banda, la que se usa | 2,0 | 14,5 | 13 de 14 |
| Envolvente de 500 a 2500 Hz | 1,8 | 13,3 | 12 de 14 |
| Envolvente de 2500 a 5500 Hz | 1,7 | 6,2 | 13 de 14 |
| Envolvente de 5500 a 10 000 Hz | 1,8 | 3,2 | 12 de 14 |
| Toda la banda, después de limpiar con Hampel | 2,0 | 13,4 | 13 de 14 |
| Toda la banda, después de limpiar con wavelets | 1,8 | 9,0 | 13 de 14 |
| Toda la banda, solo el primer cuarto del registro | 1,4 | 2,6 | 8 de 14 |
| Espectro del registro, sin envolvente | 6,3 | 36,1 | 12 de 14 |

- **La envolvente de toda la banda** es la que más separa el final del principio. El único rodamiento que se le escapa es el 3_5 de XJTU-SY, que ya tenía la línea alta en los primeros minutos.
- **Ninguna banda sirve para las dos máquinas.** En XJTU-SY, la grave supera a toda la banda en siete de los once rodamientos, como mucho en un tercio, y la aguda casi pierde la línea. En los tres de IMS, la grave se queda entre la mitad y dos tercios, y la mejor es otra. De antemano no se sabe cuál toca.
- **Quitar ruido tapa la avería.** Los golpes son cortos y pequeños, igual que el ruido, y la limpieza por wavelets se lleva más de un tercio de la línea. El filtro de Hampel apenas la toca en XJTU-SY, pero en el segundo ensayo de IMS la baja de 21 a 13.
- **Cortar el registro es lo que más la tapa.** Con la cuarta parte, la línea final se queda en 2,6, y en seis de los catorce rodamientos ya no se distingue de su principio.
- **Sin envolvente** la línea sale más alta en XJTU-SY, donde el daño es tan grande que se nota en la propia vibración, no solo en cómo suena. Pero ya era alta al principio, y en IMS casi no crece: en el segundo ensayo pasa de 3,5 a 4,6, y en la envolvente, de 1,9 a 21.

## Los indicadores

`indicators` da una fila por canal. Los que son un cociente van en logaritmo decimal: al restar el arranque sano de un rodamiento, cada uno dice cuántas veces ha crecido desde entonces.

| Columna | Qué es |
|---|---|
| `rms` | valor eficaz. Es la única con amplitud: de ella sale la alarma, y nunca entra en un modelo |
| `kurtosis` | la media de la cuarta potencia, con el RMS a 1: 3 en ruido y más si hay golpes sueltos |
| `crest` | la muestra más alejada de la media, también con el RMS a 1 |
| `skewness` | la media del cubo: hacia qué lado son más altos los picos. Tiene signo y va sin logaritmo |
| `energy_0_300` … `energy_5000_10000` | qué parte de la energía hay entre esos hercios, de la que queda por debajo de 10 kHz |
| `centroid` | el centro de gravedad del espectro, en hercios |
| `flatness` | la media geométrica del espectro entre la aritmética: 1 en ruido y casi 0 en un tono |
| `spectral_kurtosis` | la curtosis espectral más alta, más 2 |
| `packet_1` … `packet_8` | qué parte de la energía hay en cada paquete wavelet |
| `shaft` | la altura de las dos primeras vueltas del eje |
| `outer`, `inner`, `ball` | la altura de la línea de cada pieza |
| `entropy_1` … `entropy_5` | la entropía muestral en cada escala, sin logaritmo |

Multiplicar la señal por un número solo cambia `rms`. Cambiar los canales de orden solo cambia las filas de orden.

`order_spectrum` da otra cosa: el espectro de la envolvente entero, de 0 a 64 golpes por vuelta y en 2560 casillas. En él una avería está siempre en el mismo sitio, a cualquier velocidad. Es una entrada alternativa para la red.

## La revisión de cada registro

| Aviso | Cuándo sale | ¿Se puede usar? |
|---|---|---|
| `non_finite` | una muestra no es un número, o es infinita | no |
| `flat_channel` | un canal tiene menos de 16 valores distintos: un cable suelto, o un sensor cuya última cifra parpadea con la máquina parada | no |
| `short` | hay menos de 2560 muestras, o duran menos de 0,1 s | no |
| `saturated` | el valor más alto, o el más bajo, sale al menos el triple de veces que el que le sigue: lo que pasaba del límite del sensor se guardó como ese límite | sí, con el aviso |
| `isolated_peaks` | una muestra se separa más de ocho veces el RMS de la mediana de las once de su alrededor, y las otras diez no llegan a la cuarta parte. Un golpe hace sonar la estructura y no viene solo; una interferencia eléctrica, sí | sí, con el aviso |

Un canal malo no estropea a los demás: solo se quedan vacías sus columnas.

## La tabla de un conjunto

`make demo` deja ocho rodamientos inventados en la carpeta de su ejecución. Esta orden calcula sus indicadores:

```bash
NEUROPHM_DATA=runs/20261228-111436-demo/data uv run neurophm features synthetic --processes 4
```

Sirve igual para cualquier conjunto ya convertido. Calcula varios registros a la vez y los guarda todos en `features/indicators.parquet`, dentro de la carpeta del conjunto. Sale la misma tabla con cualquier número de procesos. Al acabar dice cuántos registros tienen cada aviso.

Trabaja en partes de dieciséis registros. Si se corta, la misma orden sigue por la que iba. Cada parte lleva la huella de los datos y de los parámetros: si alguno ha cambiado mientras tanto, la orden no mezcla las dos versiones y dice qué carpeta hay que borrar para empezar otra vez.

## Cuánto cuesta

[`benchmarks/chain.py`](../benchmarks/chain.py) mide cada operación en doce registros reales de cada conjunto, repartidos por varios rodamientos y por toda su vida, y deja el resultado en [`results/profile/chain.json`](../results/profile/chain.json).

| Operación | FEMTO, 2560 muestras | IMS, 20 480 muestras | XJTU-SY, 32 768 muestras |
| --- | ---: | ---: | ---: |
| Entropía muestral, cinco escalas | 95,1 % | 71,5 % | 67,9 % |
| Revisión del registro | 2,9 % | 8,7 % | 12,2 % |
| Paquetes wavelet, con el remuestreo | 1,3 % | 5,8 % | 3,7 % |
| Giro y líneas de avería | 0,0 % | 6,6 % | 6,6 % |
| Curtosis espectral (STFT) | 0,7 % | 1,6 % | 2,0 % |
| Welch y forma del espectro | 0,9 % | 1,4 % | 1,5 % |
| Curtosis, cresta y asimetría | 0,1 % | 0,3 % | 0,4 % |
| Quitar la media y dividir entre el valor eficaz | 0,7 % | 2,5 % | 4,0 % |
| Escalograma (fuera de la cadena) | 13,3 % | 29,7 % | 37,6 % |
| Limpieza de Hampel (fuera de la cadena) | 1,5 % | 6,7 % | 9,9 % |
| Limpieza por wavelets (fuera de la cadena) | 1,2 % | 3,2 % | 4,1 % |
| Paso banda sin desfase (fuera de la cadena) | 4,8 % | 5,1 % | 5,6 % |
| Espectro en órdenes (fuera de la cadena) | 2,0 % | 10,6 % | 13,7 % |
| Ventanas de la red (fuera de la cadena) | 0,3 % | 3,0 % | 0,8 % |

Cada cifra es la parte del tiempo de la cadena entera que se lleva la operación, la mediana de los doce registros. Se mide cada una por separado y por eso no suman cien exactos. Van en porcentaje, sin milisegundos, porque el procesador estaba limitado a 10 W y a 1,4 GHz, cuando puede llegar a 5,3. El reparto sí vale: las operaciones se miden una detrás de otra sobre el mismo registro, así que el límite las frena a todas por igual.

La entropía tarda entre el doble y veinte veces lo que todo lo demás junto, y ninguna otra operación de la cadena llega a la octava parte. Es la única que merece la pena llevar a C++. El trabajo está en contar parejas, y eso lo hace una sola función, `match_counts`, para que otro motor pueda ocupar su sitio sin tocar nada más. De momento solo existe el de Python. Fuera de la cadena, lo más caro es el escalograma.

Para repetir las medidas hacen falta los registros de los tres conjuntos en matrices de NumPy y las grabaciones de HUST. Las primeras líneas del guion dicen cómo se llama cada archivo. Las tablas de esta página salen de los dos archivos de `results/profile/`, y una prueba comprueba que coinciden.
