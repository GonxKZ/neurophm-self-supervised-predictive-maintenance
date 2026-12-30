# Paderborn LDM

La Universidad de Paderborn gastó diecisiete rodamientos 61806-2RS cambiando el giro y la carga antes de cada medida, como pasa en una máquina de verdad. Aquí se usan cinco, los que menos ocupan: cada uno viene entero en un ZIP de entre 0,97 y 2,60 GB.

| Ensayo | Registros | Dura | Giro | Carga fija | Qué se rompió | Por qué acabó |
|---|---|---|---|---|---|---|
| B01 | 377 | 124 min | 2 400 a 3 000 rpm | 3 300 a 3 800 N | interior, exterior y bola | temperatura |
| B03 | 614 | 193 min | 2 400 a 3 000 rpm | 3 300 a 3 800 N | interior | temperatura, más de 110 °C |
| B05 | 572 | 173 min | 1 500 a 3 000 rpm | 2 500 a 3 800 N | bola | **un error del aparato** |
| B11 | 1 953 | 530 min | 1 500 a 2 700 rpm | 3 000 N | interior, exterior y bola | vibración |
| B12 | 767 | 153 min | 1 500 a 2 700 rpm | 3 000 N | interior y bola | vibración |

Cada registro dura 1,6 segundos y tiene dos acelerómetros, `rear` y `frontal`, a 128 000 Hz, o a 64 000 en B11 y B12. Entre uno y otro suelen pasar de doce a diecinueve segundos. Los rodamientos se llaman `paderborn-ldm/B01`, `paderborn-ldm/B03`…

## Condiciones de uso

- **Licencia:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hay que citar al autor, enlazar la licencia y decir qué se ha cambiado.
- **Aquí:** se pueden publicar los modelos entrenados con ellos ([ADR 004](../adr/004-que-se-publica.md)). El conversor pasa la señal a 32 bits y guarda la escala, 10 g por voltio.
- **Cita:** O. K. Aimiyekagbon. Run-to-failure data set of ball bearings subjected to time-varying load and speed conditions. Zenodo, 2024. [doi:10.5281/zenodo.10868257](https://doi.org/10.5281/zenodo.10868257)

## Lo que hay que saber

- **El giro cambia en cada registro y arrastra el nivel de vibración.** `speed_hz` y `load_n` llevan lo que se midió en cada uno, no lo que se pidió. Encima de la carga fija hay otra que oscila, y no se guarda.
- **Unos ensayos empiezan en frío y otros no.** B01 y B05 pasan los diez primeros minutos a 750 rpm. B11 y B12 no tienen ese calentamiento, y B03 tampoco: su documento lo anuncia, pero la tabla empieza a 2 793 rpm.
- **B05 no llegó a fallar.** Lo paró un error del aparato de medida, sin que se pasara ningún límite. Al desmontarlo había una bola dañada, así que `damaged` es cierto en el último registro y `failed` es falso. Su vida restante dice cuánto quedaba de ensayo, no de rodamiento.
- **Los documentos no siempre cuadran con las tablas.** El de B01 dice que acabó a las 9:13, y la tabla sigue hasta las 10:59. El de B05 pone el 17 de noviembre, y la tabla, el 22. El conversor usa las tablas.
- **La medida cambió entre unos ensayos y otros.** Cambiaron la frecuencia de muestreo, el tipo de carga y hasta el número de cifras de los nombres.
- **B01 tiene una pausa de 19 minutos.** Cuenta como diez, así que su reloj acaba en el minuto 124 y no en el 133.

## La alarma, con una regla escrita mirando solo B01

La regla general toma por sanos los quince primeros minutos. En B01 no sirve: pasa ese rato a 750 rpm, y en cuanto coge velocidad salta la alarma. Por eso [`protocol/health.toml`](../../protocol/health.toml) tiene una excepción para este conjunto, que se salta los primeros 10,5 minutos y divide el nivel entre el giro. Se escribió mirando solo B01, así que los otros cuatro son los primeros datos con los que nadie la ajustó.

En cada casilla, el minuto en que salta la alarma y, entre paréntesis, los que quedan hasta el final:

| Ensayo | Acaba | Regla general | General, con el giro | Excepción, sin el giro | Excepción | Arranque, con la excepción |
|---|---|---|---|---|---|---|
| B01 | 123,5 | 16,5 (107,0) | 16,5 (107,0) | 72,2 (51,3) | 72,2 (51,3) | inestable |
| B03 | 192,9 | 176,4 (16,5) | 176,4 (16,5) | 176,4 (16,5) | 176,4 (16,5) | estable |
| B05 | 173,3 | 16,2 (157,1) | 16,2 (157,1) | 164,6 (8,7) | 164,6 (8,7) | estable |
| B11 | 530,5 | 192,9 (337,6) | 192,6 (337,9) | 192,9 (337,6) | 192,6 (337,9) | estable |
| B12 | 153,0 | 15,8 (137,2) | 15,8 (137,2) | 93,2 (59,8) | 94,8 (58,2) | inestable |

- **Saltarse el calentamiento hace falta, y no solo en B01.** Sin eso, B05 da la alarma en el minuto 16 con dos horas y media por delante. En B03 y B11, que empiezan ya a su velocidad, no cambia nada.
- **Corregir por el giro casi no cambia la alarma.** Salta en el mismo minuto en tres ensayos, y en los otros dos se mueve 0,3 y 1,6 minutos. Los cuatro nuevos no dan ninguna razón para el exponente 1 que se eligió con B01, y tampoco lo desmienten.
- **En B12 la excepción puede estar tapando un aviso.** Ahí no hay calentamiento. En el minuto 12 la vibración se multiplica por más de dos con el mismo giro y la misma carga, y el documento del ensayo no dice por qué. La excepción empieza a contar un poco antes, así que toma por sano ese nivel más alto.
- **B11 avisa muy pronto.** Su nivel se dobla hacia el minuto 190 y ya no baja, pero el ensayo sigue otras cinco horas y media.
- **Con B01 y B12 el modelo exportado no daría la alarma.** Exige que el nivel no llegue a doblarse en el arranque sano, y se multiplica por 2,1 en B01 y por 3,4 en B12. Contestaría `unknown`.

La excepción se queda como estaba: retocarla ahora sería ajustarla con los ensayos que la comprueban. La tabla sale de este código, con un conjunto convertido cuya huella (`store.sha256`) empieza por `ee38aa4b9c00`:

```python
from pathlib import Path

from neurophm.config import read_toml
from neurophm.contracts.health import HealthRules
from neurophm.datasets._cases import make_history
from neurophm.datasets._features import write_levels
from neurophm.datasets._store import Store
from neurophm.health.alarm import first_alarm, levels, stable_start

rules = read_toml(Path("protocol/health.toml"), HealthRules)
store = Store("paderborn-ldm")
table = write_levels(store)
for bearing in sorted(store.table["bearing"].unique()):
    history = make_history(store, bearing, table)
    end = history.minutes[-1]
    cells = [bearing, f"{end:.1f}"]
    for rule in (rules.default, rules.of(bearing)):
        for exponent in (0.0, 1.0):
            tried = rule.model_copy(update={"speed_exponent": exponent})
            level = levels(history.minutes, history.rms, tried, history.speed_hz)
            alarm = first_alarm(history.minutes, level, tried)
            at = None if alarm is None else history.minutes[alarm]
            cells.append("no salta" if at is None else f"{at:.1f} ({end - at:.1f})")
    cells.append("estable" if stable_start(history.minutes, level, tried) else "inestable")
    print(" | ".join(cells))
```

## Para qué sirve y para qué no

Sirve para probar la alarma y la vida restante en una máquina que no trabaja siempre igual. Es además el único de los tres conjuntos con licencia libre que tiene vidas enteras, así que de aquí tendrá que aprender la vida restante cualquier modelo que se publique.

No sirve para el diagnóstico: son cinco rodamientos, y en tres se rompió más de una pieza. Tampoco dice qué pasa en otra máquina, porque los cinco son del mismo modelo y del mismo banco.
