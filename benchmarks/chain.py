"""What each operation of the signal costs, and what each one does to the line of a fault, in real records.

    python benchmarks/chain.py cost MATRICES results/profile/chain.json
    python benchmarks/chain.py lines MATRICES results/profile/lines.json --hust RECORDINGS
    python benchmarks/chain.py tables results/profile/chain.json

MATRICES is a folder with the records of IMS, FEMTO and XJTU-SY as NumPy arrays [records, samples, channels]:
`ims1.npy`, `femto/*.npy` and `xjtu/*.npy`. RECORDINGS is the folder of the `.mat` files of HUST as they are published.
The last order prints the tables of `docs/senal.md` that come from either of the two results.

A time only means something in another machine if the processor ran at its own speed, so the file keeps its frequency
and its watts. If something held it back, what counts is the share of each operation in the whole chain: all of them
are measured one after another on the same record, so they slow down together.
"""

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from scipy.io import loadmat

from neurophm.contracts.arrays import Double, Single
from neurophm.contracts.signals import Geometry, Signal
from neurophm.files import replacing, sha256_of
from neurophm.signal.definition import LINES, signal_version
from neurophm.signal.entropy import multiscale_entropy
from neurophm.signal.filters import band_pass, hampel
from neurophm.signal.indicators import indicators, moments, packets, shape
from neurophm.signal.lines import PARTS, read_lines, search, stand_out
from neurophm.signal.quality import check, standard
from neurophm.signal.spectrum import order_spectrum
from neurophm.signal.transforms import spectral_kurtosis, spectrum
from neurophm.signal.wavelets import clean, scalogram
from neurophm.signal.windows import windows

IMS = Geometry(elements=16, diameter=0.331, pitch=2.815, contact_deg=15.17)
FEMTO = Geometry(elements=13, diameter=3.5, pitch=25.6)
XJTU = Geometry(elements=8, diameter=7.92, pitch=34.55)
HUST = {
    4: Geometry(elements=8, diameter=7.6, pitch=33.5),
    5: Geometry(elements=9, diameter=7.8, pitch=38.5),
    6: Geometry(elements=9, diameter=9, pitch=46),
    7: Geometry(elements=9, diameter=11, pitch=53.5),
    8: Geometry(elements=9, diameter=12, pitch=60),
}
SPEEDS = {"femto": (30.0, 27.5, 25.0), "xjtu": (35.0, 37.5, 40.0), "ims": (100 / 3,)}  # nominal, of each condition

# The bearings with a damaged race, as the authors of XJTU-SY and the notes of IMS say, the channels of each one and the
# first record that is taken as healthy: the tests of IMS begin with some hours of adjustments
DAMAGED = {
    **{f"xjtu/{name}": ("outer", (0, 1), 0) for name in ("1_1", "1_2", "1_3", "2_2", "2_4", "2_5", "3_1", "3_5")},
    **{f"xjtu/{name}": ("inner", (0, 1), 0) for name in ("2_1", "3_3", "3_4")},
    "ims1": ("inner", (4, 5), 200),
    "ims2": ("outer", (0,), 200),
    "ims3": ("outer", (2,), 200),
}
NAMES = {"femto": "FEMTO", "ims": "IMS", "xjtu": "XJTU-SY"}
RECORDS = 12  # of each dataset to measure the cost
ENDS = 10  # healthy records, and as many from the end, to look at the lines

# In the order and with the words of the document
CHAIN = {
    "entropy": "Entropía muestral, cinco escalas",
    "checks": "Revisión del registro",
    "packets": "Paquetes wavelet, con el remuestreo",
    "lines": "Giro y líneas de avería",
    "spectral_kurtosis": "Curtosis espectral (STFT)",
    "shape": "Welch y forma del espectro",
    "moments": "Curtosis, cresta y asimetría",
    "scaling": "Quitar la media y dividir entre el valor eficaz",
}
OTHERS = {
    "scalogram": "Escalograma",
    "hampel": "Limpieza de Hampel",
    "cleaning": "Limpieza por wavelets",
    "band_pass": "Paso banda sin desfase",
    "order_spectrum": "Espectro en órdenes",
    "windows": "Ventanas de la red",
}
WAYS = {
    "whole": "Envolvente de toda la banda, la que se usa",
    "low": "Envolvente de 500 a 2500 Hz",
    "middle": "Envolvente de 2500 a 5500 Hz",
    "high": "Envolvente de 5500 a 10 000 Hz",
    "hampel": "Toda la banda, después de limpiar con Hampel",
    "cleaning": "Toda la banda, después de limpiar con wavelets",
    "quarter": "Toda la banda, solo el primer cuarto del registro",
    "record": "Espectro del registro, sin envolvente",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", maxsplit=1)[0])
    orders = parser.add_subparsers(dest="order", required=True)
    for order in ("cost", "lines"):
        given = orders.add_parser(order)
        given.add_argument("matrices", type=Path)
        given.add_argument("output", type=Path)
        if order == "lines":
            given.add_argument("--hust", type=Path, required=True)
    orders.add_parser("tables").add_argument("result", type=Path)
    args = parser.parse_args()
    if args.order == "tables":
        sys.stdout.write("\n".join(tables(json.loads(args.result.read_text(encoding="utf-8")))))
        return 0
    begin = time.monotonic()
    before = conditions()
    command = f"python benchmarks/chain.py {args.order} MATRICES {args.output.name}"
    data = {"MATRICES": fingerprint(args.matrices, "*.npy")}
    if args.order == "cost":
        result = cost(args.matrices)
    else:
        command += " --hust RECORDINGS"
        data["RECORDINGS"] = fingerprint(args.hust, "*.mat")
        result = {"hust": hust(args.hust), "bearings": lines(args.matrices)}
    content = {
        "command": command,
        **origin(),
        "data": data,
        "conditions": {"before": before, "after": conditions()},
        "seconds": round(time.monotonic() - begin, 1),
        **result,
    }
    with replacing(args.output) as file:
        file.write((json.dumps(content, indent=2, ensure_ascii=False) + "\n").encode())
    return 0


def read(matrices: Path, name: str, row: int, channels: Sequence[int]) -> tuple[Signal, Geometry]:
    """A negative row counts from the last record."""
    matrix = np.load(matrices / f"{name}.npy", mmap_mode="r")
    dataset = re.split(r"[/\d]", name)[0]
    condition = re.search(r"(\d)_\d$", name)
    signal = Signal(
        samples=np.ascontiguousarray(matrix[row][:, list(channels)].T, dtype=np.float32),
        rate_hz=20_480.0 if dataset == "ims" else 25_600.0,
        channels=tuple(map(str, channels)),
        speed_hz=SPEEDS[dataset][int(condition[1]) - 1 if condition else 0],
    )
    return signal, {"ims": IMS, "femto": FEMTO, "xjtu": XJTU}[dataset]


def cost(matrices: Path) -> dict[str, Any]:
    """Time of processor of each operation, per record and channel, and its share of what `neurophm features` does."""
    names = {
        "femto": sorted(f"femto/{path.stem}" for path in (matrices / "femto").glob("*.npy")),
        "ims": ["ims1", "ims2", "ims3"],
        "xjtu": sorted(f"xjtu/{path.stem}" for path in (matrices / "xjtu").glob("*.npy")),
    }
    result: dict[str, Any] = {}
    seen: list[dict[str, float]] = []
    for dataset, trials in names.items():
        spent: dict[str, list[float]] = {name: [] for name in ("features", *CHAIN, *OTHERS)}
        samples = 0
        for k in range(RECORDS):  # spread over the bearings and over their lives
            name = trials[k * len(trials) // RECORDS]
            records = len(np.load(matrices / f"{name}.npy", mmap_mode="r"))
            signal, geometry = read(matrices, name, int((k + 0.5) / RECORDS * records), (0, 1))
            samples = signal.samples.shape[1]
            orders = operations(signal, geometry)
            for operation in orders.values():
                operation()  # what is prepared only once does not count
            for name, operation in orders.items():
                begin = time.process_time_ns()
                operation()
                spent[name].append((time.process_time_ns() - begin) / 1e6 / len(signal.channels))
            seen.append(conditions())
        whole = np.array(spent["features"])
        result[dataset] = {
            "samples": samples,
            "ms_of_features": float(np.median(whole)),
            "operations": {
                name: {
                    "ms": float(np.median(spent[name])),
                    "share": np.quantile(np.array(spent[name]) / whole, [0.5, 0.25, 0.75]).round(4).tolist(),
                }
                for name in (*CHAIN, *OTHERS)
            },
        }
    during = {key: np.quantile([moment[key] for moment in seen], [0, 0.5, 1]).round(1).tolist() for key in seen[0]}
    at_most = _number(Path("/sys/devices/system/cpu/cpu0/cpufreq/cpuinfo_max_freq")) / 1000
    return {
        "records": RECORDS,
        "during": during,  # least, median and most
        "mhz_at_most": at_most,
        "held_back": during["mhz"][1] < at_most / 2,
        "datasets": result,
    }


def operations(signal: Signal, geometry: Geometry) -> dict[str, Callable[[], object]]:
    """Each one with what the steps before it leave, and `features`, which is all those of the chain together."""
    x, _ = standard(signal)
    rate, speed = signal.rate_hz, signal.speed_hz or 0.0
    return {
        "features": lambda: (check(signal), indicators(signal, geometry, entropy=True)),
        "entropy": lambda: multiscale_entropy(x),
        "checks": lambda: check(signal),
        "packets": lambda: packets(x, rate),
        "lines": lambda: read_lines(x, rate, speed, geometry),
        "spectral_kurtosis": lambda: spectral_kurtosis(x),
        "shape": lambda: shape(x, rate),
        "moments": lambda: moments(x),
        "scaling": lambda: standard(signal),
        "scalogram": lambda: scalogram(x, rate),
        "hampel": lambda: hampel(x),
        "cleaning": lambda: clean(x),
        "band_pass": lambda: band_pass(x, rate, (2500.0, 5500.0)),
        "order_spectrum": lambda: order_spectrum(signal),
        "windows": lambda: windows(signal),
    }


def lines(matrices: Path) -> dict[str, Any]:
    """The line of the damaged race at the start and at the end of each bearing, looked for in several ways."""
    result: dict[str, Any] = {}
    for name, (part, channels, first) in DAMAGED.items():
        at = PARTS.index(part)
        # In the two last ones the machine may be already stopping
        rows = {"healthy": range(first, first + ENDS), "end": range(-ENDS - 2, -2)}
        heights: dict[str, dict[str, list[float]]] = {way: {"healthy": [], "end": []} for way in WAYS}
        right = 0
        for moment, places in rows.items():
            for row in places:
                signal, geometry = read(matrices, name, row, channels)
                x, _ = standard(signal)
                found = {way: faults.mean(axis=0) for way, faults in looked_for(x, signal, geometry).items()}
                for way, faults in found.items():
                    heights[way][moment].append(float(faults[at]))
                if moment == "end":
                    right += PARTS[int(found["whole"].argmax())] == part
        result[name] = {
            "part": part,
            "right": right,
            "of": ENDS,  # records of the end
            "heights": {
                way: {
                    "healthy": round(float(np.median(values["healthy"])), 3),
                    "most_healthy": round(max(values["healthy"]), 3),
                    "end": round(float(np.median(values["end"])), 3),
                }
                for way, values in heights.items()
            },
        }
    return result


def hust(folder: Path) -> dict[str, Any]:
    """The part with the highest line in each recording of a bearing with only one damaged part."""
    result: dict[str, Any] = {part: {"right": 0, "of": 0, "wrong": {}} for part in PARTS}
    for path in sorted(folder.glob("*.mat")):
        name = re.fullmatch(r"([OIB])([4-8])0\d", path.stem)  # damaged part, bearing from 6204 to 6208, and load
        if name is None:
            continue
        content = loadmat(path)
        speed = float(content["fs"].item())  # what it calls `fs` is the speed of the shaft
        x, _ = standard(Signal(content["data"].astype(np.float32).T, 51_200.0, ("vertical",), speed_hz=speed))
        reading = read_lines(x, 51_200.0, speed, HUST[int(name[2])])
        if reading is None:
            raise ValueError(f"{path.name} does not last enough turns")
        found = result[{"O": "outer", "I": "inner", "B": "ball"}[name[1]]]
        said = PARTS[int(reading.faults[0].argmax())]
        found["of"] += 1
        if result[said] is found:
            found["right"] += 1
        else:
            found["wrong"][path.stem] = said
    return result


def looked_for(x: Single, signal: Signal, geometry: Geometry) -> dict[str, Double]:
    """[channels, parts] How much the line of each part stands out, for each of `WAYS`."""
    rate, speed = signal.rate_hz, signal.speed_hz or 0.0
    bands = {"low": (500.0, 2500.0), "middle": (2500.0, 5500.0), "high": (5500.0, 10_000.0)}
    readings = {
        "whole": read_lines(x, rate, speed, geometry),
        **{way: read_lines(x, rate, speed, geometry, replace(LINES, band=band)) for way, band in bands.items()},
        "hampel": read_lines(hampel(x), rate, speed, geometry),
        "cleaning": read_lines(clean(x), rate, speed, geometry),
        "quarter": read_lines(x[:, : x.shape[1] // 4], rate, speed, geometry, replace(LINES, least_turns=0.0)),
    }
    faults = {way: reading.faults for way, reading in readings.items() if reading is not None}
    faults["record"] = in_the_record(x, rate, speed, geometry)
    return faults


def in_the_record(x: Single, rate_hz: float, speed_hz: float, geometry: Geometry) -> Double:
    """The same search in the spectrum of the record itself, at the speed that `read_lines` measures."""
    reading = read_lines(x, rate_hz, speed_hz)
    speed = reading.speed_hz if reading and reading.speed_hz else speed_hz
    seconds = x.shape[1] / rate_hz
    turns = speed * seconds
    searches = [search(geometry, part, turns)[1] for part in PARTS]
    up_to = max(float(companions.max()) for companions in searches) * speed
    around = LINES.finer * max(LINES.least_around, round(LINES.around * turns))
    heights = np.log10(np.maximum(stand_out(spectrum(x, rate_hz, up_to, finer=LINES.finer), around), 1))
    places = [np.rint(companions * turns * LINES.finer).astype(np.int64) for companions in searches]
    return np.stack([heights[:, at].mean(axis=-1).max(axis=-1) for at in places], axis=-1)


def conditions() -> dict[str, float]:
    """How many programs want the processor, how fast it goes and, where the machine says so, what it spends."""
    clocks = [_number(path) for path in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cpufreq/scaling_cur_freq")]
    found = {"load": round(os.getloadavg()[0], 1), "mhz": round(float(np.median(clocks)) / 1000, 1)}
    for path in Path("/sys/class/hwmon").glob("hwmon*/power1_average"):
        if path.with_name("name").read_text(encoding="utf-8").strip() == "amdgpu":  # the whole chip, not only its GPU
            found["watts"] = _number(path) / 1e6
    return found


def fingerprint(folder: Path, pattern: str) -> str:
    """The SHA-256 of what `sha256sum` prints for those files, in the order of their names."""
    paths = sorted(path.relative_to(folder).as_posix() for path in folder.rglob(pattern))
    return hashlib.sha256("".join(f"{sha256_of(folder / path)}  {path}\n" for path in paths).encode()).hexdigest()


def origin() -> dict[str, Any]:
    """The code, the machine and the libraries that a result comes from."""
    model = re.search(r"model name\s*: (.+)", Path("/proc/cpuinfo").read_text(encoding="utf-8"))
    return {
        "commit": _git("rev-parse", "HEAD"),
        "changed": _git("status", "--porcelain", "--", "src", "benchmarks") != "",
        "signal_version": signal_version(),
        "machine": {"processor": model[1] if model else platform.machine(), "threads": os.cpu_count()},
        "versions": {
            "python": platform.python_version(),
            **{name: version(name) for name in ("numpy", "scipy", "PyWavelets")},
        },
    }


def _git(*order: str) -> str:
    program = shutil.which("git") or "git"
    done = subprocess.run([program, *order], capture_output=True, text=True, check=True)  # noqa: S603 - fixed orders
    return done.stdout.strip()


def _number(path: Path) -> float:
    return float(path.read_text(encoding="utf-8"))


def tables(result: Mapping[str, Any]) -> list[str]:
    """In Markdown, as they are in `docs/senal.md`."""
    if "datasets" in result:
        return [_costs(result)]
    return [_hits(result), _heights(result["bearings"])]


def _costs(result: Mapping[str, Any]) -> str:
    """If the processor was held back, the milliseconds would mean nothing, and there are only shares."""
    datasets = result["datasets"]
    rows = [
        ["Operación", *(f"{NAMES[name]}, {_figure(datasets[name]['samples'], 0)} muestras" for name in datasets)],
        ["---", *("---:" for _ in datasets)],
    ]
    for names, note in ((CHAIN, ""), (OTHERS, " (fuera de la cadena)")):
        for name, label in names.items():
            values: list[str] = []
            for dataset in datasets.values():
                operation = dataset["operations"][name]
                share = f"{_figure(100 * operation['share'][0], 1)} %"
                values.append(share if result["held_back"] else f"{share}, {_figure(operation['ms'], 2)} ms")
            rows.append([label + note, *values])
    return _markdown(rows)


def _hits(result: Mapping[str, Any]) -> str:
    """HUST by recording, and the others by the ten records of the end of each bearing."""
    rows = [["Conjunto", "Pista exterior", "Pista interior", "Bola"], ["---", "---:", "---:", "---:"]]
    rows.append(["HUST, grabaciones", *(f"{found['right']} de {found['of']}" for found in result["hust"].values())])
    for name in ("xjtu", "ims"):
        cells: list[str] = []
        for part in PARTS:
            found = [b for key, b in result["bearings"].items() if key.startswith(name) and b["part"] == part]
            cells.append(f"{sum(b['right'] for b in found)} de {sum(b['of'] for b in found)}" if found else "—")
        rows.append([f"{NAMES[name]}, registros", *cells])
    return _markdown(rows)


def _heights(bearings: Mapping[str, Any]) -> str:
    rows = [
        [
            "Dónde se busca la línea",
            "Al principio",
            "Al final",
            "Rodamientos en los que el final supera a todo el principio",
        ],
        ["---", "---:", "---:", "---:"],
    ]
    for way, label in WAYS.items():
        found = [bearing["heights"][way] for bearing in bearings.values()]
        over = sum(heights["end"] > heights["most_healthy"] for heights in found)
        values = [_figure(10 ** float(np.median([heights[key] for heights in found])), 1) for key in ("healthy", "end")]
        rows.append([label, *values, f"{over} de {len(found)}"])
    return _markdown(rows)


def _figure(value: float, decimals: int) -> str:
    """As it is written in Spanish: a comma for the decimals, and a space for the thousands from five digits on."""
    return f"{value:{',' if value >= 10_000 else ''}.{decimals}f}".replace(",", " ").replace(".", ",")


def _markdown(rows: Sequence[Sequence[str]]) -> str:
    return "".join(f"| {' | '.join(row)} |\n" for row in rows)


if __name__ == "__main__":
    sys.exit(main())
