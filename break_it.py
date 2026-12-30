"""Breaks one thing at a time and says which test notices. The branch that has this file is never merged."""

import re
import subprocess
import sys
from pathlib import Path

EVALUATION, TESTS = "src/neurophm/evaluation", "tests/evaluation"
FROZEN = ("protocol/PROTOCOL.md", "protocol/splits.toml", "protocol/health.toml", f"{EVALUATION}/hypotheses.py")

# file, what it says, what it would say, where the test should be
CHANGES = [
    # 1. The metrics
    (f"{EVALUATION}/life.py", "int(outside[-1]) + 1", "int(outside[0]) + 1", "test_life"),
    (f"{EVALUATION}/life.py", "BAND * left[row] + _ROUNDING", "BAND * left[0] + _ROUNDING", "test_life"),
    (f"{EVALUATION}/life.py", "error / 20, -error / 5", "error / 5, -error / 20", "test_life"),
    (f"{EVALUATION}/life.py", "(level - 1) * short", "level * short", "test_life"),
    (f"{EVALUATION}/faults.py", "counts.sum(axis=-2) + counts.sum(axis=-1)", "2 * counts.sum(axis=-1)", "test_faults"),
    (f"{EVALUATION}/faults.py", "append=np.nan) != 0)", "append=np.nan) != 7)", "test_faults"),
    (f"{EVALUATION}/statistics.py", "stats.rankdata(np.abs(values))", 'stats.rankdata(np.abs(values), "ordinal")', "test_statistics"),
    (f"{EVALUATION}/statistics.py", "for bench in np.unique(benches)]", "for bench in [benches[0]]] * 2", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "np.arange(len(p), 0, -1)", "len(p)", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "total - hits + 1)) if hits > 0", "total - hits + 2)) if hits > 0", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "for level in (0.975, 0.95)", "for level in (0.975, 0.975)", "test_statistics"),
    (f"{EVALUATION}/representation.py", "if own is not other:", "if False:", "test_representation"),
    (f"{EVALUATION}/representation.py", "sums = block.sum(axis=0) / (n - 2)", "sums = block.sum(axis=0) / n", "test_representation"),
    # 2. The promises
    ("src/neurophm/uncertainty.py", "(len(scores) + 1), 9)))", "len(scores), 9)))", "../test_uncertainty"),
    ("src/neurophm/uncertainty.py", "real[bearings == bearing].min()", "real[bearings == bearing].mean()", "../test_uncertainty"),
    ("src/neurophm/uncertainty.py", "(sick + 1) / (sick + 2), 1 / (sound + 2)", "1.0, 0.0", "../test_uncertainty"),
    ("src/neurophm/uncertainty.py", "weights = 1 / rows[owner]", "weights = 1.0 / rows[owner] ** 0", "../test_uncertainty"),
    # 3. The hypotheses
    (f"{EVALUATION}/hypotheses.py", "min(1.0, len(answers) * p) for p in known", "p for p in known", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "low, high, 0.8, None, total)", "low, high, 0.8, 0.0, total)", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", 'gain, 0.0), guard', 'gain, 0.0), guard._replace(high=1.0)', "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "threshold = 1 / 11 if added", "threshold = 1 / 10 if added", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", 'threshold=1 / 3, test="student")', "threshold=1 / 3)", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "return self.high <= self.threshold", "return self.value <= self.threshold", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "return self.low > self.threshold", "return self.value > self.threshold", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "LEAST_INSTANTS = 3", "LEAST_INSTANTS = 1", "test_cells"),
    (f"{EVALUATION}/results.py", "if lost or not asked:", "if not asked:", "test_hypotheses"),
    # 4. The leaks
    (f"{EVALUATION}/leaks.py", "if trajectory.alarm is not None:", "if False:", "test_leaks"),
    (f"{EVALUATION}/leaks.py", "np.linspace(start, rows - 1, _CUTS)", "np.linspace(1, rows - 1, _CUTS)", "test_leaks"),
    (f"{EVALUATION}/leaks.py", "np.linspace(start, rows - 1, _CUTS)", "np.linspace(rows, rows, _CUTS)", "test_leaks"),
    # 5. The known values
    (f"{EVALUATION}/scores.py", "np.sign(one.median[here] - other.median[there])", "np.sign(one.median[here] - other.median[there] + 1e-9)", "test_scores"),
    (f"{EVALUATION}/scores.py", "remaining(case.trajectory.minutes) > 0", "remaining(case.trajectory.minutes) >= 0", "test_scores"),
    (f"{EVALUATION}/scores.py", "at_stake = counted & (left >= reaction_minutes)", "at_stake = counted", "test_scores"),
    (f"{EVALUATION}/probes.py", "minutes[half[-1]] + gap", "minutes[half[-1]]", "test_probes"),
    (f"{EVALUATION}/probes.py", "            if other != name\n", "", "test_probes"),
    (f"{EVALUATION}/detection.py", "return min(self._onsets(), default=-np.inf)", "return max(self._onsets(), default=-np.inf)", "test_detection"),
    (f"{EVALUATION}/detection.py", 're.sub(r"-\\d+$", "", bearing)', "bearing", "test_detection"),
    (f"{EVALUATION}/scores.py", "warned = machine.minutes[alarm & ~healthy]", "warned = machine.minutes[alarm]", "test_detection"),
    (f"{EVALUATION}/thresholds.py", "(healthy & ~alarm).sum()", "healthy.sum()", "test_detection"),
    (f"{EVALUATION}/thresholds.py", "            break\n", "            continue\n", "test_detection"),
    # 6. The tables
    (f"{EVALUATION}/protocol.py", 'if record.status != "done":', "if False:", "test_protocol"),
    (f"{EVALUATION}/protocol.py", "if record.code.dirty:", "if False:", "test_protocol"),
    (f"{EVALUATION}/protocol.py", '            "protocol/splits.toml": record.data.splits_sha256,\n', "", "test_protocol"),
    (f"{EVALUATION}/protocol.py", '            "protocol/PROTOCOL.md": record.data.protocol_sha256,\n', "", "test_protocol"),
    (f"{EVALUATION}/protocol.py", "if topic in change.affects else", "if False else", "test_protocol"),
    (f"{EVALUATION}/cells.py", 'same_instants(others, scored, f"{method} and {query.method}")', "pass", "test_tables"),
    (f"{EVALUATION}/cells.py", 'for name in ("episodes", "healthy_hours"))', 'for name in ("episodes", "episodes"))', "test_cells"),
    (f"{EVALUATION}/tables.py", "if not any(line.simple for line in (*self.rows, *self.columns)):", "if False:", "test_tables"),
    (f"{EVALUATION}/tables.py", "self._protocol.check_run(record, topic=run.parent.name)", "pass", "test_tables"),
    ("src/neurophm/commands/report.py", "return 1 if args.check and stale else 0", "return 0", "../commands/test_report"),
    ("src/neurophm/commands/runs.py", "    protocol.check_run(read_run(runs_folder() / name), topic=folder.name)\n", "", "../commands/test_runs"),
    ("src/neurophm/runs.py", "if not math.isclose(value, measure.value, rel_tol=1e-9, abs_tol=1e-12):", "if False:", "../runs/test_runs"),
    # 7. What is frozen, by hand and with new fingerprints
    *((file, None, "\n# another line\n", "test_protocol") for file in FROZEN),
    ("protocol/frozen.toml", None, "\n# another line\n", "test_protocol"),
    # Issue 3
    ("src/neurophm/runs.py", 'return "native" if installed and asked != "python" else "python"', "return asked", "../runs/test_runs"),
    ("src/neurophm/runs.py", "        folder.mkdir(parents=True, exist_ok=True)\n", "", "../runs/test_runs"),
]


def tests(where: str) -> tuple[bool, str]:
    path = str((Path(TESTS) / f"{where}.py").resolve().relative_to(Path.cwd()))
    order = [sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", path]
    try:
        done = subprocess.run(order, capture_output=True, text=True, check=False, timeout=120)
    except subprocess.TimeoutExpired:
        return False, "it never ends"
    failed = re.search(r"^(?:FAILED|ERROR) (\S+)", done.stdout, re.M)
    return done.returncode == 0, failed[1].split("::")[-1][:110] if failed else done.stdout.strip().splitlines()[-1][:110]


unnoticed = 0
for file in sorted({where for *_, where in CHANGES}):
    passed, last = tests(file)
    print(f"as it is   {file}: {last}", flush=True)
    assert passed, "the tests have to pass before anything is broken"
for number, (file, old, new, where) in enumerate(CHANGES, 1):
    path = Path(file)
    before = path.read_text(encoding="utf-8")
    if old is None:
        after = before + new
    else:
        assert before.count(old) == 1, (file, old, before.count(old))
        after = before.replace(old, new)
    path.write_text(after, encoding="utf-8")
    try:
        passed, test = tests(where)
    finally:
        path.write_text(before, encoding="utf-8")
    unnoticed += passed
    what = "a line more" if old is None else " ".join(old.split())[:70]
    print(f"{'UNNOTICED' if passed else 'noticed  '} {number:2} {Path(file).name}: {what} | {test}", flush=True)
print(f"{len(CHANGES) - unnoticed} of {len(CHANGES)} were noticed")
sys.exit(1 if unnoticed else 0)
