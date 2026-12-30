"""Breaks one thing at a time and says which test notices. The branch that has this file is never merged."""

import re
import subprocess
import sys
from pathlib import Path

EVALUATION, TESTS = "src/neurophm/evaluation", "tests/evaluation"
FROZEN = ("protocol/PROTOCOL.md", "protocol/splits.toml", "protocol/health.toml", f"{EVALUATION}/hypotheses.py")

# file, what it says, what it would say, where the test should be
CHANGES = [
    # The two that the first round left open: one that nobody noticed and one that an old .pyc may have noticed
    (f"{EVALUATION}/hypotheses.py", "threshold = 1 / 11 if added", "threshold = 1 / 10 if added", "test_hypotheses"),
    (f"{EVALUATION}/cells.py", 'for name in ("episodes", "healthy_hours"))', 'for name in ("episodes", "episodes"))', "test_cells"),
    (f"{EVALUATION}/hypotheses.py", "LEAST_INSTANTS = 3", "LEAST_INSTANTS = 1", "test_cells"),
    # And more places
    (f"{EVALUATION}/hypotheses.py", "ordered - 0.6 * pairs", "ordered - 0.5 * pairs", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "bench, threshold=-margin)", "bench)", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "warned = errors.enough(LEAST_INSTANTS)", "warned = errors.enough(0)", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "holm(known) if len(known) == len(answers) else", "holm(known) if known else", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "signed_rank(ordered - 0.6 * pairs)", "0.0 * signed_rank(ordered - 0.6 * pairs)", "test_hypotheses"),
    (f"{EVALUATION}/hypotheses.py", "seeds=PRETRAINED)\n    found = _both(results, forecast", "seeds=FIXED)\n    found = _both(results, forecast", "test_hypotheses"),
    (f"{EVALUATION}/results.py", "if query.metric in _PROBES else fold.test", "if False else fold.test", "test_results"),
    (f"{EVALUATION}/results.py", 'name.split("-")[0] if name.startswith("hust/") else name', "name", "test_results"),
    (f"{EVALUATION}/results.py", "len(fold.label_orders) if 0 < count < units else 1", "1", "test_results"),
    (f"{EVALUATION}/results.py", "theirs = other.get((what, split, bearing), count)", "theirs = count", "test_results"),
    (f"{EVALUATION}/cells.py", "            kept &= values.enough(LEAST_INSTANTS)\n", "            pass\n", "test_cells"),
    (f"{EVALUATION}/cells.py", '1 - happened if metric == "bound_kept" else happened', "happened", "test_cells"),
    (f"{EVALUATION}/cells.py", "or len(low.scored) != 1", "", "test_cells"),
    (f"{EVALUATION}/cells.py", "            if mine.bearings != theirs.bearings:", "            if False:", "test_cells"),
    (f"{EVALUATION}/cells.py", "write(float(seeds.std(ddof=1)))", "write(float(seeds.std()))", "test_cells"),
    (f"{EVALUATION}/tables.py", "if twice := own[0].keys() & own[1].keys():", "if twice := set[str]():", "test_tables"),
    (f"{EVALUATION}/tables.py", '        code ^= line.startswith("```")', '        code ^= False', "test_tables"),
    (f"{EVALUATION}/tables.py", "(0,) if method in table.one_seed else record.seeds", "record.seeds", "test_tables"),
    (f"{EVALUATION}/tables.py", "if name != _HYPOTHESES and name not in self._tables:", "if False:", "test_tables"),
    (f"{EVALUATION}/tables.py", "        self._protocol.check()\n", "", "test_tables"),
    (f"{EVALUATION}/protocol.py", "if len(following) != 1:", "if not following:", "test_protocol"),
    (f"{EVALUATION}/protocol.py", "or not rest[1].strip()", "", "test_protocol"),
    (f"{EVALUATION}/protocol.py", "            if change.file not in frozen.files:", "            if False:", "test_protocol"),
    (f"{EVALUATION}/scores.py", "    share /= np.bincount(record)[:, None]\n", "", "test_scores"),
    (f"{EVALUATION}/scores.py", "_LEAST_PROBABILITY = 1e-6", "_LEAST_PROBABILITY = 1e-9", "test_scores"),
    (f"{EVALUATION}/scores.py", "if alarm is not None and np.isnan(given[alarm:]).any():", "if False:", "test_scores"),
    (f"{EVALUATION}/scores.py", "if not case.ending.failed:", "if False:", "test_scores"),
    (f"{EVALUATION}/scores.py", "slice(alarm, None) if origin", "slice(0, None) if origin", "test_scores"),
    (f"{EVALUATION}/scores.py", "slice(0, alarm)", "slice(0, None)", "test_scores"),
    (f"{EVALUATION}/scores.py", "np.isfinite(m.scores) & (m.healthy() | sure)", "np.isfinite(m.scores)", "test_detection"),
    (f"{EVALUATION}/detection.py", "if minute > first), default=None)", "if minute >= 0), default=None)", "test_detection"),
    (f"{EVALUATION}/detection.py", "guilty = failed or [case for case, _ in own]", "guilty = [case for case, _ in own]", "test_detection"),
    (f"{EVALUATION}/detection.py", "np.isfinite(self.scores) & (self.minutes", "(self.minutes", "test_detection"),
    (f"{EVALUATION}/detection.py", "pauses = np.diff(fired) - trial.step", "pauses = np.diff(fired)", "test_detection"),
    (f"{EVALUATION}/statistics.py", "_HALF_MINUTE = 0.5", "_HALF_MINUTE = 1e-9", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "values = np.round(values, 12)", "values = values + 0.0", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "scores >= value - 1e-12", "scores > value + 1e-12", "test_statistics"),
    (f"{EVALUATION}/statistics.py", "np.array([value, *(score", "np.array([*(score", "test_statistics"),
    (f"{EVALUATION}/representation.py", "values / (values.sum() + _TINY)", "values**2 / ((values**2).sum() + _TINY)", "test_representation"),
    (f"{EVALUATION}/representation.py", ".sum(axis=1).mean() for rows in own]))", ".sum(axis=1).sum() for rows in own]))", "test_representation"),
    (f"{EVALUATION}/probes.py", "strength=0.1)", "strength=0.1)[::-1]", "test_probes"),
    (f"{EVALUATION}/probes.py", "np.where(spent >= 0.8, 1, -1)", "np.where(spent >= 0.6, 1, -1)", "test_probes"),
    (f"{EVALUATION}/probes.py", "np.where(spread > 1e-9 * np.maximum(np.abs(mean), 1), spread, 1)", "np.maximum(spread, 1e-30)", "test_probes"),
    (f"{EVALUATION}/leaks.py", "equal_nan=True", "equal_nan=False", "test_leaks"),
    (f"{EVALUATION}/leaks.py", "trajectory.alarm, trajectory.alarm + 1)", "trajectory.alarm + 1,)", "test_leaks"),
    (f"{EVALUATION}/thresholds.py", "trial.scores > value)", "trial.scores >= value)", "test_detection"),
    ("src/neurophm/uncertainty.py", "probability * real / assumed", "probability * assumed / real", "../test_uncertainty"),
    ("src/neurophm/uncertainty.py", "np.where(np.isnan(low), -np.inf, low) - conformal", "low - conformal", "../test_uncertainty"),
    ("src/neurophm/uncertainty.py", " | (probabilities == probabilities.max(axis=-1, keepdims=True))", "", "../test_uncertainty"),
    ("src/neurophm/runs.py", "gzip.compress(content, mtime=0)", "gzip.compress(content, mtime=time.time_ns() % 2**32)", "../runs/test_runs"),
    ("src/neurophm/runs.py", "_LARGE = 500_000", "_LARGE = 50_000_000", "../runs/test_runs"),
    ("src/neurophm/runs.py", "        if tuple(columns) != Measure._fields:", "        if False:", "../runs/test_runs"),
    ("src/neurophm/runs.py", "    if copy.exists():", "    if False:", "../runs/test_runs"),
    ("src/neurophm/commands/runs.py", '    if folder.resolve().parent != Path("results").resolve():', "    if False:", "../commands/test_runs"),
    ("src/neurophm/commands/runs.py", "    protocol.check()\n", "", "../commands/test_runs"),
    ("src/neurophm/commands/experiment.py", "if recorder.record.code.dirty:", "if False:", "../commands/test_experiment"),
]


def tests(where: str) -> tuple[bool, str]:
    path = str((Path(TESTS) / f"{where}.py").resolve().relative_to(Path.cwd()))
    order = [sys.executable, "-B", "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", path]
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
