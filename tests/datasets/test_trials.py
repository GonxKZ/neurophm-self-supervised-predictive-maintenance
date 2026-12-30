"""The pieces that every dataset uses: a matrix that is filled in any order, texts with numbers and lives."""

import hashlib

import numpy as np
import pytest

from neurophm.contracts.faults import PARTS
from neurophm.datasets._trials import Matrix, inspected, life, numbers, shared

ROW = shared(
    trial="1", bearing="toy/1", condition="", channels=("a", "b"), samples=4, rate_hz=1000.0, unit="g", speed_hz=30.0
)


def digests(records: int) -> list[str]:
    return [f"{record:064}" for record in range(records)]


def test_a_matrix_is_filled_in_any_order_and_keeps_the_fingerprints() -> None:
    values = np.arange(24, dtype=np.int16).reshape(3, 4, 2)
    matrix = Matrix(3, 4, 2, np.int16)
    for record in (2, 0, 1):
        matrix.put(f"{record}.csv", record, values[record], f"{record}".encode())
    matrix.finish()
    np.testing.assert_array_equal(matrix.samples, values)
    assert matrix.sha256 == [hashlib.sha256(name).hexdigest() for name in (b"0", b"1", b"2")]


@pytest.mark.parametrize(
    ("record", "samples", "message"),
    [
        (1, 4, "9.csv: record 1 comes twice"),
        (3, 4, "9.csv would be record 3 of a trial with 3"),
        (-1, 4, "9.csv would be record -1 of a trial with 3"),
        (2, 5, r"9.csv has \(5, 2\) samples and columns instead of \(4, 2\)"),
    ],
)
def test_a_record_that_has_no_place_is_rejected_by_its_name(record: int, samples: int, message: str) -> None:
    matrix = Matrix(3, 4, 2, np.float32)
    matrix.put("1.csv", 1, np.ones((4, 2), np.float32), b"")
    with pytest.raises(ValueError, match=message):
        matrix.put("9.csv", record, np.ones((samples, 2), np.float32), b"")
    with pytest.raises(ValueError, match="2 of 3 records are missing, the first one is 0"):
        matrix.finish()


def test_a_text_becomes_numbers_with_and_without_header() -> None:
    np.testing.assert_array_equal(numbers("7.csv", b"1;-2.5\n4e2;0.001\n", ";", 2), [[1, -2.5], [400, 0.001]])
    np.testing.assert_array_equal(numbers("7.csv", b"left,right\r\n1,2\r\n", ",", 2, header=True), [[1, 2]])


@pytest.mark.parametrize(
    "text", [b"1,2\n3,x\n", b"1,2\n3,\n", b"1,2\n3,nan\n", b"1,2\n3,inf\n", b"1,2,3\n4,5,6\n", b"1\n2\n", b""]
)
def test_a_text_without_a_number_in_each_cell_is_rejected_by_its_name(text: bytes) -> None:
    with pytest.raises(ValueError, match=r"^7\.csv"):
        numbers("7.csv", text, ",", 2)


def test_a_life_that_nobody_looked_at_says_nothing_of_its_parts() -> None:
    rows = life(ROW, np.array([0.0, 1.0, 3.5]), digests(3), failed=True)
    assert [row.remaining_minutes for row in rows] == [3.5, 2.5, 0]
    assert [(row.index, row.row, row.minute) for row in rows] == [(0, 0, 0), (1, 1, 1), (2, 2, 3.5)]
    assert {row.damaged for row in rows} == {None}
    assert all(row.valid and row.speed_hz == 30 for row in rows)


def test_what_broke_is_only_known_in_the_last_record_with_the_machine_running() -> None:
    rows = life(ROW, np.arange(5.0), digests(5), failed=True, broken=("inner_race", "ball"), stopped={1, 4})
    assert [row.valid for row in rows] == [True, False, True, True, False]
    assert [row.remaining_minutes for row in rows] == [3, 2, 1, 0, None]
    assert [row.damaged for row in rows] == [None, None, None, True, None]
    assert [getattr(rows[3], part) for part in PARTS] == [False, True, True, False]


def test_a_life_can_begin_later_in_the_matrix_and_go_on_after_its_records() -> None:
    rows = life(ROW, np.arange(2.0), digests(2), failed=True, first=10, beyond=7.0)
    assert [(row.index, row.row, row.remaining_minutes) for row in rows] == [(0, 10, 8), (1, 11, 7)]


def test_a_bearing_that_was_found_whole_is_healthy() -> None:
    row = inspected(ROW, ())
    assert (row.damaged, row.outer_race, row.inner_race, row.ball, row.cage) == (False,) * 5
