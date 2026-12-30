"""The numbers of docs/redes.md are those of the networks."""

from networks.table import DOCUMENT, written_again


def test_the_table_of_the_document_is_up_to_date() -> None:
    document = DOCUMENT.read_text()
    assert written_again(document) == document, "PYTHONPATH=tests uv run --no-sync python -m networks.table"
