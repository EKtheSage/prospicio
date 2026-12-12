"""Record the compiled engine alongside deterministic model results."""

import prospicio
from prospicio.reserving import versions


def test_compiled_versions_match_the_installed_package():
    record = versions()
    assert record["prospicio-reserving"] == prospicio.__version__
    assert record["prospicio-prob"] == record["prospicio-core"] == record["prospicio-math"]
    assert set(record.values()) == {prospicio.__version__}
