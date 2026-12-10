"""``prospicio.__version__`` and the build identity in provenance records
(#1323); the twin of ``R/prospicio/tests/test-probability-build-identity.R``.

The build decides whether records carry a build: a build from a git checkout
outside a release names its commit, a release build or one without git has
none. The tests accept both, and check each case on a record written by
hand."""

import importlib.metadata
import json
import re
from pathlib import Path

import prospicio
from prospicio import prospicio_native
from prospicio.distributions import PredictiveDistribution, provenance_from_json

BUILD = re.compile(r"^git:[0-9a-f]{40}$")


def workspace_version():
    cargo = (Path(__file__).resolve().parents[2] / "Cargo.toml").read_text(encoding="utf-8")
    section = cargo.split("[workspace.package]", 1)[1]
    return re.search(r'^version = "([^"]+)"', section, re.MULTILINE).group(1)


def test_the_version_is_the_installed_packages():
    assert prospicio.__version__ == importlib.metadata.version("prospicio")
    assert prospicio.__version__ == workspace_version()
    assert "__version__" not in prospicio.__all__


def test_a_record_names_this_build_or_none():
    pd = PredictiveDistribution(["line"], [("A",), ("B",)], [[1.0, 2.0], [3.0, 4.5]])
    p = pd.provenance()
    assert "build" in p
    assert p["build"] is None or BUILD.match(p["build"])
    # The build the module compiled in (empty when none) is the one it
    # registered at import, so a record carries it.
    assert p["build"] == (prospicio_native._build or None)
    text = pd.provenance_to_json()
    back = provenance_from_json(text)
    assert back["build"] == p["build"]
    assert ("build" in json.loads(text)) == (p["build"] is not None)


def document(**keys):
    doc = {
        "format": "risk_rs.provenance",
        "format_version": 1,
        "model": "collective",
        "parameters": [],
        "versions": [["prospicio-prob", "0.6.0"]],
    }
    doc.update(keys)
    return json.dumps(doc)


def test_a_record_read_back_keeps_its_build_or_its_lack_of_one():
    build = "git:" + "0123456789abcdef" * 2 + "01234567"
    assert provenance_from_json(document(build=build))["build"] == build
    assert provenance_from_json(document())["build"] is None
    assert provenance_from_json(document(build=None))["build"] is None
