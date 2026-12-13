"""Run the docs build's link repair on representative rendered pages."""

from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[2] / "xtask" / "site" / "python_links.py"


def test_rendered_api_links(tmp_path):
    reference = tmp_path / "reference"
    guide = tmp_path / "user-guide"
    reference.mkdir()
    guide.mkdir()

    def auto(href, label):
        return f'<a href="{href}" class="gdls-link gdls-code">{label}</a>'

    tower = "reinsurance.Tower.html#prospicio.reinsurance.Tower"
    event = "aggregate.EventSet.html#prospicio.aggregate.EventSet"
    method = auto(event + ".from_long", "from_long")
    qualified = auto(tower + ".apply", "Tower.apply()")
    parameter = auto(tower + ".apply", "apply")
    index = (
        f'<a href="../reference/{tower}" class="doc-class doc-label doc-label-class">'
        "reinsurance.Tower</a>"
    )
    # A fully qualified anchor takes precedence if the renderer supplies it.
    correct = auto("reference/pricing.npv.html#prospicio.pricing.npv", "npv")
    (tmp_path / "index.html").write_text(correct)
    (reference / "pricing.npv.html").write_text('<section id="prospicio.pricing.npv"></section>')
    (reference / "reinsurance.Tower.html").write_text('<section id="apply"></section>')
    (reference / "aggregate.EventSet.html").write_text('<section id="from_long"></section>')
    triangle = reference / "reserving.Triangle.html"
    contents = '<section id="from_long">Δ ' + method + " " + qualified + "</section>"
    special = '<a href="#__eq__" class="doc-function doc-label doc-label-method">__eq__()</a>'
    special += '<a href="#C" class="doc-attribute doc-label doc-label-property">C</a>'
    section = '<section id="eq__"></section><section id="c"></section>'
    triangle.write_bytes((contents + special + section).encode())
    listing = reference / "index.html"
    listing.write_text(index)
    article = guide / "example.html"
    # On Windows the relative path can be missing its leading ../
    original = auto("reference/" + event, "EventSet")
    external = auto("https://example.com/" + event, "EventSet")
    authored = f'<a href="{tower}.apply">apply</a>'
    script = f"<script>let example = '{method}'</script>"
    untouched = external + authored + script + '<a href="#ordinary">A</a>'
    missing = auto("reference/pricing.Price.html#prospicio.pricing.Price.premium", "premium")
    long_name = auto("../reference/" + tower + ".apply", "prospicio.reinsurance.Tower.apply()")
    contents = original + "\r\n" + parameter + untouched + missing + long_name
    article.write_bytes(contents.encode())

    for _ in range(2):
        subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], check=True)
        assert (tmp_path / "index.html").read_text() == correct
        assert listing.read_text() == index.replace("../reference/" + tower, "reinsurance.Tower.html")
        assert triangle.read_bytes().decode() == (
            '<section id="from_long">Δ '
            + auto("#from_long", "from_long")
            + " "
            + auto("reinsurance.Tower.html#apply", "Tower.apply()")
            + "</section>"
            + special.replace("#__eq__", "#eq__").replace("#C", "#c")
            + section
        )
        assert article.read_bytes().decode() == (
            auto("../reference/aggregate.EventSet.html", "EventSet")
            + "\r\n<code>apply</code>" + untouched + "<code>premium</code>"
            + auto("../reference/reinsurance.Tower.html#apply", "prospicio.reinsurance.Tower.apply()")
        )
