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


def test_price_class_and_function_have_distinct_destinations(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "pricing.Price-class.html").write_text('<section id="premium"></section>')
    (reference / "pricing.price.html").write_text("<main>price()</main>")
    listing = reference / "index.html"
    original = (
        '<a href="../reference/pricing.Price.qmd" class="sidebar-item-text sidebar-link">'
        "pricing.Price</a>"
        '<a href="pricing.Price.qmd#prospicio.pricing.Price" '
        'class="doc-class doc-label doc-label-class">pricing.Price</a>'
        '<a href="pricing.price.html#prospicio.pricing.price" '
        'class="doc-function doc-label doc-label-function">pricing.price()</a>'
        '<a href="pricing.Price.html#prospicio.pricing.Price.premium" '
        'class="gdls-link gdls-code">Price.premium</a>'
    )
    listing.write_text(original)
    subprocess.run([sys.executable, str(SCRIPT), str(tmp_path)], check=True)
    expected = (
        original.replace("pricing.Price.qmd#prospicio.pricing.Price", "pricing.Price-class.html")
        .replace("pricing.Price.qmd", "pricing.Price-class.html")
        .replace("pricing.price.html#prospicio.pricing.price", "pricing.price.html")
        .replace("pricing.Price.html#prospicio.pricing.Price.premium", "pricing.Price-class.html#premium")
    )
    assert listing.read_text() == expected


def test_render_price_pages_on_a_case_insensitive_volume(tmp_path):
    # The regular Python environment need not have the documentation toolchain.
    import os
    import pytest

    pytest.importorskip("great_docs")
    reference = tmp_path / "reference"
    reference.mkdir()
    function = reference / "pricing.price.qmd"
    price = reference / "pricing.Price.qmd"
    function.write_text("One page overwrote the other")
    if not price.exists():
        os.link(function, price)  # Exercise samefile on a case-sensitive host too.
    subprocess.run(
        [sys.executable, str(SCRIPT.with_name("pricing_pages.py"))], cwd=tmp_path, check=True
    )
    assert "[pricing.price()]" in function.read_text(encoding="utf-8")
    assert "[pricing.Price]" in (reference / "pricing.Price-class.qmd").read_text(encoding="utf-8")
