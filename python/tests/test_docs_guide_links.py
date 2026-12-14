"""Check staged guide links and their section targets on the rendered site."""

from pathlib import Path
import subprocess
import sys


SITE = Path(__file__).resolve().parents[2] / "xtask" / "site"
REPO = "https://github.com/EKtheSage/prospicio"


def test_quarto_receives_site_links_without_changing_examples(tmp_path):
    root = tmp_path / "repo"
    project = root / "python" / "great-docs"
    pages = project / "user-guide"
    pages.mkdir(parents=True)
    for name in [
        "docs/guides/risk.qmd",
        "docs/design/risk.md",
        "examples/reading.ipynb",
        "examples/reading.qmd",
        "examples/templates/a.qmd",
        "examples/data/input.csv",
        "knowledge/sources.md",
    ]:
        f = root / name
        f.parent.mkdir(parents=True, exist_ok=True)
        f.touch()
    (tmp_path / "outside.md").touch()

    guide = pages / "risk.qmd"
    notebook = pages / "reading.md"
    sample = (
        "`[inline](reading.md)` and [external](https://example.org/reading.md)\r\n"
        "```{python}\r\nprint('[code](reading.md)')\r\n```\r\n"
        "~~~text\r\n[output](reading.md)\r\n~~~\r\n"
        "[unknown](missing.md) [outside](../../../outside.md)\r\n"
    )
    guide.write_bytes((
        "[R twin](risk.qmd) [notebook](reading.md?view=1#map)\r\n"
        "[design](../design/risk.md#model) [data](../../examples/data/)\r\n"
        "[template](../../examples/templates/a.qmd)\r\n" + sample
    ).encode())
    notebook.write_text("[R](reading.qmd) [guide](risk.md) [source](../knowledge/sources.md)")
    for _ in range(2):
        subprocess.run([sys.executable, str(SITE / "guide_links.py")], cwd=project, check=True)
        assert guide.read_bytes() == (
            "[R twin](../../r/articles/risk.html) [notebook](reading.html?view=1#map)\r\n"
            f"[design]({REPO}/blob/main/docs/design/risk.md#model) "
            f"[data]({REPO}/tree/main/examples/data)\r\n"
            f"[template]({REPO}/blob/main/examples/templates/a.qmd)\r\n" + sample
        ).encode()
        assert notebook.read_text() == (
            "[R](../../r/articles/reading.html) [guide](risk.html) "
            f"[source]({REPO}/blob/main/knowledge/sources.md)"
        )


def test_numbered_links_follow_the_ids_in_the_destination(tmp_path):
    reference = tmp_path / "reference"
    reference.mkdir()
    guides = tmp_path / "user-guide"
    guides.mkdir()
    target = (
        '<section id="quota-share"></section><section id="capital"></section>'
        '<section id="2-capital"></section>'
    )
    (guides / "risk.html").write_text(target)
    start = guides / "start.html"
    links = (
        '<a href="risk.html#4-quota-share">layer</a>\n'
        '<a href="../user-guide/risk.html?q=1#12-quota-share">later</a>\n'
        '<a href="risk.html#2-capital">keep</a>\n'
        '<a href="risk.html#3-unknown">absent</a>\n'
        '<a href="https://example.org/risk.html#4-quota-share">external</a>\n'
    )
    start.write_text(links)
    other = reference / "index.html"
    other.write_text(links)
    for _ in range(2):
        subprocess.run([sys.executable, str(SITE / "python_links.py"), str(tmp_path)], check=True)
        assert start.read_text() == links.replace("#4-quota", "#quota", 1).replace("#12-quota", "#quota")
        assert other.read_text() == links


def test_collected_site_repairs_only_links_from_r_to_python(tmp_path):
    articles = tmp_path / "r" / "articles"
    guide = tmp_path / "python" / "user-guide"
    articles.mkdir(parents=True)
    guide.mkdir(parents=True)
    (guide / "risk.html").write_text('<section id="quota-share"></section>')
    page = articles / "index.html"
    links = (
        '<a href="../../python/user-guide/risk.html#4-quota-share">Python</a>\n'
        '<a href="risk.html#4-quota-share">R</a>\n'
        '<a href="../../python/user-guide/risk.html#5-other">unknown</a>\n'
        '<a href="../reference/pricing.Price.qmd" class="sidebar-item-text sidebar-link">Price</a>\n'
    )
    page.write_text(links)
    for _ in range(2):
        subprocess.run(
            [sys.executable, str(SITE / "python_links.py"), "--articles", str(tmp_path)], check=True
        )
        assert page.read_text() == links.replace("#4-quota", "#quota", 1)
