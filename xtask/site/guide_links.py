"""Point staged Python guides at site pages and repository files before Quarto runs."""

from pathlib import Path
import re
from urllib.parse import quote


# Only the path in an inline Markdown link. Leave its query, fragment and
# label in place, and skip fenced examples and inline code.
LINK = re.compile(
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n(?s:.*?)^ {0,3}(?P=fence)[ \t]*\r?$"
    r"|(?P<ticks>`+)[^\n]*?(?P=ticks)"
    r"|(?<=\]\()(?P<path>[\w./-]+)(?=[?#)])",
    re.MULTILINE,
)
REPO = "https://github.com/EKtheSage/prospicio"


def prepare_guides(project):
    # great-docs copies this script into python/great-docs/scripts and
    # runs it from python/great-docs. Only edit its staged guide copies.
    root = project.parents[1]
    pages = [p for p in (project / "user-guide").iterdir() if p.suffix in (".md", ".qmd")]
    names = {p.stem for p in pages}

    def destination(match, source):
        path = match["path"]
        if not path:
            return match[0]
        # xtask already maps links between guides and notebooks to
        # <name>.md. Executed guides are actually staged as <name>.qmd.
        if path.endswith(".md") and path[:-3] in names:
            return path[:-3] + ".html"
        if "/" not in path and path.endswith(".qmd") and (source / path).is_file():
            return "../../r/articles/" + path[:-4] + ".html"
        if path.startswith("../") and path.endswith((".md", ".qmd", ".py", "/")):
            target = (source / path).resolve()
            if root in target.parents and target.exists():
                kind = "tree" if target.is_dir() else "blob"
                return f"{REPO}/{kind}/main/{quote(target.relative_to(root).as_posix())}"
        return path

    for page in pages:
        notebook = root / "examples" / (page.stem + ".ipynb")
        source = notebook.parent if notebook.is_file() else root / "docs" / "guides"
        original = page.read_bytes()
        updated = LINK.sub(lambda m: destination(m, source), original.decode()).encode()
        if updated != original:
            page.write_bytes(updated)


if __name__ == "__main__":
    prepare_guides(Path.cwd())
