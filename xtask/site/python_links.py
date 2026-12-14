"""Resolve great-docs API links and numbered guide sections against the rendered site."""

from html.parser import HTMLParser
from pathlib import Path
import posixpath
import re
import sys


# Match only the generator's simple inline-code and API index links. Keep
# external URLs and all other markup byte for byte.
LINK = re.compile(
    r'<a href="((?:\.\./reference/|reference/)?([\w.]+)\.(?:html|qmd)#prospicio\.([\w.]+))" '
    r'class="(gdls-link gdls-code|doc-[\w-]+ doc-label doc-label-[\w-]+)">([\w.]+(?:\(\))?)</a>'
)
MEMBER = re.compile(
    r'<a href="#(\w+)" class="doc-(?:function|attribute) doc-label '
    r'doc-label-(?:method|property)">\1(?:\(\))?</a>'
)
PRICE_SIDEBAR = re.compile(
    r'<a href="\.\./reference/pricing\.Price\.qmd" class="sidebar-item-text sidebar-link">'
)


# GitHub keeps leading section numbers in headings. Quarto often drops
# them. Fix only links whose destination confirms that change.
NUMBERED = re.compile(
    r'<a href="(?:(?P<cross>\.\./\.\./python/user-guide/)|\.\./user-guide/|\./)?'
    r'(?P<stem>[\w.-]+)\.html(?:\?[^"#]*)?#(?P<number>\d+-)(?P<section>[^"]+)"'
)


class Page(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.starts = [0] + [m.end() for m in re.finditer("\n", source)]
        self.ids = set()
        self.sections = set()
        self.links = []
        self.feed(source)
        self.close()
        self.starts.clear()

    def handle_starttag(self, tag, attrs):
        anchor = dict(attrs).get("id")
        if anchor:
            self.ids.add(anchor)
            if tag == "section":
                self.sections.add(anchor)
        if tag == "a":
            line, col = self.getpos()
            offset = self.starts[line - 1] + col
            link = (
                LINK.match(self.source, offset)
                or MEMBER.match(self.source, offset)
                or PRICE_SIDEBAR.match(self.source, offset)
                or NUMBERED.match(self.source, offset)
            )
            if link:
                self.links.append(link)

    def rewrite(self, path, replace):
        chunks = []
        start = 0
        for link in self.links:
            chunks.extend((self.source[start:link.start()], replace(link)))
            start = link.end()
        html = "".join(chunks) + self.source[start:]
        if html != self.source:
            path.write_bytes(html.encode())


def section_link(link, guides, *, cross):
    if link.re is NUMBERED and bool(link["cross"]) == cross:
        target = guides.get(link["stem"])
        prefix, section = link["number"], link["section"]
        if target and prefix + section not in target.ids and section in target.ids:
            return link[0].replace("#" + prefix, "#", 1)
    return link[0]


def resolve(link, page, refs, guides):
    if link.re is NUMBERED:
        if posixpath.dirname(page) == "user-guide":
            return section_link(link, guides, cross=False)
        return link[0]
    local = refs.get(Path(page).stem) if posixpath.dirname(page) == "reference" else None
    split = "pricing.Price-class" in refs and "pricing.Price" not in refs
    if link.re is PRICE_SIDEBAR:
        return link[0].replace("pricing.Price.qmd", "pricing.Price-class.html") if split else link[0]
    if link.re is MEMBER:
        # Quarto lowercases section IDs and drops leading underscores.
        member = link[1]
        short = member.lstrip("_").lower()
        if local and member not in local.ids and short in local.sections:
            return link[0].replace("#" + member, "#" + short, 1)
        return link[0]
    href, name, obj, css, label = link.groups()
    stem = "pricing.Price-class" if split and name == "pricing.Price" else name
    target = refs.get(stem)
    if not (obj == name or obj.startswith(name + ".")):
        return link[0]
    if target is None:
        return f"<code>{label}</code>" if css == "gdls-link gdls-code" else link[0]
    # The inventory uses site-relative paths. A Windows guide can lose its ../.
    path = posixpath.relpath("reference/" + stem + ".html", posixpath.dirname(page))
    fragment = ""
    if "prospicio." + obj in target.ids:
        fragment = "#prospicio." + obj
    elif obj != name:
        # A short name can occur on many classes. The inventory chooses
        # the first match, even for another class's method or a parameter.
        member = obj.removeprefix(name + ".")
        text = label.removeprefix("prospicio.").removesuffix("()")
        if text == member and css == "gdls-link gdls-code":
            if local and member in local.sections:
                return link[0].replace(href, "#" + member, 1)
            return f"<code>{label}</code>"
        if member not in target.sections or not ("." + obj).endswith("." + text):
            return link[0]
        fragment = "#" + member
    return link[0].replace(href, path + fragment, 1)


def pages(folder):
    return {p.stem: Page(p.read_bytes().decode()) for p in folder.glob("*.html")}


def fix_links(site):
    files = sorted(site.rglob("*.html"))
    ref_dir = site / "reference"
    refs = pages(ref_dir)
    guide_dir = site / "user-guide"
    guides = pages(guide_dir)
    if not refs:
        raise ValueError(f"No Python reference pages in {site}")
    for path in files:
        page = path.relative_to(site).as_posix()
        if path.parent == ref_dir:
            doc = refs[path.stem]
        elif path.parent == guide_dir:
            doc = guides[path.stem]
        else:
            doc = Page(path.read_bytes().decode())
        doc.rewrite(path, lambda link: resolve(link, page, refs, guides))


def fix_articles(site):
    # Only the collected site has both the R articles and the target IDs.
    guides = pages(site / "python" / "user-guide")
    for path in (site / "r" / "articles").glob("*.html"):
        doc = Page(path.read_bytes().decode())
        doc.rewrite(path, lambda link: section_link(link, guides, cross=True))


if __name__ == "__main__":
    if sys.argv[1] == "--articles":
        fix_articles(Path(sys.argv[2]))
    else:
        fix_links(Path(sys.argv[1]))
