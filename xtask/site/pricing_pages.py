"""Keep the pricing function and its result class distinct on case-insensitive disks."""

from pathlib import Path


def split_pages(folder):
    function = folder / "pricing.price.qmd"
    result = folder / "pricing.Price.qmd"
    if not (function.is_file() and result.is_file() and function.samefile(result)):
        return

    # great-docs 0.17 writes each object to <name>.qmd. Reuse the renderer
    # for these two pages only. The public Linux site keeps its original URLs.
    from great_docs._apiref.api_reference import APIReference
    from great_docs._apiref.write import write_pages

    ref = APIReference({
        "package": "prospicio",
        "dynamic": False,
        "parser": "numpy",
        "sections": [{"title": "Pricing", "contents": ["pricing.price", "pricing.Price"]}],
    })
    pages = ref.resolved[0].contents
    for page in pages:
        if page.path == "pricing.Price":
            page.path = "pricing.Price-class"
    write_pages(
        pages, dir=str(folder), out_page_suffix=".qmd", rewrite_all_pages=True,
        header_level=ref.settings.header_level, page_filter="*",
    )


if __name__ == "__main__":
    split_pages(Path("reference"))
