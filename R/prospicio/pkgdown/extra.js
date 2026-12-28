// pkgdown links this script relative to the site root, even in nested articles.
{
  const icon = document.createElement("link");
  icon.rel = "icon";
  icon.href = new URL("favicon.svg", document.currentScript.src);
  document.head.append(icon);
}
