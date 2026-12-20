"""Generates the model family cards in index.html from the pages in
modell-familien/. The card title is the page's <meta name="nav-label">, or
its <title> up to the first " – ". Vendor and description come from the
first <p class="subtitle"> (first " · " segment = vendor), the tags from
<div class="family-tags">, the model count from the number of spec cards."""
import html
import os
import re
from dataclasses import dataclass, field

FAMILY_DIR = "modell-familien"
INDEX_FILE = "index.html"
MAX_TAGS = 5

NAV_RE = re.compile(r"(<!-- BEGIN FAMILIES[^>]*-->\n)(.*?)(\s*<!-- END FAMILIES -->)", re.DOTALL)
LABEL_RE = re.compile(r'<meta\s+name="nav-label"\s+content="([^"]*)"', re.IGNORECASE)
TITLE_RE = re.compile(r"<title>(.*?)</title>", re.IGNORECASE | re.DOTALL)
SUBTITLE_RE = re.compile(r'<p class="subtitle">(.*?)</p>', re.DOTALL)
TAGS_RE = re.compile(r'<div class="family-tags">(.*?)</div>', re.DOTALL)
TAG_RE = re.compile(r'<span class="badge( badge-(?:arch|moe))?"[^>]*>(.*?)</span>', re.DOTALL)
SPEC_CARD_RE = re.compile(r'class="spec-card"')
TAG_STRIP_RE = re.compile(r"<[^>]+>")


@dataclass
class Family:
    label: str
    href: str
    vendor: str = ""
    description: str = ""
    tags: list[tuple[str, str]] = field(default_factory=list)  # (css class, text)
    model_count: int = 0


def _text(fragment):
    return " ".join(html.unescape(TAG_STRIP_RE.sub("", fragment)).split())


def family_label(page_html, fallback):
    m = LABEL_RE.search(page_html)
    if m:
        return html.unescape(m.group(1)).strip()
    m = TITLE_RE.search(page_html)
    if m:
        return html.unescape(m.group(1)).split(" – ")[0].strip()
    return fallback


def parse_family(page_html, href, fallback):
    family = Family(family_label(page_html, fallback), href)
    m = SUBTITLE_RE.search(page_html)
    if m:
        parts = [p.strip() for p in _text(m.group(1)).split(" · ") if p.strip()]
        if parts:
            family.vendor = parts[0]
            family.description = " · ".join(parts[1:])
    m = TAGS_RE.search(page_html)
    if m:
        family.tags = [
            ("badge" + (cls or ""), _text(text)) for cls, text in TAG_RE.findall(m.group(1))
        ][:MAX_TAGS]
    family.model_count = len(SPEC_CARD_RE.findall(page_html))
    return family


def collect_families(root="."):
    """[Family] sorted by label."""
    family_dir = os.path.join(root, FAMILY_DIR)
    families = []
    for name in os.listdir(family_dir):
        if not name.endswith(".html"):
            continue
        with open(os.path.join(family_dir, name), encoding="utf-8") as f:
            families.append(parse_family(f.read(), f"{FAMILY_DIR}/{name}", name[:-5]))
    return sorted(families, key=lambda f: f.label.lower())


def render_card(f):
    e = html.escape
    lines = [f'    <a href="{e(f.href)}" class="family-card">']
    lines.append('      <div class="family-card-head">')
    lines.append(f'        <span class="family-card-title">{e(f.label)}</span>')
    if f.model_count:
        unit = "Modell" if f.model_count == 1 else "Modelle"
        lines.append(f'        <span class="family-card-count">{f.model_count} {unit}</span>')
    lines.append("      </div>")
    if f.vendor:
        lines.append(f'      <div class="family-card-vendor">{e(f.vendor)}</div>')
    if f.description:
        lines.append(f'      <p class="family-card-desc">{e(f.description)}</p>')
    if f.tags:
        tags = "".join(f'<span class="{e(cls)}">{e(text)}</span>' for cls, text in f.tags)
        lines.append(f'      <div class="family-card-tags">{tags}</div>')
    lines.append("    </a>")
    return "\n".join(lines)


def render_nav(families):
    return "\n".join(render_card(f) for f in families)


def generate(root=".", check=False):
    """Rewrites the block between the FAMILIES markers in index.html.
    Returns True if the file changed (or would change, with check=True)."""
    index_path = os.path.join(root, INDEX_FILE)
    with open(index_path, encoding="utf-8") as f:
        old = f.read()
    if not NAV_RE.search(old):
        raise ValueError(f"Marker <!-- BEGIN FAMILIES --> / <!-- END FAMILIES --> fehlen in {index_path}")
    nav = render_nav(collect_families(root))
    new = NAV_RE.sub(lambda m: m.group(1) + nav + m.group(3), old, count=1)
    if new == old:
        return False
    if not check:
        with open(index_path, "w", encoding="utf-8") as f:
            f.write(new)
    return True


def add_arguments(parser):
    parser.add_argument("--root", default=".", help="Repo-Verzeichnis mit index.html (Default: %(default)s)")
    parser.add_argument("--check", action="store_true", help="Nichts schreiben, Exit-Code 1 bei veralteten Familienkarten")


def run(args):
    changed = generate(args.root, check=args.check)
    if args.check:
        print("❌ Familienkarten veraltet" if changed else "✅ Familienkarten aktuell")
        return 1 if changed else 0
    print("✅ Familienkarten aktualisiert" if changed else "✅ Familienkarten waren schon aktuell")
    return 0
