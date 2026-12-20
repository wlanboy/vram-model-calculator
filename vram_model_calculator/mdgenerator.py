"""Converts the model family pages in modell-familien/*.html to Markdown files.

The pages only use a small set of elements (family header, spec cards, tables,
note boxes), so the converter walks a light DOM tree instead of using a
general HTML-to-Markdown library."""
import os
import re
from html.parser import HTMLParser

FAMILY_DIR = "modell-familien"

VOID_TAGS = {"br", "meta", "link", "img", "hr", "input"}
CAP_SYMBOLS = {"cap-yes": "✅", "cap-no": "❌", "cap-part": "◐"}


class Node:
    def __init__(self, tag, attrs=None, parent: "Node | None" = None):
        self.tag = tag
        self.attrs = dict(attrs or [])
        self.parent = parent
        self.children: list["Node | str"] = []

    @property
    def classes(self):
        return set(self.attrs.get("class", "").split())

    def find_all(self, tag=None, cls=None):
        for child in self.children:
            if isinstance(child, Node):
                if (tag is None or child.tag == tag) and (cls is None or cls in child.classes):
                    yield child
                yield from child.find_all(tag, cls)

    def find(self, tag=None, cls=None):
        return next(self.find_all(tag, cls), None)

    def elements(self):
        return [c for c in self.children if isinstance(c, Node)]


class TreeBuilder(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.cur: Node = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs, self.cur)
        self.cur.children.append(node)
        if tag not in VOID_TAGS:
            self.cur = node

    def handle_startendtag(self, tag, attrs):
        self.cur.children.append(Node(tag, attrs, self.cur))

    def handle_endtag(self, tag):
        node = self.cur
        while node is not self.root and node.tag != tag:
            if node.parent is None:
                return
            node = node.parent
        if node is not self.root and node.parent is not None:
            self.cur = node.parent

    def handle_data(self, data):
        self.cur.children.append(data)


def parse(page_html):
    builder = TreeBuilder()
    builder.feed(page_html)
    builder.close()
    return builder.root


# --- inline rendering -------------------------------------------------------

def _wrap(marker, text):
    """Wraps text in an emphasis marker, keeping surrounding spaces outside."""
    stripped = text.strip()
    if not stripped:
        return text
    lead = text[: len(text) - len(text.lstrip())]
    trail = text[len(text.rstrip()):]
    return f"{lead}{marker}{stripped}{marker}{trail}"


def inline(node, table=False):
    """Renders the children of node as one line of Markdown."""
    parts = []
    for child in node.children:
        if isinstance(child, str):
            parts.append(re.sub(r"\s+", " ", child))
            continue
        tag = child.tag
        if tag == "br":
            parts.append("<br>")
        elif tag in ("strong", "b"):
            parts.append(_wrap("**", inline(child, table)))
        elif tag in ("em", "i"):
            parts.append(_wrap("*", inline(child, table)))
        elif tag == "code":
            text = "".join(c for c in child.children if isinstance(c, str))
            parts.append(f"`{text}`" if "`" not in text else text)
        elif tag == "a":
            parts.append(f"[{inline(child, table).strip()}]({child.attrs.get('href', '')})")
        elif tag == "small":
            parts.append(f" ({inline(child, table).strip()})")
        else:
            parts.append(inline(child, table))
    text = "".join(parts)
    if table:
        text = text.replace("|", "\\|")
    return text


def line(node, table=False):
    """Inline text with <br> turned into spaces and whitespace collapsed."""
    text = inline(node, table).replace("<br>", " ")
    return re.sub(r"\s+", " ", text).strip()


def paragraphs(node):
    """Inline text split at <br><br> into separate paragraphs."""
    text = re.sub(r"\s+", " ", inline(node))
    chunks = re.split(r"\s*(?:<br>\s*){2,}", text)
    return [c.replace("<br>", "  \n").strip() for c in chunks if c.strip()]


# --- block rendering --------------------------------------------------------

def render_cell(cell):
    classes = cell.classes
    for cls, symbol in CAP_SYMBOLS.items():
        if cls in classes:
            title = cell.attrs.get("title")
            return f"{symbol} ({title})" if title else symbol
    if "fit-detail" in classes:
        strong = cell.find("strong")
        detail = cell.find("span")
        head = line(strong, True) if strong else ""
        body = line(detail, True) if detail else ""
        if head and body:
            return f"**{head}**: {body}"
        return f"**{head}**" if head else body
    return inline(cell, True).strip() or " "


def render_table(table):
    rows = [(row, [c for c in row.elements() if c.tag in ("th", "td")]) for row in table.find_all("tr")]
    rows = [(row, cells) for row, cells in rows if cells]
    if not rows:
        return []
    rendered = [[render_cell(c) for c in cells] for _, cells in rows]
    width = max(len(r) for r in rendered)
    for r in rendered:
        r.extend([" "] * (width - len(r)))
    out = ["| " + " | ".join(rendered[0]) + " |", "|" + "|".join([" --- "] * width) + "|"]
    out.extend("| " + " | ".join(r) + " |" for r in rendered[1:])
    return ["\n".join(out)]


def render_spec_card(card):
    header = card.find(cls="spec-card-header")
    title = line(header.find(cls="spec-card-title")) if header else ""
    badges = [line(b) for b in header.find_all(cls="badge")] if header else []
    heading = f"### {title}" + (f" ({', '.join(badges)})" if badges else "")
    rows = []
    for row in card.find_all(cls="spec-row"):
        label = row.find(cls="spec-label")
        value = row.find(cls="spec-value")
        rows.append(f"- **{line(label)}:** {line(value)}" if label and value else f"- {line(row)}")
    return [heading, "\n".join(rows)] if rows else [heading]


def render_blocks(node):
    out = []
    for child in node.children:
        if not isinstance(child, Node):
            continue
        classes = child.classes
        if child.tag == "h1":
            out.append(f"# {line(child)}")
        elif child.tag == "h2":
            out.append(f"## {line(child)}")
        elif child.tag == "table":
            out.extend(render_table(child))
        elif "spec-card" in classes:
            out.extend(render_spec_card(child))
        elif "family-tags" in classes:
            tags = [line(b) for b in child.find_all(cls="badge")]
            if tags:
                out.append("**Merkmale:** " + " · ".join(tags))
        elif "nav-back" in classes:
            continue
        elif "note-box" in classes:
            quoted = []
            for para in paragraphs(child):
                quoted.append("\n".join(f"> {ln}" if ln else ">" for ln in para.split("\n")))
            out.append("\n>\n".join(quoted))
        elif child.tag == "p":
            text = line(child)
            out.append(f"*{text}*" if "subtitle" in classes else text)
        elif child.tag in ("head", "script", "style"):
            continue
        else:
            out.extend(render_blocks(child))
    return out


def page_title(root):
    h1 = root.find("h1")
    if h1:
        return line(h1)
    title = root.find("title")
    return line(title).split(" – ")[0] if title else ""


def html_to_markdown(page_html):
    root = parse(page_html)
    body = root.find("body") or root
    return "\n\n".join(b for b in render_blocks(body) if b.strip()) + "\n"


# --- CLI --------------------------------------------------------------------

def generate(root=".", out_dir=None, check=False):
    """Writes one .md file per modell-familien/*.html page. Returns the list
    of files that changed (or would change, with check=True)."""
    family_dir = os.path.join(root, FAMILY_DIR)
    out_dir = out_dir or family_dir
    changed = []
    for name in sorted(os.listdir(family_dir)):
        if not name.endswith(".html"):
            continue
        with open(os.path.join(family_dir, name), encoding="utf-8") as f:
            md = html_to_markdown(f.read())
        target = os.path.join(out_dir, name[:-5] + ".md")
        old = None
        if os.path.exists(target):
            with open(target, encoding="utf-8") as f:
                old = f.read()
        if md == old:
            continue
        changed.append(target)
        if not check:
            os.makedirs(out_dir, exist_ok=True)
            with open(target, "w", encoding="utf-8") as f:
                f.write(md)
    return changed


def add_arguments(parser):
    parser.add_argument("--root", default=".", help="Repo-Verzeichnis mit modell-familien/ (Default: %(default)s)")
    parser.add_argument("--out", default=None, help="Ausgabeverzeichnis (Default: modell-familien/)")
    parser.add_argument("--check", action="store_true", help="Nichts schreiben, Exit-Code 1 bei veralteten Markdown-Dateien")


def run(args):
    changed = generate(args.root, args.out, check=args.check)
    if args.check:
        for path in changed:
            print(f"❌ veraltet: {path}")
        if not changed:
            print("✅ Markdown aktuell")
        return 1 if changed else 0
    for path in changed:
        print(f"✅ geschrieben: {path}")
    if not changed:
        print("✅ Markdown war schon aktuell")
    return 0
