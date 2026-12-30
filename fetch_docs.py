"""Download the pages listed in docs_sources.csv and save them as docs/*.txt for the RAG library.

    python fetch_docs.py                 # fetch everything in docs_sources.csv
    python fetch_docs.py --force         # re-download files that already exist
    python fetch_docs.py --check         # inspect what was saved (word counts, shared boilerplate)

docs_sources.csv columns:  url, title, date_start, date_end     (leave both dates empty for general background)

Some sites block scripts or sit behind a paywall. Those are reported at the end. For them, open the page in
your browser, copy the text, and save it by hand in the same format (see src/rag.py).
"""
import argparse
import csv
import hashlib
import io
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
DOCS_DIR = ROOT / "docs"
HEADERS = {"User-Agent": "Mozilla/5.0 (research project; personal use)"}
MIN_WORDS = 120          # fewer words than this usually means a paywall or a blocked page


def html_to_text(html):
    """Keep headings, paragraphs and list items; drop menus, scripts and short junk lines."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    root = soup.find("article") or soup.find("main") or soup.body or soup
    lines = []
    for tag in root.find_all(["h1", "h2", "h3", "p", "li"]):
        text = re.sub(r"\s+", " ", tag.get_text(" ", strip=True))
        if tag.name in ("h1", "h2", "h3") or len(text.split()) >= 8:
            if text and text not in lines:
                lines.append(text)
    return "\n\n".join(lines)


def pdf_to_text(content):
    from pypdf import PdfReader
    pages = [page.extract_text() or "" for page in PdfReader(io.BytesIO(content)).pages]
    paragraphs = []
    for page in pages:
        paragraphs += [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", page)]
    return "\n\n".join(p for p in paragraphs if len(p.split()) >= 8)


def fetch_text(url):
    response = requests.get(url, headers=HEADERS, timeout=30)
    response.raise_for_status()
    is_pdf = url.lower().split("?")[0].endswith((".pdf", "/download")) or "pdf" in response.headers.get("content-type", "")
    return pdf_to_text(response.content) if is_pdf else html_to_text(response.text)


def write_doc(path, row, text):
    header = [f"title: {row['title']}", f"source: {row['url']}"]
    if row.get("date_start"):
        header += [f"date_start: {row['date_start']}", f"date_end: {row.get('date_end') or row['date_start']}"]
    path.write_text("\n".join(header) + "\n---\n" + text + "\n", encoding="utf-8")


def slug(row):
    """File name from the title plus a short hash of the URL, so reordering the CSV never creates duplicates."""
    name = re.sub(r"[^a-z0-9]+", "_", row["title"].lower()).strip("_")[:45]
    return f"{name}_{hashlib.md5(row['url'].encode()).hexdigest()[:6]}.txt"


def check_docs(docs_dir=DOCS_DIR, strip=False):
    """Report each saved document and flag paragraphs that appear in more than one file (usually site boilerplate)."""
    bodies = {}
    for path in sorted(Path(docs_dir).glob("*.txt")):
        head, _, body = path.read_text(encoding="utf-8").partition("\n---\n")
        bodies[path] = (head, [p.strip() for p in body.split("\n\n") if p.strip()])
    seen = {}
    for path, (_, paras) in bodies.items():
        for p in set(paras):
            seen.setdefault(p, set()).add(path.name)
    for path, (head, paras) in bodies.items():
        shared = [p for p in paras if len(seen[p]) > 1]
        words = sum(len(p.split()) for p in paras)
        flag = "   <-- mostly boilerplate? check it" if paras and len(shared) / len(paras) > 0.3 else ""
        print(f"{path.name}: {words} words, {len(paras)} paragraphs, {len(shared)} shared with other docs{flag}")
        print(f"    starts: {paras[0][:140] if paras else '(empty)'}")
        if strip and shared:
            kept = [p for p in paras if len(seen[p]) == 1]
            path.write_text(head + "\n---\n" + "\n\n".join(kept) + "\n", encoding="utf-8")
            print(f"    removed {len(shared)} shared paragraphs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--check", action="store_true", help="inspect the saved documents, do not download")
    parser.add_argument("--strip-shared", action="store_true", help="with --check: delete paragraphs found in several files")
    args = parser.parse_args()
    if args.check:
        check_docs(strip=args.strip_shared)
        raise SystemExit

    DOCS_DIR.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(ROOT / "docs_sources.csv", encoding="utf-8")))
    failed = []
    for row in rows:
        path = DOCS_DIR / slug(row)
        if path.exists() and not args.force:
            print(f"skip   {path.name} (already there)")
            continue
        try:
            text = fetch_text(row["url"])
            words = len(text.split())
            if words < MIN_WORDS:
                raise ValueError(f"only {words} words extracted (paywall or blocked page?)")
            write_doc(path, row, text)
            print(f"saved  {path.name}  ({words} words)")
        except Exception as exc:
            failed.append((row["title"], row["url"], str(exc)))
            print(f"FAILED {row['title'][:50]}: {exc}")

    if failed:
        print("\nSave these by hand (copy the page text into a .txt file in docs/, same header format):")
        for title, url, why in failed:
            print(f"  - {title}\n    {url}\n    ({why})")