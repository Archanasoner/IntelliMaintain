"""
Downloads the real manuals listed in rag/sources.json into data/manuals/.

Run from the repository root:  python -m rag.download_manuals
The PDFs are copyrighted by their publishers, so git ignores them: each teammate downloads
their own copy. If a site blocks the script, open the printed link in a browser and save the
file under the printed name.
"""
import json
import logging
import ssl
import urllib.request
from pathlib import Path

from pypdf import PdfReader

from rag.retriever import MANUALS_DIR

logging.getLogger("pypdf").setLevel(logging.ERROR)  # hides harmless notes about old PDFs

SOURCES = json.loads((Path(__file__).resolve().parent / "sources.json").read_text(encoding="utf-8"))


def ssl_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def fetch(url: str, magic: bytes = b"%PDF") -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=180, context=ssl_context()) as response:
        data = response.read()
    if not data.startswith(magic):
        raise ValueError("the site returned a web page instead of the file")
    return data


def main():
    MANUALS_DIR.mkdir(parents=True, exist_ok=True)
    missing = []
    for src in SOURCES:
        path = MANUALS_DIR / src["file"]
        if not path.exists():
            for url in src["urls"]:
                try:
                    path.write_bytes(fetch(url))
                    break
                except Exception as e:
                    print(f"  could not download {url}: {e}")
        if not path.exists():
            missing.append(src)
            continue
        try:
            pages = PdfReader(path).pages
            print(f"OK       {src['file']}  ({len(pages)} pages)  starts: {' '.join((pages[0].extract_text() or '').split())[:60]!r}")
        except Exception as e:
            print(f"UNREADABLE {src['file']}: {e}. Delete it and download it again.")
    for src in missing:
        print(f"\nMISSING  {src['file']}\n  open {src['urls'][0]}\n  save it as {MANUALS_DIR / src['file']}")
    print(f"\n{len(SOURCES) - len(missing)} of {len(SOURCES)} manuals present. The app works with any number of them.")
    print("Next: python -m rag.check_manuals")


if __name__ == "__main__":
    main()
