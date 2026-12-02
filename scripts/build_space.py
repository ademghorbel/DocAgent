"""Assemble the folder of the Hugging Face Space (nothing is uploaded here).

    python scripts/build_space.py --out ../space_build --colqwen path/to/manuals/colqwen --text path/to/manuals/text

--colqwen / --text: the index folders of the manuals, from the Kaggle output
(DocAgent/data/indexes/manuals/colqwen and /text). Without them the Space would have to build the text
index at start and would search on text only, so a missing folder stops the build unless --code-only.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from docagent.data import PageStore  # noqa: E402

IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--colqwen", type=Path)
    ap.add_argument("--text", type=Path)
    ap.add_argument("--code-only", action="store_true", help="no pages, no indexes (to look at the code)")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty: pick a new folder.")

    shutil.copytree(ROOT / "docagent", args.out / "docagent", ignore=IGNORE)
    shutil.copytree(ROOT / "demo", args.out / "demo", ignore=IGNORE)
    (args.out / "demo" / "app.py").rename(args.out / "demo" / "app_demo.py")
    for name in ("app.py", "requirements.txt", "README.md"):
        shutil.copy(ROOT / "space" / name, args.out / name)
    shutil.copytree(ROOT / "data" / "catalog", args.out / "data" / "catalog")
    if args.code_only:
        return

    shutil.copytree(ROOT / "data" / "pages" / "manuals", args.out / "data" / "pages" / "manuals")
    store = PageStore(ROOT / "data" / "pages", "manuals")
    for kind, src, stamp in (("colqwen", args.colqwen, None), ("text", args.text, "n_pages.txt")):
        if not src or not src.is_dir():
            raise SystemExit(f"--{kind}: folder not found ({src}).")
        if stamp and (src / stamp).read_text().strip() != str(len(store)):
            raise SystemExit(f"--{kind}: built for {(src / stamp).read_text().strip()} pages, the store has {len(store)}.")
        shutil.copytree(src, args.out / "data" / "indexes" / "manuals" / kind)
    check_pages(args.out, store)
    size = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file()) / 1e6
    print(f"{args.out}: {size:.0f} MB, {len(store)} pages")


def check_pages(out: Path, store: PageStore):
    """The page vectors must be of exactly the pages in the store."""
    import json

    import numpy as np
    keys = set()
    for s in sorted((out / "data/indexes/manuals/colqwen").glob("shard_*.npz")):
        keys |= {(d, int(p)) for d, p in json.loads(str(np.load(s, allow_pickle=False)["keys"]))}
    pages = {p.key for p in store.pages}
    if keys != pages:
        raise SystemExit(f"ColQwen index and pages differ: {len(keys - pages)} extra, {len(pages - keys)} missing.")


if __name__ == "__main__":
    main()
