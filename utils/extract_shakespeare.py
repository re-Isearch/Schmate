#!/usr/bin/env python3
"""Extract spoken <LINE> elements from Shakespeare XML into passages.txt.

Usage: python3 extract_shakespeare.py Shakespeare.xml passages.txt [--limit 10000]
No third-party packages required.
"""

import argparse
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path


LINE_TAGS = {"LINE", "L"}  # Shakespeare XML and TEI verse-line spelling
STAGE_TAGS = {"STAGEDIR", "STAGEDIRECTION", "STAGE", "DIRECTION"}
CLEAR_TAGS = {"SPEECH", "SCENE", "ACT", "PLAY"}


def tag_name(tag):
    return tag.rsplit("}", 1)[-1].upper() if isinstance(tag, str) else ""


def spoken_text(node):
    """Keep nested emphasis/text, omit inline stage directions and retain tails."""
    parts = [node.text or ""]
    for child in node:
        if tag_name(child.tag) not in STAGE_TAGS:
            parts.append(spoken_text(child))
        parts.append(child.tail or "")
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, help="Shakespeare.xml input")
    parser.add_argument("output", type=Path, help="UTF-8 passages.txt output")
    parser.add_argument("--limit", type=int, default=0,
                        help="max exported passages (0 = all)")
    parser.add_argument("--min-words", type=int, default=1,
                        help="omit spoken lines shorter than N words (default 1)")
    parser.add_argument("--force", action="store_true", help="overwrite output")
    args = parser.parse_args()

    if args.limit < 0 or args.min_words < 1:
        parser.error("--limit must be >= 0 and --min-words must be >= 1")
    if not args.xml.is_file():
        parser.error(f"file not found: {args.xml}")
    if args.xml.resolve() == args.output.resolve():
        parser.error("output cannot be the XML input file")
    if args.output.exists() and not args.force:
        parser.error(f"output already exists: {args.output} (use --force)")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    seen = written = 0
    try:
        with args.output.open("w", encoding="utf-8") as out:
            # Streaming parser avoids loading Shakespeare's complete works.
            for _, node in ET.iterparse(args.xml, events=("end",)):
                name = tag_name(node.tag)
                if name in LINE_TAGS:
                    seen += 1
                    line = re.sub(r"\s+", " ", spoken_text(node)).strip()
                    if line and len(line.split()) >= args.min_words:
                        out.write(line + "\n")
                        written += 1
                    node.clear()
                    if args.limit and written >= args.limit:
                        break
                elif name in CLEAR_TAGS:
                    node.clear()
        if not seen:
            raise ValueError("no <LINE> or <l> elements found; inspect your XML schema")
    except Exception:
        # Do not leave a partial corpus after XML parse or write failures.
        args.output.unlink(missing_ok=True)
        raise

    print(f"Read {seen:,} XML verse lines; wrote {written:,} passages to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ET.ParseError, ValueError) as exc:
        print(f"extract_shakespeare: {exc}", file=sys.stderr)
        sys.exit(1)
