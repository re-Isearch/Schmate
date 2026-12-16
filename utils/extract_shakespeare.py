#!/usr/bin/env python3
"""Extract spoken lines from Shakespeare's concatenated XML plays.

The source may consist of several adjacent <PLAY>...</PLAY> documents,
without a single enclosing root. A conventional XML parser rejects that
layout ("junk after document element"). HTMLParser is used here as a
streaming, XML-like *fragment text extractor*, not as an XML validator.

Usage:
    python3 utils/extract_shakespeare.py shakespeare.xml passages.txt
    python3 utils/extract_shakespeare.py shakespeare.xml passages.txt \
        --limit 5000 --min-words 3

Only Python's standard library is required.
"""

import argparse
from html.parser import HTMLParser
from pathlib import Path
import re
import sys
import tempfile


LINE_TAGS = {"LINE", "L"}
STAGE_TAGS = {"STAGEDIR", "STAGEDIRECTION", "STAGE", "DIRECTION"}


def tag_name(tag):
    # Handles both <LINE> and namespace-like <tei:l>.
    return tag.rsplit(":", 1)[-1].upper()


class LimitReached(Exception):
    """Stop parsing once the requested number of passages is written."""


class ShakespeareLines(HTMLParser):
    """Extract <LINE> or <l> content across multiple top-level <PLAY> roots."""

    def __init__(self, output, min_words, limit):
        super().__init__(convert_charrefs=True)
        self.output = output
        self.min_words = min_words
        self.limit = limit
        self.seen = 0
        self.written = 0
        self.parts = []
        self.line_depth = 0
        self.stage_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag_name(tag)
        if self.line_depth:
            self.line_depth += 1
            if self.stage_depth:
                self.stage_depth += 1
            elif tag in STAGE_TAGS:
                self.stage_depth = 1
        elif tag in LINE_TAGS:
            self.line_depth = 1
            self.stage_depth = 0
            self.parts = []

    def handle_startendtag(self, tag, attrs):
        # XML empty elements such as <STAGEDIR /> are not text.
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if not self.line_depth:
            return
        if self.stage_depth:
            self.stage_depth -= 1
        self.line_depth -= 1
        if self.line_depth == 0:
            self.seen += 1
            cleaned = re.sub(r"\s+", " ", "".join(self.parts)).strip()
            if cleaned and len(cleaned.split()) >= self.min_words:
                self.output.write(cleaned + "\n")
                self.written += 1
            self.parts = []
            if self.limit and self.written >= self.limit:
                raise LimitReached()

    def handle_data(self, data):
        if self.line_depth and not self.stage_depth:
            self.parts.append(data)

    def unknown_decl(self, data):
        # The fragment parser may report <![CDATA[...]]> via this callback.
        if data.startswith("CDATA[") and self.line_depth and not self.stage_depth:
            self.parts.append(data[6:])

    def handle_entityref(self, name):
        # HTMLParser(convert_charrefs=True) resolves ordinary entities.
        if self.line_depth and not self.stage_depth:
            self.parts.append("&" + name + ";")

    def handle_charref(self, name):
        if self.line_depth and not self.stage_depth:
            self.parts.append("&#" + name + ";")


def extract(source, output, min_words=1, limit=0):
    parser = ShakespeareLines(output, min_words, limit)
    try:
        # Chunked input: no complete XML document or complete text corpus
        # ever needs to be held in RAM.
        with source.open("r", encoding="utf-8-sig") as src:
            while True:
                block = src.read(65536)
                if not block:
                    break
                parser.feed(block)
        parser.close()
    except LimitReached:
        pass
    if not parser.seen:
        raise ValueError("no <LINE> or <l> elements found in the source")
    return parser.seen, parser.written


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("xml", type=Path, help="Shakespeare XML file")
    ap.add_argument("output", type=Path, help="UTF-8 output passages.txt")
    ap.add_argument("--limit", type=int, default=0,
                    help="maximum exported lines, default all")
    ap.add_argument("--min-words", type=int, default=1,
                    help="minimum number of words in a line, default 1")
    ap.add_argument("--force", action="store_true",
                    help="replace existing output after successful extraction")
    args = ap.parse_args()

    if args.limit < 0 or args.min_words < 1:
        ap.error("--limit must be >= 0 and --min-words must be >= 1")
    if not args.xml.is_file():
        ap.error(f"XML input not found: {args.xml}")
    if args.xml.resolve() == args.output.resolve():
        ap.error("output must not overwrite the XML input")
    if args.output.exists() and not args.force:
        ap.error(f"output exists: {args.output} (choose another path or --force)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=args.output.parent,
            prefix=f".{args.output.name}.", suffix=".tmp",
            delete=False
        ) as out:
            temporary = Path(out.name)
            seen, written = extract(args.xml, out, args.min_words, args.limit)
        # Only commit a successful extraction. --force is safe if a parse
        # error occurs: existing output remains untouched.
        if args.output.exists() and not args.force:
            raise FileExistsError(f"output appeared during export: {args.output}")
        temporary.replace(args.output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    print(f"Read {seen:,} XML verse lines; wrote {written:,} passages to {args.output}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, UnicodeError, ValueError) as error:
        print(f"extract_shakespeare: {error}", file=sys.stderr)
        sys.exit(1)
