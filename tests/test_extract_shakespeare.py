#!/usr/bin/env python3
"""Model-free regression test for concatenated Shakespeare XML fragment export."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


TOOL = Path(__file__).resolve().parents[1] / "utils" / "extract_shakespeare.py"


class ExtractShakespeareTests(unittest.TestCase):
    def run_tool(self, *args):
        return subprocess.run(
            [sys.executable, str(TOOL), *map(str, args)],
            capture_output=True, text=True, check=False)

    def test_adjacent_play_roots_and_inline_stage_direction(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "shakespeare.xml"
            output = root / "passages.txt"
            source.write_text(
                '<?xml version="1.0"?>\n'
                '<PLAY><TITLE>First</TITLE><SPEECH>'
                '<SPEAKER>Hamlet</SPEAKER>'
                '<LINE>To <EM>be</EM>, or <STAGEDIR>exit</STAGEDIR>'
                'not to be.</LINE>'
                '<LINE>Aye!</LINE>'
                '</SPEECH></PLAY>\n'
                '<?xml version="1.0"?>\n'
                '<PLAY><SPEECH><SPEAKER>Another</SPEAKER>'
                '<LINE>What light &amp; warmth remain?</LINE>'
                '<LINE>Another <EM>beautiful</EM> day.</LINE>'
                '</SPEECH></PLAY>\n', encoding="utf-8")
            result = self.run_tool(
                source, output, "--min-words", "3")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_text(encoding="utf-8").splitlines(), [
                "To be, or not to be.",
                "What light & warmth remain?",
                "Another beautiful day."])
            self.assertIn("Read 4 XML verse lines", result.stdout)

    def test_limit_and_no_overwrite_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "shakespeare.xml"
            output = root / "passages.txt"
            source.write_text(
                "<PLAY><LINE>First verse line.</LINE></PLAY>"
                "<PLAY><LINE>Second verse line.</LINE></PLAY>",
                encoding="utf-8")
            result = self.run_tool(source, output, "--limit", "1")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                output.read_text(encoding="utf-8"), "First verse line.\n")
            result = self.run_tool(source, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                output.read_text(encoding="utf-8"), "First verse line.\n")
            source.write_text("<PLAY><TITLE>No lines here</TITLE></PLAY>",
                              encoding="utf-8")
            result = self.run_tool(source, output, "--force")
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(
                output.read_text(encoding="utf-8"), "First verse line.\n")


if __name__ == "__main__":
    unittest.main()
