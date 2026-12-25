#!/usr/bin/env python3
"""Provenance-checked MS MARCO export through the native GGUF exporter.

Uses only the Python standard library. The prepared query order is retained:
tuning prefix followed by acceptance. No automatic changes to partitions.
"""
import argparse
import csv
import hashlib
import json
import pathlib
import shutil
import struct
import subprocess
import sys

from hare_run import digest, positive

ARTIFACTS = ("base.txt", "queries.txt", "base.ids.tsv", "queries.ids.tsv",
             "tuning.qrels.tsv", "acceptance.qrels.tsv", "reserved-test.ids.tsv")


def validate_fvecs(path, count, dim):
    width = 4+4*dim
    if path.stat().st_size != count*width:
        raise ValueError(f"unexpected fvecs size: {path}")
    with path.open("rb") as stream:
        for i in range(count):
            if struct.unpack("<i", stream.read(4))[0] != dim:
                raise ValueError(f"unexpected dimension at row {i}: {path}")
            stream.seek(4*dim, 1)


def validate_ids(path, id_key, count, ntune=None):
    seen = set()
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        expected = ["row_index", id_key] + (["partition"] if ntune is not None else [])
        if reader.fieldnames != expected:
            raise ValueError(f"unexpected ID mapping header: {path}")
        for i, row in enumerate(reader):
            identifier = row[id_key]
            if int(row["row_index"]) != i or not identifier or identifier in seen:
                raise ValueError(f"invalid ID mapping at row {i}: {path}")
            if ntune is not None and row["partition"] != ("tuning" if i < ntune else "acceptance"):
                raise ValueError(f"unexpected query partition at row {i}: {path}")
            seen.add(identifier)
    if len(seen) != count:
        raise ValueError(f"unexpected ID mapping count: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=pathlib.Path, required=True)
    parser.add_argument("--model", type=pathlib.Path, required=True)
    parser.add_argument("--exporter", type=pathlib.Path, default=pathlib.Path("./schmate_fvecs"))
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--dimension", type=positive, default=1024)
    parser.add_argument("--base-prefix", default="")
    parser.add_argument("--query-prefix", default="Represent this sentence for searching relevant passages: ")
    args = parser.parse_args()
    src, model, exporter = (p.resolve() for p in (args.prepared, args.model, args.exporter))
    out = args.out.resolve()
    prep_path = src/"manifest.json"
    prep_bytes = prep_path.read_bytes()
    prep = json.loads(prep_bytes)
    if prep["schema_version"] != 1 or prep["status"] != "complete" or prep["dataset"] != "BEIR/msmarco":
        raise ValueError("expected a completed MS MARCO preparation")
    n, nt, na = (prep[key] for key in ("N", "tuning_queries", "acceptance_queries"))
    if any(type(v) is not int or v <= 0 for v in (n, nt, na)):
        raise ValueError("invalid prepared counts")
    for name in ARTIFACTS:
        if digest(src/name) != prep["outputs_sha256"][name]:
            raise ValueError(f"prepared artifact fingerprint mismatch: {name}")
    for name, count in (("base.txt", n), ("queries.txt", nt+na)):
        with (src/name).open("rb") as stream:
            actual = 0
            for line in stream:
                if not line.strip():
                    raise ValueError(f"blank text row: {name}")
                actual += 1
        if actual != count:
            raise ValueError(f"unexpected text row count: {name}")
    validate_ids(src/"base.ids.tsv", "corpus-id", n)
    validate_ids(src/"queries.ids.tsv", "query-id", nt+na, nt)
    inputs = {str(prep_path): hashlib.sha256(prep_bytes).hexdigest(),
              str(model): digest(model), str(exporter): digest(exporter)}
    for name in ARTIFACTS:
        inputs[str(src/name)] = prep["outputs_sha256"][name]
    out.mkdir(parents=True, exist_ok=False)
    command = [str(exporter), "--model", str(model), "--base", str(src/"base.txt"),
               "--queries", str(src/"queries.txt"), "--out-dir", str(out),
               "--base-limit", str(n), "--query-limit", str(nt+na), "--no-auto-prefix",
               "--base-prefix", args.base_prefix, "--query-prefix", args.query_prefix]
    manifest = {"schema_version": 1, "status": "running", "dataset": "BEIR/msmarco",
                "N": n, "D": args.dimension, "tuning_queries": nt, "acceptance_queries": na,
                "query_order": "tuning prefix followed by acceptance",
                "normalized_by_exporter": True,
                "base_prefix": args.base_prefix, "query_prefix": args.query_prefix,
                "command": command, "inputs_sha256": inputs,
                "official_full_corpus_score": False, "held_out_validated": False}
    mp = out/"embedding-manifest.json"

    def record():
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        tmp.replace(mp)

    record()
    try:
        (out/"preparation.json").write_bytes(prep_bytes)
        for name in ARTIFACTS[2:]:
            shutil.copyfile(src/name, out/name)
            if digest(out/name) != prep["outputs_sha256"][name]:
                raise ValueError(f"copied artifact fingerprint mismatch: {name}")
        print(f"Exporting {n:,} passages and {nt+na:,} queries using {model.name}", flush=True)
        with (out/"export.log").open("x", encoding="utf-8") as log:
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, encoding="utf-8", errors="replace") as proc:
                try:
                    for line in proc.stdout:
                        log.write(line)
                        log.flush()
                        print(line, end="", flush=True)
                except KeyboardInterrupt:
                    proc.terminate()
                    raise
                if proc.wait() != 0:
                    raise RuntimeError(f"native exporter failed: {proc.returncode}")
        validate_fvecs(out/"base.fvecs", n, args.dimension)
        validate_fvecs(out/"queries.fvecs", nt+na, args.dimension)
        if any(digest(pathlib.Path(p)) != h for p, h in inputs.items()):
            raise ValueError("input changed during export")
        manifest["outputs_sha256"] = {p.name: digest(p) for p in sorted(out.iterdir()) if p != mp}
        manifest["status"] = "complete"
        record()
        print(f"Embedding export complete: {n:,} base + {nt+na:,} query vectors, D={args.dimension}")
        print(f"Manifest: {mp}")
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc) or type(exc).__name__)
        record()
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("embed_msmarco: interrupted", file=sys.stderr)
        sys.exit(130)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"embed_msmarco: {exc}", file=sys.stderr)
        sys.exit(1)
