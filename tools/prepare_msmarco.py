#!/usr/bin/env python3
"""Prepare nested, development-relevance-enriched BEIR MS MARCO subsets.

Standard library only. Keep official test queries reserved. Query partitions
are disjoint by ID and normalized text; passage IDs are never deduplicated
by text (distinct benchmark documents may have identical content).
"""
import argparse
import collections
import csv
import hashlib
import heapq
import json
import pathlib
import tempfile
import sys

from hare_run import digest, positive


def clean(text):
    if not isinstance(text, str):
        raise ValueError("expected text string")
    return " ".join(text.split())


def text_id(row):
    value = row["_id"]
    if not isinstance(value, str) or not value or any(c.isspace() for c in value):
        raise ValueError("invalid BEIR identifier")
    return value


def rank(seed, domain, identifier):
    return int.from_bytes(hashlib.blake2b(
        f"{seed}:{domain}:{identifier}".encode("utf-8"), digest_size=16).digest(), "big")


def read_qrels(path):
    groups = collections.defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        if reader.fieldnames != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"unexpected qrels header: {path}")
        for row in reader:
            q, p, score = row["query-id"], row["corpus-id"], int(row["score"])
            if not q or not p or score < 0 or p in groups[q]:
                raise ValueError(f"invalid or duplicate qrel: {q}/{p} in {path}")
            groups[q][p] = score
    if not groups:
        raise ValueError(f"empty qrels: {path}")
    return groups


def read_queries(path, wanted):
    queries = {}
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for raw in stream:
            h.update(raw)
            row = json.loads(raw)
            q = text_id(row)
            if q not in wanted:
                continue
            if q in queries:
                raise ValueError(f"duplicate query ID: {q}")
            text = clean(row["text"])
            if not text:
                raise ValueError(f"empty judged query: {q}")
            queries[q] = text
    missing = wanted - queries.keys()
    if missing:
        raise ValueError(f"{len(missing)} judged queries absent from queries.jsonl")
    return queries, h.hexdigest()


def query_partitions(dev, test, queries, seed, ntune, naccept):
    # Reserve test IDs and identical normalized test texts. Select only
    # development queries with at least one positively judged passage.
    seen = {queries[q].casefold() for q in test}
    eligible = []
    for q in sorted(dev, key=lambda q: (rank(seed, "query", q), q)):
        text = queries[q].casefold()
        if q in test or text in seen or not any(v > 0 for v in dev[q].values()):
            continue
        seen.add(text)
        eligible.append(q)
    if len(eligible) < ntune+naccept:
        raise ValueError(f"only {len(eligible)} eligible development queries")
    return eligible[:ntune], eligible[ntune:ntune+naccept], eligible


def passage_text(row):
    return clean(clean(row.get("title", ""))+" "+clean(row["text"]))


def file_state(path):
    st = path.stat()
    return st.st_ino, st.st_size, st.st_mtime_ns


def sample_corpus(path, mandatory, n, seed):
    """Single sequential scan. Keep offsets, not passage texts, in a bounded heap.

    Mandatory passages form a fixed prefix, followed by distractors in
    stable seeded hash order. A larger run with unchanged inputs and seed
    therefore contains the smaller run as an exact prefix.
    """
    budget = n-len(mandatory)
    if budget < 0:
        raise ValueError(f"corpus size must cover {len(mandatory)} mandatory passages")
    h = hashlib.sha256()
    fixed = {}
    heap = []
    offset = 0
    count = blank = 0
    with path.open("rb") as stream:
        for raw in stream:
            here = offset
            offset += len(raw)
            h.update(raw)
            row = json.loads(raw)
            p = text_id(row)
            count += 1
            if not passage_text(row):
                blank += 1
                if p in mandatory:
                    raise ValueError(f"empty relevant passage: {p}")
                continue
            if p in mandatory:
                if p in fixed:
                    raise ValueError(f"duplicate mandatory passage ID: {p}")
                fixed[p] = here
            elif budget:
                # Negative keys turn heapq into a bounded max-heap.
                item = (-rank(seed, "passage", p), -here, p)
                if len(heap) < budget:
                    heapq.heappush(heap, item)
                elif item > heap[0]:
                    heapq.heapreplace(heap, item)
            if count % 1000000 == 0:
                print(f"Scanned {count:,} passages", flush=True)
    missing = mandatory - fixed.keys()
    if missing:
        raise ValueError(f"{len(missing)} relevant passages absent from corpus")
    if len(heap) != budget:
        raise ValueError("not enough eligible distractor passages")
    selected = [(p, fixed[p]) for p in sorted(fixed, key=lambda p: (rank(seed, "mandatory", p), p))]
    selected.extend((p, -neg_offset) for _, neg_offset, p in sorted(heap, reverse=True))
    if len({p for p, _ in selected}) != n:
        raise ValueError("duplicate selected passage ID")
    return selected, h.hexdigest(), count, blank


def write_tsv(path, fields, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def prepare(source, out, n, ntune, naccept, seed):
    paths = {name: source/relative for name, relative in (
        ("corpus", "corpus.jsonl"), ("queries", "queries.jsonl"),
        ("dev_qrels", "qrels/dev.tsv"), ("test_qrels", "qrels/test.tsv"))}
    before = {name: file_state(p) for name, p in paths.items()}
    dev = read_qrels(paths["dev_qrels"])
    test = read_qrels(paths["test_qrels"])
    queries, qhash = read_queries(paths["queries"], set(dev) | set(test))
    tune, accept, eligible = query_partitions(dev, test, queries, seed, ntune, naccept)
    # Enrich from all eligible dev queries, including unused dev queries.
    # No test relevance scores are used to choose passages.
    mandatory = {p for q in eligible for p, score in dev[q].items() if score > 0}
    print(f"Dev queries={len(dev):,}; reserved test queries={len(test):,}; "
          f"eligible dev={len(eligible):,}; mandatory passages={len(mandatory):,}", flush=True)
    out.mkdir(parents=True, exist_ok=False)
    manifest = {"schema_version": 1, "status": "preparing", "dataset": "BEIR/msmarco",
                "sampling": "development-positive-enriched; seeded hash distractors",
                "seed": seed, "N": n, "tuning_queries": ntune, "acceptance_queries": naccept,
                "dev_query_count": len(dev), "eligible_dev_query_count": len(eligible),
                "reserved_test_query_count": len(test), "mandatory_passages": len(mandatory),
                "text_transform": "title and text joined; Unicode whitespace collapsed; no blank lines",
                "query_duplicate_rule": "normalized text casefold; test takes precedence",
                "official_full_corpus_score": False, "test_relevance_used_for_sampling": False,
                "embedding_status": "not_generated"}
    mp = out/"manifest.json"

    def record():
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
        tmp.replace(mp)

    record()
    try:
        selected, chash, total, blank = sample_corpus(paths["corpus"], mandatory, n, seed)
        selected_ids = {p for p, _ in selected}
        with paths["corpus"].open("rb") as src, (out/"base.txt").open("x", encoding="utf-8", newline="\n") as dest:
            for p, offset in selected:
                src.seek(offset)
                row = json.loads(src.readline())
                text = passage_text(row)
                if text_id(row) != p or not text:
                    raise ValueError("corpus changed during preparation")
                dest.write(text+"\n")
        write_tsv(out/"base.ids.tsv", ("row_index", "corpus-id"),
                  ((i, p) for i, (p, _) in enumerate(selected)))
        # Tuning prefix, then independent development acceptance partition.
        combined = [(q, "tuning") for q in tune]+[(q, "acceptance") for q in accept]
        with (out/"queries.txt").open("x", encoding="utf-8", newline="\n") as stream:
            for q, _ in combined:
                stream.write(queries[q]+"\n")
        write_tsv(out/"queries.ids.tsv", ("row_index", "query-id", "partition"),
                  ((i, q, split) for i, (q, split) in enumerate(combined)))
        write_tsv(out/"reserved-test.ids.tsv", ("query-id",), ((q,) for q in sorted(test)))
        coverage = {}
        for name, ids in (("tuning", tune), ("acceptance", accept)):
            judgments = [(q, p, score) for q in ids for p, score in sorted(dev[q].items())]
            filtered = [(q, p, score) for q, p, score in judgments if p in selected_ids]
            positive_total = sum(s > 0 for _, _, s in judgments)
            positive_retained = sum(s > 0 for _, _, s in filtered)
            if positive_total != positive_retained:
                raise ValueError("positive judgment missing from subset")
            write_tsv(out/f"{name}.qrels.tsv", ("query-id", "corpus-id", "score"), filtered)
            coverage[name] = {"all_judgments": len(judgments), "retained_judgments": len(filtered),
                              "positive_total": positive_total, "positive_retained": positive_retained}
        hashes = {"corpus": chash, "queries": qhash,
                  "dev_qrels": digest(paths["dev_qrels"]), "test_qrels": digest(paths["test_qrels"])}
        if any(file_state(p) != before[name] for name, p in paths.items()):
            raise ValueError("source changed during preparation")
        manifest.update(status="complete", source_passages=total, blank_passages_skipped=blank,
                        distractor_passages=n-len(mandatory), relevance_coverage=coverage,
                        inputs_sha256={name: {"path": str(p.resolve()), "sha256": hashes[name]}
                                       for name, p in paths.items()},
                        outputs_sha256={p.name: digest(p) for p in sorted(out.iterdir()) if p != mp})
        record()
        print(f"Prepared {n:,} passages; {ntune:,} tuning + {naccept:,} acceptance queries")
        print(f"Manifest: {mp}")
        return manifest
    except (Exception, KeyboardInterrupt) as exc:
        manifest.update(status="failed", error=str(exc))
        record()
        raise


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        root = pathlib.Path(tmp)
        src = root/"source"
        (src/"qrels").mkdir(parents=True)
        for file, records in (
            ("corpus.jsonl", [{"_id": str(i), "title": "", "text": f"passage {i}\ncontinued"} for i in range(12)]),
            ("queries.jsonl", [{"_id": q, "text": t} for q,t in (
                ("a","first"),("b","second"),("c","third"),("d","reserved"),
                ("e"," RESERVED "),("f","zero only"))])):
            (src/file).write_text("".join(json.dumps(r)+"\n" for r in records), encoding="utf-8")
        fields = ("query-id", "corpus-id", "score")
        write_tsv(src/"qrels/dev.tsv", fields, [
            ("a","0",1),("b","1",2),("c","2",1),("d","3",1),("e","4",1),("f","5",0),("a","1",0)])
        write_tsv(src/"qrels/test.tsv", fields, [("d","3",2),("d","9",0)])
        a = prepare(src, root/"small", 6, 1, 1, 7)
        b = prepare(src, root/"large", 10, 1, 1, 7)
        if a["mandatory_passages"] != 3 or b["eligible_dev_query_count"] != 3:
            raise RuntimeError("query partition or mandatory set self-test failed")
        small = root/"small"
        large = root/"large"
        for name in ("base.txt", "base.ids.tsv"):
            if not (large/name).read_bytes().startswith((small/name).read_bytes()):
                raise RuntimeError("nested corpus self-test failed")
        if (small/"queries.ids.tsv").read_bytes() != (large/"queries.ids.tsv").read_bytes():
            raise RuntimeError("query partition stability self-test failed")
        if "reserved" in (small/"queries.txt").read_text().casefold():
            raise RuntimeError("test exclusion self-test failed")
        for m in (a, b):
            for coverage in m["relevance_coverage"].values():
                if coverage["positive_total"] != coverage["positive_retained"]:
                    raise RuntimeError("coverage self-test failed")
    print("MS MARCO preparation self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--n", type=positive, default=100000)
    parser.add_argument("--tuning", type=positive, default=1000)
    parser.add_argument("--acceptance", type=positive, default=1000)
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return 0
    if not args.source or not args.out:
        parser.error("--source and --out are required")
    prepare(args.source, args.out, args.n, args.tuning, args.acceptance, args.seed)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        print(f"prepare_msmarco: {exc}", file=sys.stderr)
        sys.exit(1)
