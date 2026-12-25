#!/usr/bin/env python3
"""Sequential, reproducibly shuffled HARE-Tune experiment driver.

Python standard library only; the probe and selector remain standalone C++.
Run from the build directory (or specify executable paths).
"""
import argparse
import csv
import hashlib
import itertools
import json
import pathlib
import platform
import random
import shlex
import subprocess
import sys


def positive(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def fraction(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("must be in [0,1]")
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plan(bits, layouts, repeats, seed):
    jobs = list(itertools.product(range(1, repeats + 1), sorted(set(bits)),
                                  sorted(set(layouts))))
    random.Random(seed).shuffle(jobs)
    return jobs


def probe_args(layout):
    if layout == "u4":
        return ["--coarse-unroll", "4"], ".lut8.u4.split.native.two_stage.csv"
    if layout == "t4":
        return ["--coarse-block", "4", "--coarse-transpose"], ".lut8.b4.split.transpose.native.two_stage.csv"
    raise ValueError("unsupported layout")


def check_csv(path, args, bits):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise RuntimeError(f"empty measurement file: {path}")
    seen = set()
    for row in rows:
        if (row["mode"] != f"RaBitQHd{bits}" or
                int(row["N"]) != args.n or int(row["Q"]) != args.queries or
                int(row["k"]) != args.k or row["metric"] != "L2" or
                row["normalized"] != "true" or
                row["base_file"] != str(args.base) or
                row["query_file"] != str(args.query)):
            raise RuntimeError(f"unexpected measurement identity: {path}")
        c = int(row["candidates"])
        if c in seen or not args.k <= c <= args.n:
            raise RuntimeError(f"invalid candidate sweep: {path}")
        seen.add(c)
    if args.pool not in seen or args.n not in seen:
        raise RuntimeError(f"incomplete candidate sweep: {path}")
    return sorted(seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=pathlib.Path, required=True)
    parser.add_argument("--query", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True,
                        help="new directory; never append to a previous study")
    parser.add_argument("--probe", type=pathlib.Path, default=pathlib.Path("./rabitq_extended_probe"))
    parser.add_argument("--selector", type=pathlib.Path, default=pathlib.Path("./hare_tune"))
    parser.add_argument("--n", type=positive, default=100000)
    parser.add_argument("--queries", type=positive, default=50)
    parser.add_argument("--k", type=positive, default=10)
    parser.add_argument("--pool", type=positive, default=200)
    parser.add_argument("--bits", type=int, choices=range(2, 7), nargs="+", default=[5, 6])
    parser.add_argument("--layouts", choices=["u4", "t4"], nargs="+", default=["u4", "t4"])
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--min-recall", type=fraction, default=0.98)
    parser.add_argument("--recall-margin", type=fraction, default=0.0,
                        help="additional tuning recall fraction; acceptance threshold unchanged")
    parser.add_argument("--objective", choices=["mean", "p95", "payload", "recall", "utility"], default="mean")
    parser.add_argument("--max-mean-ms", type=float)
    parser.add_argument("--max-p95-ms", type=float)
    parser.add_argument("--max-payload-mib", type=float)
    utility_options = ("recall-bonus", "recall-saturation", "preferred-mean-ms",
                       "preferred-payload-mib", "preferred-p95-ms",
                       "latency-overage-weight", "latency-overage-exponent",
                       "payload-overage-weight", "payload-overage-exponent",
                       "p95-overage-weight", "p95-overage-exponent")
    for option in utility_options:
        parser.add_argument("--"+option, type=float)
    parser.add_argument("--policy", type=pathlib.Path, help="versioned KV profile for utility objective")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.min_recall + args.recall_margin > 1:
        parser.error("min recall plus recall margin must not exceed 1")
    if not args.k <= args.pool <= args.n:
        parser.error("require k <= pool <= n")
    for value in (args.max_mean_ms, args.max_p95_ms, args.max_payload_mib):
        if value is not None and not 0 <= value < float("inf"):
            parser.error("budgets must be finite and nonnegative")
    utility_args = []
    for option in utility_options:
        value = getattr(args, option.replace("-", "_"))
        if value is None:
            continue
        if not 0 <= value < float("inf"):
            parser.error("utility parameters must be finite and nonnegative")
        if option.endswith("-exponent") and value < 1:
            parser.error("overage exponents must be >= 1")
        if option == "recall-saturation" and value == 0:
            parser.error("recall saturation must be positive")
        utility_args.extend(["--"+option, str(value)])
    if args.objective == "utility":
        if not args.policy and not any((args.preferred_mean_ms, args.preferred_payload_mib, args.preferred_p95_ms)):
            parser.error("utility requires at least one positive preferred budget")
    elif utility_args or args.policy:
        parser.error("utility parameters require --objective utility")
    jobs = plan(args.bits, args.layouts, args.repeats, args.seed)
    commands = []
    for rep, bits, layout in jobs:
        prefix = args.out / f"r{rep:03d}-hare{bits}-{layout}.csv"
        flags, suffix = probe_args(layout)
        command = [str(args.probe.resolve()), str(args.n), str(args.queries),
                   str(args.k), str(args.pool), str(args.base), str(args.query),
                   "--hare-only", "--hare-bits", str(bits), "--native-split",
                   "--coarse-lut", "8", *flags, "--csv", str(prefix)]
        commands.append((rep, bits, layout, prefix, pathlib.Path(str(prefix) + suffix), command))
    selector = [str(args.selector.resolve()), "--min-recall", str(args.min_recall),
                "--recall-margin", str(args.recall_margin),
                "--objective", args.objective, "--config", str(args.out / "selected.conf"),
                "--json", str(args.out / "report.json")]
    for flag, value in (("--max-mean-ms", args.max_mean_ms),
                        ("--max-p95-ms", args.max_p95_ms),
                        ("--max-payload-mib", args.max_payload_mib)):
        if value is not None:
            selector.extend([flag, str(value)])
    if args.policy:
        selector.extend(["--policy", str(args.policy.resolve())])
    selector.extend(utility_args)
    selector.extend(str(item[4]) for item in commands)
    if args.dry_run:
        for item in commands:
            print(shlex.join(item[5]))
        print(shlex.join(selector))
        return 0
    for path in (args.base, args.query, args.probe, args.selector):
        if not path.is_file():
            parser.error(f"missing input: {path}")
    if args.policy and not args.policy.is_file():
        parser.error(f"missing policy: {args.policy}")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.policy:
        # Freeze the supplied bytes before benchmarking; the selector reads this copy.
        frozen = args.out / "policy.conf"
        frozen.write_bytes(args.policy.read_bytes())
        selector[selector.index("--policy")+1] = str(frozen.resolve())
    manifest = {
        "schema_version": 1, "status": "running", "shuffle_seed": args.seed,
        "platform": platform.platform(), "machine": platform.machine(),
        "inputs_sha256": {name: {"path": str(path.resolve()), "sha256": digest(path)}
                          for name, path in (("base", args.base), ("query", args.query),
                                             ("probe", args.probe), ("selector", args.selector))},
        "jobs": [{"command": item[5], "csv": str(item[4]), "status": "pending"}
                 for item in commands],
        "selector": selector, "held_out_validated": False,
    }
    if args.policy:
        manifest["policy_source"] = str(args.policy.resolve())
        manifest["inputs_sha256"]["policy"] = {"path": str(frozen.resolve()), "sha256": digest(frozen)}
    manifest_path = args.out / "manifest.json"

    def record():
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(manifest_path)

    record()
    sweep = None
    try:
        for i, (_, bits, _, prefix, csv_path, command) in enumerate(commands):
            print(f"[{i+1}/{len(commands)}] {shlex.join(command)}", flush=True)
            with pathlib.Path(str(prefix) + ".log").open("x") as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
            current = check_csv(csv_path, args, bits)
            if sweep is not None and current != sweep:
                raise RuntimeError("candidate sweep differs across jobs")
            sweep = current
            manifest["jobs"][i]["status"] = "complete"
            record()
        if args.policy and digest(frozen) != manifest["inputs_sha256"]["policy"]["sha256"]:
            raise RuntimeError("frozen policy changed during benchmark")
        with (args.out / "selection.log").open("x") as log:
            result = subprocess.run(selector, stdout=log, stderr=subprocess.STDOUT)
        print((args.out / "selection.log").read_text(), end="")
        if result.returncode not in (0, 2):
            raise RuntimeError(f"selector failed: {result.returncode}")
        manifest["status"] = "selected" if result.returncode == 0 else "infeasible"
        manifest["selector_exit_code"] = result.returncode
        record()
        return result.returncode
    except (Exception, KeyboardInterrupt) as exc:
        manifest["status"] = "failed"
        manifest["error"] = str(exc)
        record()
        raise


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"hare_run: {exc}", file=sys.stderr)
        sys.exit(1)
