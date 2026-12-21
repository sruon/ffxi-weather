#!/usr/bin/env python3
"""
Empirical roll provenance inspector and snapshot resync utility.

In git, `data/rolls/<pool_id>.tsv` uses neutral corpus codes (`s1..s8`, plus `_run` for
inferred same-weather repeats inside a contiguous observed span) so multi-source overlap
is 100% preserved without publishing internal contributor/machine identifiers.

If a gitignored `provenance.local.json` file is present in the repository root, this
script automatically decodes `s1..s8` back to internal corpus names for local inspection,
and can re-import fresh snapshots from an upstream research workspace (`--sync-from`).

Usage:
    python -I scripts/provenance.py --summary
    python -I scripts/provenance.py --inspect base_01 --limit 15
    python -I scripts/provenance.py --sync-from /path/to/team2
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_KEY_PATH = REPO_ROOT / "provenance.local.json"

BOAT_ALIGNMENT_TAGS = frozenset({
    "chain-interp",
    "chain-reach-unique",
    "chain-repeat",
    "chain-unique",
    "pair-linked-unique",
    "singleton-mod30",
    "singleton-unique",
})


def load_local_key() -> dict | None:
    if LOCAL_KEY_PATH.exists():
        return json.loads(LOCAL_KEY_PATH.read_text(encoding="utf-8"))
    return None


def decode_source_tag(enc_tag: str, code_to_internal: dict[str, str] | None) -> str:
    if not code_to_internal or enc_tag in BOAT_ALIGNMENT_TAGS:
        return enc_tag
    parts = []
    for tok in enc_tag.split("+"):
        is_run = tok.endswith("_run")
        base = tok[:-4] if is_run else tok
        mapped = code_to_internal.get(base, base)
        parts.append(f"{mapped}_run" if is_run else mapped)
    return "+".join(sorted(parts))


def encode_source_tag(raw_tag: str, internal_to_code: dict[str, str]) -> str:
    if raw_tag in BOAT_ALIGNMENT_TAGS:
        return raw_tag
    enc_parts = []
    for tok in raw_tag.split("+"):
        is_run = tok.endswith("_run")
        base = tok[:-4] if is_run else tok
        if base not in internal_to_code:
            raise ValueError(f"Unmapped provenance token {tok!r} in {raw_tag!r}")
        code = internal_to_code[base]
        enc_parts.append((int(code[1:]), f"{code}_run" if is_run else code))
    enc_parts.sort(key=lambda x: (x[0], x[1]))
    return "+".join(p for _, p in enc_parts)


def cmd_summary() -> None:
    key = load_local_key()
    c2i = key["code_to_internal"] if key else None
    mode = "DECODED via local provenance.local.json" if c2i else "PUBLIC neutral codes (s1..s8)"

    rolls_dir = REPO_ROOT / "data/rolls"
    by_corpus: Counter[str] = Counter()
    by_corroboration: Counter[int] = Counter()
    direct_rows = 0
    inferred_repeat_rows = 0
    total_rows = 0

    for tsv in sorted(rolls_dir.glob("*.tsv")):
        for ln in tsv.read_text(encoding="utf-8").splitlines():
            if not ln or ln.startswith("#"):
                continue
            _, _, _, _, src = ln.split("\t")
            total_rows += 1
            toks = src.split("+")
            by_corroboration[len(toks)] += 1
            if all(t.endswith("_run") for t in toks) or src == "chain-repeat":
                inferred_repeat_rows += 1
            else:
                direct_rows += 1
            for tok in toks:
                is_run = tok.endswith("_run")
                base = tok[:-4] if is_run else tok
                label = c2i.get(base, base) if (c2i and base not in BOAT_ALIGNMENT_TAGS) else base
                by_corpus[label] += 1

    print(f"=== Empirical Roll Corpus Summary ({mode}) ===")
    print(f"Files               : {len(list(rolls_dir.glob('*.tsv')))}")
    print(f"Total aligned rolls : {total_rows:,}")
    print(f"  Direct changes    : {direct_rows:,} ({100 * direct_rows / total_rows:.2f}%)")
    print(f"  Inferred repeats  : {inferred_repeat_rows:,} ({100 * inferred_repeat_rows / total_rows:.2f}%)")
    print("\nRows mentioning each source corpus:")
    for name, cnt in by_corpus.most_common():
        print(f"  {name:20s}: {cnt:8,d}")
    print("\nMulti-source corroboration depth (# of independent sources per row):")
    for k in sorted(by_corroboration):
        print(f"  {k} source{'s' if k != 1 else ' '}: {by_corroboration[k]:8,d}")


def cmd_inspect(pool_id: str, limit: int) -> None:
    tsv = REPO_ROOT / f"data/rolls/{pool_id}.tsv"
    if not tsv.exists():
        raise SystemExit(f"Roll file not found: {tsv}")
    key = load_local_key()
    c2i = key["code_to_internal"] if key else None
    print(f"# Inspecting {tsv.name} ({'decoded' if c2i else 'public codes'}):")
    print("t\tq\tweather_id\troll\tsource")
    shown = 0
    for ln in tsv.read_text(encoding="utf-8").splitlines():
        if not ln or ln.startswith("#"):
            continue
        t_s, q_s, w_s, r_s, src = ln.split("\t")
        print(f"{t_s}\t{q_s}\t{w_s}\t{r_s}\t{decode_source_tag(src, c2i)}")
        shown += 1
        if shown >= limit:
            break


def cmd_sync_from(upstream_root: Path) -> None:
    key = load_local_key()
    if not key:
        raise SystemExit(
            f"Missing {LOCAL_KEY_PATH}. Refusing to sync without local provenance encoding map."
        )
    i2c = key["internal_to_code"]
    c2i = key["code_to_internal"]
    c2leg = key["canonical_to_legacy_pool"]

    up_yaml = upstream_root / "carbon/round5/weather_pools.yaml"
    up_conv = upstream_root / "carbon/round5/convergence_status.json"
    if not up_yaml.exists():
        raise SystemExit(f"Upstream weather_pools.yaml not found at {up_yaml}")

    (REPO_ROOT / "models/weather_pools.yaml").write_bytes(
        up_yaml.read_bytes().replace(b"\r\n", b"\n")
    )
    if up_conv.exists():
        conv_doc = json.loads(up_conv.read_text(encoding="utf-8"))
        conv_doc["rolls_source"] = "data/rolls"
        (REPO_ROOT / "models/convergence_status.json").write_bytes(
            (json.dumps(conv_doc, indent=2) + "\n").encode("utf-8")
        )

    tot_rows = 0
    tot_files = 0
    up_rolls_rel = key.get("upstream_rolls_subdir", "data/rolls")
    up_boats_rel = key.get("upstream_boats_subdir", "carbon/round5/boat_rolls")
    for pid, lp in c2leg.items():
        src_f = upstream_root / f"{up_rolls_rel}/{lp}.txt"
        if not src_f.exists():
            src_f = upstream_root / f"{up_boats_rel}/{lp}.txt"
        if not src_f.exists():
            continue
        lines = ["# t\tq\tweather_id\troll\tsource"]
        for ln in src_f.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if not parts:
                continue
            q_norm = int(parts[1]) % 100000
            enc = encode_source_tag(parts[4], i2c)
            assert decode_source_tag(enc, c2i) == parts[4], f"Roundtrip failed on {parts[4]!r}"
            lines.append(f"{parts[0]}\t{q_norm}\t{parts[2]}\t{parts[3]}\t{enc}")
            tot_rows += 1
        (REPO_ROOT / f"data/rolls/{pid}.tsv").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
        tot_files += 1

    print(f"Synced models + {tot_files} roll files ({tot_rows:,} rows) from {upstream_root}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect empirical roll provenance or sync a snapshot.")
    ap.add_argument("--summary", action="store_true", help="Summarize roll counts and corpus overlap")
    ap.add_argument("--inspect", default=None, metavar="POOL_ID", help="Print rows from data/rolls/<POOL_ID>.tsv")
    ap.add_argument("--limit", type=int, default=20, help="Max rows to display with --inspect")
    ap.add_argument("--sync-from", default=None, metavar="TEAM2_DIR", help="Sync models & rolls from upstream workspace")
    args = ap.parse_args()

    if args.sync_from:
        cmd_sync_from(Path(args.sync_from))
    elif args.inspect:
        cmd_inspect(args.inspect, args.limit)
    else:
        cmd_summary()


if __name__ == "__main__":
    main()
