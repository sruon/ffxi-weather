"""
Exports solved uint8 B1 pool witnesses into the unified models/weather_pools.yaml file.
"""
from __future__ import annotations

import json
import os
import re
import sys
import textwrap
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "models/weather_pools.yaml"
GV5_PATH = ROOT / "meta/gates.json"
GV5 = json.loads((GV5_PATH if GV5_PATH.exists() else (ROOT / "meta/gates.json")).read_bytes()) | {
    "1022": {"8": [0, 1, 2, 8], "12": [2]}
}
PG = json.loads((ROOT / "meta/pool_groups.json").read_bytes()) | {
    "1011": [46, 47], "1016": [58, 59],
    "1048": [137, 138, 155, 156, 229],
    "r58": [96], "r60": [98, 164], "r61": [136], "1022": [84, 175], "1061": [293], "r33": [6],
    "r17": [15, 43, 44, 45, 131, 132, 183, 215, 216, 217, 218, 222, 223, 224, 225, 226, 253, 254, 255, 281, 282, 285, 287],
    "r26": [201],
    "r25": [38, 39, 40, 41, 42, 60, 78, 134, 135, 182, 185, 186, 187, 188, 279, 294, 295, 296, 297, 298],
    "r27": [202], "r28": [203], "r29": [207], "r30": [209], "r31": [72, 211],
    "r39": [37], "r34": [14], "r48": [77],
    "r73": [280, 288, 289, 290],
    "r72": [133, 189, 274, 275, 276, 277],
}
EXTRA_DUR = {
    "1022": {0: (90, 180), 1: (90, 210), 2: (90, 150), 3: (120, 180), 8: (90, 180), 12: (60, 120)},
    "1011": {0: (180, 300), 1: (180, 300), 2: (180, 300), 3: (90, 180), 6: (60, 420), 14: (60, 180)},
    "1016": {1: (60, 660), 2: (60, 660), 3: (90, 180), 10: (60, 300), 14: (60, 180)},
    "r17": {1: (60, 60)}, "r26": {11: (60, 60)}, "r25": {19: (60, 60)},
    "r27": {15: (60, 60)}, "r28": {13: (60, 60)}, "r29": {5: (60, 60)},
    "r30": {9: (60, 60)}, "r31": {7: (60, 60)}, "r39": {17: (60, 60)},
    "r34": {1: (60, 60)}, "r48": {16: (60, 60)}, "r73": {1: (60, 60)},
    "r72": {18: (60, 60)},
}
WITNESS_DIRS = ("complete", "dynamic", "constant")

W_NAMES = [
    "none", "sunshine", "clouds", "fog",
    "hot_spell", "heat_wave", "rain", "squall",
    "dust_storm", "sand_storm", "wind", "gales",
    "snow", "blizzards", "thunder", "thunderstorms",
    "auroras", "stellar_glare", "gloom", "darkness",
]

GENERATIONS = [
    ("base",    "Base Game (2002)",                 lambda r: 0 <= r <= 19),
    ("zilart",  "Rise of the Zilart (2003)",        lambda r: 20 <= r <= 31),
    ("cop",     "Chains of Promathia (2004)",       lambda r: 32 <= r <= 39),
    ("toau",    "Treasures of Aht Urhgan (2006)",   lambda r: 40 <= r <= 48),
    ("wotg",    "Wings of the Goddess (2007)",      lambda r: 49 <= r <= 62),
    ("adoulin", "Seekers of Adoulin (2013)",        lambda r: 63 <= r <= 73),
    ("rov",     "Rhapsodies of Vana'diel (2015)",   lambda r: 74 <= r <= 75),
]


def load_region_indices() -> dict[str, int]:
    rmap = {
        "1011": 40, "1016": 45, "1022": 52, "r33": 33, "r58": 58, "r60": 60, "r61": 61,
        "r17": 17, "r25": 25, "r26": 26, "r27": 27, "r28": 28, "r29": 29, "r30": 30, "r31": 31,
        "r34": 34, "r39": 39, "r48": 48, "r72": 72, "r73": 73,
    }
    pn_path = ROOT / "meta/pool_names.txt"
    if pn_path.exists():
        for ln in pn_path.read_text(encoding="utf-8").splitlines():
            p = ln.split(None, 4)
            if len(p) >= 3 and p[2].isdigit():
                rmap[p[0]] = int(p[2])
    return rmap


def load_zone_names() -> dict[int, str]:
    zmap: dict[int, str] = {}
    zj_path = ROOT / "meta/zones.json"
    if zj_path.exists():
        for zid_s, info in json.loads(zj_path.read_bytes()).items():
            if zid_s.isdigit() and isinstance(info, dict) and info.get("name"):
                zmap[int(zid_s)] = str(info["name"])
    pn_path = ROOT / "meta/pool_names.txt"
    if pn_path.exists():
        for ln in pn_path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^(\S+)\s+region\s+\d+\s+\S+\s+(.+)$", ln)
            if m:
                p, rest = m.group(1), m.group(2)
                if p not in PG:
                    continue
                names = [x.strip() for x in rest.split(",")]
                if len(names) == len(PG[p]):
                    for zid, nm in zip(PG[p], names):
                        zmap.setdefault(int(zid), nm)
    zmap.update({
        6: "Bearclaw Pinnacle",
        46: "Open sea route to Al Zahbi",
        47: "Open sea route to Mhaura",
        58: "Silver Sea route to Nashmau",
        59: "Silver Sea route to Al Zahbi",
        84: "Batallia Downs [S]",
        175: "The Eldieme Necropolis [S]",
        96: "Fort Karugo-Narugo [S]",
        98: "Sauromugue Champaign [S]",
        164: "Garlaige Citadel [S]",
        136: "Beaucedine Glacier [S]",
        293: "Reisenjima Sanctorium",
    })
    return zmap


ZONE_NAMES = load_zone_names()
REGION_INDICES = load_region_indices()


def find_witness_json(legacy_pool: str) -> Path:
    cands = [
        p
        for d in WITNESS_DIRS
        for p in (ROOT / f"witnesses/{d}").glob("*.json")
        if len(p.stem.split("_")) >= 3 and p.stem.split("_")[2] == legacy_pool and json.loads(p.read_bytes()).get("kind") == "B1"
    ]
    if not cands:
        raise FileNotFoundError(f"No B1 witness JSON found for pool {legacy_pool!r}")
    return sorted(cands, key=lambda p: (1 if "filtered_outliers" in p.name else 0, json.loads(p.read_bytes())["Md"] * json.loads(p.read_bytes())["Mh"]))[0]


def build_canonical_registry() -> dict[str, dict]:
    all_legacy = sorted({
        jf.stem.split("_")[2]
        for d in WITNESS_DIRS
        for jf in (ROOT / f"witnesses/{d}").glob("*.json")
        if len(jf.stem.split("_")) >= 3 and json.loads(jf.read_bytes()).get("kind") == "B1"
    })
    raw_meta = {}
    for lp in all_legacy:
        jf = find_witness_json(lp)
        sol = json.loads(jf.read_bytes())
        z = np.load(jf.with_suffix(".npz"))
        md, mh = int(z["Md"]), int(z["Mh"])
        jmeta = ROOT / f"meta/pools/{lp}.json"
        boot_r = int(sol.get("boot_roll", json.loads(jmeta.read_bytes())["start"] if jmeta.exists() else 0))
        end_r = int(sol["last_r"])
        r_idx = REGION_INDICES[lp]
        raw_meta[lp] = (r_idx, boot_r, end_r, md, mh, jf)

    registry: dict[str, dict] = {}
    for era, exp_label, pred in GENERATIONS:
        sub = sorted(
            [(boot_r, end_r, r_idx, lp, md, mh, jf) for lp, (r_idx, boot_r, end_r, md, mh, jf) in raw_meta.items() if pred(r_idx)],
            key=lambda x: (x[0], x[2]),
        )
        for seq_idx, (boot_r, end_r, r_idx, lp, md, mh, jf) in enumerate(sub, 1):
            canon_id = f"{era}_{seq_idx:02d}"
            registry[lp] = {
                "id": canon_id,
                "legacy_pool": lp,
                "era": era,
                "index": seq_idx,
                "expansion": exp_label,
                "region_index": r_idx,
                "Md": md,
                "Mh": mh,
                "start_roll": boot_r,
                "end_roll": end_r,
                "witness_json": jf,
            }
    return registry


def format_zone_comment(zids: list[int]) -> list[str]:
    names = [ZONE_NAMES.get(int(z), f"Zone {z}") for z in zids]
    out: list[str] = []
    cur = ""
    for nm in names:
        cand = f"{cur}, {nm}" if cur else nm
        if cur and len(cand) > 104:
            out.append(f"  # {cur},")
            cur = nm
        else:
            cur = cand
    if cur:
        out.append(f"  # {cur}")
    return out


def format_shape_comment(md: int, mh: int, k: int = 2) -> str:
    if md == 1 and mh == 1:
        desc = "constant single weather" if k == 1 else "constant equal weights"
    elif mh == 1:
        desc = f"every {360 // md} days, all-day"
    elif mh == 24:
        desc = f"every {360 // md} days x hourly"
    else:
        desc = f"every {360 // md} days x every {1440 // mh} min"
    return f"  # Shape: {md} x {mh} ({desc})"


def format_pool_block(legacy_pool: str, reg_entry: dict) -> list[str]:
    jf: Path = reg_entry["witness_json"]
    sol = json.loads(jf.read_bytes())
    z = np.load(jf.with_suffix(".npz"))
    A = z["A_int"].tolist()
    Md, Mh = int(z["Md"]), int(z["Mh"])
    ws = [int(x) for x in z["weathers"].tolist()]
    ws_set = set(ws)

    gd: dict[int, list[int]] = {int(k): [int(x) for x in v if int(x) in ws_set] for k, v in GV5.get(legacy_pool, {}).items() if int(k) in ws_set}
    for ug in sol.get("unrecorded_gates", []):
        w_u = int(ug["weather"])
        if w_u in ws_set:
            gd[w_u] = sorted(set(gd.get(w_u, ws)) - {int(ug["banned_after"])})

    jmeta = ROOT / f"meta/pools/{legacy_pool}.json"
    dur = (
        {int(k): (int(v[0]), int(v[1])) for k, v in json.loads(jmeta.read_bytes())["dur"].items()}
        | ({19: (780, 60)} if legacy_pool == "1048" else {})
    ) if jmeta.exists() else EXTRA_DUR[legacy_pool]
    boot_r = int(sol.get("boot_roll", json.loads(jmeta.read_bytes())["start"] if jmeta.exists() else 0))
    if "boot_weather" in sol:
        boot_w = int(sol["boot_weather"])
    else:
        v3_0 = sorted((int(s[3]), int(s[0]), int(s[2])) for l in (ROOT / f"rolls/current/{legacy_pool}.txt").read_text().splitlines() if (s := l.split()))[0]
        boot_w = int(v3_0[2])
    end_r = int(sol["last_r"])

    hd, hm = 360 // Md, 1440 // Mh
    zids = [int(x) for x in PG.get(legacy_pool, [])]
    canon_id = reg_entry["id"]

    lines = format_zone_comment(zids)
    lines.append(format_shape_comment(Md, Mh, len(ws)))
    z_str = ", ".join(str(z_id) for z_id in zids)
    lines.extend([
        f"  {canon_id}:",
        f"    zones: [{z_str}]",
        f"    rolls: [{boot_r}, {end_r}]",
        f"    initial_weather: {W_NAMES[boot_w]}",
        "    weathers:",
    ])

    pad_w = max(len(W_NAMES[w]) for w in ws) + 1
    gated_rows: list[tuple[int, list[int]]] = []
    for w in ws:
        lo, spn = dur[w]
        key_s = f"{W_NAMES[w]}:".ljust(pad_w)
        lines.append(f"      {key_s} [{lo:3d}, {spn:3d}]")
        if w in gd and sorted(gd[w]) != ws:
            gated_rows.append((w, sorted(gd[w])))

    if gated_rows:
        lines.append("    gates:")
        pad_g = max(len(W_NAMES[w]) for w, _ in gated_rows) + 1
        for w, allow_ids in gated_rows:
            gkey_s = f"{W_NAMES[w]}:".ljust(pad_g)
            allow_names = ", ".join(W_NAMES[pw] for pw in allow_ids)
            lines.append(f"      {gkey_s} [{allow_names}]")

    lines.append("    weights:")
    if Md == 1 and Mh == 1:
        for k_idx, w in enumerate(ws):
            key_s = f"{W_NAMES[w]}:".ljust(pad_w)
            lines.append(f"      {key_s} [{int(A[0][0][k_idx])}]")
    elif Mh == 1:
        per_month = Md // 12 if (Md % 12 == 0 and Md >= 12) else Md
        off_hdr = "  ".join(f"+{j * hd:2d}d" for j in range(per_month))
        for k_idx, w in enumerate(ws):
            lines.append(f"      {W_NAMES[w]}: [")
            lines.append(f"        # {off_hdr}")
            for m_idx in range(0, Md, per_month):
                vals = [int(A[m_idx + j][0][k_idx]) for j in range(per_month)]
                d_start = m_idx * hd
                d_end = (m_idx + per_month - 1) * hd
                is_last_row = (m_idx + per_month) >= Md
                row_body = ", ".join(f"{v:4d}" for v in vals)
                trail = " " if is_last_row else ","
                m_num = (m_idx // per_month) + 1
                lines.append(f"        {row_body}{trail}  # month {m_num:02d} (day {d_start:03d}..{d_end:03d})")
            lines.append("      ]")
    else:
        if Mh == 24:
            ruler = "        #         " + "".join(f" {h:02d}  " for h in range(24)).rstrip()
        else:
            ruler = "        #        " + "".join(f"{(mi * hm) // 60:02d}:{(mi * hm) % 60:02d}" for mi in range(Mh))
        for k_idx, w in enumerate(ws):
            lines.append(f"      {W_NAMES[w]}:")
            lines.append(ruler)
            for di in range(Md):
                d_day = di * hd
                vals = ", ".join(f"{int(A[di][mi][k_idx]):3d}" for mi in range(Mh))
                lines.append(f"        day_{d_day:03d}: [{vals}]")
    return lines


def export_single_yaml(out_path: Path = DEFAULT_OUT) -> None:
    registry = build_canonical_registry()
    lines = [
        "# Retail FFXI Weather Pools (76 pools covering all 76 weather regions and all 291 named zones)",
        "# rolls: [start_roll, end_roll]  |  weathers.<name>: [base_min, span_min] (base + dd % span)",
        "engine: pure_linear_b1_base256",
        "prng: mt19937_seed_4357",
        "cycle_minutes: 3110400",
        'pre_gate_cutoff: "10/256"  # 256 * raw[k] < 10 * sum(raw) -> 0',
        "",
        "weather_ids:",
    ]
    pad_wn = max(len(nm) for nm in W_NAMES) + 1
    for wid, wname in enumerate(W_NAMES):
        lines.append(f"  {f'{wname}:'.ljust(pad_wn)} {wid}")

    lines.extend(["", "pools:"])
    for era, exp_label, _ in GENERATIONS:
        sub = sorted(
            [e for e in registry.values() if e["era"] == era],
            key=lambda e: e["index"],
        )
        lines.append(f"  # === {exp_label} ===")
        lines.append("")
        for entry in sub:
            lines.extend(format_pool_block(entry["legacy_pool"], entry))
            lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    print(f"Exported all {len(registry)} pools into {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else ""
    dst = Path(arg) if arg.endswith(".yaml") or arg.endswith(".yml") else DEFAULT_OUT
    export_single_yaml(dst)
