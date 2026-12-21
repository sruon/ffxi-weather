"""
Pure-integer bilinear (B1 + 10/256 pre-gate cutoff + transition gate) schedule engine and YAML parser.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ["FFXI_WEATHER_WORK_ROOT"]) if "FFXI_WEATHER_WORK_ROOT" in os.environ else Path(__file__).resolve().parents[2]
SINGLE_YAML = ROOT / "models/weather_pools.yaml"
S = np.load(ROOT / "stream/mt19937_4357.npy", mmap_mode="r")
GV5_PATH = ROOT / "meta/gates.json"
GV4 = json.loads((GV5_PATH if GV5_PATH.exists() else (ROOT / "meta/gates.json")).read_bytes()) | {"1022": {"8": [0, 1, 2, 8], "12": [2]}}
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
DEFAULT_W_NAMES = [
    "none", "sunshine", "clouds", "fog",
    "hot_spell", "heat_wave", "rain", "squall",
    "dust_storm", "sand_storm", "wind", "gales",
    "snow", "blizzards", "thunder", "thunderstorms",
    "auroras", "stellar_glare", "gloom", "darkness",
]
DEFAULT_NAME_TO_ID = {nm: i for i, nm in enumerate(DEFAULT_W_NAMES)}

# Bijection from first zone ID of any of the 76 weather pools -> legacy pool key ("1000".."r73")
CONSTANT_13_LEGACY = {
    "r17", "r25", "r26", "r27", "r28", "r29", "r30", "r31", "r34", "r39", "r48", "r72", "r73",
}
ALL_76_LEGACY = (
    ({p.stem for p in (ROOT / "rolls/current").glob("*.txt")} if (ROOT / "rolls/current").exists() else {k for k in PG if k.startswith("r") or len(k) == 4})
    | ({p.stem for p in (ROOT / "rolls/boat").glob("*.txt")} if (ROOT / "rolls/boat").exists() else set())
    | {"1011", "1016"}
    | CONSTANT_13_LEGACY
)
ALL_63_LEGACY = ALL_76_LEGACY
ALL_61_LEGACY = ALL_76_LEGACY
FIRST_ZONE_TO_LEGACY = {int(PG[lp][0]): lp for lp in sorted(ALL_76_LEGACY) if lp in PG and PG[lp]}


def generate_region_schedule_t0(A_int: list, ws: list[int], dur: dict[int, tuple[int, int]], gates: dict[str, list[int]], boot_r: int, boot_w: int) -> list[tuple[int, int, int]]:
    """
    Pure-integer standalone `t = 0 .. 3,110,400` schedule generator.
    - `A_int`: `[Md][Mh][K]` nonnegative integer keyframe weights (`Md | 360`, `Mh | 1440`).
    - Pre-gate cutoff: `256 * raw[k] < 10 * sum(raw) -> 0` (`if (w < 10) w = 0` in Base-256).
    - Pick rule: ascending weather ID `q * sum(wc) < 100000 * cum_wc`, `q = S[3*r] % 100000`.
    - Duration rule: `dt = lo + (S[3*r + 1] % span)`.
    """
    Md, Mh, K = len(A_int), len(A_int[0]), len(ws)
    hd, hm = 360 // Md, 1440 // Mh
    t, r, pw, out = 0, boot_r, boot_w, []
    while t < 3110400:
        q, dd = int(S[3 * r]) % 100000, int(S[3 * r + 1])
        if t == 0 and r == boot_r:
            w = boot_w
        else:
            d, m = (0 if Md == 1 else (t // 1440) % 360), (0 if Mh == 1 else t % 1440)
            d0, fd = (d // hd) % Md, d % hd
            d1 = (d0 + 1) % Md
            m0, fm = (m // hm) % Mh, m % hm
            m1 = (m0 + 1) % Mh
            wd0, wd1 = hd - fd, fd
            wm0, wm1 = hm - fm, fm
            raw = [
                wd0 * (wm0 * A_int[d0][m0][k] + wm1 * A_int[d0][m1][k])
                + wd1 * (wm0 * A_int[d1][m0][k] + wm1 * A_int[d1][m1][k])
                for k in range(K)
            ]
            tot_raw = sum(raw)
            wc = [
                (0 if 256 * raw[k] < 10 * tot_raw else raw[k])
                if (str(ws[k]) not in gates or pw in gates[str(ws[k])])
                else 0
                for k in range(K)
            ]
            tot_wc, cum, w = sum(wc), 0, ws[-1]
            for k in range(K):
                cum += wc[k]
                if q * tot_wc < 100000 * cum:
                    w = ws[k]
                    break
        out.append((t, w, r))
        lo, spn = dur[w]
        t += lo + (dd % spn)
        r += 1
        pw = w
    return out


def parse_pool_entry(pool_key: str, doc: dict, global_name_to_id: dict[str, int] | None = None) -> tuple[str, list, list[int], dict[int, tuple[int, int]], dict[str, list[int]], int, int, int, list[int]]:
    """Parses a single pool dictionary from `weather_pools.yaml` (or standalone YAML)."""
    g_map = global_name_to_id or DEFAULT_NAME_TO_ID
    if "grid" in doc:
        nd, nh = int(doc["grid"]["day_knots"]), int(doc["grid"]["clock_knots"])
    else:
        first_wt = next(iter(doc["weights"].values()))
        if isinstance(first_wt, list):
            nd, nh = len(first_wt), 1
        else:
            nd = len(first_wt)
            nh = len(next(iter(first_wt.values())))
    hd = 360 // nd
    raw_ws = doc["weathers"]
    if isinstance(raw_ws, dict):
        items = sorted(
            ((int(info["id"]) if isinstance(info, dict) and "id" in info else int(g_map[str(name)]), str(name), info) for name, info in raw_ws.items()),
            key=lambda x: x[0],
        )
        ws = [wid for wid, _, _ in items]
        name_to_id = dict(g_map) | {name: wid for wid, name, _ in items}
        dur = {}
        for wid, _, info in items:
            if isinstance(info, (list, tuple)):
                dur[wid] = (int(info[0]), int(info[1]))
            else:
                d_obj = info["duration"] if "duration" in info else info
                dur[wid] = (int(d_obj["base"]), int(d_obj["span"]))
        gd: dict[str, list[int]] = {}
        for wid, _, info in items:
            if isinstance(info, dict) and "allowed_after" in info and info["allowed_after"] is not None:
                gd[str(wid)] = [name_to_id[str(p)] if isinstance(p, str) and p in name_to_id else int(p) for p in info["allowed_after"]]
        for g_w, allow_list in (doc.get("gates") or {}).items():
            g_wid = name_to_id[str(g_w)] if isinstance(g_w, str) and str(g_w) in name_to_id else int(g_w)
            gd[str(g_wid)] = [name_to_id[str(p)] if isinstance(p, str) and p in name_to_id else int(p) for p in allow_list]
    else:
        ws = [int(r["id"]) for r in raw_ws]
        name_to_id = dict(g_map) | {str(r["name"]): int(r["id"]) for r in raw_ws}
        dur = {int(r["id"]): (int(r["duration"]["base"]), int(r["duration"]["span"])) for r in raw_ws}
        gd = {str(k): [int(x) for x in v] for k, v in (doc.get("allowed_after_gates") or {}).items()}

    if "weights" in doc:
        wt = doc["weights"]
        id_to_name = {wid: name for name, wid in name_to_id.items() if wid in ws and name in wt}
        A_y = [[[0 for _ in ws] for _ in range(nh)] for _ in range(nd)]
        for k_idx, wid in enumerate(ws):
            w_block = wt[id_to_name[wid]]
            if nh == 1 and isinstance(w_block, list):
                assert len(w_block) == nd
                for di in range(nd):
                    A_y[di][0][k_idx] = int(w_block[di])
            else:
                for di in range(nd):
                    row = w_block[f"day_{di * hd:03d}"]
                    assert len(row) == nh
                    for mi in range(nh):
                        A_y[di][mi][k_idx] = int(row[mi])
    else:
        kf = doc["keyframes"]
        A_y = [
            (
                [kf[f"day_{di * hd:03d}"]]
                if nh == 1
                else [kf[f"day_{di * hd:03d}"][f"{(mi * (1440 // nh)) // 60:02d}:{(mi * (1440 // nh)) % 60:02d}"] for mi in range(nh)]
            )
            for di in range(nd)
        ]

    if "rolls" in doc:
        start_r, end_r = int(doc["rolls"][0]), int(doc["rolls"][1])
    else:
        sw = doc["stream_window"]
        if isinstance(sw, (list, tuple)):
            start_r, end_r = int(sw[0]), int(sw[1])
        else:
            start_r, end_r = int(sw["start_roll"]), int(sw["end_roll"])
    sw_w = doc.get("initial_weather", doc.get("start_weather"))
    if sw_w is None and isinstance(doc.get("stream_window"), dict):
        sw_w = doc["stream_window"].get("start_weather", doc["stream_window"].get("start_weather_t0"))
    boot_w = name_to_id[sw_w] if isinstance(sw_w, str) and sw_w in name_to_id else int(sw_w)
    if "zones" in doc:
        zones = [int(z["id"]) if isinstance(z, dict) else int(z) for z in doc["zones"]]
    else:
        zones = [int(z) for z in doc["client_zones"]]
    legacy_pool = str(doc.get("legacy_pool") or FIRST_ZONE_TO_LEGACY.get(zones[0], doc.get("pool", pool_key)))
    return legacy_pool, A_y, ws, dur, gd, start_r, boot_w, end_r, zones


def load_weather_pools_fast(yp: Path) -> dict:
    """
    Zero-dependency ~0.06s parser for the canonical `weather_pools.yaml` schema
    (falls back to PyYAML if non-canonical YAML constructs are encountered).
    """
    raw_text = yp.read_text(encoding="utf-8")
    doc: dict = {"weather_ids": {}, "pools": {}}
    section = ""
    cur_pool: dict | None = None
    sub_sec = ""
    cur_w_dict: dict | None = None

    def _strip_comment(s: str) -> str:
        return s.split("#", 1)[0].strip() if "#" in s else s.strip()

    def _parse_int_list(s: str) -> list[int]:
        inner = s.strip()[1:-1].strip()
        return [int(x) for x in inner.split(",") if x.strip()] if inner else []

    def _parse_str_list(s: str) -> list[str]:
        inner = s.strip()[1:-1].strip()
        return [x.strip().strip("\"'") for x in inner.split(",") if x.strip()] if inner else []

    try:
        pending_list_target: tuple[dict, str] | None = None
        pending_buf: list[str] = []
        for raw_ln in raw_text.splitlines():
            st = raw_ln.lstrip()
            if not st or st.startswith("#"):
                continue
            if pending_list_target is not None:
                clean_part = _strip_comment(st)
                if "]" in clean_part:
                    before_br, _, _ = clean_part.partition("]")
                    pending_buf.append(before_br)
                    tgt_d, tgt_k = pending_list_target
                    tgt_d[tgt_k] = _parse_int_list("[" + " ".join(pending_buf) + "]")
                    pending_list_target = None
                    pending_buf = []
                else:
                    pending_buf.append(clean_part)
                continue
            indent = len(raw_ln) - len(st)
            k, _, rhs_raw = st.partition(":")
            k = k.strip()
            rhs = _strip_comment(rhs_raw)
            if indent == 0:
                if k in ("weather_ids", "pools"):
                    section = k
                    cur_pool = None
                else:
                    val = rhs.strip("\"'")
                    doc[k] = int(val) if val.isdigit() else val
            elif indent == 2:
                if section == "weather_ids":
                    doc["weather_ids"][k] = int(rhs)
                elif section == "pools":
                    cur_pool = {}
                    doc["pools"][k] = cur_pool
                    sub_sec = ""
                    cur_w_dict = None
            elif indent == 4 and cur_pool is not None:
                cur_w_dict = None
                if not rhs:
                    sub_sec = k
                    cur_pool[k] = {}
                elif rhs.startswith("["):
                    if "]" in rhs:
                        cur_pool[k] = _parse_int_list(rhs)
                    else:
                        pending_list_target = (cur_pool, k)
                        pending_buf = [rhs[1:]]
                    sub_sec = ""
                else:
                    cur_pool[k] = rhs.strip("\"'")
                    sub_sec = ""
            elif indent == 6 and cur_pool is not None:
                if sub_sec == "weathers":
                    cur_pool["weathers"][k] = _parse_int_list(rhs)
                elif sub_sec == "gates":
                    cur_pool["gates"][k] = _parse_str_list(rhs)
                elif sub_sec == "weights":
                    if rhs.startswith("["):
                        if "]" in rhs:
                            cur_pool["weights"][k] = _parse_int_list(rhs)
                        else:
                            pending_list_target = (cur_pool["weights"], k)
                            pending_buf = [rhs[1:]]
                        cur_w_dict = None
                    else:
                        cur_w_dict = {}
                        cur_pool["weights"][k] = cur_w_dict
            elif indent == 8 and cur_w_dict is not None:
                if "]" in rhs:
                    cur_w_dict[k] = _parse_int_list(rhs)
                else:
                    pending_list_target = (cur_w_dict, k)
                    pending_buf = [rhs[1:]]
        if doc["pools"]:
            return doc
    except Exception:
        pass
    import yaml

    return yaml.safe_load(raw_text)


def parse_region_yaml(yp: Path, pool_key: str | None = None) -> tuple[str, list, list[int], dict[int, tuple[int, int]], dict[str, list[int]], int, int, int, list[int]]:
    """Loads a pool from `weather_pools.yaml` (when `pool_key` is given) or from a standalone pool YAML."""
    doc = load_weather_pools_fast(yp)
    if "pools" in doc:
        g_map = {str(k): int(v) for k, v in (doc.get("weather_ids") or DEFAULT_NAME_TO_ID).items()}
        target_k = pool_key if pool_key is not None else next(iter(doc["pools"]))
        if target_k not in doc["pools"]:
            raise KeyError(f"Pool {target_k!r} not found in {yp}")
        return parse_pool_entry(target_k, doc["pools"][target_k], g_map)
    return parse_pool_entry(yp.stem, doc, DEFAULT_NAME_TO_ID)


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "base_01"
    if (arg.endswith(".yaml") or arg.endswith(".yml")) and len(sys.argv) > 2:
        yp, pk = Path(arg), sys.argv[2]
        lp, A_y, ws, dur, gd, boot_r, boot_w, end_r, _ = parse_region_yaml(yp, pk)
        nd, nh = len(A_y), len(A_y[0])
        sched = generate_region_schedule_t0(A_y, ws, dur, gd, boot_r, boot_w)
        print(json.dumps({"pool": pk, "legacy_pool": lp, "witness": yp.name, "grid": f"B1_{nd}x{nh}", "params": nd * nh * len(ws), "rolls_generated": len(sched), "first_3": sched[:3], "last_roll": sched[-1], "expected_end_roll": end_r}))
        sys.exit(0)
    if arg.endswith(".yaml") or arg.endswith(".yml"):
        yp = Path(arg)
        lp, A_y, ws, dur, gd, boot_r, boot_w, end_r, _ = parse_region_yaml(yp)
        nd, nh = len(A_y), len(A_y[0])
        sched = generate_region_schedule_t0(A_y, ws, dur, gd, boot_r, boot_w)
        print(json.dumps({"pool": yp.stem, "legacy_pool": lp, "witness": yp.name, "grid": f"B1_{nd}x{nh}", "params": nd * nh * len(ws), "rolls_generated": len(sched), "first_3": sched[:3], "last_roll": sched[-1], "expected_end_roll": end_r}))
        sys.exit(0)
    if SINGLE_YAML.exists() and "_" in arg:
        lp, A_y, ws, dur, gd, boot_r, boot_w, end_r, _ = parse_region_yaml(SINGLE_YAML, arg)
        nd, nh = len(A_y), len(A_y[0])
        sched = generate_region_schedule_t0(A_y, ws, dur, gd, boot_r, boot_w)
        print(json.dumps({"pool": arg, "legacy_pool": lp, "witness": SINGLE_YAML.name, "grid": f"B1_{nd}x{nh}", "params": nd * nh * len(ws), "rolls_generated": len(sched), "first_3": sched[:3], "last_roll": sched[-1], "expected_end_roll": end_r}))
        sys.exit(0)

    pool = arg
    cands = [
        p for d in ("complete", "dynamic", "constant")
        for p in (ROOT / f"witnesses/{d}").glob("*.json")
        if len(p.stem.split("_")) >= 3 and p.stem.split("_")[2] == pool and json.loads(p.read_bytes()).get("kind") == "B1"
    ]
    jf = sorted(cands, key=lambda p: (1 if "filtered_outliers" in p.name else 0, json.loads(p.read_bytes())["Md"] * json.loads(p.read_bytes())["Mh"]))[0]
    sol = json.loads(jf.read_bytes())
    z = np.load(jf.with_suffix(".npz"))
    ws = [int(x) for x in z["weathers"].tolist()]
    gd = {k: list(v) for k, v in GV4.get(pool, {}).items()}
    for ug in sol.get("unrecorded_gates", []):
        sk = str(ug["weather"])
        gd[sk] = sorted(set(gd.get(sk, ws)) - {int(ug["banned_after"])})
    jmeta = ROOT / f"meta/pools/{pool}.json"
    dur = ({int(k): (int(v[0]), int(v[1])) for k, v in json.loads(jmeta.read_bytes())["dur"].items()} | ({19: (780, 60)} if pool == "1048" else {})) if jmeta.exists() else EXTRA_DUR[pool]
    boot_r = int(sol.get("boot_roll", json.loads(jmeta.read_bytes())["start"] if jmeta.exists() else 0))
    if "boot_weather" in sol:
        boot_w = int(sol["boot_weather"])
    else:
        v3_0 = sorted((int(s[3]), int(s[0]), int(s[2])) for l in (ROOT / f"rolls/current/{pool}.txt").read_text().splitlines() if (s := l.split()))[0]
        boot_w = int(v3_0[2])
    sched = generate_region_schedule_t0(z["A_int"].tolist(), ws, dur, gd, boot_r, boot_w)
    print(json.dumps({"pool": pool, "witness": jf.name, "grid": f"B1_{sol['Md']}x{sol['Mh']}", "params": sol["params"], "rolls_generated": len(sched), "first_3": sched[:3], "last_roll": sched[-1]}))
