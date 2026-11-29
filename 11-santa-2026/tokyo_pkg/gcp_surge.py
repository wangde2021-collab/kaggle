#!/usr/bin/env python3
"""
Santa 2026 - The Elf Calculator | Tokyo GCP (2 vCPU / 8 GB RAM) Multi-Engine Surge Controller
Places compiled binaries and checkpoints inside --workdir. Expects crossover.cpp and lns.cpp
in the same directory as this script, and auto-fetches triwalk.cpp from Kaggle datasets.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

csv.field_size_limit(1 << 30)

MAX_INS = 4096
MAX_BYTES = 131072
SCRIPT_DIR = Path(__file__).resolve().parent

PUBLIC_DATASETS = [
    "dewang2025/santa-2026-sprint-ckpt",
    "ishankarnick/santa-2026-frontier-programs",
    "goodpjw2008/santa-2026-dag-lns-programs",
    "viktorbarbarich/santa-2026-value-graph-lns-programs",
    "hillsidecollective/santa-2026-elf-r27-frontier",
    "b05204047elias/santa-2026-basin-lineage-programs",
    "alexchilton/santa-2026-rudolph-programs",
    "ozertuu/santa-2026-verified-programs",
    "georgymamarin/santa-2026-two-program-lineages",
    "evgendvorkin/santa-2026-arithmetic-program-atlas",
    "rosswade/santa-2026-elf-calculator-proved",
    "b05204047elias/santa-2026-bounds-triage-programs",
    "rishabhbafnaiiitd/santa-2026-optimal-programs",
]


def verify(start, targets, limit, regs, prog):
    if not isinstance(prog, list) or len(prog) > MAX_INS:
        raise ValueError("bad len")
    r = [None] * regs
    for k, v in enumerate(start):
        r[k] = v
    need = set(targets) - set(start)
    for n, ins in enumerate(prog):
        if not (isinstance(ins, list) and len(ins) == 4):
            raise ValueError(f"step {n}: bad ins")
        op, i, j, d = ins
        for x in (i, j, d):
            if type(x) is not int or not (0 <= x < regs):
                raise ValueError(f"step {n}: bad reg")
        a, b = r[i], r[j]
        if a is None or b is None:
            raise ValueError(f"step {n}: empty")
        if op == "+":
            v = a + b
        elif op == "-":
            if a <= b:
                raise ValueError(f"step {n}: neg")
            v = a - b
        elif op == "*":
            v = a * b
        elif op == "/":
            if a % b != 0:
                raise ValueError(f"step {n}: inexact div")
            v = a // b
        else:
            raise ValueError(f"step {n}: bad op")
        if not (1 <= v <= limit):
            raise ValueError(f"step {n}: range")
        r[d] = v
        need.discard(v)
    if need:
        raise ValueError("missing targets")
    return len(prog)


def prog_values(p, prog):
    r = list(p["start"]) + [None] * (p["regs"] - len(p["start"]))
    vals = []
    for op, i, j, d in prog:
        a, b = r[i], r[j]
        if op == "+":
            v = a + b
        elif op == "-":
            v = a - b
        elif op == "*":
            v = a * b
        else:
            v = a // b
        r[d] = v
        vals.append(v)
    return vals


def val_hash(vals):
    return hashlib.md5(",".join(map(str, sorted(set(vals)))).encode()).hexdigest()[:12]


def dag_to_program(p, steps):
    ns = len(p["start"])
    R = p["regs"]
    n = len(steps)
    last_use = [-1] * (ns + n)
    for k, (_, _, ai, bi) in enumerate(steps):
        last_use[ai] = k
        last_use[bi] = k
    node_reg = [-1] * (ns + n)
    reg_owner = [-1] * R
    for i in range(ns):
        node_reg[i] = i
        reg_owner[i] = i
    prog = []
    for k, (_, op, ai, bi) in enumerate(steps):
        ra = node_reg[ai]
        rb = node_reg[bi]
        if ra < 0 or rb < 0:
            return None
        dest = -1
        for r in range(R):
            own = reg_owner[r]
            if own == -1 or last_use[own] < k:
                dest = r
                break
        if dest == -1:
            for r in range(R):
                own = reg_owner[r]
                if last_use[own] == k:
                    dest = r
                    break
        if dest == -1:
            return None
        prog.append([op, ra, rb, dest])
        if last_use[ai] == k and reg_owner[ra] == ai:
            reg_owner[ra] = -1
            node_reg[ai] = -1
        if last_use[bi] == k and reg_owner[rb] == bi:
            reg_owner[rb] = -1
            node_reg[bi] = -1
        reg_owner[dest] = ns + k
        node_reg[ns + k] = dest
    return prog


def download_inputs(data_dir: Path):
    comp_dir = data_dir / "comp"
    comp_dir.mkdir(parents=True, exist_ok=True)
    if not (comp_dir / "puzzles.csv").exists():
        print("[SETUP] Downloading santa-2026 puzzles.csv...", flush=True)
        subprocess.run(
            ["kaggle", "competitions", "download", "-c", "santa-2026", "-f", "puzzles.csv", "-p", str(comp_dir)],
            check=False,
        )
        z = comp_dir / "puzzles.csv.zip"
        if z.exists():
            subprocess.run(["unzip", "-o", str(z), "-d", str(comp_dir)], check=False)
        if not (comp_dir / "puzzles.csv").exists():
            subprocess.run(["kaggle", "competitions", "download", "-c", "santa-2026", "-p", str(comp_dir)], check=True)
            subprocess.run(["unzip", "-o", str(comp_dir / "santa-2026.zip"), "-d", str(comp_dir)], check=True)

    ds_root = data_dir / "datasets"
    ds_root.mkdir(parents=True, exist_ok=True)
    for ds in PUBLIC_DATASETS:
        sub = ds_root / ds.replace("/", "_")
        sub.mkdir(parents=True, exist_ok=True)
        print(f"[SETUP] Syncing dataset {ds}...", flush=True)
        subprocess.run(
            ["kaggle", "datasets", "download", "-d", ds, "-p", str(sub), "--unzip"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=str, default=os.path.expanduser("~/santa2026_run"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--no-auto-submit", action="store_true")
    ap.add_argument("--baseline-lb", type=int, default=127155)
    ap.add_argument("--submit-min-gain", type=int, default=5)
    ap.add_argument("--submit-interval-min", type=int, default=30)
    args = ap.parse_args()

    t0 = time.time()
    workdir = Path(args.workdir).resolve()
    data_dir = workdir / "inputs"
    bin_dir = workdir / "bin"
    tmp_dir = workdir / "tmp"
    for d in (workdir, data_dir, bin_dir, tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        download_inputs(data_dir)

    puz_path = next(data_dir.rglob("puzzles.csv"))
    print(f"[LOAD] puzzles.csv: {puz_path}", flush=True)
    puzzles = {}
    puzzle_order = []
    with open(puz_path) as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            puzzle_order.append(pid)
            puzzles[pid] = {
                "id": pid,
                "start": json.loads(row["starting_values"]),
                "targets": json.loads(row["targets"]),
                "limit": int(row["value_limit"]),
                "regs": int(row["registers"]),
            }

    skip_names = {
        "puzzles.csv", "practice_puzzles.csv", "sample_submission.csv", "families.csv",
        "summary_by_family.csv", "triage_priorities.csv", "triage.csv",
        "search_stats.csv", "basin_diversity_map.csv",
    }
    best = {}
    lineages = defaultdict(dict)
    scan_paths = list(sorted(data_dir.rglob("*.csv")))
    for extra in (workdir / "best_programs.csv", workdir / "submission.csv"):
        if extra.exists():
            scan_paths.append(extra)

    for path in scan_paths:
        if path.name in skip_names:
            continue
        try:
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames or "id" not in reader.fieldnames or "program" not in reader.fieldnames:
                    continue
                rows = list(reader)
        except Exception:
            continue
        if len(rows) < 10:
            continue
        for r in rows:
            pid = r.get("id", "")
            if pid not in puzzles:
                continue
            cell = r.get("program", "")
            if not cell or len(cell.encode()) > MAX_BYTES:
                continue
            try:
                prog = json.loads(cell)
                p = puzzles[pid]
                n = verify(p["start"], p["targets"], p["limit"], p["regs"], prog)
            except Exception:
                continue
            if pid not in best or n < len(best[pid]):
                best[pid] = prog
            if n <= len(best[pid]) + 4:
                vh = val_hash(prog_values(p, prog))
                if vh not in lineages[pid] or n < len(lineages[pid][vh]):
                    lineages[pid][vh] = prog

    assert len(best) == len(puzzles), f"Missing puzzles: {len(best)}/{len(puzzles)}"
    init_total = sum(len(v) for v in best.values())
    print(f"[INIT] Merged exact total = {init_total:,} across 1,000 puzzles", flush=True)

    # Compile all three C++ engines
    triwalk_exe = bin_dir / "triwalk"
    triwalk_src = next(data_dir.rglob("triwalk.cpp"), None)
    have_triwalk = False
    if triwalk_src:
        r = subprocess.run(
            ["g++", "-O3", "-march=native", "-std=c++20", "-o", str(triwalk_exe), str(triwalk_src)],
            capture_output=True, text=True,
        )
        have_triwalk = (r.returncode == 0)
        print(f"[BUILD] triwalk.cpp -> ok={have_triwalk}", flush=True)
        if not have_triwalk:
            print(r.stderr[:400], flush=True)
    else:
        print("[WARN] triwalk.cpp not found in downloaded datasets!", flush=True)

    lns_src = SCRIPT_DIR / "lns.cpp"
    lns_exe = bin_dir / "lns"
    r2 = subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-o", str(lns_exe), str(lns_src)],
        capture_output=True, text=True,
    )
    have_lns = (r2.returncode == 0)
    print(f"[BUILD] lns.cpp -> ok={have_lns}", flush=True)
    if not have_lns:
        print(r2.stderr[:400], flush=True)

    cross_src = SCRIPT_DIR / "crossover.cpp"
    cross_exe = bin_dir / "crossover"
    r3 = subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++20", "-o", str(cross_exe), str(cross_src)],
        capture_output=True, text=True,
    )
    have_cross = (r3.returncode == 0)
    print(f"[BUILD] crossover.cpp -> ok={have_cross}", flush=True)
    if not have_cross:
        print(r3.stderr[:400], flush=True)

    lock = threading.Lock()
    state = {
        "last_sub_score": min(args.baseline_lb, init_total) if args.no_auto_submit else args.baseline_lb,
        "last_sub_time": t0,
    }
    progress_log = workdir / "progress.jsonl"

    def save_and_maybe_submit(tag):
        with lock:
            cur_total = sum(len(v) for v in best.values())
            sub_path = workdir / "submission.csv"
            best_path = workdir / "best_programs.csv"
            tmp_sub = workdir / "submission.csv.tmp"
            with open(tmp_sub, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["id", "program"])
                for pid in puzzle_order:
                    w.writerow([pid, json.dumps(best[pid], separators=(",", ":"))])
            # Full 1,000-row read-back exact verification
            re_total = 0
            seen = set()
            with open(tmp_sub, newline="") as f:
                for r in csv.DictReader(f):
                    pid = r["id"]
                    assert pid in puzzles and pid not in seen
                    seen.add(pid)
                    assert len(r["program"].encode()) <= MAX_BYTES
                    p = puzzles[pid]
                    re_total += verify(p["start"], p["targets"], p["limit"], p["regs"], json.loads(r["program"]))
            assert len(seen) == len(puzzles) and re_total == cur_total
            os.replace(tmp_sub, sub_path)
            subprocess.run(["cp", str(sub_path), str(best_path)], check=True)
            print(f"[CHECKPOINT] {tag}: VERIFIED 1000/1000 EXACT SCORE = {re_total:,}", flush=True)

            rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "tag": tag, "score": re_total, "submitted": False}
            if not args.no_auto_submit and re_total < state["last_sub_score"]:
                msg = f"GCP-Surge {tag} (validated exact score {re_total})"
                res = subprocess.run(
                    ["kaggle", "competitions", "submit", "-c", "santa-2026", "-f", str(sub_path), "-m", msg],
                    capture_output=True, text=True,
                )
                print(
                    f"[SUBMIT] {re_total} (< {state['last_sub_score']}): {res.stdout.strip()} {res.stderr.strip()}",
                    flush=True,
                )
                if res.returncode == 0:
                    state["last_sub_score"] = re_total
                    state["last_sub_time"] = time.time()
                    rec["submitted"] = True
            with open(progress_log, "a") as pf:
                pf.write(json.dumps(rec) + "\n")

    # Stage 1: Multi-Lineage Union-Knockout Crossover
    if have_cross:
        cross_lines = []
        multi_cnt = 0
        for pid in puzzle_order:
            p = puzzles[pid]
            blen = len(best[pid])
            cands = [prog for prog in lineages[pid].values() if len(prog) <= blen + 4]
            bh = val_hash(prog_values(p, best[pid]))
            if bh not in lineages[pid]:
                cands.append(best[pid])
            cands.sort(key=len)
            cands = cands[:5]
            if len(cands) < 2:
                continue
            multi_cnt += 1
            cross_lines.append(
                " ".join(
                    map(
                        str,
                        ["P", pid, p["limit"], p["regs"], len(p["start"]), *p["start"], len(p["targets"]), *p["targets"], len(cands)],
                    )
                )
            )
            for pr in cands:
                vals = prog_values(p, pr)
                cross_lines.append(" ".join(map(str, [len(vals), *vals])))
        print(f"[STAGE 1] Running C++20 Crossover on {multi_cnt} multi-lineage puzzles...", flush=True)
        if cross_lines:
            res = subprocess.run(
                [str(cross_exe)], input="\n".join(cross_lines) + "\n", capture_output=True, text=True, timeout=900
            )
            lines = res.stdout.splitlines()
            idx = 0
            wins = 0
            while idx < len(lines):
                ln = lines[idx]
                if ln.startswith("W "):
                    _, pid, n_s = ln.split()
                    n = int(n_s)
                    cand = [[o, int(a), int(b), int(d)] for o, a, b, d in (l.split() for l in lines[idx + 1 : idx + 1 + n])]
                    idx += 1 + n
                    p = puzzles[pid]
                    try:
                        vn = verify(p["start"], p["targets"], p["limit"], p["regs"], cand)
                        if vn < len(best[pid]):
                            gain = len(best[pid]) - vn
                            wins += gain
                            print(f"[CROSSOVER WIN] {pid}: {len(best[pid])} -> {vn} (-{gain})", flush=True)
                            best[pid] = cand
                    except Exception:
                        pass
                else:
                    idx += 1
            print(f"[STAGE 1 DONE] Crossover saved -{wins}, total = {sum(len(v) for v in best.values()):,}", flush=True)
            save_and_maybe_submit("Stage1-Crossover")

    def compute_order():
        scores = []
        for pid in puzzle_order:
            p = puzzles[pid]
            n_ins = len(best[pid])
            t = sorted(set(p["targets"]) - set(p["start"]))
            raw_bits = sum(math.log2(x) for x in t) if t else 0.0
            bpi = raw_bits / max(n_ins, 1)
            max_b = math.log2(max(t)) if t else 0.0
            span_b = max_b - math.log2(min(t)) if len(t) >= 2 else 0.0
            in_sweet = 1.0 if 45 <= n_ins <= 260 else 0.35
            roi = in_sweet * (n_ins / max(bpi, 1.0)) * (1.0 + 0.05 * span_b)
            scores.append((roi, pid))
        scores.sort(reverse=True)
        return [pid for _, pid in scores]

    def run_triwalk(pid, prog, secs, seed, opts):
        if not have_triwalk:
            return prog
        p = puzzles[pid]
        text = (
            " ".join(
                map(
                    str,
                    ["P", pid, len(p["start"]), *p["start"], len(p["targets"]), *p["targets"], p["limit"], p["regs"], len(prog)],
                )
            )
            + "\n"
        )
        text += "".join(f"{o} {i} {j} {d}\n" for o, i, j, d in prog)
        try:
            res = subprocess.run(
                [str(triwalk_exe), "--time", str(secs), "--seed", str(seed), *opts.split()],
                input=text, capture_output=True, text=True, timeout=secs * 3 + 90,
            )
        except Exception:
            return prog
        lines = res.stdout.splitlines()
        best_p = prog
        for i, ln in enumerate(lines):
            if ln.startswith("R "):
                parts = ln.split()
                if len(parts) >= 4:
                    n = int(parts[3])
                    try:
                        cand = [[o, int(x), int(y), int(d)] for o, x, y, d in (l.split() for l in lines[i + 1 : i + 1 + n])]
                        if verify(p["start"], p["targets"], p["limit"], p["regs"], cand) < len(best_p):
                            best_p = cand
                    except Exception:
                        pass
        return best_p

    def run_lns(pid, prog, secs, seed):
        if not have_lns:
            return prog
        p = puzzles[pid]
        vals = prog_values(p, prog)
        parts = [pid, len(p["start"]), *p["start"], len(p["targets"]), *p["targets"], p["limit"], len(vals), *vals]
        inp = " ".join(map(str, parts)) + "\n"
        wdir = tmp_dir / f"lns_{threading.get_ident()}_{seed % 10000}"
        wdir.mkdir(parents=True, exist_ok=True)
        try:
            res = subprocess.run(
                [str(lns_exe), str(secs), str(seed)],
                input=inp, capture_output=True, text=True, timeout=secs * 3 + 60, cwd=str(wdir),
            )
        except Exception:
            return prog
        best_p = prog
        for ln in res.stdout.splitlines():
            toks = ln.split()
            if len(toks) >= 2 and toks[0] == pid:
                n = int(toks[1])
                if n < len(best_p) and len(toks) == 2 + 4 * n:
                    steps = [(int(toks[2 + 4 * k]), toks[3 + 4 * k], int(toks[4 + 4 * k]), int(toks[5 + 4 * k])) for k in range(n)]
                    cand = dag_to_program(p, steps)
                    if cand is not None:
                        try:
                            if verify(p["start"], p["targets"], p["limit"], p["regs"], cand) < len(best_p):
                                best_p = cand
                        except Exception:
                            pass
        return best_p

    rounds = [
        ("R1-FastWide",  450,  20, 12,  8, "--rb 0.85 --deep 0.45 --pu0 0.025 --pu1 0.0005"),
        ("R2-HotDeep",   350,  50, 20, 15, "--rb 0.85 --deep 0.55 --pu0 0.035 --pu1 0.0005"),
        ("R3-FullSweep", 900,  25, 10, 10, "--rb 0.85 --deep 0.45 --pu0 0.020 --pu1 0.0004"),
        ("R4-UltraDeep", 400,  90, 30, 20, "--rb 0.85 --deep 0.60 --pu0 0.040 --pu1 0.0005"),
        ("R5-Endurance", 500, 120, 30, 25, "--rb 0.85 --deep 0.55 --pu0 0.030 --pu1 0.0003"),
    ]

    cycle = 0
    while True:
        cycle += 1
        ordered_pids = compute_order()
        for r_idx, (r_name, n_puz, tw_s, alt_s, lns_s, tw_opts) in enumerate(rounds):
            tag_prefix = f"C{cycle}-{r_name}"
            target_pids = ordered_pids[:n_puz]
            print(
                f"\n=== {tag_prefix}: {len(target_pids)} puzzles (workers={args.workers}, tw={tw_s}s, alt={alt_s}s, lns={lns_s}s) ===",
                flush=True,
            )

            def worker(idx_pid):
                idx, pid = idx_pid
                with lock:
                    cur = best[pid]
                    orig_len = len(cur)
                    p = puzzles[pid]
                    bh = val_hash(prog_values(p, cur))
                    alts = sorted(
                        [pr for vh, pr in lineages[pid].items() if vh != bh and len(pr) <= orig_len + 2], key=len
                    )

                seed = 20261128 + cycle * 10000000 + r_idx * 100000 + idx * 137
                c1 = run_triwalk(pid, cur, tw_s, seed + 1, tw_opts)
                if len(c1) < len(cur):
                    cur = c1

                if alts and alt_s > 0:
                    c2 = run_triwalk(pid, alts[0], alt_s, seed + 2, tw_opts)
                    if len(c2) < len(cur):
                        cur = c2

                if lns_s > 0:
                    c3 = run_lns(pid, cur, lns_s, seed + 3)
                    if len(c3) < len(cur):
                        cur = c3

                tap = 0
                while len(cur) < orig_len and tap < 3:
                    tap += 1
                    prev_l = len(cur)
                    c4 = run_triwalk(
                        pid, cur, min(60, tw_s + 20), seed + 10 + tap, "--rb 0.85 --deep 0.55 --pu0 0.025 --pu1 0.0005"
                    )
                    if len(c4) < len(cur):
                        cur = c4
                    c5 = run_lns(pid, cur, 12, seed + 20 + tap)
                    if len(c5) < len(cur):
                        cur = c5
                    if len(cur) == prev_l:
                        break

                gain = orig_len - len(cur)
                if gain > 0:
                    with lock:
                        if len(cur) < len(best[pid]):
                            best[pid] = cur
                            lineages[pid][val_hash(prog_values(p, cur))] = cur
                return pid, gain

            done = 0
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(worker, (i, pid)) for i, pid in enumerate(target_pids)]
                for fut in as_completed(futs):
                    pid, gain = fut.result()
                    done += 1
                    cur_tot = sum(len(v) for v in best.values())
                    if gain > 0:
                        print(
                            f"[WIN {tag_prefix}] {pid} -{gain} | total={cur_tot:,} ({done}/{len(target_pids)}, {(time.time()-t0)/60:.1f}m)",
                            flush=True,
                        )
                    elif done % 25 == 0:
                        print(
                            f"[PROG {tag_prefix}] {done}/{len(target_pids)} | total={cur_tot:,} ({(time.time()-t0)/60:.1f}m)",
                            flush=True,
                        )

                    if (cur_tot <= state["last_sub_score"] - args.submit_min_gain) or (
                        cur_tot < state["last_sub_score"]
                        and time.time() - state["last_sub_time"] >= args.submit_interval_min * 60
                    ):
                        save_and_maybe_submit(f"{tag_prefix}-d{done}")

            save_and_maybe_submit(f"{tag_prefix}-end")


if __name__ == "__main__":
    main()