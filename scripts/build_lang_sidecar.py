#!/usr/bin/env python3
"""Build the language sidecar from the SOURCE HIW-500-LeRobot ``language_persistent``.

Outputs (into --out, default artifacts/lang_sidecar/):
  * episode_lang.parquet  : one row per episode
      episode_index, global_task, timeline(JSON str of [{timestamp,subtask}...]),
      source_num_frames, source_end_timestamp, ma2_num_frames, ma2_end_timestamp, alignment_ok
  * subtask_vocab_hiw.json : sorted unique sub-tasks (timeline entries after t=0) — Phase-3 targets
And (into --split-out, default artifacts/split/train_val_split.json):
  * a FIXED 95/5 episode-level train/val split (seeded), reused by all experiments.

STRICT alignment: SOURCE vs MA2 must agree on episode set, per-episode length and
end-timestamp. ANY mismatch -> raise (no silent continue). `language_events` is empty
in this dump: we keep the read interface but never synthesise pseudo-events.

Run (project venv):
  scripts/build_lang_sidecar.py \
    --src /path/to/HIW-500-LeRobot \
    --ma2 /path/to/HIW-500-MA2 \
    --workers 12
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

FPS = 30

# NOTE: parse_timeline / compose_text are inlined here (identical to
# lerobot_policy_hiw500_dit.data.lang_sidecar) so this builder is standalone —
# it needs only pandas+numpy and can run in ANY venv (e.g. the HIW-500 venv)
# without importing torch/lerobot.


def parse_timeline(lp_value) -> list:
    """language_persistent cell -> sorted [(timestamp, content)]; [] if absent."""
    if lp_value is None:
        return []
    try:
        entries = list(lp_value)
    except TypeError:
        return []
    out = []
    for e in entries:
        if not isinstance(e, dict):
            continue
        content = e.get("content")
        ts = e.get("timestamp")
        if content is None or ts is None:
            continue
        out.append((float(ts), str(content)))
    out.sort(key=lambda x: x[0])
    return out


def compose_text(global_task: str, active_subtask: str | None, *, with_subtask: bool) -> str:
    g = (global_task or "do the task").strip().rstrip(".")
    if not with_subtask or not active_subtask:
        return f"Task: {g}."
    s = active_subtask.strip().rstrip(".")
    return f"Task: {g}. Current step: {s}."


# --------------------------------------------------------------------------- #
def sorted_data_files(root: str) -> list:
    return sorted(glob.glob(os.path.join(root, "data", "chunk-*", "file-*.parquet")))


def load_coarse_tasks(root: str) -> dict:
    t = pd.read_parquet(os.path.join(root, "meta", "tasks.parquet"))
    return {int(r.task_index): str(idx) for idx, r in t.iterrows()}


def ep_lengths_from_meta(root: str) -> dict:
    """episode_index -> length, from meta/episodes/*.parquet (no data read)."""
    files = sorted(glob.glob(os.path.join(root, "meta", "episodes", "**", "*.parquet"), recursive=True))
    out = {}
    for f in files:
        e = pd.read_parquet(f, columns=["episode_index", "length"])
        for ei, ln in zip(e["episode_index"], e["length"]):
            out[int(ei)] = int(ln)
    return out


def _timeline_one_file(args):
    """Per source data file -> {ep: (global_task, timeline[(ts,subtask)...])}."""
    src_file, idx2coarse = args
    df = pd.read_parquet(src_file, columns=["episode_index", "task_index", "language_persistent"])
    out = {}
    for ep, g in df.groupby("episode_index", sort=False):
        tl = parse_timeline(g["language_persistent"].iloc[0])
        coarse = idx2coarse.get(int(g["task_index"].iloc[0]), "do the task")
        global_task = tl[0][1] if tl else coarse
        out[int(ep)] = (global_task, coarse, tl)
    return out


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.environ.get("HIW500_LEROBOT_ROOT", ""))
    ap.add_argument("--ma2", default=os.environ.get("MA2_ROOT", ""))
    ap.add_argument(
        "--out", default=os.path.join(os.path.dirname(__file__), "..", "artifacts", "lang_sidecar")
    )
    ap.add_argument(
        "--split-out",
        default=os.path.join(os.path.dirname(__file__), "..", "artifacts", "split", "train_val_split.json"),
    )
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N source data files")
    ap.add_argument("--no-token-check", action="store_true")
    args = ap.parse_args()
    if not args.src or not args.ma2:
        ap.error("set --src/--ma2 or HIW500_LEROBOT_ROOT/MA2_ROOT")

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.split_out)), exist_ok=True)

    print("[1/6] reading meta/episodes lengths (source + MA2) ...", flush=True)
    src_len = ep_lengths_from_meta(args.src)
    ma2_len = ep_lengths_from_meta(args.ma2)
    print(f"      source episodes={len(src_len)}  MA2 episodes={len(ma2_len)}", flush=True)

    print("[2/6] scanning source language_persistent timelines ...", flush=True)
    idx2coarse = load_coarse_tasks(args.src)
    files = sorted_data_files(args.src)
    if args.limit:
        files = files[: args.limit]
    ep_info: dict = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_timeline_one_file, (f, idx2coarse)) for f in files]
        for i, fu in enumerate(as_completed(futs), 1):
            ep_info.update(fu.result())
            print(f"      [{i}/{len(files)}] episodes so far={len(ep_info)}", flush=True)

    # ------------------------------------------------------------------ #
    # STRICT alignment: episode set + per-episode length + end timestamp
    # ------------------------------------------------------------------ #
    print("[3/6] STRICT source<->MA2 alignment check ...", flush=True)
    errors = []
    src_eps, ma2_eps = set(src_len), set(ma2_len)
    if src_eps != ma2_eps:
        only_src = sorted(src_eps - ma2_eps)[:20]
        only_ma2 = sorted(ma2_eps - src_eps)[:20]
        errors.append(f"episode sets differ: only_src={only_src} only_ma2={only_ma2}")
    if args.limit == 0 and ep_info and set(ep_info) != src_eps:
        miss = sorted(src_eps - set(ep_info))[:20]
        errors.append(f"timeline scan missed source episodes: {miss}")

    rows = []
    n_mismatch, n_coarse_mismatch = 0, 0
    eps_iter = sorted(ep_info) if args.limit else sorted(src_eps)
    for ep in eps_iter:
        gtask, coarse, tl = ep_info.get(ep, (idx2coarse.get(0, "do the task"), None, []))
        s_len = src_len.get(ep)
        m_len = ma2_len.get(ep)
        s_end = (s_len - 1) / FPS if s_len else float("nan")
        m_end = (m_len - 1) / FPS if m_len else float("nan")
        aligned = ep in src_len and ep in ma2_len and s_len == m_len and abs(s_end - m_end) < (1.0 / FPS)
        if not aligned:
            n_mismatch += 1
            if n_mismatch <= 20:
                errors.append(f"ep {ep}: src_len={s_len} ma2_len={m_len} (end {s_end:.3f} vs {m_end:.3f})")
        if coarse is not None and gtask != coarse:
            n_coarse_mismatch += 1
        rows.append(
            dict(
                episode_index=ep,
                global_task=gtask,
                timeline=json.dumps([{"timestamp": t, "subtask": c} for t, c in tl], ensure_ascii=False),
                source_num_frames=s_len,
                source_end_timestamp=s_end,
                ma2_num_frames=m_len,
                ma2_end_timestamp=m_end,
                alignment_ok=bool(aligned),
            )
        )

    if n_coarse_mismatch:
        print(
            f"      NOTE: global_task != coarse task for {n_coarse_mismatch} eps "
            f"(using persistent t=0 entry as global; non-fatal).",
            flush=True,
        )

    if errors:
        print("\n*** ALIGNMENT FAILED — refusing to write sidecar ***", flush=True)
        for e in errors[:40]:
            print("   -", e, flush=True)
        raise SystemExit(1)
    print(f"      OK: {len(rows)} episodes aligned (len + end-timestamp).", flush=True)

    # ------------------------------------------------------------------ #
    print("[4/6] building sub-task vocab (timeline entries after t=0) ...", flush=True)
    subtasks = set()
    for ep in eps_iter:
        _, _, tl = ep_info.get(ep, (None, None, []))
        for _, c in tl[1:]:
            subtasks.add(c)
    vocab = sorted(subtasks)
    print(f"      {len(vocab)} distinct sub-tasks", flush=True)

    # ------------------------------------------------------------------ #
    if not args.no_token_check:
        print("[5/6] CLIP token-length check (persistent template <= 77) ...", flush=True)
        try:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch16")
            globals_set = sorted({r["global_task"] for r in rows})
            worst, worst_txt = 0, ""
            for g in globals_set:
                for s in vocab:
                    txt = compose_text(g, s, with_subtask=True)
                    n = len(tok(txt, add_special_tokens=True)["input_ids"])
                    if n > worst:
                        worst, worst_txt = n, txt
            print(f"      max composed tokens = {worst}  e.g. {worst_txt!r}", flush=True)
            if worst > 77:
                print("      WARNING: exceeds 77; wrapper will truncate the GLOBAL prefix.", flush=True)
        except Exception as exc:
            print(f"      (skipped token check: {exc})", flush=True)
    else:
        print("[5/6] token check skipped (--no-token-check)", flush=True)

    # ------------------------------------------------------------------ #
    print("[6/6] writing sidecar + split ...", flush=True)
    df = pd.DataFrame(rows)
    lp_path = os.path.join(out_dir, "episode_lang.parquet")
    df.to_parquet(lp_path, index=False)
    with open(os.path.join(out_dir, "subtask_vocab_hiw.json"), "w") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    # fixed 95/5 episode split (only over aligned episodes)
    aligned_eps = sorted(int(r["episode_index"]) for r in rows if r["alignment_ok"])
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(aligned_eps)
    n_val = max(1, int(round(len(perm) * args.val_frac)))
    val = sorted(int(x) for x in perm[:n_val])
    train = sorted(int(x) for x in perm[n_val:])
    with open(os.path.abspath(args.split_out), "w") as f:
        json.dump(
            dict(
                seed=args.seed,
                val_frac=args.val_frac,
                n_train=len(train),
                n_val=len(val),
                train=train,
                val=val,
            ),
            f,
        )
    print(f"      wrote {lp_path}  ({len(df)} eps)", flush=True)
    print(f"      wrote subtask_vocab_hiw.json  ({len(vocab)} sub-tasks)", flush=True)
    print(f"      wrote split  train={len(train)} val={len(val)} (seed={args.seed})", flush=True)
    print("DONE.", flush=True)


if __name__ == "__main__":
    main()
