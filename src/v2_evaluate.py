"""
V2 evaluation & ablation script on the 15% VALIDATION split (test stays untouched).

To save LLM quota, `--collect` defaults to sampling 300 comments ONLY from the
uncertain band (low < prob < high, ~17.7% of traffic), because the hybrid
pipeline never calls the LLM outside that band. We combine the LLM results on
that sample with the exact classifier outputs on the remaining 82.3% of
validation comments to compute the full-traffic ablation.

Modes:
  1. Offline baseline ablation (runs immediately with zero LLM quota):
       python src/v2_evaluate.py
  2. Collect 300 uncertain-band LLM answers (resumable; ~22 min in one run):
       python src/v2_evaluate.py --collect
  3. Re-run after collecting (or partially collecting) to see the full ablation:
       python src/v2_evaluate.py

Writes:
  - results/v2_val_sample.json        (fixed validation sample manifest, ids only)
  - results/v2_val_llm_answers.jsonl  (resumable LLM answers, ids only)
  - results/v2_ablation.json          (ablation metrics + traffic breakdown)
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from split_data import load_splits  # noqa: E402
from v0_baseline import RESULTS_DIR, SEED  # noqa: E402
from v1_evaluate import (  # noqa: E402
    BOOT_SEED,
    N_BOOT,
    ci,
    counts,
    group_scores,
    print_row,
    scores_from_counts,
)
from v1_llm_baseline import (  # noqa: E402
    DAILY_CAP,
    MIN_SECONDS_BETWEEN_CALLS,
    MODEL_ID,
    PRICE_IN_PER_M,
    PRICE_OUT_PER_M,
)
from v2_pipeline import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    CommentModerator,
    call_llm,
    load_env_file,
    make_llm_client,
)

VAL_MANIFEST_PATH = RESULTS_DIR / "v2_val_sample.json"
VAL_ANSWERS_PATH = RESULTS_DIR / "v2_val_llm_answers.jsonl"
ABLATION_PATH = RESULTS_DIR / "v2_ablation.json"

DEFAULT_N_RANDOM = 0
DEFAULT_N_UNCERTAIN = 300


def load_val_frame(mod: CommentModerator) -> pd.DataFrame:
    """Load the 15% validation split and attach calibrated classifier probabilities."""
    texts, y, splits = load_splits()
    val_idx = splits["val"]
    val_texts = texts.iloc[val_idx]
    val_labels = y.iloc[val_idx]
    probs = mod.score_batch(val_texts)
    return pd.DataFrame(
        {
            "text": val_texts.values,
            "label": val_labels.values,
            "classifier_prob": probs,
        },
        index=val_texts.index,
    )


def load_saved_answers() -> pd.DataFrame:
    """Load deduplicated LLM answers from VAL_ANSWERS_PATH if present."""
    if not VAL_ANSWERS_PATH.exists():
        return pd.DataFrame()
    raw = [json.loads(l) for l in VAL_ANSWERS_PATH.read_text().splitlines() if l.strip()]
    if not raw:
        return pd.DataFrame()
    return pd.DataFrame(raw).drop_duplicates("id", keep="last")


def build_val_manifest(
    val_df: pd.DataFrame,
    mod: CommentModerator,
    n_random: int = DEFAULT_N_RANDOM,
    n_uncertain: int = DEFAULT_N_UNCERTAIN,
    rebuild: bool = False,
) -> list[dict]:
    """Create or load a fixed validation sample, preserving any already-collected uncertain IDs."""
    if VAL_MANIFEST_PATH.exists() and not rebuild:
        return json.loads(VAL_MANIFEST_PATH.read_text())

    rng = np.random.default_rng(SEED)
    random_ids = (
        rng.choice(val_df.index.values, size=min(n_random, len(val_df)), replace=False)
        if n_random > 0
        else np.array([], dtype=int)
    )

    uncertain_pool = val_df[
        (val_df.classifier_prob > mod.low)
        & (val_df.classifier_prob < mod.high)
        & ~val_df.index.isin(random_ids)
    ]

    # Reuse any uncertain-band IDs we already paid quota for in VAL_ANSWERS_PATH.
    saved = load_saved_answers()
    kept_ids = []
    if len(saved) > 0:
        valid_set = set(uncertain_pool.index.values)
        kept_ids = [int(i) for i in saved["id"].tolist() if int(i) in valid_set][:n_uncertain]

    needed = max(0, n_uncertain - len(kept_ids))
    remaining_pool = uncertain_pool[~uncertain_pool.index.isin(kept_ids)]
    extra_ids = (
        rng.choice(
            remaining_pool.index.values,
            size=min(needed, len(remaining_pool)),
            replace=False,
        ).tolist()
        if needed > 0
        else []
    )
    uncertain_ids = kept_ids + [int(i) for i in extra_ids]

    def make_rows(ids, group):
        return [
            {
                "id": int(i),
                "group": group,
                "label": int(val_df.loc[i, "label"]),
                "classifier_prob": round(float(val_df.loc[i, "classifier_prob"]), 6),
            }
            for i in ids
        ]

    r = make_rows(random_ids, "random")
    u = make_rows(uncertain_ids, "uncertain")
    manifest = [x for pair in zip(r, u) for x in pair] + r[len(u) :] + u[len(r) :]

    RESULTS_DIR.mkdir(exist_ok=True)
    VAL_MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))
    print(
        f"Saved validation sample manifest: {len(r)} random + {len(u)} uncertain "
        f"(reused {len(kept_ids)} collected) -> {VAL_MANIFEST_PATH}"
    )
    return manifest


def collect_llm_answers(val_df: pd.DataFrame, manifest: list[dict], daily_cap: int = DAILY_CAP):
    """Resumable LLM collection on the fixed validation sample."""
    load_env_file()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY in your environment or .env file before running --collect.")

    saved = load_saved_answers()
    done = set(saved["id"].astype(int).tolist()) if len(saved) else set()
    todo = [m for m in manifest if m["id"] not in done]
    print(f"Validation sample: {len(manifest)} | already done: {len(done)} | remaining: {len(todo)}")
    if not todo:
        print("All validation LLM answers already collected.")
        return

    client = make_llm_client()
    RESULTS_DIR.mkdir(exist_ok=True)
    calls = 0
    done_in_manifest = len(manifest) - len(todo)
    last_call = 0.0

    def refresh_client():
        nonlocal client
        client = make_llm_client()
        return client

    with VAL_ANSWERS_PATH.open("a") as f:
        for m in todo:
            if calls >= daily_cap:
                print(f"Reached cap of {daily_cap} calls. Re-run later to resume.", flush=True)
                break

            wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            last_call = time.time()
            calls += 1

            result = call_llm(client, val_df.loc[m["id"], "text"], reset_client=refresh_client)
            if result is None:
                print("Stopping: API kept failing (likely quota limit or network down). Re-run later.", flush=True)
                break

            record = {"id": m["id"], "group": m["group"], "model": MODEL_ID, **result}
            f.write(json.dumps(record) + "\n")
            f.flush()

            if calls % 10 == 0 or calls == len(todo):
                now = time.strftime("%H:%M:%S")
                total_done = done_in_manifest + calls
                print(
                    f"  [{now}] {total_done}/{len(manifest)} done "
                    f"({calls} this session, last {result['latency_s']:.1f}s)",
                    flush=True,
                )


def routing_stats_from_counts(tp: float, fp: float, fn: float, tn: float) -> dict:
    """Compute auto-allow share, toxic leak rate, and review workload from confusion counts."""
    total = tp + fp + fn + tn
    n_allow = fn + tn
    n_review = tp + fp
    n_toxic = tp + fn
    return {
        "auto_allow_share": round(float(n_allow / total), 4) if total else 0.0,
        "review_share": round(float(n_review / total), 4) if total else 0.0,
        "allow_toxic_leak_rate": round(float(fn / n_allow), 4) if n_allow else 0.0,
        "toxic_recall_into_review": round(float(tp / n_toxic), 4) if n_toxic else 0.0,
        "review_precision": round(float(tp / n_review), 4) if n_review else 0.0,
    }


def stratified_ablation_scores(strata: list[dict], names: list[str], rng) -> dict:
    """Stratified point + bootstrap CI + routing stats. Strata with exact=True are not resampled."""

    def point(sts):
        res = {}
        for nm in names:
            total = np.zeros(4)
            for s in sts:
                total += np.array(counts(s["y"], s[nm]), dtype=float) / len(s["y"]) * s["N"]
            res[nm] = {
                **scores_from_counts(*total),
                "routing": routing_stats_from_counts(*total),
            }
        return res

    base = point(strata)
    draws = {nm: {"f1": [], "recall": [], "precision": []} for nm in names}
    for _ in range(N_BOOT):
        resampled = []
        for s in strata:
            if s.get("exact"):
                resampled.append(s)
            else:
                idx = rng.integers(0, len(s["y"]), len(s["y"]))
                resampled.append(
                    {"y": s["y"][idx], "N": s["N"], **{nm: s[nm][idx] for nm in names}}
                )
        pt = point(resampled)
        for nm in names:
            for k in draws[nm]:
                draws[nm][k].append(pt[nm][k])
    for nm in names:
        for k in draws[nm]:
            base[nm][f"{k}_ci"] = ci(draws[nm][k])
    return base


def evaluate_full_validation_offline(val_df: pd.DataFrame, mod: CommentModerator) -> dict:
    """Evaluate classifier-only and router (no LLM) on all 23,936 validation comments."""
    y = val_df.label.values
    probs = val_df.classifier_prob.values

    clf_preds = (probs >= mod.decision_threshold).astype(int)
    offline_flagged = (probs > mod.low).astype(int)

    rng = np.random.default_rng(BOOT_SEED)
    clf_scores = group_scores(y, clf_preds, rng)
    offline_scores = group_scores(y, offline_flagged, rng)

    clf_route = routing_stats_from_counts(*counts(y, clf_preds))
    off_route = routing_stats_from_counts(*counts(y, offline_flagged))

    print("== Full Validation Set (n=23,936) — Offline Ablation (no LLM) ==")
    print_row("classifier only", clf_scores)
    print_row("router (no LLM)", offline_scores)
    print("\n== Traffic & Safety Breakdown (Full Validation) ==")
    for label, stats in [("classifier only", clf_route), ("router (no LLM)", off_route)]:
        print(
            f"  {label:<18} allow={stats['auto_allow_share']:.1%} "
            f"(toxic leak {stats['allow_toxic_leak_rate']:.2%}) | "
            f"review={stats['review_share']:.1%} "
            f"(catches {stats['toxic_recall_into_review']:.1%} of all toxic)"
        )
    print()

    return {
        "n_val": int(len(val_df)),
        "classifier_only": {**clf_scores, "routing": clf_route},
        "router_no_llm": {**offline_scores, "routing": off_route},
    }


def evaluate_with_llm(val_df: pd.DataFrame, mod: CommentModerator) -> dict | None:
    """Combine sampled uncertain-band LLM answers with exact non-escalated val population."""
    answers = load_saved_answers()
    if len(answers) == 0:
        return None

    manifest_ids = None
    if VAL_MANIFEST_PATH.exists():
        manifest = pd.DataFrame(json.loads(VAL_MANIFEST_PATH.read_text()))
        manifest_ids = set(manifest["id"].astype(int).tolist())

    # Join directly against val_df so any collected val answer is usable even after shrinking manifest.
    val_meta = val_df[["label", "classifier_prob"]].copy()
    val_meta["id"] = val_meta.index.astype(int)
    ans = answers.copy()
    ans["id"] = ans["id"].astype(int)
    df = val_meta.merge(ans, on="id", how="inner")
    if len(df) == 0:
        return None

    df["escalated"] = (df.classifier_prob > mod.low) & (df.classifier_prob < mod.high)
    esc_df = df[df.escalated].copy()
    if len(esc_df) == 0:
        return None

    esc_df["clf_pred"] = (esc_df.classifier_prob >= mod.decision_threshold).astype(int)
    esc_df["llm_pred"] = np.where(esc_df.verdict == "not_toxic", 0, 1)
    esc_df["no_llm_pred"] = 1  # everything in uncertain band goes to review without LLM

    v2_decisions = [
        mod.decide_from_outputs(
            r.classifier_prob,
            {
                "verdict": r.verdict,
                "reason": r.reason,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "latency_s": r.latency_s,
            },
        )
        for r in esc_df.itertuples()
    ]
    esc_df["v2_action"] = [d["action"] for d in v2_decisions]
    esc_df["v2_stage"] = [d["stage"] for d in v2_decisions]
    esc_df["v2_pred"] = (esc_df.v2_action != "allow").astype(int)

    # Exact non-escalated validation population (82.3% of val where LLM is never called)
    val_esc_mask = (val_df.classifier_prob > mod.low) & (val_df.classifier_prob < mod.high)
    rest_df = val_df[~val_esc_mask]
    rest_clf = (rest_df.classifier_prob >= mod.decision_threshold).astype(int).values
    rest_router = (rest_df.classifier_prob > mod.low).astype(int).values

    n_esc_pop = int(val_esc_mask.sum())
    n_rest_pop = int(len(rest_df))
    share_esc = n_esc_pop / len(val_df)

    # 1. Uncertain band only (head-to-head on the hard cases)
    rng = np.random.default_rng(BOOT_SEED)
    uncertain_only = {
        "n": int(len(esc_df)),
        "n_toxic": int(esc_df.label.sum()),
        "classifier": group_scores(esc_df.label.values, esc_df.clf_pred.values, rng),
        "llm": group_scores(esc_df.label.values, esc_df.llm_pred.values, rng),
        "hybrid_v2": group_scores(esc_df.label.values, esc_df.v2_pred.values, rng),
    }

    print(
        f"== Uncertain Band Only (n={len(esc_df)}, truly toxic={int(esc_df.label.sum())}) =="
    )
    print_row("classifier", uncertain_only["classifier"])
    print_row("LLM", uncertain_only["llm"])
    print_row("hybrid V2", uncertain_only["hybrid_v2"])
    print()

    # 2. Full-traffic ablation (exact non-escalated stratum + bootstrapped uncertain sample)
    strata = [
        {
            "y": esc_df.label.values,
            "clf": esc_df.clf_pred.values,
            "no_llm": esc_df.no_llm_pred.values,
            "hybrid_simple": esc_df.llm_pred.values,
            "hybrid_v2": esc_df.v2_pred.values,
            "N": n_esc_pop,
            "exact": False,
        },
        {
            "y": rest_df.label.values,
            "clf": rest_clf,
            "no_llm": rest_router,
            "hybrid_simple": rest_router,
            "hybrid_v2": rest_router,
            "N": n_rest_pop,
            "exact": True,
        },
    ]
    ablation = stratified_ablation_scores(
        strata, ["clf", "no_llm", "hybrid_simple", "hybrid_v2"], rng
    )

    esc_df["cost"] = (
        esc_df.input_tokens / 1e6 * PRICE_IN_PER_M + esc_df.output_tokens / 1e6 * PRICE_OUT_PER_M
    )
    hybrid_cost_1k = float(share_esc * esc_df.cost.mean() * 1000)

    print("== Full Validation Ablation (exact outside band + LLM sample inside band) ==")
    labels = [
        ("classifier only", "clf"),
        ("router (no LLM)", "no_llm"),
        ("hybrid (simple)", "hybrid_simple"),
        ("hybrid V2 (full)", "hybrid_v2"),
    ]
    for title, key in labels:
        print_row(title, ablation[key])

    print("\n== Traffic & Leak Rate Breakdown (with LLM) ==")
    for title, key in labels:
        rt = ablation[key]["routing"]
        print(
            f"  {title:<18} allow={rt['auto_allow_share']:.1%} "
            f"(toxic leak {rt['allow_toxic_leak_rate']:.2%}) | "
            f"review={rt['review_share']:.1%} "
            f"(catches {rt['toxic_recall_into_review']:.1%} of all toxic)"
        )
    print(
        f"\n  LLM called on {share_esc:.1%} of traffic (~{share_esc * 1000:.0f} calls/1,000) "
        f"| est. cost/1,000: ${hybrid_cost_1k:.3f}"
    )
    print(f"  Uncertain-band stage breakdown: {esc_df.v2_stage.value_counts().to_dict()}\n")

    return {
        "n_uncertain_evaluated": int(len(esc_df)),
        "n_manifest": int(len(manifest_ids)) if manifest_ids else int(len(esc_df)),
        "share_escalated": share_esc,
        "uncertain_band_only": uncertain_only,
        "stratified_ablation": ablation,
        "v2_stage_counts_uncertain": esc_df.v2_stage.value_counts().to_dict(),
        "hybrid_cost_per_1000": hybrid_cost_1k,
    }


def main():
    ap = argparse.ArgumentParser(description="Evaluate the V2 pipeline on the validation split.")
    ap.add_argument("--collect", action="store_true", help="Collect LLM answers on val sample")
    ap.add_argument("--rebuild-sample", action="store_true", help="Rebuild v2_val_sample.json")
    ap.add_argument("--daily-cap", type=int, default=DAILY_CAP, help="Max LLM calls this run")
    ap.add_argument("--n-random", type=int, default=DEFAULT_N_RANDOM)
    ap.add_argument("--n-uncertain", type=int, default=DEFAULT_N_UNCERTAIN)
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    mod = CommentModerator(model_path=args.model_path, use_llm=False)
    val_df = load_val_frame(mod)

    if args.rebuild_sample or (args.collect and not VAL_MANIFEST_PATH.exists()):
        manifest = build_val_manifest(
            val_df,
            mod,
            n_random=args.n_random,
            n_uncertain=args.n_uncertain,
            rebuild=args.rebuild_sample,
        )
    elif VAL_MANIFEST_PATH.exists():
        manifest = json.loads(VAL_MANIFEST_PATH.read_text())
    else:
        manifest = []

    if args.collect:
        collect_llm_answers(val_df, manifest, daily_cap=args.daily_cap)

    offline = evaluate_full_validation_offline(val_df, mod)
    llm_ablation = evaluate_with_llm(val_df, mod)
    if llm_ablation is None:
        print(
            "No validation LLM answers collected yet. "
            "Run `python src/v2_evaluate.py --collect` when ready to add LLM rows to the ablation."
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "evaluated_on": "val",
        "test_split_untouched": True,
        "router_config": {
            "low": mod.low,
            "high": mod.high,
            "decision_threshold": mod.decision_threshold,
            "calibration_method": mod.calibration_method,
        },
        "offline_full_val": offline,
        "llm_sample_ablation": llm_ablation,
    }
    ABLATION_PATH.write_text(json.dumps(payload, indent=2, default=float))
    print(f"Saved -> {ABLATION_PATH}")


if __name__ == "__main__":
    main()
