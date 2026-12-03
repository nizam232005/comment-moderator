"""
FINAL EVALUATION on the locked 15% TEST split (n = 23,936).

Everything is frozen from validation (V2/V3):
  - Model: models/v3_calibrated.joblib (isotonic calibration, low=0.05, high=0.80, thr=0.42)
  - Prompt: V1 SYSTEM_PROMPT (winner of the V4 validation A/B test)
  - No thresholds or prompts may be tuned after seeing these numbers.

Usage:
  1. Collect 300 uncertain-band LLM answers on the test split (resumable):
       python src/final_test_evaluate.py --collect
  2. Print/save final test report anytime (offline baseline + collected LLM results):
       python src/final_test_evaluate.py

Writes:
  - results/final_test_sample.json       (fixed 300-comment test sample, ids only)
  - results/final_test_llm_answers.jsonl (resumable LLM answers, ids only)
  - results/final_test_results.json      (final locked test metrics & ablation)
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
from v1_evaluate import BOOT_SEED, counts, group_scores, print_row  # noqa: E402
from v1_llm_baseline import (  # noqa: E402
    DAILY_CAP,
    MIN_SECONDS_BETWEEN_CALLS,
    MODEL_ID,
    PRICE_IN_PER_M,
    PRICE_OUT_PER_M,
)
from v2_evaluate import routing_stats_from_counts, stratified_ablation_scores  # noqa: E402
from v2_pipeline import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    CommentModerator,
    call_llm,
    load_env_file,
    make_llm_client,
)

TEST_MANIFEST_PATH = RESULTS_DIR / "final_test_sample.json"
TEST_ANSWERS_PATH = RESULTS_DIR / "final_test_llm_answers.jsonl"
FINAL_RESULTS_PATH = RESULTS_DIR / "final_test_results.json"

DEFAULT_N_UNCERTAIN = 300


def load_test_frame(mod: CommentModerator) -> pd.DataFrame:
    """Load ONLY the 15% held-out test split and attach frozen classifier probabilities."""
    texts, y, splits = load_splits()
    test_idx = splits["test"]
    test_texts = texts.iloc[test_idx]
    test_labels = y.iloc[test_idx]
    probs = mod.score_batch(test_texts)
    return pd.DataFrame(
        {
            "text": test_texts.values,
            "label": test_labels.values,
            "classifier_prob": probs,
        },
        index=test_texts.index,
    )


def build_test_manifest(
    test_df: pd.DataFrame, mod: CommentModerator, n_uncertain: int = DEFAULT_N_UNCERTAIN
) -> list[dict]:
    """Create or load the fixed 300-comment uncertain-band sample from the test split."""
    if TEST_MANIFEST_PATH.exists():
        return json.loads(TEST_MANIFEST_PATH.read_text())

    pool = test_df[(test_df.classifier_prob > mod.low) & (test_df.classifier_prob < mod.high)]
    rng = np.random.default_rng(SEED + 99)
    chosen = rng.choice(pool.index.values, size=min(n_uncertain, len(pool)), replace=False)

    manifest = [
        {
            "id": int(i),
            "group": "uncertain",
            "label": int(test_df.loc[i, "label"]),
            "classifier_prob": round(float(test_df.loc[i, "classifier_prob"]), 6),
        }
        for i in chosen
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    TEST_MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))
    print(f"Created final test sample manifest: {len(manifest)} uncertain -> {TEST_MANIFEST_PATH}")
    return manifest


def load_saved_test_answers() -> pd.DataFrame:
    if not TEST_ANSWERS_PATH.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in TEST_ANSWERS_PATH.read_text().splitlines() if l.strip()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates("id", keep="last")


def collect_test_answers(test_df: pd.DataFrame, manifest: list[dict], daily_cap: int = DAILY_CAP):
    """Resumable LLM collection on the fixed test sample."""
    load_env_file()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY in your environment or .env file before running --collect.")

    saved = load_saved_test_answers()
    done = set(saved["id"].astype(int).tolist()) if len(saved) else set()
    todo = [m for m in manifest if m["id"] not in done]
    print(f"Test sample: {len(manifest)} | already done: {len(done)} | remaining: {len(todo)}")
    if not todo:
        print("All test LLM answers already collected.")
        return

    client = make_llm_client()
    RESULTS_DIR.mkdir(exist_ok=True)
    calls = 0
    done_before = len(manifest) - len(todo)
    last_call = 0.0

    def refresh_client():
        nonlocal client
        client = make_llm_client()
        return client

    with TEST_ANSWERS_PATH.open("a") as f:
        for m in todo:
            if calls >= daily_cap:
                print(f"Reached cap of {daily_cap} calls. Re-run later to resume.", flush=True)
                break

            wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            last_call = time.time()
            calls += 1

            result = call_llm(client, test_df.loc[m["id"], "text"], reset_client=refresh_client)
            if result is None:
                print("Stopping: API kept failing (quota or network). Re-run later.", flush=True)
                break

            record = {"id": m["id"], "group": "uncertain", "model": MODEL_ID, **result}
            f.write(json.dumps(record) + "\n")
            f.flush()

            if calls % 10 == 0 or calls == len(todo):
                now = time.strftime("%H:%M:%S")
                print(
                    f"  [{now}] {done_before + calls}/{len(manifest)} done "
                    f"({calls} this session, last {result['latency_s']:.1f}s)",
                    flush=True,
                )


def evaluate_full_test_offline(test_df: pd.DataFrame, mod: CommentModerator) -> dict:
    """Offline evaluation across all 23,936 held-out test comments."""
    y = test_df.label.values
    probs = test_df.classifier_prob.values

    clf_preds = (probs >= mod.decision_threshold).astype(int)
    offline_flagged = (probs > mod.low).astype(int)

    rng = np.random.default_rng(BOOT_SEED)
    clf_scores = group_scores(y, clf_preds, rng)
    offline_scores = group_scores(y, offline_flagged, rng)

    clf_route = routing_stats_from_counts(*counts(y, clf_preds))
    off_route = routing_stats_from_counts(*counts(y, offline_flagged))

    print(f"== Held-Out TEST Set (n={len(test_df):,}) — Offline Baselines ==")
    print_row("classifier only", clf_scores)
    print_row("router (no LLM)", offline_scores)
    print("\n== Traffic & Leak Rate (Full Test, Offline) ==")
    for title, rt in [("classifier only", clf_route), ("router (no LLM)", off_route)]:
        print(
            f"  {title:<18} allow={rt['auto_allow_share']:.1%} "
            f"(toxic leak {rt['allow_toxic_leak_rate']:.2%}) | "
            f"review={rt['review_share']:.1%} "
            f"(catches {rt['toxic_recall_into_review']:.1%} of all toxic)"
        )
    print()

    return {
        "n_test": int(len(test_df)),
        "classifier_only": {**clf_scores, "routing": clf_route},
        "router_no_llm": {**offline_scores, "routing": off_route},
    }


def evaluate_final_with_llm(
    test_df: pd.DataFrame, manifest: list[dict], mod: CommentModerator
) -> dict | None:
    """Final test ablation combining exact non-escalated test comments + LLM test sample."""
    answers = load_saved_test_answers()
    if len(answers) == 0:
        return None

    man_df = pd.DataFrame(manifest)[["id", "label", "classifier_prob"]]
    ans = answers.copy()
    ans["id"] = ans["id"].astype(int)
    df = man_df.merge(ans, on="id", how="inner")
    if len(df) == 0:
        return None

    if len(df) < len(manifest):
        print(
            f"NOTE: {len(df)}/{len(manifest)} test LLM answers collected so far "
            "(preliminary until 300/300 finish).\n"
        )

    df["clf_pred"] = (df.classifier_prob >= mod.decision_threshold).astype(int)
    df["llm_pred"] = np.where(df.verdict == "not_toxic", 0, 1)
    df["no_llm_pred"] = 1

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
        for r in df.itertuples()
    ]
    df["v2_action"] = [d["action"] for d in v2_decisions]
    df["v2_stage"] = [d["stage"] for d in v2_decisions]
    df["v2_pred"] = (df.v2_action != "allow").astype(int)

    esc_mask = (test_df.classifier_prob > mod.low) & (test_df.classifier_prob < mod.high)
    rest_df = test_df[~esc_mask]
    rest_clf = (rest_df.classifier_prob >= mod.decision_threshold).astype(int).values
    rest_router = (rest_df.classifier_prob > mod.low).astype(int).values

    n_esc_pop = int(esc_mask.sum())
    n_rest_pop = int(len(rest_df))
    share_esc = n_esc_pop / len(test_df)

    rng = np.random.default_rng(BOOT_SEED)
    uncertain_only = {
        "n": int(len(df)),
        "n_toxic": int(df.label.sum()),
        "classifier": group_scores(df.label.values, df.clf_pred.values, rng),
        "llm": group_scores(df.label.values, df.llm_pred.values, rng),
        "hybrid_v2": group_scores(df.label.values, df.v2_pred.values, rng),
    }

    print(
        f"== TEST Uncertain Band Only (n={len(df)}, truly toxic={int(df.label.sum())}) =="
    )
    print_row("classifier", uncertain_only["classifier"])
    print_row("LLM", uncertain_only["llm"])
    print_row("hybrid V2", uncertain_only["hybrid_v2"])
    print()

    strata = [
        {
            "y": df.label.values,
            "clf": df.clf_pred.values,
            "no_llm": df.no_llm_pred.values,
            "hybrid_simple": df.llm_pred.values,
            "hybrid_v2": df.v2_pred.values,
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

    df["cost"] = (
        df.input_tokens / 1e6 * PRICE_IN_PER_M + df.output_tokens / 1e6 * PRICE_OUT_PER_M
    )
    hybrid_cost_1k = float(share_esc * df.cost.mean() * 1000)

    print("== FINAL TEST Ablation (exact outside band + LLM sample inside band) ==")
    labels = [
        ("classifier only", "clf"),
        ("router (no LLM)", "no_llm"),
        ("hybrid (simple)", "hybrid_simple"),
        ("hybrid V2 (full)", "hybrid_v2"),
    ]
    for title, key in labels:
        print_row(title, ablation[key])

    print("\n== FINAL TEST Traffic & Leak Rate Breakdown ==")
    for title, key in labels:
        rt = ablation[key]["routing"]
        print(
            f"  {title:<18} allow={rt['auto_allow_share']:.1%} "
            f"(toxic leak {rt['allow_toxic_leak_rate']:.2%}) | "
            f"review={rt['review_share']:.1%} "
            f"(catches {rt['toxic_recall_into_review']:.1%} of all toxic)"
        )

    print(
        f"\n  LLM called on {share_esc:.1%} of test traffic (~{share_esc * 1000:.0f} calls/1,000) "
        f"| est. cost/1,000: ${hybrid_cost_1k:.3f}"
    )
    print(
        f"  LLM latency: median {df.latency_s.median():.2f}s, "
        f"p95 {df.latency_s.quantile(0.95):.2f}s, mean {df.latency_s.mean():.2f}s"
    )
    print(f"  Uncertain-band stage breakdown: {df.v2_stage.value_counts().to_dict()}\n")

    return {
        "n_uncertain_evaluated": int(len(df)),
        "n_manifest": int(len(manifest)),
        "complete": len(df) == len(manifest),
        "share_escalated": share_esc,
        "uncertain_band_only": uncertain_only,
        "stratified_ablation": ablation,
        "v2_stage_counts_uncertain": df.v2_stage.value_counts().to_dict(),
        "hybrid_cost_per_1000": hybrid_cost_1k,
        "llm_latency": {
            "median_s": float(df.latency_s.median()),
            "p95_s": float(df.latency_s.quantile(0.95)),
            "mean_s": float(df.latency_s.mean()),
        },
    }


def main():
    ap = argparse.ArgumentParser(description="Final locked evaluation on the 15% test split.")
    ap.add_argument("--collect", action="store_true", help="Collect LLM answers on test sample")
    ap.add_argument("--daily-cap", type=int, default=DAILY_CAP, help="Max LLM calls this run")
    ap.add_argument("--n-uncertain", type=int, default=DEFAULT_N_UNCERTAIN)
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    mod = CommentModerator(model_path=args.model_path, use_llm=False)
    test_df = load_test_frame(mod)
    manifest = build_test_manifest(test_df, mod, n_uncertain=args.n_uncertain)

    if args.collect:
        collect_test_answers(test_df, manifest, daily_cap=args.daily_cap)

    offline = evaluate_full_test_offline(test_df, mod)
    llm_results = evaluate_final_with_llm(test_df, manifest, mod)
    if llm_results is None:
        print(
            "No test LLM answers collected yet. "
            "Run `python src/final_test_evaluate.py --collect` to finish the final evaluation."
        )

    RESULTS_DIR.mkdir(exist_ok=True)
    payload = {
        "evaluated_on": "test",
        "model": MODEL_ID,
        "prompt_version": "v1",
        "router_config": {
            "low": mod.low,
            "high": mod.high,
            "decision_threshold": mod.decision_threshold,
            "calibration_method": mod.calibration_method,
        },
        "offline_full_test": offline,
        "llm_sample_test": llm_results,
    }
    FINAL_RESULTS_PATH.write_text(json.dumps(payload, indent=2, default=float))
    print(f"Saved -> {FINAL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
