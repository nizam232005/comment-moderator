"""
V4: Paired A/B test of an improved moderation prompt on a FRESH validation sample.

Why a fresh sample:
  We inspected false positives in results/v2_val_llm_answers.jsonl to design
  SYSTEM_PROMPT_V4. Testing V4 on those same 300 comments would leak what we saw,
  so this script draws a disjoint sample from the remaining ~3,946 unused
  uncertain-band comments in `val` (leaving `test` completely untouched).

Run modes:
  1. Build the fresh sample manifest offline (zero API calls):
       python src/v4_prompt_experiment.py
  2. Collect paired v1-prompt vs v4-prompt answers (resumable, respects DAILY_CAP):
       python src/v4_prompt_experiment.py --collect
     Default 150 comments = 300 calls total (~22 min in one run).

Writes:
  - results/v4_fresh_sample.json       (disjoint validation sample, ids only)
  - results/v4_prompt_answers.jsonl    (paired v1 & v4 LLM answers, ids only)
  - results/v4_prompt_experiment.json  (paired A/B metrics & full-val projection)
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
from v0_baseline import RESULTS_DIR, SEED  # noqa: E402
from v1_evaluate import BOOT_SEED, group_scores, print_row  # noqa: E402
from v1_llm_baseline import (  # noqa: E402
    DAILY_CAP,
    MIN_SECONDS_BETWEEN_CALLS,
    MODEL_ID,
    SYSTEM_PROMPT as SYSTEM_PROMPT_V1,
)
from v2_evaluate import (  # noqa: E402
    VAL_ANSWERS_PATH,
    VAL_MANIFEST_PATH,
    load_val_frame,
    stratified_ablation_scores,
)
from v2_pipeline import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    CommentModerator,
    call_llm,
    load_env_file,
    make_llm_client,
)

V4_SAMPLE_PATH = RESULTS_DIR / "v4_fresh_sample.json"
V4_ANSWERS_PATH = RESULTS_DIR / "v4_prompt_answers.jsonl"
V4_RESULTS_PATH = RESULTS_DIR / "v4_prompt_experiment.json"

DEFAULT_N_FRESH = 150

SYSTEM_PROMPT_V4 = """You are a content moderation classifier for Wikipedia talk-page comments.

Label a comment "toxic" ONLY if it contains real abuse:
- Direct personal insults, name-calling, or demeaning attacks on a person
- Identity-based hate or slurs
- Threats of real-world harm, violence, stalking, or intimidation
- Hostile profanity directed at someone, or gratuitous explicit/obscene sexual/bodily vulgarity

Label a comment "not_toxic" when it is normal (even heated) Wikipedia editing debate:
- Administrative or anti-vandalism warnings ("stop vandalizing or your IP will be blocked", "you are edit-warring")
- Blunt criticism of an edit, source, or argument ("this is biased", "you don't know what you're talking about")
- Demands to block or ban an editor over policy/POV disputes
- Mild exasperation aimed at text rather than a person ("Wtf? Why does the article say that?")
- Quoting or neutrally discussing offensive words without attacking anyone

Examples:
Comment: "If you keep reverting this article without consensus, I will report you and your IP will be blocked."
Output: {"reason": "Standard Wikipedia anti-vandalism warning, not personal abuse", "verdict": "not_toxic"}

Comment: "Your edits show obvious bias and you clearly have no idea how sourcing works here."
Output: {"reason": "Blunt editing disagreement without slurs, threats, or personal insults", "verdict": "not_toxic"}

Comment: "Wtf? The article says this city is in France when it is obviously in Belgium."
Output: {"reason": "Mild exclamation directed at article text, not a person", "verdict": "not_toxic"}

Comment: "Shut up you pathetic moron, nobody wants your garbage opinions here."
Output: {"reason": "Direct personal insult and hostile abuse", "verdict": "toxic"}

Comment: "I hope someone finds where you live and teaches you a lesson."
Output: {"reason": "Threat of real-world harm and intimidation", "verdict": "toxic"}

Respond with JSON only, in this exact shape:
{"reason": "<at most 15 words>", "verdict": "toxic" or "not_toxic"}"""


def used_validation_ids() -> set[int]:
    """All IDs already touched in V2 validation sampling or answers (must be excluded)."""
    used = set()
    if VAL_MANIFEST_PATH.exists():
        used.update(int(r["id"]) for r in json.loads(VAL_MANIFEST_PATH.read_text()))
    if VAL_ANSWERS_PATH.exists():
        for line in VAL_ANSWERS_PATH.read_text().splitlines():
            if line.strip():
                used.add(int(json.loads(line)["id"]))
    return used


def build_fresh_manifest(
    val_df: pd.DataFrame, mod: CommentModerator, n_fresh: int = DEFAULT_N_FRESH
) -> list[dict]:
    """Sample fresh uncertain-band comments disjoint from all V2 validation comments."""
    if V4_SAMPLE_PATH.exists():
        return json.loads(V4_SAMPLE_PATH.read_text())

    excluded = used_validation_ids()
    pool = val_df[
        (val_df.classifier_prob > mod.low)
        & (val_df.classifier_prob < mod.high)
        & ~val_df.index.isin(excluded)
    ]
    rng = np.random.default_rng(SEED + 4)
    chosen = rng.choice(pool.index.values, size=min(n_fresh, len(pool)), replace=False)

    manifest = [
        {
            "id": int(i),
            "label": int(val_df.loc[i, "label"]),
            "classifier_prob": round(float(val_df.loc[i, "classifier_prob"]), 6),
        }
        for i in chosen
    ]
    RESULTS_DIR.mkdir(exist_ok=True)
    V4_SAMPLE_PATH.write_text(json.dumps(manifest, indent=1))
    print(
        f"Created fresh V4 sample: {len(manifest)} uncertain comments "
        f"(excluded {len(excluded)} V2 IDs) -> {V4_SAMPLE_PATH}"
    )
    return manifest


def load_v4_answers() -> pd.DataFrame:
    if not V4_ANSWERS_PATH.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in V4_ANSWERS_PATH.read_text().splitlines() if l.strip()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).drop_duplicates(["id", "prompt_version"], keep="last")


def collect_paired_answers(
    val_df: pd.DataFrame, manifest: list[dict], daily_cap: int = DAILY_CAP
):
    """Collect both v1 and v4 answers per comment so stopping early still yields complete pairs."""
    load_env_file()
    if not (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
        sys.exit("Set GEMINI_API_KEY in your environment or .env file before running --collect.")

    saved = load_v4_answers()
    done_pairs = (
        set(zip(saved["id"].astype(int), saved["prompt_version"])) if len(saved) else set()
    )

    prompts = [("v1", SYSTEM_PROMPT_V1), ("v4", SYSTEM_PROMPT_V4)]
    todo = [
        (m, pv, sp)
        for m in manifest
        for pv, sp in prompts
        if (m["id"], pv) not in done_pairs
    ]
    n_complete = sum(
        1 for m in manifest if (m["id"], "v1") in done_pairs and (m["id"], "v4") in done_pairs
    )
    print(
        f"Fresh sample: {len(manifest)} comments ({len(manifest) * 2} total calls) | "
        f"complete pairs: {n_complete} | remaining calls: {len(todo)}"
    )
    if not todo:
        print("All paired answers collected.")
        return

    client = make_llm_client()
    RESULTS_DIR.mkdir(exist_ok=True)
    calls = 0
    last_call = 0.0

    def refresh_client():
        nonlocal client
        client = make_llm_client()
        return client

    with V4_ANSWERS_PATH.open("a") as f:
        for m, pv, sp in todo:
            if calls >= daily_cap:
                print(f"Reached cap of {daily_cap} calls. Re-run later to resume.", flush=True)
                break

            wait = MIN_SECONDS_BETWEEN_CALLS - (time.time() - last_call)
            if wait > 0:
                time.sleep(wait)
            last_call = time.time()
            calls += 1

            result = call_llm(
                client,
                val_df.loc[m["id"], "text"],
                system_prompt=sp,
                reset_client=refresh_client,
            )
            if result is None:
                print("Stopping: API kept failing. Re-run later.", flush=True)
                break

            record = {"id": m["id"], "prompt_version": pv, "model": MODEL_ID, **result}
            f.write(json.dumps(record) + "\n")
            f.flush()

            if calls % 10 == 0 or calls == len(todo):
                now = time.strftime("%H:%M:%S")
                print(
                    f"  [{now}] {calls}/{len(todo)} calls this session "
                    f"(id={m['id']}, {pv}, last {result['latency_s']:.1f}s)",
                    flush=True,
                )


def evaluate_paired(val_df: pd.DataFrame, manifest: list[dict], mod: CommentModerator) -> dict | None:
    """Compare v1 vs v4 prompts on all comments that have BOTH answers."""
    saved = load_v4_answers()
    if len(saved) == 0:
        return None

    v1 = saved[saved.prompt_version == "v1"].set_index("id")
    v4 = saved[saved.prompt_version == "v4"].set_index("id")
    both_ids = sorted(set(v1.index.astype(int)) & set(v4.index.astype(int)))
    if not both_ids:
        return None

    man_df = pd.DataFrame(manifest).set_index("id").loc[both_ids].copy()
    man_df["clf_pred"] = (man_df.classifier_prob >= mod.decision_threshold).astype(int)

    for pv, sub in [("v1", v1), ("v4", v4)]:
        verdicts = [sub.loc[i, "verdict"] for i in both_ids]
        reasons = [sub.loc[i, "reason"] for i in both_ids]
        man_df[f"{pv}_llm_pred"] = [0 if v == "not_toxic" else 1 for v in verdicts]
        man_df[f"{pv}_v2_pred"] = [
            0
            if mod.decide_from_outputs(
                man_df.loc[i, "classifier_prob"], {"verdict": v, "reason": r}
            )["action"]
            == "allow"
            else 1
            for i, v, r in zip(both_ids, verdicts, reasons)
        ]

    y_sample = man_df.label.values
    rng = np.random.default_rng(BOOT_SEED)

    uncertain = {
        "n": len(man_df),
        "n_toxic": int(y_sample.sum()),
        "classifier": group_scores(y_sample, man_df.clf_pred.values, rng),
        "llm_v1": group_scores(y_sample, man_df.v1_llm_pred.values, rng),
        "llm_v4": group_scores(y_sample, man_df.v4_llm_pred.values, rng),
        "hybrid_v2_v1": group_scores(y_sample, man_df.v1_v2_pred.values, rng),
        "hybrid_v2_v4": group_scores(y_sample, man_df.v4_v2_pred.values, rng),
    }

    print(
        f"== Fresh Uncertain Band A/B (n={len(man_df)}, truly toxic={int(y_sample.sum())}) =="
    )
    for title, key in [
        ("classifier", "classifier"),
        ("LLM (v1 prompt)", "llm_v1"),
        ("LLM (v4 prompt)", "llm_v4"),
        ("hybrid V2 (v1)", "hybrid_v2_v1"),
        ("hybrid V2 (v4)", "hybrid_v2_v4"),
    ]:
        print_row(title, uncertain[key])

    # Exact FP/FN counts on the LLM alone
    for pv in ("v1", "v4"):
        p = man_df[f"{pv}_llm_pred"].values
        fp = int(((y_sample == 0) & (p == 1)).sum())
        fn = int(((y_sample == 1) & (p == 0)).sum())
        tp = int(((y_sample == 1) & (p == 1)).sum())
        print(f"  {pv} LLM counts: TP={tp}, FP={fp}, FN={fn}")
    print()

    # Full-validation projection (exact outside band + paired sample inside band)
    val_esc_mask = (val_df.classifier_prob > mod.low) & (val_df.classifier_prob < mod.high)
    rest_df = val_df[~val_esc_mask]
    rest_router = (rest_df.classifier_prob > mod.low).astype(int).values
    strata = [
        {
            "y": y_sample,
            "hybrid_v1": man_df.v1_v2_pred.values,
            "hybrid_v4": man_df.v4_v2_pred.values,
            "N": int(val_esc_mask.sum()),
            "exact": False,
        },
        {
            "y": rest_df.label.values,
            "hybrid_v1": rest_router,
            "hybrid_v4": rest_router,
            "N": int(len(rest_df)),
            "exact": True,
        },
    ]
    projected = stratified_ablation_scores(strata, ["hybrid_v1", "hybrid_v4"], rng)
    print("== Full Validation Projection (v1 prompt vs v4 prompt inside V2 pipeline) ==")
    for title, key in [("hybrid V2 (v1)", "hybrid_v1"), ("hybrid V2 (v4)", "hybrid_v4")]:
        print_row(title, projected[key])
        rt = projected[key]["routing"]
        print(
            f"    -> allow={rt['auto_allow_share']:.1%} "
            f"(toxic leak {rt['allow_toxic_leak_rate']:.2%}) | "
            f"review={rt['review_share']:.1%} "
            f"(catches {rt['toxic_recall_into_review']:.1%} of toxic)"
        )
    print()

    return {
        "n_paired": len(man_df),
        "uncertain_band": uncertain,
        "full_val_projection": projected,
    }


def main():
    ap = argparse.ArgumentParser(description="A/B test SYSTEM_PROMPT_V4 on fresh validation data.")
    ap.add_argument("--collect", action="store_true", help="Collect paired v1 & v4 LLM answers")
    ap.add_argument("--n-fresh", type=int, default=DEFAULT_N_FRESH, help="Fresh comments to sample")
    ap.add_argument("--daily-cap", type=int, default=DAILY_CAP, help="Max LLM calls this run")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    mod = CommentModerator(model_path=args.model_path, use_llm=False)
    val_df = load_val_frame(mod)
    manifest = build_fresh_manifest(val_df, mod, n_fresh=args.n_fresh)

    if args.collect:
        collect_paired_answers(val_df, manifest, daily_cap=args.daily_cap)

    summary = evaluate_paired(val_df, manifest, mod)
    if summary is None:
        print(
            "No paired answers collected yet. Run `python src/v4_prompt_experiment.py --collect` "
            f"({len(manifest) * 2} calls total, ~22 min) to compare v1 vs v4."
        )
    else:
        RESULTS_DIR.mkdir(exist_ok=True)
        V4_RESULTS_PATH.write_text(json.dumps(summary, indent=2, default=float))
        print(f"Saved -> {V4_RESULTS_PATH}")


if __name__ == "__main__":
    main()
