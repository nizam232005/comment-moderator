"""
V2: Unified hybrid comment moderation pipeline.

Combines the calibrated classifier (models/v3_calibrated.joblib) with Gemini
on the uncertain band and a human-review fallback for disagreements or failures:

  prob <= low                         -> allow  (classifier confident safe)
  prob >= high                        -> review (or remove if auto_remove_threshold set)
  low < prob < high  (uncertain band) -> call LLM:
      - LLM failed / blocked          -> review (safe fallback)
      - LLM says toxic                -> review
      - LLM says not_toxic + prob < decision_threshold  -> allow (both lean safe)
      - LLM says not_toxic + prob >= decision_threshold -> review (disagreement)

Run on a single comment from the project root:
    python src/v2_pipeline.py "Thanks for fixing that typo!"
    python src/v2_pipeline.py --offline "You will be blocked if you keep doing this."
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional if env vars already exported
    load_dotenv = None

sys.path.insert(0, str(Path(__file__).parent))
from v0_baseline import MODELS_DIR, ROOT  # noqa: E402
from v1_llm_baseline import MAX_CHARS, MODEL_ID, SAFETY_SETTINGS, SYSTEM_PROMPT  # noqa: E402

DEFAULT_MODEL_PATH = MODELS_DIR / "v3_calibrated.joblib"
DEFAULT_TIMEOUT_MS = 30_000


def load_env_file():
    """Load .env from project root if python-dotenv is available."""
    if load_dotenv is not None:
        env_path = ROOT / ".env"
        if env_path.exists():
            load_dotenv(env_path)


def make_llm_client(timeout_ms: int = DEFAULT_TIMEOUT_MS):
    """Create a Gemini client with an explicit HTTP timeout so Windows sockets never hang."""
    return genai.Client(http_options=types.HttpOptions(timeout=timeout_ms))


def truncate_text(text: str, max_chars: int = MAX_CHARS) -> str:
    """Keep both head and tail of long comments so late-appearing toxicity isn't cropped."""
    text = text or ""
    if len(text) <= max_chars:
        return text
    marker = "\n...[truncated]...\n"
    keep = max_chars - len(marker)
    head = int(keep * 0.7)
    tail = keep - head
    return text[:head] + marker + text[-tail:]


def call_llm(
    client,
    text: str,
    model_id: str = MODEL_ID,
    system_prompt: str = SYSTEM_PROMPT,
    max_retries: int = 3,
    reset_client=None,
) -> dict | None:
    """Call Gemini on one comment. Returns result dict, or None if all retries failed."""
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        response_mime_type="application/json",
        safety_settings=SAFETY_SETTINGS,
    )
    contents = f"Comment:\n{truncate_text(text)}"

    for attempt in range(max_retries):
        start = time.time()
        try:
            resp = client.models.generate_content(model=model_id, contents=contents, config=config)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            wait = 65 if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) else 5
            if attempt + 1 < max_retries:
                print(
                    f"  API error (attempt {attempt + 1}/{max_retries}): {msg[:120]} -> waiting {wait}s",
                    flush=True,
                )
                time.sleep(wait)
                if reset_client is not None and "429" not in msg and "RESOURCE_EXHAUSTED" not in msg:
                    client = reset_client()
            continue

        latency = time.time() - start
        usage = getattr(resp, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (
            getattr(usage, "thoughts_token_count", 0) or 0
        )

        try:
            raw = resp.text
        except Exception:  # noqa: BLE001
            raw = None

        verdict, reason = "blocked", ""
        if raw:
            try:
                data = json.loads(raw)
                verdict = data.get("verdict", "unparseable")
                reason = str(data.get("reason", ""))[:200]
                if verdict not in ("toxic", "not_toxic"):
                    verdict = "unparseable"
            except json.JSONDecodeError:
                verdict = "unparseable"

        return {
            "verdict": verdict,
            "reason": reason,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "latency_s": round(latency, 3),
        }
    return None


class CommentModerator:
    """Calibrated classifier + LLM + human-review router."""

    def __init__(
        self,
        model_path: Path | str = DEFAULT_MODEL_PATH,
        llm_client=None,
        model_id: str = MODEL_ID,
        system_prompt: str = SYSTEM_PROMPT,
        low: float | None = None,
        high: float | None = None,
        decision_threshold: float | None = None,
        auto_remove_threshold: float | None = None,
        use_llm: bool = True,
    ):
        bundle = joblib.load(model_path)
        self.vectorizer = bundle["vectorizer"]
        self.model = bundle["model"]
        self.calibration_method = bundle.get("calibration_method", "unknown")

        router = bundle.get("recommended_router", {"low": 0.05, "high": 0.80})
        self.low = float(router["low"] if low is None else low)
        self.high = float(router["high"] if high is None else high)
        self.decision_threshold = float(
            bundle.get("decision_threshold", 0.5)
            if decision_threshold is None
            else decision_threshold
        )
        self.auto_remove_threshold = auto_remove_threshold

        self.model_id = model_id
        self.system_prompt = system_prompt
        self.use_llm = use_llm
        self._llm_client = llm_client

    def _get_llm_client(self):
        if not self.use_llm:
            return None
        if self._llm_client is not None:
            return self._llm_client
        load_env_file()
        if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            self._llm_client = make_llm_client()
        return self._llm_client

    def score_batch(self, texts) -> np.ndarray:
        """Return calibrated P(toxic) for an iterable of comment strings."""
        cleaned = [t if isinstance(t, str) else "" for t in texts]
        X = self.vectorizer.transform(cleaned)
        return self.model.predict_proba(X)[:, 1]

    def score(self, text: str) -> float:
        """Return calibrated P(toxic) for one comment."""
        return float(self.score_batch([text])[0])

    def decide_from_outputs(self, prob: float, llm_result: dict | None = None) -> dict:
        """Pure routing logic given a classifier probability and optional LLM output."""
        prob = float(prob)
        base = {
            "classifier_prob": round(prob, 6),
            "llm_verdict": None,
            "input_tokens": 0,
            "output_tokens": 0,
            "latency_s": 0.0,
        }

        if prob <= self.low:
            return {
                **base,
                "action": "allow",
                "stage": "classifier",
                "reason": f"classifier confident safe (prob {prob:.3f} <= {self.low})",
            }

        if prob >= self.high:
            action = (
                "remove"
                if self.auto_remove_threshold is not None and prob >= self.auto_remove_threshold
                else "review"
            )
            return {
                **base,
                "action": action,
                "stage": "classifier",
                "reason": f"classifier high risk (prob {prob:.3f} >= {self.high})",
            }

        # Uncertain band: low < prob < high
        if llm_result is None:
            return {
                **base,
                "action": "review",
                "stage": "fallback",
                "llm_verdict": "unavailable",
                "reason": "uncertain band; LLM unavailable or failed",
            }

        verdict = llm_result.get("verdict", "unparseable")
        llm_reason = str(llm_result.get("reason", ""))
        llm_meta = {
            "llm_verdict": verdict,
            "input_tokens": int(llm_result.get("input_tokens", 0)),
            "output_tokens": int(llm_result.get("output_tokens", 0)),
            "latency_s": float(llm_result.get("latency_s", 0.0)),
        }

        if verdict not in ("toxic", "not_toxic"):
            return {
                **base,
                **llm_meta,
                "action": "review",
                "stage": "fallback",
                "reason": f"LLM returned '{verdict}'; routed to human review",
            }

        if verdict == "toxic":
            return {
                **base,
                **llm_meta,
                "action": "review",
                "stage": "llm",
                "reason": llm_reason or "LLM flagged toxic",
            }

        # LLM said not_toxic: allow only if classifier lean also agrees (< decision_threshold)
        if prob < self.decision_threshold:
            return {
                **base,
                **llm_meta,
                "action": "allow",
                "stage": "llm",
                "reason": llm_reason or "LLM safe and classifier leans safe",
            }

        return {
            **base,
            **llm_meta,
            "action": "review",
            "stage": "disagreement",
            "reason": (
                f"classifier leans toxic ({prob:.3f} >= {self.decision_threshold}) "
                f"but LLM said not_toxic ({llm_reason})"
            ).strip(),
        }

    def moderate(self, text: str) -> dict:
        """Score one comment and return its final moderation decision."""
        t0 = time.time()
        prob = self.score(text)
        llm_result = None

        if self.low < prob < self.high:
            client = self._get_llm_client()
            if client is not None:
                llm_result = call_llm(
                    client,
                    text,
                    model_id=self.model_id,
                    system_prompt=self.system_prompt,
                )

        decision = self.decide_from_outputs(prob, llm_result)
        decision["total_latency_s"] = round(time.time() - t0, 4)
        return decision


def main():
    ap = argparse.ArgumentParser(description="Moderate a single comment with the V2 pipeline.")
    ap.add_argument("text", help="Comment text to moderate")
    ap.add_argument("--offline", action="store_true", help="Skip LLM calls (uncertain band -> review)")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH), help="Path to calibrated joblib")
    args = ap.parse_args()

    mod = CommentModerator(model_path=args.model_path, use_llm=not args.offline)
    result = mod.moderate(args.text)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
