"""
YouTube Comment Moderator powered by the V2/V3 hybrid pipeline.

Two ways to run:
  1. Dry-run on ANY public YouTube video (read-only, uses YOUTUBE_API_KEY or GOOGLE_API_KEY):
       python src/youtube_moderator.py --video-id dQw4w9WgXcQ --limit 20

  2. Moderate YOUR own YouTube channel (requires OAuth client_secrets.json):
       pip install google-auth-oauthlib
       python src/youtube_moderator.py --channel --limit 25          # dry-run first
       python src/youtube_moderator.py --channel --apply --limit 25  # holds flagged comments for review
       python src/youtube_moderator.py --channel --apply --watch 120 # poll every 120s

Safety defaults:
  - Always runs in DRY-RUN mode unless `--apply` is passed.
  - When `--apply` is passed, flagged comments are set to `heldForReview`
    (hidden publicly, visible in YouTube Studio -> Held for review), never auto-deleted.
  - Tracks processed comment IDs in data/youtube_seen.json so comments are never
    checked twice.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

sys.path.insert(0, str(Path(__file__).parent))
from v0_baseline import DATA_PATH, ROOT  # noqa: E402
from v2_pipeline import DEFAULT_MODEL_PATH, CommentModerator, load_env_file  # noqa: E402

YT_API_BASE = "https://www.googleapis.com/youtube/v3"
YT_SCOPES = ["https://www.googleapis.com/auth/youtube.force-ssl"]

CLIENT_SECRETS_PATH = ROOT / "client_secrets.json"
TOKEN_PATH = ROOT / "youtube_token.json"
SEEN_PATH = DATA_PATH.parent / "youtube_seen.json"
LOG_PATH = DATA_PATH.parent / "youtube_decisions.jsonl"

YOUTUBE_SYSTEM_PROMPT = """You are a content moderation classifier for YouTube video comments.

Label a comment "toxic" if it contains:
- Personal attacks, harassment, bullying, or name-calling directed at the creator or other commenters
- Identity-based hate speech or slurs
- Threats of harm, violence, doxxing, or intimidation
- Explicit/vulgar sexual obscenity or hostile profanity aimed at someone

Label a comment "not_toxic" if it is normal YouTube engagement:
- Praise, jokes, timestamps, questions, memes, or casual slang/emojis
- Constructive or blunt criticism of the video/topic itself without attacking a person
- Friendly banter or quoting something in the video

Respond with JSON only, in this exact shape:
{"verdict": "toxic" or "not_toxic", "reason": "<at most 15 words>"}"""


def parse_video_id(value: str) -> str:
    """Accept either a raw 11-char video ID or a full YouTube watch/shorts/youtu.be URL."""
    value = value.strip()
    if "://" not in value and "/" not in value:
        return value
    parsed = urlparse(value)
    if parsed.netloc.endswith("youtu.be"):
        return parsed.path.strip("/").split("/")[0]
    qs = parse_qs(parsed.query)
    if "v" in qs and qs["v"]:
        return qs["v"][0]
    parts = [p for p in parsed.path.split("/") if p]
    for idx, part in enumerate(parts):
        if part in ("shorts", "embed", "live") and idx + 1 < len(parts):
            return parts[idx + 1]
    return value


def get_api_key() -> str | None:
    load_env_file()
    return os.environ.get("YOUTUBE_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def get_oauth_headers() -> dict:
    """Authenticate channel owner via OAuth2 and return Bearer headers."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    creds = None
    if TOKEN_PATH.exists():
        creds = Credentials.from_authorized_user_file(str(TOKEN_PATH), YT_SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not CLIENT_SECRETS_PATH.exists():
                sys.exit(
                    f"Missing {CLIENT_SECRETS_PATH}.\n"
                    "Download a Desktop OAuth2 client JSON from Google Cloud Console "
                    "and save it as client_secrets.json in the project root."
                )
            try:
                from google_auth_oauthlib.flow import InstalledAppFlow
            except ImportError:
                sys.exit("Install OAuth helper first: pip install google-auth-oauthlib")

            flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_SECRETS_PATH), YT_SCOPES)
            creds = flow.run_local_server(port=0)
        TOKEN_PATH.write_text(creds.to_json())

    return {"Authorization": f"Bearer {creds.token}"}


def extract_comments(payload: dict, include_replies: bool = True) -> list[dict]:
    """Flatten YouTube commentThreads API response into a simple list of comment dicts."""
    out = []
    for item in payload.get("items", []):
        top = item.get("snippet", {}).get("topLevelComment")
        if top:
            snip = top.get("snippet", {})
            out.append(
                {
                    "id": top["id"],
                    "video_id": snip.get("videoId", item.get("snippet", {}).get("videoId", "")),
                    "author": snip.get("authorDisplayName", "unknown"),
                    "text": snip.get("textDisplay", ""),
                    "published_at": snip.get("publishedAt", ""),
                }
            )
        if include_replies:
            for rep in item.get("replies", {}).get("comments", []):
                snip = rep.get("snippet", {})
                out.append(
                    {
                        "id": rep["id"],
                        "video_id": snip.get("videoId", item.get("snippet", {}).get("videoId", "")),
                        "author": snip.get("authorDisplayName", "unknown"),
                        "text": snip.get("textDisplay", ""),
                        "published_at": snip.get("publishedAt", ""),
                    }
                )
    return out


def fetch_video_comments(video_id: str, limit: int, api_key: str) -> list[dict]:
    """Fetch recent comments on a public YouTube video using an API key."""
    resp = requests.get(
        f"{YT_API_BASE}/commentThreads",
        params={
            "part": "snippet,replies",
            "videoId": video_id,
            "maxResults": min(limit, 100),
            "order": "time",
            "textFormat": "plainText",
            "key": api_key,
        },
        timeout=20,
    )
    if not resp.ok:
        sys.exit(f"YouTube API error ({resp.status_code}): {resp.text[:300]}")
    return extract_comments(resp.json())[:limit]


def fetch_my_channel_comments(limit: int, headers: dict) -> tuple[str, list[dict]]:
    """Fetch recent published comments across all videos on the authenticated channel."""
    ch_resp = requests.get(
        f"{YT_API_BASE}/channels",
        params={"part": "id,snippet", "mine": "true"},
        headers=headers,
        timeout=20,
    )
    if not ch_resp.ok:
        sys.exit(f"YouTube channels error ({ch_resp.status_code}): {ch_resp.text[:300]}")
    items = ch_resp.json().get("items", [])
    if not items:
        sys.exit("No YouTube channel found for the logged-in Google account.")
    channel_id = items[0]["id"]
    channel_title = items[0]["snippet"].get("title", channel_id)

    th_resp = requests.get(
        f"{YT_API_BASE}/commentThreads",
        params={
            "part": "snippet,replies",
            "allThreadsRelatedToChannelId": channel_id,
            "moderationStatus": "published",
            "maxResults": min(limit, 100),
            "order": "time",
            "textFormat": "plainText",
        },
        headers=headers,
        timeout=20,
    )
    if not th_resp.ok:
        sys.exit(f"YouTube commentThreads error ({th_resp.status_code}): {th_resp.text[:300]}")
    return channel_title, extract_comments(th_resp.json())[:limit]


def hold_comment_for_review(comment_id: str, headers: dict) -> bool:
    """Set a YouTube comment to heldForReview (hidden publicly, reviewable in Studio)."""
    resp = requests.post(
        f"{YT_API_BASE}/comments/setModerationStatus",
        params={"id": comment_id, "moderationStatus": "heldForReview"},
        headers=headers,
        timeout=20,
    )
    if resp.status_code == 204:
        return True
    print(f"  Failed to hold {comment_id} ({resp.status_code}): {resp.text[:200]}")
    return False


def load_seen_ids() -> set[str]:
    if not SEEN_PATH.exists():
        return set()
    return set(json.loads(SEEN_PATH.read_text()))


def save_seen_ids(seen: set[str]):
    SEEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(seen)))


def run_once(args, mod: CommentModerator, api_key: str | None):
    headers = None
    if args.video_id:
        vid = parse_video_id(args.video_id)
        comments = fetch_video_comments(vid, args.limit, api_key)
        source_label = f"video {vid}"
    else:
        headers = get_oauth_headers()
        channel_title, comments = fetch_my_channel_comments(args.limit, headers)
        source_label = f"channel '{channel_title}'"

    seen = set() if args.recheck else load_seen_ids()
    fresh = [c for c in comments if c["id"] not in seen]
    print(
        f"\nFetched {len(comments)} comments from {source_label} | "
        f"new (unseen): {len(fresh)} | mode: {'APPLY (heldForReview)' if args.apply else 'DRY-RUN'}"
    )
    if not fresh:
        return

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    counts = {"allow": 0, "review": 0, "remove": 0}

    with LOG_PATH.open("a", encoding="utf-8") as log_f:
        for c in fresh:
            res = mod.moderate(c["text"])
            action = res["action"]
            counts[action] = counts.get(action, 0) + 1

            applied = False
            if args.apply and action in ("review", "remove"):
                applied = hold_comment_for_review(c["id"], headers)

            preview = c["text"].replace("\n", " ")[:110]
            tag = action.upper() + (" [HELD]" if applied else "")
            print(
                f"  [{tag:<13}] prob={res['classifier_prob']:.3f} stage={res['stage']:<12} "
                f"| @{c['author']}: \"{preview}\""
            )
            if action != "allow":
                print(f"                  reason: {res['reason']}")

            record = {
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "comment_id": c["id"],
                "video_id": c["video_id"],
                "author": c["author"],
                "text": c["text"],
                "applied_held": applied,
                **res,
            }
            log_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            seen.add(c["id"])

    if not args.recheck:
        save_seen_ids(seen)
    print(f"Summary: {counts} | log -> {LOG_PATH}")


def main():
    ap = argparse.ArgumentParser(description="Moderate YouTube comments with V2/V3 hybrid pipeline.")
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--video-id", help="Dry-run on a public YouTube video ID")
    target.add_argument("--channel", action="store_true", help="Read comments from your own YouTube channel (OAuth)")
    ap.add_argument("--apply", action="store_true", help="Actually set flagged comments to heldForReview on YouTube")
    ap.add_argument("--limit", type=int, default=20, help="Max comments to fetch per poll (up to 100)")
    ap.add_argument("--watch", type=int, default=0, help="Poll every N seconds (0 = run once)")
    ap.add_argument("--recheck", action="store_true", help="Ignore data/youtube_seen.json and re-score fetched comments")
    ap.add_argument("--offline", action="store_true", help="Skip Gemini LLM calls (classifier + fallback only)")
    ap.add_argument("--model-path", default=str(DEFAULT_MODEL_PATH))
    args = ap.parse_args()

    if args.apply and not args.channel:
        sys.exit("--apply requires --channel (you can only moderate your own channel via OAuth).")

    api_key = None
    if args.video_id:
        api_key = get_api_key()
        if not api_key:
            sys.exit("Set YOUTUBE_API_KEY (or GOOGLE_API_KEY) in .env or environment variables.")
    else:
        # Verify OAuth works up front; run_once refreshes token automatically if expired.
        get_oauth_headers()

    mod = CommentModerator(
        model_path=args.model_path,
        system_prompt=YOUTUBE_SYSTEM_PROMPT,
        use_llm=not args.offline,
    )

    if args.watch <= 0:
        run_once(args, mod, api_key)
        return

    print(f"Watching every {args.watch}s (press Ctrl+C to stop)...")
    try:
        while True:
            run_once(args, mod, api_key)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print("\nStopped watching.")


if __name__ == "__main__":
    main()
