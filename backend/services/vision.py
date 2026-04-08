import logging
import os
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

# Number of CLIP candidates to verify with VLM
VLM_VERIFY_COUNT = 3

def _format_clip_time(timestamp_str: str) -> str:
    """
    Return a label like "3:24 PM (about 5 minutes ago)" for a clip timestamp.
    Uses the server's local timezone for the clock time.
    """
    try:
        ts = datetime.fromtimestamp(float(timestamp_str), tz=timezone.utc)
    except ValueError:
        ts = datetime.fromisoformat(timestamp_str.replace("Z", "+00:00"))
    now = datetime.now(timezone.utc)
    delta = now - ts
    seconds = int(delta.total_seconds())

    # Relative part
    if seconds < 60:
        relative = "just now"
    elif seconds < 3600:
        minutes = seconds // 60
        relative = f"about {minutes} minute{'s' if minutes != 1 else ''} ago"
    elif seconds < 86400:
        hours = seconds // 3600
        relative = f"about {hours} hour{'s' if hours != 1 else ''} ago"
    else:
        days = seconds // 86400
        relative = f"about {days} day{'s' if days != 1 else ''} ago"

    # Exact local clock time (strip leading zero for Windows/Unix compat)
    local_ts = ts.astimezone()
    clock = local_ts.strftime("%I:%M %p").lstrip("0") or local_ts.strftime("%I:%M %p")

    return f"{clock} ({relative})"

async def _classify_intent(question: str) -> str:
    """Returns 'VISUAL' if the question is about locating or timing something, 'CHAT' otherwise."""
    q_lower = question.lower()
    visual_keywords = ["where", "find", "locate", "see", "when", "show", "what"]
    if any(k in q_lower for k in visual_keywords):
        return "VISUAL"
    return "CHAT"


def _load_image_bytes(image_url: str) -> bytes | None:
    """Load the raw JPEG bytes from disk given a /storage/frames/... URL."""
    if not image_url:
        return None
    # image_url looks like /storage/frames/frame_12345.jpg
    # Resolve to backend/storage/frames/frame_12345.jpg
    filename = image_url.split("/")[-1]
    filepath = os.path.join("storage", "frames", filename)
    try:
        with open(filepath, "rb") as f:
            return f.read()
    except FileNotFoundError:
        logger.warning("Frame file not found: %s", filepath)
        return None


async def ask_claude_about_frames(question: str, frames: list[dict]) -> dict:
    """
    Evaluate the local clips with optional VLM verification.
    (Keeps the original function name so main.py doesn't break).
    """
    intent = await _classify_intent(question)

    if intent == "CHAT":
        return {
            "answer": "I'm your memory assistant. Try asking me where you left something!",
            "best_frame": None,
            "all_frames": [],
        }

    if not frames:
        return {
            "answer": "I haven't seen that recently.",
            "best_frame": None,
            "all_frames": [],
        }

    # Extract the object noun for VLM verification
    from services.search import extract_object_noun
    object_noun = extract_object_noun(question)

    # If we can extract an object noun, verify candidates with VLM
    verified_frame = None
    if object_noun:
        logger.info("VLM verification: looking for '%s' in top %d candidates", object_noun, VLM_VERIFY_COUNT)
        from services.vlm import verify_object

        for frame in frames[:VLM_VERIFY_COUNT]:
            image_bytes = _load_image_bytes(frame.get("image_url"))
            if image_bytes is None:
                continue
            if verify_object(image_bytes, object_noun):
                verified_frame = frame
                logger.info("VLM confirmed '%s' in frame %s (similarity=%.4f)",
                            object_noun, frame.get("id"), frame.get("similarity", 0))
                break
            else:
                logger.info("VLM rejected frame %s for '%s'", frame.get("id"), object_noun)

        if verified_frame is None:
            logger.info("VLM could not confirm '%s' in any of the top %d candidates", object_noun, VLM_VERIFY_COUNT)
            return {
                "answer": f"I haven't seen a {object_noun} recently.",
                "best_frame": None,
                "all_frames": [],
            }
    else:
        # No clear object noun — fall back to top CLIP result
        verified_frame = frames[0]

    # Build the response with the verified frame
    best = verified_frame
    if best.get("timestamp"):
        clip_time = _format_clip_time(best["timestamp"])
        answer_text = f"I saw it at {clip_time}."
    else:
        answer_text = "I saw it recently."

    best_frame = {
        "image_url": best.get("image_url"),
        "timestamp": best.get("timestamp", ""),
    }

    return {
        "answer": answer_text,
        "best_frame": best_frame,
        "all_frames": [
            {
                "image_url": f.get("image_url"),
                "timestamp": f.get("timestamp", ""),
                "similarity": f.get("similarity", 0),
            }
            for f in frames
        ],
    }

