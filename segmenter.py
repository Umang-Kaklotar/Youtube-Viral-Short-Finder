"""
segmenter.py
Divides timestamped transcript entries into meaningful 30-60 second conversation segments.
"""

from typing import Any, Dict, List

from youtube_transcript import format_timestamp


def segment_transcript(
    transcript_entries: List[Dict[str, Any]],
    target_duration: float = 45.0,
    min_duration: float = 25.0,
    max_duration: float = 65.0,
) -> List[Dict[str, Any]]:
    """
    Group raw transcript entries into meaningful reel-sized segments.

    Every segment preserves the exact start time, end time, duration, and
    transcript text from the original video captions.
    """
    if not transcript_entries:
        return []

    segments: List[Dict[str, Any]] = []
    current_texts: List[str] = []
    seg_start: float = transcript_entries[0]["start"]
    seg_end: float = seg_start

    for idx, entry in enumerate(transcript_entries):
        text = entry["text"].strip()
        if not text:
            continue

        entry_start = float(entry["start"])
        entry_duration = float(entry.get("duration", 0.0))

        # Handle missing/zero duration on an entry using the next entry's start time
        if entry_duration <= 0.0 and idx + 1 < len(transcript_entries):
            next_start = float(transcript_entries[idx + 1]["start"])
            entry_duration = max(1.0, next_start - entry_start)
        elif entry_duration <= 0.0:
            entry_duration = 2.0

        entry_end = max(entry_start, entry_start + entry_duration)

        if not current_texts:
            seg_start = entry_start

        current_texts.append(text)
        seg_end = max(seg_end, entry_end)
        current_duration = seg_end - seg_start

        # Prefer splitting at natural sentence endings once we reach target_duration,
        # or force a split if we hit max_duration.
        ends_sentence = text.endswith((".", "?", "!"))
        should_split = (
            (current_duration >= target_duration and ends_sentence)
            or current_duration >= max_duration
        )

        if should_split and current_duration >= min_duration:
            segments.append(_build_segment(len(segments) + 1, seg_start, seg_end, current_texts))
            current_texts = []

    # Handle any remaining entries at the end of the video
    if current_texts:
        leftover_duration = seg_end - seg_start
        # If the final piece is very short, merge it with the previous segment when possible
        if segments and leftover_duration < 15.0 and (seg_end - segments[-1]["start"]) <= max_duration + 20.0:
            prev = segments[-1]
            combined_text = f"{prev['text']} {' '.join(current_texts)}".strip()
            segments[-1] = _build_segment(
                prev["segment_id"], prev["start"], seg_end, [combined_text]
            )
        else:
            segments.append(_build_segment(len(segments) + 1, seg_start, seg_end, current_texts))

    return segments


def _build_segment(
    segment_id: int, start: float, end: float, texts: List[str]
) -> Dict[str, Any]:
    """Create a normalized segment dictionary with formatted HH:MM:SS timestamps."""
    safe_start = max(0.0, start)
    safe_end = max(safe_start + 1.0, end)
    duration_seconds = max(1, int(round(safe_end - safe_start)))

    return {
        "segment_id": segment_id,
        "start": safe_start,
        "end": safe_end,
        "start_formatted": format_timestamp(safe_start),
        "end_formatted": format_timestamp(safe_end),
        "duration": duration_seconds,
        "text": " ".join(texts).strip(),
    }
