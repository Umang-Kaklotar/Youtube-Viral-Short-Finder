"""
youtube_transcript.py
Extracts a YouTube video's transcript with timestamps using youtube-transcript-api.
"""

import re
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

try:
    from youtube_transcript_api._errors import (
        NoTranscriptFound,
        TranscriptsDisabled,
        VideoUnavailable,
    )
except ImportError:  # Fallback if internal error module path changes
    NoTranscriptFound = Exception
    TranscriptsDisabled = Exception
    VideoUnavailable = Exception


# Standard YouTube video IDs are 11 characters of letters, digits, '-' or '_'
VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def extract_video_id(url: str) -> str:
    """Extract and validate the 11-character YouTube video ID from a URL."""
    if not url or not isinstance(url, str):
        raise ValueError("Please provide a non-empty YouTube URL.")

    cleaned_url = url.strip()

    # Allow passing a raw 11-character video ID directly as well
    if VIDEO_ID_PATTERN.match(cleaned_url):
        return cleaned_url

    parsed = urlparse(cleaned_url)
    host = parsed.netloc.lower()
    path_parts = [part for part in parsed.path.split("/") if part]

    video_id: Optional[str] = None

    if "youtu.be" in host and path_parts:
        # Short URL format: https://youtu.be/<video_id>
        video_id = path_parts[0]
    elif "youtube.com" in host or "youtube-nocookie.com" in host:
        if parsed.path == "/watch":
            # Standard URL format: https://www.youtube.com/watch?v=<video_id>
            query_params = parse_qs(parsed.query)
            video_id = query_params.get("v", [None])[0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed", "v"):
            # Formats like /shorts/<id>, /live/<id>, /embed/<id>
            video_id = path_parts[1]

    if not video_id or not VIDEO_ID_PATTERN.match(video_id):
        raise ValueError(
            "Invalid YouTube URL. Please enter a valid link like "
            "'https://www.youtube.com/watch?v=VIDEO_ID' or 'https://youtu.be/VIDEO_ID'."
        )

    return video_id


def format_timestamp(seconds: float) -> str:
    """Convert seconds (float) into HH:MM:SS format safely."""
    total_seconds = max(0, int(round(seconds)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _normalize_entries(raw_entries: Any) -> List[Dict[str, Any]]:
    """Convert raw transcript items (dicts or snippet objects) into clean dicts."""
    normalized: List[Dict[str, Any]] = []

    for item in raw_entries:
        # Support both dict entries (v0.6.x) and FetchedTranscriptSnippet objects (v1.x)
        if isinstance(item, dict):
            raw_text = item.get("text", "")
            raw_start = item.get("start", 0.0)
            raw_duration = item.get("duration", 0.0)
        else:
            raw_text = getattr(item, "text", "")
            raw_start = getattr(item, "start", 0.0)
            raw_duration = getattr(item, "duration", 0.0)

        clean_text = " ".join(str(raw_text).split())
        if not clean_text:
            continue

        try:
            start = max(0.0, float(raw_start))
        except (TypeError, ValueError):
            start = 0.0

        try:
            duration = max(0.0, float(raw_duration))
        except (TypeError, ValueError):
            duration = 0.0

        normalized.append(
            {
                "text": clean_text,
                "start": start,
                "duration": duration,
            }
        )

    # Sort chronologically in case any caption items are out of order
    normalized.sort(key=lambda entry: entry["start"])
    return normalized


def fetch_transcript(
    url: str, languages: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Fetch the YouTube transcript with timestamps for a given video URL.

    Returns a list of dicts:
        [{"text": "...", "start": 12.34, "duration": 4.2}, ...]
    """
    if languages is None:
        languages = ["en", "en-US", "en-GB"]

    video_id = extract_video_id(url)

    try:
        # Handle both youtube-transcript-api >= 1.0 (instance .fetch)
        # and older 0.6.x (class method .get_transcript)
        if hasattr(YouTubeTranscriptApi, "get_transcript"):
            raw_transcript = YouTubeTranscriptApi.get_transcript(
                video_id, languages=languages
            )
        else:
            api = YouTubeTranscriptApi()
            raw_transcript = api.fetch(video_id, languages=languages)

    except TranscriptsDisabled:
        raise RuntimeError(
            "Transcripts are disabled for this YouTube video. Please try another video."
        )
    except VideoUnavailable:
        raise RuntimeError(
            "This YouTube video is unavailable, private, or removed."
        )
    except NoTranscriptFound:
        # Fallback: try fetching any available transcript language if English isn't available
        raw_transcript = _fetch_fallback_language(video_id)
    except Exception as exc:
        raise RuntimeError(f"Could not fetch transcript: {exc}") from exc

    entries = _normalize_entries(raw_transcript)
    if not entries:
        raise RuntimeError("The video transcript is empty.")

    return entries


def _fetch_fallback_language(video_id: str) -> Any:
    """Try retrieving the first available transcript if preferred languages are missing."""
    try:
        if hasattr(YouTubeTranscriptApi, "list_transcripts"):
            transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)
        else:
            transcript_list = YouTubeTranscriptApi().list(video_id)

        for transcript in transcript_list:
            return transcript.fetch()
    except Exception as exc:
        raise RuntimeError(
            "No usable transcript was found for this video."
        ) from exc

    raise RuntimeError("No transcript tracks were found for this video.")
