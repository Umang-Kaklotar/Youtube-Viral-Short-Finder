"""
main.py
Terminal entry point for the YouTube Viral Moment Finder (LangChain + Groq + RAG).
"""

import sys
from typing import Any, Dict, List

from analyzer import analyze_segments
from rag import build_viral_vectorstore
from segmenter import segment_transcript
from youtube_transcript import fetch_transcript


def display_results(clips: List[Dict[str, Any]]) -> None:
    """Print the ranked viral clip recommendations in a clean terminal format."""
    print("\n====================================")
    print("       TOP VIRAL MOMENTS")
    print("====================================\n")

    for rank, clip in enumerate(clips, start=1):
        # Clean surrounding quotes if the hook already included them
        hook = clip["suggested_hook"].strip().strip('"')

        print(f"[{rank}] {clip['category']}\n")
        print(f"Start: {clip['start']}")
        print(f"End:   {clip['end']}")
        print(f"Duration: {clip['duration']} seconds\n")
        print("Transcript:")
        print(f"\"{clip['transcript']}\"\n")
        print(f"Topic: {clip['topic']}\n")
        print("Why selected:")
        print(f"{clip['why_selected']}\n")
        print("Suggested Hook:")
        print(f"\"{hook}\"\n")
        print(f"Potential Score: {clip['score']}/100\n")
        print("====================================\n")


def main() -> None:
    """Run the terminal workflow from YouTube URL input to ranked viral moments."""
    # Allow passing URL as a CLI argument or typing it interactively
    if len(sys.argv) > 1:
        url = sys.argv[1].strip()
    else:
        print("Enter YouTube URL:")
        url = input().strip()

    if not url:
        print("\nError: No YouTube URL provided.")
        sys.exit(1)

    try:
        print("\nExtracting transcript...")
        transcript_entries = fetch_transcript(url)

        print("Analyzing conversations...")
        segments = segment_transcript(transcript_entries)
        if not segments:
            print("\nError: Could not create conversation segments from this transcript.")
            sys.exit(1)

        vectorstore = build_viral_vectorstore()

        print("Finding viral moments...")
        top_clips = analyze_segments(segments, vectorstore, top_n=7)

        display_results(top_clips)

    except ValueError as err:
        print(f"\nInput Error: {err}")
        sys.exit(1)
    except FileNotFoundError as err:
        print(f"\nFile Error: {err}")
        sys.exit(1)
    except RuntimeError as err:
        print(f"\nError: {err}")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        sys.exit(0)
    except Exception as err:
        print(f"\nUnexpected error: {err}")
        sys.exit(1)


if __name__ == "__main__":
    main()
