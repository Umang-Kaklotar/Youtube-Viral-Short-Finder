"""
analyzer.py
Uses LangChain and the Groq API to score transcript segments for short-form
viral potential using retrieved RAG examples.
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from rag import retrieve_similar_clips

# Load API keys from .env (override=True ensures edits in .env take effect)
load_dotenv(override=True)

DEFAULT_GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

ANALYSIS_PROMPT = PromptTemplate(
    template="""You are a short-form content analyst for Instagram Reels and YouTube Shorts.
Analyze the podcast transcript segment below and compare it against BOTH:
1. The world's top 25 viral podcast Reel/Short transcript benchmarks below (e.g., Raj Shamani / Figuring Out, The Diary Of A CEO, Modern Wisdom, Alex Hormozi, Jay Shetty, Naval Ravikant, Huberman Lab, TRS).
2. The similar viral clip examples retrieved from the RAG database.

World's Top 25 Viral Podcast Reel Transcript Benchmarks (Style & Hook Reference Only):
1. [Raj Shamani Style - Business Reality] "In India, people don't fail because they lack talent; they fail because they are terrified of looking stupid in front of relatives for six months."
2. [Raj Shamani Style - Wealth & Mindset] "Middle-class people buy liabilities to look rich to neighbors they don't even like, while rich people buy assets quietly for ten years."
3. [Raj Shamani Style - Career Hook] "If your salary only pays your bills and gives you zero time to learn a high-income skill, you're not in a job—you're in a slow trap."
4. [Raj Shamani Style - Bold Question] "Ask yourself honestly: if your boss fired you tomorrow, how many days could your savings actually pay your rent?"
5. [Diary Of A CEO Style - Emotional Truth] "Success doesn't change you. It just removes the excuses you used to hide behind when nobody was watching."
6. [Diary Of A CEO Style - Relationships] "Never marry or partner with someone just because you're scared of being lonely at 30. Loneliness with the wrong person is ten times heavier."
7. [Diary Of A CEO Style - Focus & Discipline] "Every time you say yes to a distraction, you are silently saying no to the version of yourself you promised to build."
8. [Modern Wisdom Style - Psychology] "You don't actually hate Mondays. You hate spending forty hours a week building a life you never chose."
9. [Modern Wisdom Style - Modern Dating] "High standards aren't toxic, but expecting perfection while offering zero emotional effort is why everyone feels exhausted."
10. [Alex Hormozi Style - Execution] "You don't need another course or morning routine. You need to do the boring work 100 times until you're impossible to ignore."
11. [Alex Hormozi Style - Confidence] "Confidence doesn't come from shouting affirmations in the mirror; it comes from having undeniable proof that you kept promises to yourself."
12. [Naval Ravikant Style - Leverage] "You will never get rich renting out your time. Real wealth comes from assets, code, or media that work while you sleep."
13. [Jay Shetty Style - Peace & Healing] "Sometimes the person who hurt you didn't break you—they showed you where your boundaries were missing."
14. [Huberman Lab Style - Science Hook] "If you check your phone in the first 10 minutes after waking up, you hijack your dopamine baseline and feel drained before 11 AM."
15. [TRS / Ranveer Style - Deep Curiosity] "Have you ever wondered why the smartest person in the classroom often works for the dropout who knew how to talk to people?"
16. [GaryVee Style - Regret] "At 85 years old, nobody wishes they scrolled more or played it safer; they only regret the one shot they never took because of other people's opinions."
17. [Ali Abdaal Style - Productivity] "Motivation is unreliable weather. Systems are the roof over your head—build the system so you still ship on rainy days."
18. [Andrew Schulz / Funny Podcast Style] "My dad never gave me therapy; he just looked at my report card, turned off the Wi-Fi, and let silence do the healing."
19. [Funny Relatable Moment] "Adulting is basically just saying 'next week will be less busy' every single Sunday until you retire."
20. [Controversial Work Take] "Working 14 hours a day isn't hustle if 10 of those hours are spent fixing problems you created by never thinking clearly."
21. [Startup Storytelling Hook] "We had three days of runway left, zero investors replying, and one honest 2-minute video saved the entire company."
22. [Parenting & Family Emotion] "The day you finally start earning well is often the day you notice your parents are getting older faster than your career is growing."
23. [Self-Sabotage Insight] "People don't stay in bad habits because they enjoy them; they stay because familiar pain feels safer than unfamiliar change."
24. [Communication Secret] "The most magnetic person in any room isn't the loudest speaker—it's the one who makes you feel genuinely understood in 30 seconds."
25. [Hard Truth Hook] "Stop waiting to feel ready. Nobody who built something meaningful felt ready on day one—they just refused to quit on day thirty."

Evaluation Criteria:
1. Strong opening hooks (grabs attention in the first 3 seconds)
2. Emotional conversations (relatable, vulnerable, inspiring)
3. Funny moments (witty, surprising, humorous)
4. Controversial opinions (sparks discussion and comments)
5. Motivational statements (quotable, empowering advice)
6. Interesting facts and storytelling (curiosity, tension, clear takeaway)

Similar Viral Clip Examples (from RAG database):
{rag_examples}

Transcript Segment to Analyze:
Start: {start_time} | End: {end_time} | Duration: {duration} seconds
Transcript:
\"\"\"{transcript_text}\"\"\"

Instructions:
- Score this segment from 0 to 100 by comparing its hook strength, emotional punch, storytelling, humor, or bold opinion against the 25 viral benchmarks and RAG examples above.
- Use the 25 benchmarks ONLY for comparison and inspiration—NEVER copy any benchmark text into your response.
- Never claim that a clip is guaranteed to go viral; explain why it has strong potential.
- Respond ONLY with valid JSON (no extra text, no markdown fences) using these exact keys:
{{
  "category": "One of: Strong Opening Hook, Motivational Conversation, Emotional Conversation, Funny Moment, Controversial Opinion, Interesting Fact & Storytelling",
  "topic": "Short 2-5 word topic title",
  "why_selected": "1-2 sentences explaining why this moment has strong short-form potential.",
  "suggested_hook": "Catchy short-form Reel title or hook in uppercase or punchy phrasing",
  "score": 85
}}
""",
    input_variables=[
        "rag_examples",
        "start_time",
        "end_time",
        "duration",
        "transcript_text",
    ],
)


PREFERRED_GROQ_MODELS = [
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3-32b",
    "gemma2-9b-it",
]


def _get_api_key_and_model(model_name: Optional[str] = None) -> tuple:
    """Read and validate GROQ_API_KEY and model name from .env."""
    load_dotenv(override=True)

    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key or api_key == "your_groq_api_key_here":
        raise ValueError(
            "GROQ_API_KEY is missing! Please add your real Groq API key to the .env file."
        )

    selected_model = (
        model_name or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    ).strip().strip('"').strip("'") or "llama-3.3-70b-versatile"

    return api_key, selected_model


def get_available_groq_models(api_key: str) -> List[str]:
    """Query Groq /models to find chat models enabled on the user's API key."""
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10,
        )
        if resp.status_code != 200:
            return []

        raw_models = resp.json().get("data", [])
        excluded = ("whisper", "tts", "guard", "orpheus", "playai")
        chat_models = [
            m.get("id", "")
            for m in raw_models
            if m.get("id") and not any(tag in m["id"].lower() for tag in excluded)
        ]

        # Order preferred models first, keeping any other available chat models after
        ordered = [m for m in PREFERRED_GROQ_MODELS if m in chat_models]
        for m in chat_models:
            if m not in ordered:
                ordered.append(m)
        return ordered
    except Exception:
        return []


def create_groq_chain(model_name: Optional[str] = None) -> Any:
    """Create a simple LangChain chain (Prompt -> Groq LLM -> String Parser)."""
    api_key, selected_model = _get_api_key_and_model(model_name=model_name)

    os.environ["GROQ_API_KEY"] = api_key
    llm = ChatGroq(
        model=selected_model,
        temperature=0.2,
    )
    parser = StrOutputParser()
    return ANALYSIS_PROMPT | llm | parser


def _parse_llm_json(raw_output: str) -> Dict[str, Any]:
    """Safely parse JSON from the LLM output, even if wrapped in markdown fences."""
    cleaned = raw_output.strip()

    # Remove markdown code fences like ```json ... ``` if present
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(1)

    try:
        data = json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        # Fallback: extract individual fields if the LLM added unescaped quotes/newlines
        data = {}
        for key in ("category", "topic", "why_selected", "suggested_hook"):
            match = re.search(rf'"{key}"\s*:\s*"(.*?)"', cleaned, re.DOTALL)
            if match:
                data[key] = match.group(1).strip()
        score_match = re.search(r'"score"\s*:\s*(\d+)', cleaned)
        if score_match:
            data["score"] = int(score_match.group(1))
        if not data:
            raise

    # Normalize and clamp score to 0..100
    try:
        score = int(round(float(data.get("score", 0))))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(100, score))

    return {
        "category": str(data.get("category", "Interesting Moment")).strip(),
        "topic": str(data.get("topic", "Podcast Highlight")).strip(),
        "why_selected": str(
            data.get("why_selected", "Strong conversational moment with relatable phrasing.")
        ).strip(),
        "suggested_hook": str(
            data.get("suggested_hook", "WATCH THIS MOMENT!")
        ).strip(),
        "score": score,
    }


def select_candidate_segments(
    segments: List[Dict[str, Any]],
    vectorstore: Any,
    max_segments: int = 10,
) -> List[Dict[str, Any]]:
    """
    If a video is very long, use RAG similarity to pick the best candidate segments
    so we stay fast and avoid Groq free-tier rate limits.
    """
    if len(segments) <= max_segments:
        return segments

    scored_by_rag = []
    for seg in segments:
        _, distance = retrieve_similar_clips(vectorstore, seg["text"], k=1)
        scored_by_rag.append((distance, seg))

    # Smaller L2 distance means closer match to viral clip examples
    scored_by_rag.sort(key=lambda item: item[0])
    top_candidates = [item[1] for item in scored_by_rag[:max_segments]]

    # Restore chronological order before LLM analysis
    top_candidates.sort(key=lambda seg: seg["start"])
    return top_candidates


def _invoke_with_retry(chain: Any, payload: Dict[str, Any]) -> str:
    """Invoke the Groq chain with simple backoff for free-tier rate limits."""
    wait_seconds = 5
    for attempt in range(3):
        try:
            return chain.invoke(payload)
        except Exception as exc:
            error_msg = str(exc).lower()
            is_rate_limit = "429" in error_msg or "rate limit" in error_msg or "rate_limit" in error_msg
            if is_rate_limit and attempt < 2:
                time.sleep(wait_seconds)
                wait_seconds *= 2
                continue
            raise


def analyze_segments(
    segments: List[Dict[str, Any]],
    vectorstore: Any,
    top_n: int = 7,
    max_segments_to_analyze: int = 10,
) -> List[Dict[str, Any]]:
    """
    Analyze transcript segments using RAG + Groq LLM and return the top 5-10 moments.

    Every returned clip uses the exact real transcript text and timestamps from
    the video segment so nothing is invented.
    """
    if not segments:
        return []

    api_key, selected_model = _get_api_key_and_model()
    available_models = get_available_groq_models(api_key)

    # If the configured model isn't enabled on this Groq key, switch to an available one
    if available_models and selected_model not in available_models:
        print(
            f"Note: Model '{selected_model}' is not enabled on your Groq key. "
            f"Using '{available_models[0]}' instead."
        )
        selected_model = available_models[0]

    chain = create_groq_chain(model_name=selected_model)
    tried_models = {selected_model}

    candidates = select_candidate_segments(
        segments, vectorstore, max_segments=max_segments_to_analyze
    )

    analyzed_clips: List[Dict[str, Any]] = []
    first_error: Optional[str] = None
    last_error: Optional[str] = None

    for index, seg in enumerate(candidates):
        rag_examples, _ = retrieve_similar_clips(vectorstore, seg["text"], k=2)
        payload = {
            "rag_examples": rag_examples,
            "start_time": seg["start_formatted"],
            "end_time": seg["end_formatted"],
            "duration": seg["duration"],
            "transcript_text": seg["text"],
        }

        parsed: Optional[Dict[str, Any]] = None
        try:
            raw_response = _invoke_with_retry(chain, payload)
            parsed = _parse_llm_json(raw_response)

        except Exception as exc:
            error_msg = str(exc).lower()
            if first_error is None:
                first_error = str(exc)
            last_error = str(exc)

            # Stop immediately on invalid API key so the user gets a clear message
            if "api key" in error_msg or "authentication" in error_msg or "401" in error_msg:
                raise RuntimeError(
                    "Groq API authentication failed. Check GROQ_API_KEY in your .env file."
                ) from exc

            # Try other chat models available on the user's Groq account if current one fails
            fallback_pool = [m for m in available_models if m not in tried_models][:2]
            for alt_model in fallback_pool:
                tried_models.add(alt_model)
                try:
                    chain = create_groq_chain(model_name=alt_model)
                    raw_response = _invoke_with_retry(chain, payload)
                    parsed = _parse_llm_json(raw_response)
                    break
                except Exception as fallback_exc:
                    last_error = str(fallback_exc)

            if parsed is None:
                continue

        # Always keep exact timestamps and exact quote from the real transcript segment
        analyzed_clips.append(
            {
                "category": parsed["category"],
                "start": seg["start_formatted"],
                "end": seg["end_formatted"],
                "duration": seg["duration"],
                "transcript": seg["text"],
                "topic": parsed["topic"],
                "why_selected": parsed["why_selected"],
                "suggested_hook": parsed["suggested_hook"],
                "score": parsed["score"],
            }
        )

        # Small pause between segments helps avoid Groq free-tier TPM bursts
        if index < len(candidates) - 1:
            time.sleep(1.0)

    if not analyzed_clips:
        details = []
        if first_error:
            details.append(f"Primary error ({selected_model}): {first_error}")
        if last_error and last_error != first_error:
            details.append(f"Fallback error: {last_error}")
        if available_models:
            details.append(
                f"Available models on your Groq key: {', '.join(available_models[:8])}"
            )
        else:
            details.append("Could not retrieve available models from Groq /models.")

        raise RuntimeError(
            "Could not analyze any segments with the Groq API. "
            "Please check your internet connection, GROQ_API_KEY, or API quota.\n"
            + "\n".join(details)
        )

    # Sort highest viral potential score first and return top 5-10 clips
    analyzed_clips.sort(key=lambda clip: clip["score"], reverse=True)
    limit = max(5, min(10, top_n))
    return analyzed_clips[:limit]
