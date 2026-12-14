# YouTube Viral Moment Finder (LangChain + Groq + RAG)

A simple, beginner-friendly terminal Python project that takes any YouTube podcast/video URL, extracts its timestamped transcript, compares conversation segments against a sample dataset of viral clips using **RAG (ChromaDB + HuggingFace Embeddings)**, and uses **LangChain + Groq API** to rank the top 5–10 moments with high potential for Instagram Reels and YouTube Shorts.

---

## Project Structure

```text
Youtube Viral Reel Finder/
├── main.py                  # Terminal entry point
├── youtube_transcript.py    # Extracts YouTube transcript with timestamps
├── segmenter.py             # Splits transcript into ~30-60s conversation segments
├── rag.py                   # Loads viral clips dataset into ChromaDB for RAG
├── analyzer.py              # Uses LangChain + Groq LLM to score & rank moments
├── requirements.txt         # Python dependencies
├── .env                     # Stores your GROQ_API_KEY
├── README.md                # Setup and usage guide
└── data/
    └── viral_clips.txt      # Sample dataset of viral clip patterns
```

---

## Prerequisites

- Python 3.9 or higher
- A free Groq API key from [Groq Console](https://console.groq.com/keys)

---

## Installation

1. Open your terminal inside the project folder:

   ```bash
   cd "/Users/umangkaklotar/Desktop/Youtube Viral Reel Finder "
   ```

2. (Recommended) Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

   On Windows (Command Prompt):
   ```bat
   python -m venv venv
   venv\Scripts\activate
   ```

3. Install the required dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Add your Groq API key inside `.env`:

   ```env
   GROQ_API_KEY=gsk_your_actual_groq_api_key_here
   GROQ_MODEL=llama-3.3-70b-versatile
   ```

---

## How to Run

Run the program from your terminal:

```bash
python main.py
```

Then paste any valid YouTube video or podcast URL when prompted:

```text
Enter YouTube URL:
https://www.youtube.com/watch?v=Gfr50f6ZBvo
```

You can also pass the URL directly as an argument:

```bash
python main.py "https://www.youtube.com/watch?v=Gfr50f6ZBvo"
```

---

## Notes

- Every quote and timestamp in the output comes directly from the video's real transcript.
- Viral potential scores (out of 100) are heuristic AI + RAG estimates and never guarantee a clip will go viral.
- The first run downloads the lightweight `sentence-transformers/all-MiniLM-L6-v2` embedding model (~90 MB) once and caches it locally.
