# TalkTrack AI

TalkTrack AI is an end-to-end assistant for processing video or audio content into transcripts, summaries, action items, decisions, questions, and a retrieval-based chat experience.

## Features

- Download or process local video/audio input
- Transcribe speech into text
- Generate summaries and structured meeting outputs
- Chat with the transcript using a RAG pipeline
- Optional Streamlit web UI

## Setup

1. Create and activate a Python virtual environment
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your environment variables in a `.env` file, for example:
   ```dotenv
   MISTRAL_API_KEY=your_key_here
   ```
4. Run the CLI:
   ```bash
   python main.py
   ```
   or the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Project structure

- `core/` – transcription, summarization, extraction, and RAG logic
- `utils/` – audio/video preprocessing helpers
- `app.py` – Streamlit UI for TalkTrack AI
- `main.py` – terminal-based workflow
