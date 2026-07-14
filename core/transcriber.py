import whisper
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")  # Default to 'small' if not set

_model = None

def get_whisper_model():
    global _model
    if _model is None:
        print(f"Loading Whisper model: {WHISPER_MODEL}")
        _model = whisper.load_model(WHISPER_MODEL)
    return _model


def transcribe_chunk(chunk_path: str, translate: bool = False) -> str:
    """
    Transcribes the given audio file using the Whisper model.
    """
    model = get_whisper_model()

    task  = "translate" if translate else "transcribe"
    print(f"Transcribing chunk: {chunk_path} with task: {task}")

    result = model.transcribe(chunk_path, task = task)
    return result["text"]

def transcribe_all(chunk_paths: list, translate: bool = False):
    """
    Transcribes all given audio chunks using the Whisper model.
    """
    transcriptions = ""
    for i, chunk_path in enumerate(chunk_paths):
        print(f"Transcribing chunk {i + 1}/{len(chunk_paths)}: {chunk_path}")
        text = transcribe_chunk(chunk_path, translate=translate)
        transcriptions += text + " "
    print("Transcription Completed")
    return transcriptions