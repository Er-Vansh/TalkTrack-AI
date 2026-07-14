from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize
from core.extractor import extract_action_items, extract_decisions, extract_questions

source  = "https://youtu.be/QFdHTbchxWw?si=ORvm-mqiLo4oY5Vr"  # Replace with your YouTube URL or local file path
chunk_paths = process_input(source)
transcriptions = transcribe_all(chunk_paths)

print("Final Transcriptions:")
print(transcriptions)

summary = summarize(transcriptions)
print("Final Summary:")
print(summary)

action_items = extract_action_items(transcriptions)
print("Final Action Items:")
print(action_items)

decisions = extract_decisions(transcriptions)
print("Final Decisions:")
print(decisions)

questions = extract_questions(transcriptions)
print("Final Questions:")
print(questions)