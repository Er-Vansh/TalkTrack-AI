from dotenv import load_dotenv
from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question


load_dotenv()

def run_pipeline(source: str) -> dict:
    """
    Runs the entire pipeline: processes audio, transcribes it, summarizes it, extracts action items, decisions, and questions,
    and finally answers a user-provided question using the RAG chain.
    """

    print("Starting AI Video Assistant...")
    # Process the input audio/video
    chunk_paths = process_input(source)
    
    # Transcribe the audio chunks
    transcriptions = transcribe_all(chunk_paths)
    print(f"Final Transcriptions: {transcriptions[:300]}...")  # Print first 300 characters for brevity

    title = generate_title(transcriptions)
    
    summary = summarize(transcriptions)
    
    action_items = extract_action_items(transcriptions)
 
    decisions = extract_decisions(transcriptions)

    questions = extract_questions(transcriptions)

    rag_chain = build_rag_chain(transcriptions)

    return {
        "title": title,
        "transcriptions": transcriptions,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain
    }


if __name__ == "__main__":
    source  = input("Enter the YouTube URL or local file path: ").strip()
    results = run_pipeline(source)

    print("\n" + "="*60 + "\n")
    print(f"Generated Title: {results['title']}\n")
    print(f"Final Summary:\n{results['summary']}\n")
    print(f"Final Action Items:\n{results['action_items']}\n")
    print(f"Key Decisions:\n{results['key_decisions']}\n")
    print(f"Open Questions:\n{results['open_questions']}\n")
    print("\n" + "="*60 + "\n")


    print("\n Chat with your meeting transcript! Type 'exit' or 'quit' to quit.\n")
    rag_chain = results['rag_chain']
    while True:
        user_question = input("Your Question: ").strip()
        if user_question.lower() in ['exit', 'quit']:
            print("Exiting the chat. Goodbye!")
            break
        answer = ask_question(rag_chain, user_question)
        print(f"\n Assistant: {answer}\n")
