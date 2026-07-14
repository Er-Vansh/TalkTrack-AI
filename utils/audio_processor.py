import os

import yt_dlp
from pydub import AudioSegment

DOWNLOAD_DIR = "downloads"
os.makedirs(DOWNLOAD_DIR, exist_ok=True)

def download_youtube_audio(url :str) -> str:
    """
    Downloads audio from a YouTube video and saves it as a WAV file.
    """
    ydl_opts = {
        'format': 'bestaudio/best',
        'outtmpl': os.path.join(DOWNLOAD_DIR, '%(title)s.%(ext)s'),
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        "quiet": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        audio_file = ydl.prepare_filename(info).replace('.webm', '.wav').replace('.m4a', '.wav')

    return audio_file




def convert_audio_to_wav(input_path: str) -> str:
    """
    Converts an audio file to WAV format.
    """
    output_path = os.path.splitext(input_path)[0] + "_converted.wav"
    audio = AudioSegment.from_file(input_path)
    audio = audio.set_channels(1).set_frame_rate(16000)  # Convert to mono and set frame rate
    audio.export(output_path, format="wav")
    return output_path




def chunk_audio(wav_path :str, chunk_minutes : int = 10) -> list:
    audio = AudioSegment.from_wav(wav_path)
    chunk_length_ms = chunk_minutes * 60 * 1000  # Convert minutes to milliseconds
    
    chunk_paths = []
    for i, start in enumerate(range(0, len(audio), chunk_length_ms)):
        chunk = audio[start:start + chunk_length_ms]
        chunk_path = os.path.splitext(wav_path)[0] + f"_chunk_{i}.wav"
        chunk.export(chunk_path, format="wav")
        chunk_paths.append(chunk_path)
    return chunk_paths

  

def process_input(source: str) -> list:
    """
    Processes the input source, which can be a YouTube URL or a local audio file path.
    Returns a list of paths to the processed audio chunks.
    """
    if source.startswith("http://") or source.startswith("https://"):
        print("Detected Youtube URL. Downloading audio...")
        audio_path = download_youtube_audio(source)
    else:
        print("Detected local audio file. Processing...")
        audio_path = convert_audio_to_wav(source)

    print("Chunking Audio....")
    converted_audio_path = convert_audio_to_wav(audio_path)
    chunk_paths = chunk_audio(converted_audio_path, chunk_minutes=2)
    
    return chunk_paths