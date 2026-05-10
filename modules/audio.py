# modules/audio.py
import edge_tts
import asyncio
from utils.logger import setup_logger
from utils.exceptions import async_log_exceptions

logger = setup_logger(__name__)

# Voice Config
VOICE_ALEX = "en-US-GuyNeural"      # Deep, calm male voice
VOICE_JAMIE = "en-US-AriaNeural"    # Energetic female voice

@async_log_exceptions
async def generate_audio_file(script_text, output_file="podcast.mp3"):
    """
    Takes a script text (Alex: ..., Jamie: ...) and generates a single MP3.
    """
    logger.info(f"🔊 Synthesizing Audio to {output_file}...")
    
    # Open file in write-binary mode
    with open(output_file, "wb") as file:
        lines = script_text.split('\n')
        
        for line in lines:
            line = line.strip()
            if not line: continue
            
            # Determine speaker and text
            if line.startswith("Alex:"):
                text = line.replace("Alex:", "").strip()
                voice = VOICE_ALEX
            elif line.startswith("Jamie:"):
                text = line.replace("Jamie:", "").strip()
                voice = VOICE_JAMIE
            else:
                continue # Skip narration or malformed lines
            
            # Generate audio for this line
            communicate = edge_tts.Communicate(text, voice)
            
            # Stream chunks and write directly to file
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    file.write(chunk["data"])
                    
    logger.info("✅ Audio generation complete!")
    return output_file

if __name__ == "__main__":
    # TEST BLOCK
    # We use a dummy script to test the voices without needing the LLM
    dummy_script = """
    Alex: Wait, so you're telling me this AI can actually read?
    Jamie: Not just read, Alex! It can understand tables, summarize charts, and even speak to us.
    Alex: That sounds too good to be true.
    """
    
    asyncio.run(generate_audio_file(dummy_script, "test_podcast.mp3"))