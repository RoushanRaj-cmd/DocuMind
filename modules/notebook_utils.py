# modules/notebook_utils.py
from utils.logger import setup_logger
from utils.exceptions import log_exceptions

logger = setup_logger(__name__)

@log_exceptions
def generate_briefing(query_engine):
    """
    Generates a structured briefing document (Summary + Key Risks/Insights).
    Simulates the 'NotebookLM' overview.
    """
    logger.info("📝 Generating Briefing Document...")
    
    # We force a structured output via the prompt
    prompt = (
        "Analyze the provided document and generate a structured briefing "
        "using the following format strictly:\n"
        "## Executive Summary\n"
        "[Provide a concise 3-sentence summary]\n\n"
        "## Key Insights\n"
        "- [Insight 1]\n"
        "- [Insight 2]\n"
        "- [Insight 3]\n\n"
        "## Critical Data/Methodology\n"
        "[Mention specific models, numbers, or techniques used]"
    )
    
    response = query_engine.query(prompt)
    return response.response

@log_exceptions
def generate_suggested_questions(query_engine):
    """
    Generates 3 follow-up questions to guide the user.
    """
    logger.info("🤔 Generating Suggested Questions...")
    
    prompt = (
        "Based on the document, suggest 3 specific, interesting questions "
        "a user might want to ask to learn more. "
        "Return ONLY the questions, separated by newlines."
    )
    
    response = query_engine.query(prompt)
    
    # Clean up the output into a python list
    questions_text = response.response.strip()
    questions = [q.strip() for q in questions_text.split('\n') if "?" in q]
    
    return questions[:3] # Ensure we return max 3

@log_exceptions
def generate_podcast_script(query_engine):
    """
    Generates a conversational script between two hosts.
    """
    logger.info("🎙️ Generating Podcast Script...")
    
    prompt = (
        "Turn the key findings of this document into a 2-minute engaging podcast script "
        "between two hosts, 'Alex' (skeptical/curious) and 'Jamie' (expert/enthusiastic). "
        "Focus on the 'Why this matters' aspect. "
        "Strictly use this format:\n"
        "Alex: [Line]\n"
        "Jamie: [Line]\n"
        "Alex: [Line]\n"
        "..."
    )
    
    response = query_engine.query(prompt)
    return response.response

if __name__ == "__main__":
    # TEST BLOCK
    from ingestion import load_document
    from rag import create_query_engine
    
    # 1. Setup
    docs = load_document("modules/test.pdf")
    engine = create_query_engine(docs)
    
    # 2. Test Briefing
    briefing = generate_briefing(engine)
    print("\n--- BRIEFING DOC ---\n")
    print(briefing)
    
    # 3. Test Suggestions
    suggestions = generate_suggested_questions(engine)
    print("\n--- SUGGESTIONS ---\n")
    for q in suggestions:
        print(f"👉 {q}")