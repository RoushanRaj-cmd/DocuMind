import functools

from utils.logger import setup_logger

logger = setup_logger(__name__)


class DocuMindError(Exception):
    """Base exception for all DocuMind related errors."""

    def __init__(self, message="An error occurred in DocuMind."):
        self.message = message
        super().__init__(self.message)


class IngestionError(DocuMindError):
    """Raised when there's an error parsing or ingesting a document."""

    pass


class AudioGenerationError(DocuMindError):
    """Raised when audio generation or TTS fails."""

    pass


class QueryEngineError(DocuMindError):
    """Raised when the RAG query engine fails to build or query."""

    pass


class NotebookUtilsError(DocuMindError):
    """Raised when generating briefing or podcast scripts fails."""

    pass


def log_exceptions(func):
    """
    Decorator to automatically catch and log exceptions for synchronous functions.
    It logs the error using the configured logger and re-raises it.
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Exception in '{func.__name__}': {str(e)}", exc_info=True)
            raise

    return wrapper


def async_log_exceptions(func):
    """
    Decorator to automatically catch and log exceptions for asynchronous functions.
    """

    @functools.wraps(func)
    async def wrapper(*args, **kwargs):
        try:
            return await func(*args, **kwargs)
        except Exception as e:
            logger.error(f"Async exception in '{func.__name__}': {str(e)}", exc_info=True)
            raise

    return wrapper
