import logging
import os
from logging.handlers import RotatingFileHandler


def setup_logger(name="DocuMind", log_dir="logs", log_file="app.log", level=logging.DEBUG):
    """
    Sets up a detailed logger with console and file output.
    """
    # Create the log directory if it doesn't exist
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Avoid duplicate logs if setup_logger is called multiple times
    if logger.hasHandlers():
        logger.handlers.clear()

    # Detailed formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s"
    )

    # File Handler - Rotates after reaching 5MB, keeps 3 backups
    file_handler = RotatingFileHandler(
        os.path.join(log_dir, log_file), maxBytes=5 * 1024 * 1024, backupCount=3
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # Console Handler - Outputs to terminal
    console_handler = logging.StreamHandler()
    console_handler.setLevel(
        logging.INFO
    )  # Keep terminal less cluttered with INFO level as default
    console_handler.setFormatter(formatter)

    # Add both handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger
