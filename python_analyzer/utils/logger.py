import logging


def setup_logger(
    name: str,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Sets up a logger with the specified name and logging level.

    Args:
        name (str): The name of the logger.
        level (int): The logging level (e.g., logging.INFO, logging.DEBUG).

    Returns:
        logging.Logger: Configured logger instance.
    """
    _logger = logging.getLogger(name)
    _logger.setLevel(level)

    if not _logger.hasHandlers():
        ch = logging.StreamHandler()
        ch.setLevel(level)

        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        ch.setFormatter(formatter)

        _logger.addHandler(ch)

    return _logger


logger = setup_logger("hash-tagger")
