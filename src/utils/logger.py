"""
Structured logging utility for Diagnexa experiments.

Provides a factory function to create JSON-structured loggers with
console and file output. Ensures consistent logging format across
experiments and runtime.
"""

import logging
import sys
from typing import Optional
from datetime import datetime

import json


def setup_json_formatter() -> logging.Formatter:
    """
    Create a structured JSON formatter for logging.

    Output format:
    {
        "timestamp": "2026-11-25T14:30:00.123456",
        "level": "INFO",
        "logger": "src.utils.logger",
        "message": "Experiment started",
        "additional_data": {...}
    }

    Returns:
        logging.Formatter: Custom JSON formatter
    """
    class JSONFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            log_entry = {
                "timestamp": datetime.utcnow().isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
                "module": record.module,
                "line": record.lineno
            }

            # Add extra attributes if any
            for key, value in record.__dict__.items():
                if not key.startswith("_") and key not in [
                    "args", "asctime", "created", "exc_info",
                    "exc_text", "filename", "funcName", "levelname",
                    "lineno", "message", "module", "msecs", "msg",
                    "name", "pathname", "processName", "process",
                    "relativeCreated", "stack_info", "threadName", "thread"
                ]:
                    log_entry[key] = value

            return json.dumps(log_entry)

    return JSONFormatter()


def get_logger(
    name: str,
    log_file: Optional[str] = None,
    log_level: str = "INFO"
) -> logging.Logger:
    """
    Create a structured JSON logger for experiments and runtime.

    Args:
        name: Logger name (typically __name__ of the module)
        log_file: Optional path to file output. If None, logs only to console.
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

    Returns:
        logging.Logger: Configured logger instance

    Example:
        >>> logger = get_logger(__name__, log_file="logs/experiment.log")
        >>> logger.info("Training epoch 10 started", epoch=10, loss=0.12345)
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, log_level.upper()))

    # Avoid duplicate handlers
    if logger.handlers:
        return logger

    # Colored console format
    console_format = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(getattr(logging, log_level.upper()))
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # File output (JSON format) if specified
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(getattr(logging, log_level.upper()))
        file_handler.setFormatter(setup_json_formatter())
        logger.addHandler(file_handler)

    return logger


# Convenience aliases for common use cases
def get_experiment_logger(log_dir: str = "experiments") -> logging.Logger:
    """
    Create a logger optimized for experiment tracking.

    Logs to `{log_dir}/diagnexa_{timestamp}.log` with experiment-specific metadata.

    Args:
        log_dir: Directory to store experiment logs

    Returns:
        logging.Logger: Experiment logger
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"diagnexa_{timestamp}.log")

    return get_logger("diagnexa.experiment", log_file=log_file)


def get_mlflow_logger(log_to_mlflow: bool = True) -> logging.Logger:
    """
    Create a logger configured for MLflow integration.

    Args:
        log_to_mlflow: If True, additional MLflow fields added to logs

    Returns:
        logging.Logger: MLflow-ready logger
    """
    logger = get_logger("diagnexa.mlflow")

    # Add MLflow trace attributes
    if not hasattr(logger, "_mlflow_logged"):
        logger._mlflow_logged = True

    return logger