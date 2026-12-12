"""Configure runtime logs with explicit UTC timestamps."""
import logging
import time


class UTCFormatter(logging.Formatter):
    converter = time.gmtime


def configure_logging(stream=None, log_path=None, error_path=None):
    handlers = [logging.StreamHandler(stream)]
    if log_path is not None:
        handlers.append(logging.FileHandler(log_path, mode="w", encoding="utf-8"))
    if error_path is not None:
        error_handler = logging.FileHandler(error_path, mode="w", encoding="utf-8")
        error_handler.addFilter(lambda record: record.levelno >= logging.WARNING
                                or getattr(record, "run_summary", False))
        handlers.append(error_handler)
    formatter = UTCFormatter(
        "%(asctime)s.%(msecs)03dZ %(levelname)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    for handler in handlers:
        handler.setFormatter(formatter)
    logging.basicConfig(level=logging.INFO, handlers=handlers, force=True)
