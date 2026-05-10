"""
Structured logging via structlog.

Every agent decision becomes a single JSON line in a per-fight .jsonl
file under ./logs/. This is the audit trail you read days later when
you need to know "why did the agent do X on turn 6?"

Two sinks:
  - stderr (console) — for live tailing during dev
  - logs/fight_<id>.jsonl — opened per fight via open_fight_log()

The console sink uses structlog's pretty dev renderer so dev output
stays readable. The file sink uses pure JSON so the log is
machine-parseable for replay/eval scripts later.
"""

import logging
import sys
from pathlib import Path

import structlog


LOG_DIR = Path("logs")
_configured = False


def setup_logging(level: str = "INFO") -> None:
    """Idempotent — safe to call multiple times. Configures structlog +
    a console handler. Per-fight file handlers are added later via
    open_fight_log()."""
    global _configured
    if _configured:
        return

    LOG_DIR.mkdir(exist_ok=True)

    # Shared processors: build the structured event dict.
    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
    ]

    structlog.configure(
        processors=shared_processors + [
            # ProcessorFormatter wraps the event so each handler can
            # render it differently (pretty for console, JSON for file).
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    # Console: pretty dev formatter
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.dev.ConsoleRenderer(colors=False),
            ],
        )
    )

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(console_handler)
    _configured = True


def open_fight_log(fight_id: str) -> logging.Handler:
    """Add a JSON file handler scoped to one fight. Returns the handler
    so the caller can detach it when the fight ends — otherwise every
    fight's logs would also leak into every other fight's file."""
    setup_logging()  # safe — idempotent
    path = LOG_DIR / f"fight_{fight_id}.jsonl"
    handler = logging.FileHandler(path)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=[
                structlog.contextvars.merge_contextvars,
                structlog.stdlib.add_log_level,
                structlog.processors.TimeStamper(fmt="iso"),
            ],
            processors=[
                structlog.stdlib.ProcessorFormatter.remove_processors_meta,
                structlog.processors.JSONRenderer(),
            ],
        )
    )
    logging.getLogger().addHandler(handler)
    return handler


def close_fight_log(handler: logging.Handler) -> None:
    logging.getLogger().removeHandler(handler)
    handler.close()
