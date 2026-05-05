"""
run.py — Entry point for the MDR AI System.
Run with:  python run.py
Or via Gunicorn:  gunicorn run:app
"""

import logging
import os

from app import create_app, socketio

logger = logging.getLogger(__name__)

# Create the Flask app instance (used by Gunicorn via `run:app`)
app = create_app()


if __name__ == "__main__":
    # ── Development server ─────────────────────────────────────────────────────
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_ENV", "development") == "development"

    logger.info("Starting MDR AI System on http://0.0.0.0:%d", port)

    # Use SocketIO's run() so WebSocket events work in development
    socketio.run(
        app,
        host="0.0.0.0",
        port=port,
        debug=debug,
        use_reloader=False,
        log_output=True,
    )
