"""Gateway entrypoint: check Redis, then serve.

Usage: .venv/bin/python run_gateway.py [--host 127.0.0.1] [--port 8000]
Config via GATEWAY_* env vars (see gateway/config.py), e.g.:
    GATEWAY_SEMANTIC_THRESHOLD=0.85 .venv/bin/python run_gateway.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM routing gateway")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    check = subprocess.run([sys.executable, "scripts/check_env.py"])
    if check.returncode != 0:
        return check.returncode

    import uvicorn

    from gateway.app import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(main())
