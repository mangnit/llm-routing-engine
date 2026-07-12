"""Phase 1 environment check: verify Redis is running and usable.

Run with the project venv: ``.venv/bin/python scripts/check_env.py``
Exits 0 if Redis passes a ping + SET/GET/DEL round-trip, non-zero otherwise
with the exact commands needed to fix it (WSL2 Ubuntu: no systemd — use
``service``, and services do not auto-start across WSL restarts).
"""

from __future__ import annotations

import sys

REDIS_URL = "redis://localhost:6379/0"

FIX_COMMANDS = """\
Redis is not reachable. Install and start it (WSL2 Ubuntu uses `service`,
not systemctl), then re-run this script:

    sudo apt update && sudo apt install -y redis-server
    sudo service redis-server start
    redis-cli ping   # expect: PONG

Note: WSL2 does not auto-start services — after a WSL restart you need
`sudo service redis-server start` again (or add it to ~/.bashrc or
/etc/wsl.conf [boot] command)."""


def main() -> int:
    try:
        import redis
    except ImportError:
        print("[check] FAIL: the 'redis' Python package is not installed.")
        print("[check] fix: .venv/bin/pip install redis")
        return 2

    client = redis.Redis.from_url(REDIS_URL, socket_connect_timeout=2, socket_timeout=2)
    try:
        if not client.ping():
            raise redis.ConnectionError("PING did not return PONG")
        version = client.info("server").get("redis_version", "unknown")

        probe_key = "_check_env_probe"
        client.set(probe_key, b"ok", ex=10)
        value = client.get(probe_key)
        client.delete(probe_key)
        if value != b"ok":
            print(f"[check] FAIL: SET/GET round-trip returned {value!r}, expected b'ok'")
            return 1
    except redis.RedisError as exc:
        print(f"[check] FAIL: cannot talk to Redis at {REDIS_URL}: {exc}")
        print()
        print(FIX_COMMANDS)
        return 1

    print(f"[check] OK: Redis {version} at {REDIS_URL} — ping + SET/GET/DEL round-trip passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
