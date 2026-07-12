"""Online request path (Phase 1): FastAPI gateway + dual-layer cache + telemetry.

``app`` (heavy: FastAPI, torch) is imported lazily by consumers; importing the
package only pulls the light config/schemas surface.
"""

from .config import GatewayConfig

__all__ = ["GatewayConfig"]
