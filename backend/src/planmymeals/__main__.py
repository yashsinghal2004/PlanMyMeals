from __future__ import annotations

import os

import uvicorn

from planmymeals.core.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "planmymeals.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        reload=os.getenv("PMM_RELOAD", "0") == "1",
    )


if __name__ == "__main__":
    main()
