from __future__ import annotations

import os

import uvicorn


def main() -> None:
    uvicorn.run(
        "planmymeals.api.app:create_app",
        factory=True,
        host=os.getenv("PMM_HOST", "127.0.0.1"),
        port=int(os.getenv("PMM_PORT", "8000")),
        reload=os.getenv("PMM_RELOAD", "0") == "1",
    )


if __name__ == "__main__":
    main()
