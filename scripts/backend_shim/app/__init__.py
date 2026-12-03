"""Shim: expose westa-app/backend/app submodules without running its __init__.py
(which starts the Quart web app). The backend source files are used unmodified.
Set WESTA_APP_DIR to the westa-app checkout (default: ~/Documents/Git/westa-app)."""
import os
from pathlib import Path

__path__ = [str(Path(os.environ.get("WESTA_APP_DIR", Path.home() / "Documents/Git/westa-app")) / "backend" / "app")]
