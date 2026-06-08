import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "src")))

try:
    from citymind.ui.eoc_pyqt6 import launch_eoc_app
except ImportError as exc:
    print("Failed to launch PyQt6 UI. Ensure dependencies are installed.")
    print(f"Import error: {exc}")
    raise SystemExit(1) from exc


if __name__ == "__main__":
    raise SystemExit(launch_eoc_app())

