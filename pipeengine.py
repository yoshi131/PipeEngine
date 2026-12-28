"""Select one backend before loading any model or CUDA library."""
import argparse
import runpy
import sys
from pathlib import Path

BACKENDS = {"qwen4": "pipe2_server", "muse": "pipe2_muse"}


def main():
    parser = argparse.ArgumentParser(description="PipeEngine v2")
    parser.add_argument("backend", choices=BACKENDS)
    parser.add_argument("options", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    server = Path(__file__).resolve().parent / "server"
    entry = server / (BACKENDS[args.backend] + ".py")
    sys.path.insert(0, str(server))
    sys.argv = [str(entry), *args.options]
    runpy.run_path(str(entry), run_name="__main__")


if __name__ == "__main__":
    main()
