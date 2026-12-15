"""Compatibility entry point for previously queued full archive downloads."""
from pathlib import Path
import sys
from surveillance.train import train

if __name__ == "__main__":
    task = sys.argv[1]
    archive = Path(task + ".zip")
    train(task, None, archive if archive.exists() else None)
