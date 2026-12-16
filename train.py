"""Compatibility entry point for previously queued full archive downloads."""
# Build portable filesystem paths.
from pathlib import Path
# Access command arguments and process settings.
import sys
# Reuse the training data pipeline.
from surveillance.train import train

# Keep old training commands working.
if __name__ == "__main__":
    # Read the queued task name.
    task = sys.argv[1]
    # Check for an earlier download in the root.
    archive = Path(task + ".zip")
    # Fall back to the structured archive directory.
    train(task, None, archive if archive.exists() else None)
