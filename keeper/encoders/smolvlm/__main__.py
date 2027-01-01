"""CLI entry point for ``python -m keeper.encoders.smolvlm``."""

from .model import main

if __name__ == "__main__":  # run as `uv run python -m keeper.encoders.smolvlm --image ... --prompt ...`
    main()
