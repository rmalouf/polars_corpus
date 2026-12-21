"""Fixtures shared across test modules."""

from pathlib import Path

import pytest


@pytest.fixture
def write_corpus(tmp_path: Path):
    """Write each string to its own file and hand back the paths."""

    def write(*contents: str) -> list[Path]:
        paths = []
        for i, content in enumerate(contents):
            path = tmp_path / f"corpus{i}.txt"
            path.write_text(content)
            paths.append(path)
        return paths

    return write
