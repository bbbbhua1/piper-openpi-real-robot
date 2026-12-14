"""Keep LAW's flat imports separate from the parent repository's model tests."""

from pathlib import Path

LAW_ROOT = Path(__file__).resolve().parent


def pytest_ignore_collect(collection_path, config):
    # Several tests and imported modules have the same names as those in sibling model directories.
    # Collect the LAW suites only when the caller targets this subtree directly.
    if collection_path.parent == LAW_ROOT and collection_path.name in {"models", "tests"}:
        for arg in config.args:
            target = (config.invocation_params.dir / arg.split("::", 1)[0]).resolve()
            if target == LAW_ROOT or LAW_ROOT in target.parents:
                return None
        return True
    return None
