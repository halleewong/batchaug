"""Backend selection through the top-level ``batchaug`` namespace."""
import pytest

import batchaug


@pytest.fixture(autouse=True)
def restore_backend():
    original = batchaug.get_backend()
    yield
    batchaug.set_backend(original)


def test_set_backend_applies_after_first_access():
    """Switching backend must affect transforms that were already accessed."""
    batchaug.set_backend("triton")
    assert batchaug.ScaleIntensity.__module__.startswith("batchaug.triton.")

    batchaug.set_backend("pytorch")
    assert batchaug.ScaleIntensity.__module__.startswith("batchaug.pytorch.")

    batchaug.set_backend("triton")
    assert batchaug.ScaleIntensity.__module__.startswith("batchaug.triton.")
