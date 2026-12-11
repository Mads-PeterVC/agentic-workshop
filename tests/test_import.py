"""Placeholder so the suite is not empty; replace once real tests exist."""

import importlib


def test_package_imports() -> None:
    module = importlib.import_module("gpmlip")
    assert module.__doc__ is not None
