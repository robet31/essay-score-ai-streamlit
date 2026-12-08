from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


class _FakeColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeStreamlit(types.ModuleType):
    """Streamlit tiruan agar logika non-UI (database, router) bisa diuji tanpa server."""

    def __init__(self) -> None:
        super().__init__("streamlit")
        self.session_state: dict = {}
        self.secrets: dict = {}

    def cache_resource(self, *args, **kwargs):
        def decorate(fn):
            return fn

        return decorate

    def columns(self, spec, **kwargs):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeColumn() for _ in range(count)]

    def container(self, *args, **kwargs):
        return _FakeColumn()

    def button(self, *args, **kwargs):
        return False

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def load_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Muat app.py sebagai modul terpisah dengan database sementara."""
    monkeypatch.setenv("AES_DB_PATH", str(tmp_path / "app.db"))
    fake = FakeStreamlit()
    original = sys.modules.get("streamlit")
    sys.modules["streamlit"] = fake
    try:
        spec = importlib.util.spec_from_file_location("aes_app_under_test", ROOT / "app.py")
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        if original is None:
            sys.modules.pop("streamlit", None)
        else:
            sys.modules["streamlit"] = original


@pytest.fixture()
def aes_app(tmp_path, monkeypatch):
    return load_app(tmp_path, monkeypatch)
