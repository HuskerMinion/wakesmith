"""Hugging Face downloads come from a fixed commit, so an upstream replacement can't break new installs."""

from __future__ import annotations

import contextlib
import re

from wakesmith import assets


def test_every_hugging_face_download_is_pinned_to_a_commit():
    hf = [a for a in assets.ASSETS.values() if a.url and a.url.startswith(assets.HF)]
    assert hf
    for a in hf:
        assert re.search(r"/resolve/[0-9a-f]{40}/", a.url), a.name


def test_german_thorsten_medium_comes_from_the_commit_matching_its_checksum():
    url = assets.ASSETS["tts-de-thorsten-medium"].url
    assert "/resolve/e7229f7d33a10e145e109b886d661984201ac3c4/" in url


def test_folder_snapshots_are_pinned_too():
    from wakesmith import commonvoice

    for a in assets.ASSETS.values():
        if a.hf_repo:
            assert re.fullmatch(r"[0-9a-f]{40}", assets.HF_REVISION[f"datasets/{a.hf_repo}"]), (
                a.name
            )
    assert re.fullmatch(r"[0-9a-f]{40}", assets.HF_REVISION[f"datasets/{commonvoice.HF_REPO}"])


def test_snapshot_download_gets_the_pinned_revision(tmp_path, monkeypatch):
    import sys
    import types

    seen = {}

    def fake(**kw):
        seen.update(kw)
        (tmp_path / "x.part").mkdir(exist_ok=True)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=fake)
    )
    a = next(a for a in assets.ASSETS.values() if a.hf_repo)
    monkeypatch.setattr(type(a), "local", property(lambda self: tmp_path / "x"))
    with contextlib.suppress(
        OSError
    ):  # the fake leaves an empty folder: only the call matters here
        assets._fetch_unlocked(a, progress=False)
    assert seen["revision"] == assets.HF_REVISION[f"datasets/{a.hf_repo}"]


def test_the_common_voice_hint_names_a_real_command():
    import inspect

    from typer.main import get_command

    from wakesmith import cli, commonvoice

    names = set(get_command(cli.app).commands)
    for cmd in re.findall(r"`wakesmith ([a-z-]+)", inspect.getsource(commonvoice)):
        assert cmd in names, cmd
