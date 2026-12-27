"""Feature pools without microWakeWord, or with a worker that can't start: a clear error, not a hang."""

import sys
from multiprocessing import get_context

import pytest

from wakesmith import assets, hardware, mww, oww, project


@pytest.fixture
def no_microwakeword(monkeypatch):
    # None in sys.modules makes the import raise ImportError
    monkeypatch.setitem(sys.modules, "microwakeword.audio.augmentation", None)


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "projects"))
    return project.create("hey jarvis", negatives=["jarvis"])


def _no_downloads(*_a, **_k):
    raise AssertionError("fetched data before checking microWakeWord")


@pytest.mark.parametrize("build", [mww.build_features, oww.build_features])
def test_feature_builds_stop_up_front_without_microwakeword(
    proj, no_microwakeword, monkeypatch, build
):
    monkeypatch.setattr(assets, "fetch", _no_downloads)
    with pytest.raises(RuntimeError, match="run `wakesmith setup` again"):
        build(proj, 2, log=lambda *_: None)


def _broken_init(_arg):
    raise ImportError("No module named 'microwakeword'")


def _task(x):
    hardware.check_worker()
    return x


def test_a_worker_that_cannot_start_fails_the_task_instead_of_looping():
    with (
        get_context("fork").Pool(
            1, initializer=hardware.guarded_init, initargs=(_broken_init, 0)
        ) as pool,
        pytest.raises(RuntimeError, match="worker didn't start: ImportError"),
    ):
        pool.apply_async(_task, (1,)).get(timeout=30)  # before: workers respawned forever


def test_disk_free_before_the_data_folder_exists(tmp_path):
    """A new computer: doctor and serve ask for the free space of a data folder setup hasn't made yet."""
    from wakesmith import hardware

    missing = tmp_path / "no" / "such" / "share" / "wakesmith"
    assert hardware.disk_free_gb(str(missing)) == hardware.disk_free_gb(str(tmp_path))
