"""The exported microWakeWord model names the front end its cutoff was tuned on."""

from __future__ import annotations

import pytest

from wakesmith import export, mww, project


@pytest.fixture
def proj(tmp_path, monkeypatch):
    monkeypatch.setenv("WAKESMITH_PROJECTS", str(tmp_path / "projects"))
    return project.create("hey jarvis", negatives=["jarvis", "hey harvest"])


def _tiny_tflite() -> bytes:
    import tensorflow as tf

    m = tf.keras.Sequential([tf.keras.Input((4,)), tf.keras.layers.Dense(1)])
    return tf.lite.TFLiteConverter.from_keras_model(m).convert()


@pytest.mark.parametrize("frontend", ["tflm", "zserge"])
def test_export_tags_the_projects_frontend(proj, frontend):
    model = mww.model_path(proj)
    model.parent.mkdir(parents=True)
    model.write_bytes(_tiny_tflite())
    proj.microwakeword.frontend = frontend
    export.export(proj)
    exported = proj.path("export", "microwakeword", "hey_jarvis.tflite")
    assert export.model_frontend(exported) == frontend
    assert export.model_frontend(model) is None  # the trained model itself stays untagged


def test_tagging_keeps_every_weight_and_operator(proj):
    from tensorflow.lite.tools import flatbuffer_utils as fu

    model = mww.model_path(proj)
    model.parent.mkdir(parents=True)
    model.write_bytes(_tiny_tflite())
    export.export(proj)
    a = fu.read_model(str(model))
    b = fu.read_model(str(proj.path("export", "microwakeword", "hey_jarvis.tflite")))
    assert len(b.buffers) == len(a.buffers) + 1
    for x, y in zip(a.buffers, b.buffers):
        assert list(x.data if x.data is not None else []) == list(
            y.data if y.data is not None else []
        )
    for g, h in zip(a.subgraphs, b.subgraphs, strict=True):
        assert [(o.opcodeIndex, list(o.inputs), list(o.outputs)) for o in g.operators] == [
            (o.opcodeIndex, list(o.inputs), list(o.outputs)) for o in h.operators
        ]
    names = [m.name for m in b.metadata]
    assert [m.name for m in a.metadata or []] == names[:-1] and names[-1] in (
        b"mww_feature_frontend",
        "mww_feature_frontend",
    )


def test_the_tag_follows_the_front_end_the_pick_used(proj):
    import json

    model = mww.model_path(proj)
    model.parent.mkdir(parents=True)
    model.write_bytes(_tiny_tflite())
    cands = proj.path("mww", "candidates")
    kept = cands / "s1" / model.relative_to(proj.path("mww", "trained"))
    kept.parent.mkdir(parents=True)
    kept.write_bytes(model.read_bytes())
    (cands / "pick.json").write_text(json.dumps({"picked": 1, "frontend": "zserge"}))
    proj.microwakeword.frontend = "tflm"  # changed after training: the model was picked on zserge
    out = proj.path("export", "microwakeword", "hey_jarvis.tflite")
    export.export(proj)
    assert export.model_frontend(out) == "zserge"
    # retrained since with one candidate: the old pick.json no longer describes the model
    model.write_bytes(model.read_bytes() + b"\0")
    export.export(proj)
    assert export.model_frontend(out) == "tflm"


def test_a_combined_model_takes_the_tag_of_the_round_it_was_built_from(proj):
    import json

    for d, fe in (("candidates", "tflm"), ("candidates.previous", "zserge")):
        proj.path("mww", d).mkdir(parents=True)
        proj.path("mww", d, "pick.json").write_text(json.dumps({"picked": 1, "frontend": fe}))
    assert export.picked_frontend(proj, {"previous": True}) == "zserge"
    assert export.picked_frontend(proj, {"previous": False}) == "tflm"


def test_after_a_stopped_round_the_tag_comes_from_the_round_before(proj):
    import json

    model = mww.model_path(proj)
    model.parent.mkdir(parents=True)
    model.write_bytes(_tiny_tflite())
    prev = proj.path("mww", "candidates.previous")
    kept = prev / "s2" / model.relative_to(proj.path("mww", "trained"))
    kept.parent.mkdir(parents=True)
    kept.write_bytes(model.read_bytes())
    (prev / "pick.json").write_text(json.dumps({"picked": 2, "frontend": "tflm"}))
    proj.microwakeword.frontend = "zserge"  # set for the round that was stopped
    assert export.picked_frontend(proj) == "tflm"
