"""0.4.17: PyTorch 2.16 removed torch.jit.script, and `wakesmith setup` installs the newest PyTorch on a
Mac, a computer without a graphics card or one with an Intel one, so a @torch.jit.script left in the
voice code stopped wakesmith from starting."""

import ast
from pathlib import Path

import wakesmith


def _jit_uses(tree: ast.AST) -> list[int]:
    """Lines that use torch.jit in any form: torch.jit.x (also through `import torch as t`), import
    torch.jit (as ...), from torch.jit import x, from torch import jit. Comments and strings don't
    count."""
    names = {"torch"} | {
        a.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for a in node.names
        if a.name == "torch" and a.asname
    }
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "jit":
            if isinstance(node.value, ast.Name) and node.value.id in names:
                lines.append(node.lineno)
        elif isinstance(node, ast.Import):
            if any(a.name == "torch.jit" or a.name.startswith("torch.jit.") for a in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.ImportFrom) and node.module:
            jit_module = node.module == "torch.jit" or node.module.startswith("torch.jit.")
            jit_name = node.module == "torch" and any(a.name == "jit" for a in node.names)
            if jit_module or jit_name:
                lines.append(node.lineno)
    return lines


def test_the_scan_finds_every_form():
    code = (
        "import torch\n@torch.jit.script\ndef f(): pass\n"
        "import torch.jit as j\nfrom torch.jit import script\nfrom torch import jit\n"
        "# torch.jit.script in a comment\ns = 'torch.jit.script in a string'\n"
        "import torch as t\nt.jit.trace\nself.jit = 1\n"
    )
    assert sorted(_jit_uses(ast.parse(code))) == [2, 4, 5, 6, 10]


def test_no_torchscript_in_wakesmith():
    src = Path(wakesmith.__file__).parent
    used = [
        f"{f.relative_to(src)}:{n}"
        for f in src.rglob("*.py")
        for n in _jit_uses(ast.parse(f.read_text(encoding="utf-8"), str(f)))
    ]
    assert used == []


def test_the_voice_gate_runs_without_torchscript():
    import torch

    from wakesmith.tts.vits import commons

    a, b = torch.ones(1, 4, 3), torch.zeros(1, 4, 3)
    out = commons.fused_add_tanh_sigmoid_multiply(a, b, torch.IntTensor([2]))
    assert out.shape == (1, 2, 3)
    assert torch.allclose(out, torch.tanh(a[:, :2]) * torch.sigmoid(a[:, 2:]))
