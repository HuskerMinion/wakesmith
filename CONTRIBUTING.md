# Contributing to wakesmith

Fixes, improvements and test results are welcome: open an issue or a pull request.

- **License of contributions.** wakesmith is licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE).
  By sending a contribution you agree that it is licensed under those same terms, and that the author may
  also license it, along with the rest of wakesmith, under other terms later. Send only work you have the
  right to give on those terms.
- **Tests.** Run the tests and lint before sending code, as the CI does, and add a test when you fix a
  bug. In a clone (with `espeak-ng` installed: `sudo apt install espeak-ng`):

  ```bash
  uv venv && uv pip install -e ".[dev]"
  uv pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
  uv run --no-sync python -c "from wakesmith import setup_env; setup_env.install_microwakeword()"
  uv run --no-sync pytest -q
  uv run --no-sync ruff check src tests && uv run --no-sync ruff format --check src tests
  ```

- **Numbers.** If a change claims a better model, show held-out results (recordings the model never trained
  on), scored the way the device runs it (`wakesmith test`), next to the run before the change.
- **Data.** Don't attach recordings of other people without their consent, and don't add datasets whose
  license doesn't allow this use; `src/wakesmith/assets.py` lists every download with its license.
