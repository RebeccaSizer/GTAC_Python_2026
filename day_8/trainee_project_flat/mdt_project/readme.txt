Looking closely at your previous pytest failure log, there is a path and version mismatch happening under the hood:

1. **Path Divergence:** You ran the tests from `...\Day 8\Backup 2`, but pytest executed tests from a parallel or parent directory: `..\mdt_project\tests\test_report.py`.
2. **Code Ghosting (The "Streamlined" Version):** The failure log explicitly quoted a docstring from the failing test: *`"as implemented in the streamlined report.py."`* This test was trying to use population frequency metrics (`min_af`) and completely lacked the depth tracking logic (`min_dp`) and the `add_qc_flag` method.

**Root Cause:** Python is importing an old, cached, or different version of the `mdt_reporter` package installed in your environment (likely via an old editable `pip install -e .` from the `mdt_project` directory), rather than using the local files you are currently editing.

---

### How to Fix It

To force Python and pytest to look at your current local files instead of the ghost version, follow these steps in your PowerShell terminal:

#### 1. Identify where Python is pulling the library from

Run this one-liner to see the exact file path of the package currently active in your environment:

```powershell
python -c "import mdt_reporter; print(mdt_reporter.__file__)"

```

If this points to a directory inside `mdt_project` or your global `site-packages` instead of your current workspace, your environment is conflicted.

#### 2. Reset your editable installation

If you previously installed the project using `pip install -e .`, navigate to your current project root directory (where your current `pyproject.toml` or `setup.py` lives) and refresh the binding:

```powershell
pip uninstall mdt_reporter -y
pip install -e .

```

#### 3. Explicitly set the Python Path for Pytest

If you aren't using an editable install and are relying on a raw `src/` layout, force Python to prioritize your current local `src` directory by setting the environment variable right before running pytest:

```powershell
$env:PYTHONPATH="src"
python -m pytest

```

#### 4. Clear the cache (Just in case)

Sometimes aggressive caching preserves old structural definitions. Wipe the local pytest cache before rerunning:

```powershell
python -m pytest --cache-clear

```