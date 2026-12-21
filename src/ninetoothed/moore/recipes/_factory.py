"""Materialize parameterized NineToothed recipe modules into the build tree."""

import importlib.util
from pathlib import Path
import textwrap


def materialize_recipe(out_dir: Path, module_name: str, source: str):
    """Write a generated recipe module under `out_dir/_recipes` and import it.

    NineToothed's Python frontend inspects AST source via `inspect.getsource`,
    so parameterizing dtype or split count from a single source template avoids
    duplicating kernel bodies while remaining fully lowerable.
    """
    recipe_dir = Path(out_dir) / "_recipes"
    recipe_dir.mkdir(parents=True, exist_ok=True)
    module_path = recipe_dir / f"{module_name}.py"
    module_path.write_text(textwrap.dedent(source).lstrip())

    spec = importlib.util.spec_from_file_location(module_name, module_path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load generated recipe module `{module_name}`.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module
