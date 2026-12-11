"""Small helpers shared by the pipeline scripts (scripts/NN_*.py).

Each helper used to be copied into several scripts; it now lives here once, so a fix applies everywhere.
"""
import importlib.util
from pathlib import Path
from types import ModuleType

from .config import REPO_ROOT


def load_script(file_name: str, module_name: str) -> ModuleType:
    """Import a pipeline script as a module, to reuse its functions without running its main().

    The script files start with a digit (e.g. 11_threshold_calibration.py), so a plain `import` cannot
    load them; their `if __name__ == "__main__"` block does not run, since the module gets `module_name`.

    Args:
        file_name: file name inside scripts/, e.g. "11_threshold_calibration.py".
        module_name: name given to the loaded module (any name but "__main__").
    Returns:
        The executed module.
    """
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / "scripts" / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save_figure(fig, base: Path, dpi: int, exts: tuple = ("png", "pdf"), **savefig_kw) -> None:
    """Save a matplotlib figure as <base>.<ext> for every extension, then close it.

    Report figures are saved both as PNG (quick look, slides) and as PDF (vector, for the LaTeX report).

    Args:
        fig: the matplotlib figure.
        base: output path without extension; its folder is created if missing.
        dpi: resolution of the raster formats.
        exts: file extensions, in the order they are written.
        **savefig_kw: other arguments of `Figure.savefig` (e.g. facecolor).
    """
    import matplotlib.pyplot as plt
    base = Path(base)
    base.parent.mkdir(parents=True, exist_ok=True)
    for ext in exts:
        kw = dict(savefig_kw)
        if ext == "pdf":
            # no creation date: re-running a script leaves an unchanged figure byte-identical (versioned figures)
            kw.setdefault("metadata", {"CreationDate": None})
        fig.savefig(base.parent / f"{base.name}.{ext}", dpi=dpi, **kw)
    plt.close(fig)
