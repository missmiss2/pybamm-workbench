"""Start the workbench with the Pillow CVE-2026-137940 mitigation enabled."""

import runpy
import sys
from pathlib import Path


def disable_pillow_image_math() -> None:
    """Block the unused Python wrapper and its native extension until Pillow is patched."""
    modules = ("PIL.ImageMath", "PIL._imagingmath")
    if any(sys.modules.get(name) is not None for name in modules):
        raise RuntimeError("请在新的 Python 进程中启动工作台，避免已加载的 Pillow 图像运算模块。")
    for name in modules:
        sys.modules[name] = None


if __name__ == "__main__":
    disable_pillow_image_math()
    app = Path(__file__).resolve().with_name("streamlit_app.py")
    sys.argv[1:1] = ["run", str(app)]
    runpy.run_module("streamlit", run_name="__main__", alter_sys=True)
