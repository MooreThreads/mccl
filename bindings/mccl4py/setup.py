#
# Copyright (c) 2026 Moore Threads Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
#
import os
from pathlib import Path

from Cython.Build import cythonize
from setuptools import Extension, setup


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MCCL_HOME = ROOT / "build"


def _existing_dir(env_name: str, default: Path | None = None) -> str | None:
    value = os.environ.get(env_name)
    path = Path(value) if value else default
    if path and path.exists() and path.is_dir():
        return str(path)
    return None


mccl_home = _existing_dir("MCCL_HOME", DEFAULT_MCCL_HOME)
musa_home = _existing_dir("MUSA_HOME") or _existing_dir("MUSA_PATH")

include_dirs = []
library_dirs = []

if mccl_home:
    include_dirs.append(str(Path(mccl_home) / "include"))
    library_dirs.append(str(Path(mccl_home) / "lib"))
include_dirs.append(str(ROOT / "src" / "include"))

if musa_home:
    include_dirs.append(str(Path(musa_home) / "include"))


def calculate_modules(module: str):
    module_parts = module.split(".")

    lowpp_mod = module_parts.copy()
    lowpp_pyx = os.path.join(*lowpp_mod[:-1], f"{lowpp_mod[-1]}.pyx")
    lowpp_mod = ".".join(lowpp_mod)
    lowpp_ext = Extension(
        lowpp_mod,
        sources=[lowpp_pyx],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        language="c++",
        extra_compile_args=["-std=c++14"],
        libraries=["dl"],
    )

    cy_mod = module_parts.copy()
    cy_mod[-1] = f"cy{cy_mod[-1]}"
    cy_mod_pyx = os.path.join(*cy_mod[:-1], f"{cy_mod[-1]}.pyx")
    cy_mod = ".".join(cy_mod)
    cy_ext = Extension(
        cy_mod,
        sources=[cy_mod_pyx],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        language="c++",
        extra_compile_args=["-std=c++14"],
        libraries=["dl"],
    )

    inter_mod = module_parts.copy()
    inter_mod.insert(-1, "_internal")
    inter_mod_pyx = os.path.join(*inter_mod[:-1], f"{inter_mod[-1]}_linux.pyx")
    inter_mod = ".".join(inter_mod)
    inter_ext = Extension(
        inter_mod,
        sources=[inter_mod_pyx],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        language="c++",
        extra_compile_args=["-std=c++14"],
        libraries=["dl"],
    )

    inter_utils_mod = module_parts.copy()
    inter_utils_mod.insert(-1, "_internal")
    inter_utils_mod[-1] = "utils"
    inter_utils_mod_pyx = os.path.join(*inter_utils_mod[:-1], f"{inter_utils_mod[-1]}.pyx")
    inter_utils_mod = ".".join(inter_utils_mod)
    inter_utils_ext = Extension(
        inter_utils_mod,
        sources=[inter_utils_mod_pyx],
        include_dirs=include_dirs,
        library_dirs=library_dirs,
        language="c++",
        extra_compile_args=["-std=c++14"],
        libraries=["dl"],
    )

    return lowpp_ext, cy_ext, inter_ext, inter_utils_ext


ext_modules = [e for ext in ["mccl4py.bindings.mccl"] for e in calculate_modules(ext)]

compiler_directives = {
    "embedsignature": True,
}


setup(
    ext_modules=cythonize(
        ext_modules,
        force=True,
        verbose=True,
        language_level=3,
        compiler_directives=compiler_directives,
    ),
    zip_safe=False,
    options={"build_ext": {"inplace": False}},
)
