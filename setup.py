"""
Alternate build path via pip install -e .
Wraps the cmake build so `pip install .` works in the Docker image.
"""
import subprocess, sys, os
from pathlib import Path
from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeBuild(build_ext):
    def build_extension(self, ext):
        build_dir = Path(self.build_temp) / "cmake_build"
        build_dir.mkdir(parents=True, exist_ok=True)

        source_dir = Path(__file__).parent.resolve()
        lib_out    = Path(self.get_ext_fullpath(ext.name)).parent.resolve()
        lib_out.mkdir(parents=True, exist_ok=True)

        arch = os.environ.get("CUDA_ARCH", "70;75;80;86;90")

        subprocess.check_call([
            "cmake", str(source_dir),
            f"-DCMAKE_BUILD_TYPE=Release",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_INSTALL_PREFIX={lib_out}",
            f"-Dpybind11_DIR={_pybind11_cmake_dir()}",
        ], cwd=build_dir)

        jobs = os.cpu_count() or 4
        subprocess.check_call(["cmake", "--build", ".", f"-j{jobs}"], cwd=build_dir)
        subprocess.check_call(["cmake", "--install", "."], cwd=build_dir)


def _pybind11_cmake_dir():
    import pybind11
    return pybind11.get_cmake_dir()


setup(
    name="gpu_itemset_mining",
    version="0.1.0",
    description="GPU-accelerated Apriori frequent-itemset mining (CUDA bitset kernels)",
    ext_modules=[Extension("gpu_mining_ext", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    packages=["gpu_mining"],
    package_dir={"gpu_mining": "python"},
    python_requires=">=3.8",
    install_requires=["numpy", "pandas"],
    extras_require={"dev": ["mlxtend", "pytest"]},
)
