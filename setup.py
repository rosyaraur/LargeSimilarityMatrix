
import sys
from setuptools import setup, Extension
import pybind11

compile_args = ['-O3']
link_args = []

if sys.platform == 'win32':
    compile_args.append('/openmp')
elif sys.platform == 'darwin':
    compile_args.extend(['-Xpreprocessor', '-fopenmp'])
    link_args.append('-lomp')
else:
    compile_args.append('-fopenmp')
    link_args.append('-fopenmp')

ext_modules = [
    Extension(
        "landmark_core_fb03c6",
        ["landmark_core_fb03c6.cpp"],
        include_dirs=[pybind11.get_include()],
        extra_compile_args=compile_args,
        extra_link_args=link_args,
        language="c++"
    )
]

setup(name="landmark_core_fb03c6", ext_modules=ext_modules)
    