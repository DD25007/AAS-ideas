"""Phase UB: compile the two Cython extensions 3C needs (CCC/HDC/_HDC_utils.pyx, CCC/utils/_rerank.pyx) in place in a PATCHED COPY of upstream (usage: build_ext.py <dest>).
Cython 3.0.11 is installed only for this build, to --target /bhallukah/dd25007/envs/cython_build (pip, no change to the `hitl` env); the compiled .so files do not need Cython at run time.  Compiler flags as the
repository's setup.py (-fopenmp).  upstream/ is never touched."""
import os, sys, subprocess
dest = os.path.abspath(sys.argv[1]); CY = os.environ.get("UB_CYTHON_DIR", "/bhallukah/dd25007/envs/cython_build")      # dgx-b200: override via UB_CYTHON_DIR
setup = f'''
import numpy as np
from setuptools import Extension, setup
from Cython.Build import cythonize
ext = [Extension("CCC.HDC._HDC_utils", ["CCC/HDC/_HDC_utils.pyx"], extra_compile_args=["-fopenmp"], extra_link_args=["-fopenmp"], include_dirs=[np.get_include()]),
       Extension("CCC.utils._rerank", ["CCC/utils/_rerank.pyx"], extra_compile_args=["-fopenmp"], extra_link_args=["-fopenmp"], include_dirs=[np.get_include()])]
setup(name="ccc_ub_build", ext_modules=cythonize(ext, language_level=3), packages=[])
'''
open(f"{dest}/_ub_setup.py", "w").write(setup)
env = dict(os.environ, PYTHONPATH=CY + ":" + os.environ.get("PYTHONPATH", ""))
r = subprocess.run([sys.executable, "_ub_setup.py", "build_ext", "--inplace"], cwd=dest, env=env, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
so = [f for f in (os.listdir(f"{dest}/CCC/HDC") + os.listdir(f"{dest}/CCC/utils")) if f.endswith(".so")]
print("built:", so); sys.exit(0 if len(so) == 2 else 1)
