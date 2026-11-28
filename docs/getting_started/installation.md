# Installation

**In one sentence.** ViSta is a Python package with a compiled kernel
(`ms_ops`: C++ with OpenMP); `pip install` builds the kernel and installs
the dependencies in one step.

**To try it without installing anything**, open the
[example notebook](../examples/index) in Google Colab: it installs
everything by itself.

## Requirements

**Python** ≥ 3.10 and

```text
numpy >= 1.21
dask >= 2022.1
dask-ms >= 0.2.18
xarray >= 0.19
python-casacore >= 3.5      # reading and writing Measurement Sets
zarr >= 2.12                # the stack (zarr 2 or 3; the store is v2 either way)
numcodecs >= 0.10
astropy >= 5.0              # coordinates, luminosity distances
scipy >= 1.7                # the measurement
matplotlib >= 3.4           # figures
```

**To build the kernel**: a C++ compiler with OpenMP (GCC). CMake and
`pybind11` are fetched by `pip` when they are missing.

CASA is **not** needed (`python-casacore` is, and its wheels carry the
data tables it uses). To image a stack, `vista.export_ms` writes it as a
Measurement Set for CASA's `tclean`.

## Install

```bash
git clone https://github.com/martitors/ViSta-HPC.git
cd ViSta-HPC
pip install .
```

`pip install .` compiles the kernel, installs the package with its
dependencies and the command `vista-hpc`. Build on the kind of machine that
will run the stacking (on a cluster, on its login node, with the compiler
of the machine).

## Check

```bash
python -c "import vista; from vista import ms_ops; print(vista.__version__, ms_ops.__file__)"
vista-hpc --help
```

## From the repository, without installing

To change the code and use it from the checkout:

```bash
pip install -r requirements.txt pybind11
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build
export PYTHONPATH=/path/to/ViSta-HPC:$PYTHONPATH
```

`cmake --install` puts the module (`ms_ops*.so`) in the `vista/`
directory of the checkout; `./run_vista.sh` runs the command line from
there.

**Without the kernel** the stacking does not run. The continuum subtraction
and the compression fall back to NumPy (much slower). The measurement needs
only NumPy and SciPy, so it can be repeated on a laptop from the statistics.

## On Google Colab

The [example notebook](../examples/index) installs and builds everything by
itself: open it in Colab and run all the cells.

## Building this documentation

```bash
pip install -r docs/requirements.txt
sphinx-build -b html docs docs/_build/html
```
