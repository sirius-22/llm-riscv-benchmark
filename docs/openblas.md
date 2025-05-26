# 2b. Install OPENBLAS

To install OPENBLAS follow the steps below:

```bash
# Navigate to the directory where you want to clone the repository
cd $SOURCE_PATH

# Load compiler (required to buld Openblas)
module load xuantie-gcc

# Clone the repository 
git clone https://github.com/OpenMathLib/OpenBLAS.git
git checkout v0.3.29

# Clean any previous builds (optional but recommended)
make clean

# build and install BLIS
make TARGET=C910V OPENMP=1 PREFIX=$BUILD_DIR -jN_CORES
make install
```

**Variables**:
- `SOURCE_PATH`: path to the directory where the repository will be cloned (e.g. `src/git`)
- `BUILD_DIR`: path where the build output will be installed (e.g. `build/git/blis`)
- `N_CORES`: number of CPU cores to use for the compilation (e.g. 8)

## Reference BLIS
Now that you have installed OPENBLAS on the installation folder, **remeber** to set the
`LD_LIBRARY_PATH` in the virtual environment [step 3](./virtualenv.md):

`LD_LIBRARY_PATH=$BUILD_DIR/lib:$LD_LIBRARY_PATH`
