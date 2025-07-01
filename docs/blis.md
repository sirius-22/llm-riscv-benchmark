# 2a. Install BLIS

To install BLIS follow the steps below:

```bash
# Navigate to the directory where you want to clone the repository
cd $SOURCE_PATH

# Load GCC (required to buld BLIS)
module load gcc-14.2.0

# Clone the repository and switch to the correct branch
git clone https://github.com/evenieri/blis_xtheadvector/tree/ev/vector_lmul4
cd blis_xtheadvector
git checkout ev/vector_lmul4

# Clean any previous builds (optional but recommended)
make clean

# Configure, build and install BLIS
./configure --prefix=$BUILD_DIR --enable-cblas rv64iv
make -j$N_CORES
make install
```

**Variables**:
- `SOURCE_PATH`: path to the directory where the repository will be cloned (e.g. `src/git`)
- `BUILD_DIR`: path where the build output will be installed (e.g. `build/git/blis`)
- `N_CORES`: number of CPU cores to use for the compilation (e.g. 8)

## Reference BLIS
Now that you have installed BLIS on the installation folder, **remeber to set the
`LD_LIBRARY_PATH`** system variable:

`LD_LIBRARY_PATH=$BUILD_DIR/lib:$LD_LIBRARY_PATH`
