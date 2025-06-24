# 4. Install PyTorch

To install PyTorch follow the steps below:

```bash
# Navigate to the directory where you want to clone the repository
cd $SOURCE_PATH


# Clone the repository and switch to the correct branch
git clone --recursive https://github.com/pytorch/pytorch
cd pytorch

# ACTIVATE Python virtual environment (optional but recommended)
source $VIRT_ENV_PATH/bin/activate

#set flags
echo 'export USE_OPENMP=1' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_LAPACK=1' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_KINETO=ON' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_NUMPY=ON' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_CUDA=0' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_MKLDNN=0' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_XNNPACK=0' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_FBGEMM=0' >> $VIRT_ENV_PATH/bin/activate


############################################
## OPENBLAS ONLY
echo 'export BLAS=OpenBLAS' >> $VIRT_ENV_PATH/bin/activate
echo 'export USE_BLAS=1' >> $VIRT_ENV_PATH/bin/activate

# Defining OpenBLAS_HOME to allow CMake to find the OpenBLAS installation
echo 'export OpenBLAS_HOME=~/build/git/OpenBLAS' >> $VIRT_ENV_PATH/bin/activate
echo 'export LD_LIBRARY_PATH=$OPENBLAS_ROOT/lib:$LD_LIBRARY_PATH' >> $VIRT_ENV_PATH/bin/activate
echo 'export LIBRARY_PATH=$OPENBLAS_HOME/lib:$LIBRARY_PATH' >> $VIRT_ENV_PATH/bin/activate
echo 'export C_INCLUDE_PATH=$OPENBLAS_HOME/include:$C_INCLUDE_PATH' >> $VIRT_ENV_PATH/bin/activate
echo 'export CPLUS_INCLUDE_PATH=$OPENBLAS_ROOT/include:$CPLUS_INCLUDE_PATH' >> $VIRT_ENV_PATH/bin/activate
#########################################

#enabling variables
deactivate
source $VIRT_ENV_PATH/bin/activate

# Required to build PyTorch
module load gcc-14.2.0
module load xuantie-gcc

pip install --upgrade pip

# Install requested packages
pip install pyyaml
pip install typing_extensions
pip install cmake ninja numpy lintrunner

#Open requirements.txt and comment out any entries corresponding to dependencies that are already installed
pip install -r requirements.txt

# Build PyTorch
python setup.py clean

# Install PyTorch
CMAKE_PREFIX_PATH="$VIRTUAL_ENV:${CMAKE_PREFIX_PATH}" MAX_JOBS=$(nproc) python setup.py install --prefix=$BUILD_DIR

# Use instelled PyTorch in virtual environment
echo "$BUILD_DIR/lib64/python3.11/site-packages" >
$VIRTUAL_ENV/lib/python3.11/site-packages/pytorch_link.pth

```

**Variables**:
- `SOURCE_PATH`: path to the directory where the repository will be cloned (e.g.
  `src`)
- `BUILD_DIR`: path where the build output will be installed (e.g. `build/git/pytorch`)
- `VIRTUAL_ENV`: the path to the Python virtual environment (e.g., `virt-env/pytorch`). _STANDARD_: no setup is required.
 


## Test installation
To test the installation run this command:

`python -c "import torch; print(torch.__version__, torch.rand(2, 3))"`

if it runs then you've completed the installation process.
