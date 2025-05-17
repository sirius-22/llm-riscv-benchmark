# 5. Install PyTorch

To install PyTorch follow the steps below:

```bash
# Navigate to the directory where you want to clone the repository
cd $SOURCE_PATH

# Required to build PyTorch
module load gcc-14.2.0
module load xuantie-gcc

# Clone the repository and switch to the correct branch
git clone --recursive https://github.com/pytorch/pytorch
cd pytorch

# ACTIVATE Python virtual environment (optional but recommended)
source $VIRT_ENV_PATH/bin/activate

# Install requested packages
pip install pyyaml
pip install typing_extensions
pip install cmake ninja numpy lintrunner
pip install -r requirements.txt

# Build PyTorch
python setup.py build --cmake

# Install PyTorch
python setup.py install --prefix=$BUILD_DIR

# Use instelled PyTorch in virtual environment
echo "$BUILD_DIR/lib64/python3.11/site-packages" >
$VIRT_ENV_PATH/lib/python3.11/site-packages/pytorch_link.pth

```

**Variables**:
- `SOURCE_PATH`: path to the directory where the repository will be cloned (e.g.
  `src`)
- `BUILD_DIR`: path where the build output will be installed (e.g. `build/git/pytorch`)
- `VIRT_ENV_PATH`: path to Python virtual environment (e.g. `virt-env/pytorch`)


## Test installation
To test the installation run this command:

`python -c "import torch; print(torch.__version__, torch.rand(2, 3))"`

if it runs then you've completed the installation process.
