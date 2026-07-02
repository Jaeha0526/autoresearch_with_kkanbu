#!/bin/bash
# Consolidated environment setup script for Locomotion and Navigation Training
# This script combines all necessary setup for training, evaluation, and video generation

# The parentheses signify that the script runs in a subshell. Thus, if an
# error occurs, the program stops but does not close the terminal such that 
# you can't see the error message.
(
set -e  # Exit on any error

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Helper functions
print_status() { echo -e "${BLUE}[INFO]${NC} $1"; }
print_success() { echo -e "${GREEN}[✓]${NC} $1"; }
print_warning() { echo -e "${YELLOW}[!]${NC} $1"; }
print_error() { echo -e "${RED}[✗]${NC} $1"; }

# Detect script purpose from argument
MODE="${1:-full}"

# System
PRE_CMD="" # "" if root, else "sudo"
PYTHON_VERSION="3.11" # Expected python version

show_help() {
    echo "Locomotion/Navigation Training Environment Setup"
    echo ""
    echo "Usage: $0 [MODE]"
    echo ""
    echo "Modes:"
    echo "  full       - Complete setup with dependencies installation (default)"
    # echo "  activate   - Quick activation of environment variables only"
    # echo "  cuda       - Set up CUDA 12 environment for GPU usage"
    # echo "  video      - Set up for video generation (includes CUDA)"
    echo "  help       - Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0              # Full setup (first time)"
    # echo "  $0 activate     # Quick environment activation"
    # echo "  $0 video        # Prepare for video generation"
    echo ""
}

# activate_environment() {
#     print_status "Activating environment..."
    
#     # Set Python path
#     export PYTHONPATH="/workspace/playground_test:/workspace/playground_test/venv/lib/python3.10/site-packages"
    
#     # Set CUDA paths
#     VENV_PATH="/workspace/playground_test/venv"
#     SITE_PACKAGES="$VENV_PATH/lib/python3.10/site-packages"
    
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_cupti/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_nvcc/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
    
#     # Set CUDA_HOME
#     export CUDA_HOME="$SITE_PACKAGES/nvidia/cuda_nvcc"
#     export PATH="$CUDA_HOME/bin:$PATH"
    
#     # Unset limiting variables
#     unset CUDA_VISIBLE_DEVICES
#     unset JAX_PLATFORMS
    
#     # Set MuJoCo rendering backend
#     export MUJOCO_GL=osmesa
    
#     print_success "Environment activated"
    
#     # Quick test
#     python -c "import jax; print('JAX devices:', jax.devices())" 2>/dev/null || true
# }

# # CUDA setup only
# setup_cuda() {
#     print_status "Setting up CUDA 12 environment..."
    
#     VENV_PATH="/workspace/playground_test/venv"
#     SITE_PACKAGES="$VENV_PATH/lib/python3.10/site-packages"
    
#     # CUDA 12 library paths
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_runtime/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_cupti/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_nvcc/lib:$LD_LIBRARY_PATH"
#     export LD_LIBRARY_PATH="$SITE_PACKAGES/nvidia/cuda_nvrtc/lib:$LD_LIBRARY_PATH"
    
#     export CUDA_HOME="$SITE_PACKAGES/nvidia/cuda_nvcc"
#     export PATH="$CUDA_HOME/bin:$PATH"
    
#     unset CUDA_VISIBLE_DEVICES
#     unset JAX_PLATFORMS
    
#     print_success "CUDA 12 environment ready"
    
#     # Test JAX
#     python -c "
#     import jax
#     print('JAX version:', jax.__version__)
#     print('JAX backend:', jax.default_backend())
#     print('JAX devices:', jax.devices())
#     " || print_warning "JAX test failed"
# }

show_setup_banner() {
    echo "=================================================="
    echo "  Locomotion/Navigation Training Complete Setup"
    echo "=================================================="
    echo ""
}

check_sudo() {
    # Check if we need to run commands using sudo
    if ! [ $(id -u) = 0 ]; then
        PRE_CMD="sudo"
        print_status "Using sudo"
    else
        print_status "Using root"
    fi
}

upgrade_apt() {
    print_status "Updating apt"
    $PRE_CMD apt update
    print_status "Upgrading apt"
    $PRE_CMD apt upgrade -y
}

check_python_version() {
    # Checks if the computer has the correct version of python
    if command -v python$PYTHON_VERSION &> /dev/null; then
        print_success "python$PYTHON_VERSION found"
    else
        print_error "python$PYTHON_VERSION not found."
        print_status "Enable deadsnakes repo"
        $PRE_CMD add-apt-repository ppa:deadsnakes/ppa -y
        print_status "Installing python$PYTHON_VERSION." 
        $PRE_CMD apt install python$PYTHON_VERSION -y
    fi
}

check_gpu() {
    # Check if the computer has a GPU
    print_status "Checking for GPU support..."
    if command -v nvidia-smi &> /dev/null; then
        print_success "NVIDIA GPU detected"
        GPU_AVAILABLE=true
    else
        print_warning "No NVIDIA GPU detected. Training will be slower on CPU."
        GPU_AVAILABLE=false
    fi
}

create_venv() {
    # Create virtual environment
    print_status "Creating virtual environment..."
    if ! python$PYTHON_VERSION -m venv venv; then
        print_error "Failed to create virtual environment."
        print_status "Installing python$PYTHON_VERSION-venv."
        $PRE_CMD apt install python$PYTHON_VERSION-venv -y
    fi
    python$PYTHON_VERSION -m venv venv
    print_success "Virtual environment created"
}

activate_venv() {
    # Activate virtual environment
    if [ ! -d "venv" ]; then
        create_venv
    fi
    
    print_status "Activating virtual environment..."
    source venv/bin/activate
    print_success "Virtual environment activated"
}

upgrade_pip() {
    # Upgrade pip
    print_status "Upgrading pip..."
    pip install --upgrade pip -q
}

install_requirements_txt() {
    # Install dependencies where it does not matter if the GPU is available
    if [ -f "requirements.txt" ]; then
        print_status "Installing dependencies from requirements.txt..."
        pip install -r requirements.txt
        print_success "Dependencies installed"
    fi
}

install_venv_dependencies() {
    # Install venv dependencies
    upgrade_pip
    install_requirements_txt
    install_jax
}

install_jax() {
     # Install JAX
    if [ "$GPU_AVAILABLE" = true ]; then
        print_status "Installing JAX with CUDA support..."
         # Install CUDA-enabled jaxlib on WSL 2
        pip install -U "jax[cuda12]"

        # The following did not install CUDA-enabled jaxlib on WSL 2
        # pip install "jax[cuda12_pip]" -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html
        print_success "JAX with CUDA support installed"
    else
        print_status "Installing JAX CPU-only version..."
        pip install "jax[cpu]" -q
        print_success "JAX CPU version installed"
    fi
}

check_osmesa() {
    # Check for OSMesa
    if ldconfig -p 2>/dev/null | grep -q "libOSMesa"; then
        print_success "OSMesa libraries found"
    else
        print_warning "OSMesa not found. Installing..."
        $PRE_CMD apt install libosmesa6-dev -qq -y
        if [ $? -eq 0 ]; then # Checks if previous command was successful
            print_success "OSMesa installed successfully"
        fi
    fi
}

check_ffmpeg() {
    # Check for ffmpeg
    if command -v ffmpeg &> /dev/null; then
        print_success "ffmpeg found"
    else
        print_warning "ffmpeg not found. Installing..."
        $PRE_CMD apt install ffmpeg -y -qq
        if [ $? -eq 0 ]; then
            print_success "ffmpeg installed successfully"
        fi
    fi
}

test_video_setup() {
    python -c "
import os
os.environ['MUJOCO_GL'] = 'osmesa'
os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
import mujoco
print('✓ Video generation ready')
" 2>/dev/null || print_warning "Video generation test failed - check OSMesa installation"
}

install_system_dependencies() {
    # Check and install system dependencies for video generation
    print_status "Checking system dependencies for video generation..."
    check_osmesa
    check_ffmpeg
    test_video_setup
    apt-get install git-lfs -y -qq
    git lfs install
    git lfs pull
    # sudo apt install nodejs npm -y # for Claude code
    # npm install -g @anthropic-ai/claude-code
}

verify_installation() {
    # Verify installation
    print_status "Verifying installation..."
    python -c "
import jax, mujoco, brax
from mujoco_playground import registry
# print('✓ All packages imported successfully')
# print(f'✓ JAX backend: {jax.default_backend()}')
" || print_error "Installation verification failed"
    
    echo ""
    print_success "Setup completed successfully!"
}

create_data_main_dirs() {
    # Create main directories
    for dir in "$@"; do
        mkdir -p "data/$dir"
    done
}

create_data_dirs() {
    # Create directories to store data if the data folder doesn't exist
    if [ ! -d "data" ]; then
        print_status "Creating project directories..."
        create_data_main_dirs "locomotion" "navigation"
        print_success "Directories created"
    fi
}

# Full setup (for first-time installation)
full_setup() {
    show_setup_banner
    check_sudo
    upgrade_apt
    check_python_version
    check_gpu
    activate_venv
    install_venv_dependencies
    install_system_dependencies
    verify_installation
    create_data_dirs
    source "utils.sh"
    show_quickstart_commands
}

# Main execution
case "$MODE" in
    "help"|"-h"|"--help")
        show_help
        ;;
    # "activate"|"quick")
    #     activate_environment
    #     ;;
    # "cuda")
    #     setup_cuda
    #     ;;
    "full"|"")
        full_setup
        ;;
    *)
        print_error "Unknown mode: $MODE"
        show_help
        exit 1
        ;;
esac
)

# Export functions for sourcing
# export -f activate_environment # setup_cuda setup_video