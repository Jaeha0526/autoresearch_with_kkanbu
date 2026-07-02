#!/bin/bash
# Consolidated environment setup script for Locomotion and Navigation Training
# NO SUDO VERSION - For environments without root access
# This script skips system package installations and assumes dependencies are available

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
# Set PYTHON_VERSION to use a specific version, or leave empty to use default python3
PYTHON_VERSION="${PYTHON_VERSION:-}"  # Can be overridden: PYTHON_VERSION=3.11 ./setup_no_sudo.sh

show_help() {
    echo "Locomotion/Navigation Training Environment Setup (No Sudo)"
    echo ""
    echo "Usage: $0 [MODE]"
    echo ""
    echo "Modes:"
    echo "  full       - Complete setup with dependencies installation (default)"
    echo "  help       - Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0              # Full setup (first time)"
    echo ""
    echo "Note: This script does not use sudo. System packages (OSMesa, ffmpeg)"
    echo "      must be pre-installed or available via modules."
    echo ""
}

show_setup_banner() {
    echo "=================================================="
    echo "  Locomotion/Navigation Training Setup (No Sudo)"
    echo "=================================================="
    echo ""
    echo "Recommended: Load Python 3.11 before running this script:"
    echo "  module load python/3.11.6-gcc-11.3.1-rphh4kv"
    echo ""
}

check_python_version() {
    # Checks if python is available
    if [ -n "$PYTHON_VERSION" ]; then
        # Specific version requested
        PYTHON_CMD="python$PYTHON_VERSION"
        if command -v $PYTHON_CMD &> /dev/null; then
            print_success "$PYTHON_CMD found"
        else
            print_error "$PYTHON_CMD not found."
            print_warning "Please load the appropriate module first:"
            print_warning "  module load python/$PYTHON_VERSION"
            print_warning "Or run without specifying version to use default python3"
            exit 1
        fi
    else
        # Use default python3
        if command -v python3 &> /dev/null; then
            PYTHON_CMD="python3"
            PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
            print_success "python3 found (version $PYTHON_VERSION)"
        else
            print_error "python3 not found."
            print_warning "Please load a Python module first:"
            print_warning "  module load python/3.11.6-gcc-11.3.1-rphh4kv"
            exit 1
        fi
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
    if ! $PYTHON_CMD -m venv venv 2>/dev/null; then
        print_error "Failed to create virtual environment."
        print_warning "The venv module may not be available. Try:"
        print_warning "  module load python/3.11.6-gcc-11.3.1-rphh4kv"
        print_warning "  or use: $PYTHON_CMD -m pip install --user virtualenv"
        exit 1
    fi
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
    # Check for OSMesa (no installation, just verification)
    if ldconfig -p 2>/dev/null | grep -q "libOSMesa"; then
        print_success "OSMesa libraries found"
    else
        print_warning "OSMesa not found."
        print_warning "Video generation may not work. Ask your system administrator to install libosmesa6-dev"
        print_warning "Or try: module load mesa (if available)"
    fi
}

check_ffmpeg() {
    # Check for ffmpeg (no installation, just verification)
    if command -v ffmpeg &> /dev/null; then
        print_success "ffmpeg found"
    else
        print_warning "ffmpeg not found."
        print_warning "Video generation may not work. Ask your system administrator to install ffmpeg"
        print_warning "Or try: module load ffmpeg (if available)"
    fi
}

test_video_setup() {
    python -c "
import os
os.environ['MUJOCO_GL'] = 'osmesa'
os.environ['PYOPENGL_PLATFORM'] = 'osmesa'
import mujoco
print('Video generation ready')
" 2>/dev/null && print_success "Video generation ready" || print_warning "Video generation test failed - OSMesa may not be available"
}

check_system_dependencies() {
    # Check system dependencies for video generation (no installation)
    print_status "Checking system dependencies for video generation..."
    check_osmesa
    check_ffmpeg
    test_video_setup
}

verify_installation() {
    # Verify installation
    print_status "Verifying installation..."
    python -c "
import jax, mujoco, brax
from mujoco_playground import registry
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

show_quickstart_commands() {
    echo ""
    echo "Quick start commands:"
    echo "  source activate.sh # Activate environment"
    echo "  python src/locomotion/main.py list-envs # List environments"
    echo "  python src/locomotion/main.py train Go1JoystickFlatTerrain --num_timesteps 100000000  # Train"
    echo ""
    echo "  python src/navigation/main.py train ppo # Train navigation with PPO"
    echo "  python src/navigation/main.py evaluate # Evaluate navigation policy"
    echo ""
}

# Full setup (for first-time installation)
full_setup() {
    show_setup_banner
    check_python_version
    check_gpu
    activate_venv
    install_venv_dependencies
    check_system_dependencies
    verify_installation
    create_data_dirs
    show_quickstart_commands
}

# Main execution
case "$MODE" in
    "help"|"-h"|"--help")
        show_help
        ;;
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
