#!/usr/bin/env bash
#
# ComfyUI installer for AMD Ryzen AI Max 395 (APU) + ROCm
#
# - Checks ROCm tools presence (rocminfo, rocm-smi; hipinfo optional)
# - Does NOT fail if rocminfo returns non-zero (common on Ryzen AI)
# - Installs ComfyUI into a Python venv
# - Installs ROCm-enabled PyTorch from the configured index URL
# - Creates an AMD-safe launcher script for ComfyUI
#
# Usage:
#   chmod +x install_comfyui_amd_ryzen.sh
#   ./install_comfyui_amd_ryzen.sh
#

set -euo pipefail

COMFY_DIR="${COMFY_DIR:-$HOME/ComfyUI}"

# IMPORTANT: The known-working gfx1151 wheel from scottt requires Python 3.11
# The CloudFront nightly wheels have a broken rocm_sdk that tries to load hipsparselt
# which doesn't exist for gfx1151.
PYTHON_BIN="${PYTHON_BIN:-python3.11}"

# Self-contained wheel from scottt - known to work on gfx1151
# Source: https://github.com/scottt/rocm-TheRock/releases/tag/v6.5.0rc-pytorch
TORCH_WHEEL_URL="https://github.com/scottt/rocm-TheRock/releases/download/v6.5.0rc-pytorch/torch-2.7.0a0+gitbfd8155-cp311-cp311-linux_x86_64.whl"

# CloudFront index for additional gfx1151 packages (torchvision, torchaudio)
# Note: These may have issues - we'll install torch separately first
GFX1151_INDEX_URL="${GFX1151_INDEX_URL:-https://d2awnip2yjpvqn.cloudfront.net/v2/gfx1151/}"

# Fallback to standard ROCm index (does NOT support gfx1151)
ROCM_INDEX_URL="${ROCM_INDEX_URL:-https://download.pytorch.org/whl/rocm6.1}"

# NVIDIA CUDA packages that need explicit removal (glob patterns don't work with pip)
NVIDIA_PKGS="nvidia-cublas-cu12 nvidia-cuda-cupti-cu12 nvidia-cuda-nvrtc-cu12 \
    nvidia-cuda-runtime-cu12 nvidia-cudnn-cu12 nvidia-cufft-cu12 nvidia-curand-cu12 \
    nvidia-cusolver-cu12 nvidia-cusparse-cu12 nvidia-cusparselt-cu12 nvidia-nccl-cu12 \
    nvidia-nvjitlink-cu12 nvidia-nvtx-cu12"

echo "=============================================================="
echo "   ComfyUI Installer for AMD Ryzen AI Max 395 + ROCm"
echo "=============================================================="
echo " Target directory : $COMFY_DIR"
echo " Python binary    : $PYTHON_BIN"
echo " PyTorch wheel    : scottt/rocm-TheRock v6.5.0rc (self-contained)"
echo "=============================================================="
echo

# ---------------------------------------------------------------------------
# 0. Python version check (scottt wheel requires Python 3.11)
# ---------------------------------------------------------------------------

echo "==> Checking Python version..."

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "ERROR: $PYTHON_BIN not found."
    echo "The self-contained gfx1151 PyTorch wheel requires Python 3.11."
    echo "Install it with: sudo apt install python3.11 python3.11-venv python3.11-dev"
    exit 1
fi

PYTHON_VERSION=$("$PYTHON_BIN" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo " [INFO] Python version: $PYTHON_VERSION"

if [[ "$PYTHON_VERSION" != "3.11" ]]; then
    echo ""
    echo "WARNING: The self-contained gfx1151 wheel from scottt requires Python 3.11"
    echo "         You are using Python $PYTHON_VERSION"
    echo ""
    echo "Options:"
    echo "  1. Install Python 3.11: sudo apt install python3.11 python3.11-venv python3.11-dev"
    echo "  2. Run with: PYTHON_BIN=python3.11 ./install_comfyui_amd_ryzen.sh"
    echo ""
    read -p "Continue anyway with Python $PYTHON_VERSION? (y/N) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo

# ---------------------------------------------------------------------------
# 1. ROCm tools presence + basic GPU visibility
# ---------------------------------------------------------------------------

echo "==> Checking ROCm tools (presence)..."

missing_critical=0

check_required() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo " [MISSING] $cmd not found (REQUIRED)"
        missing_critical=1
    else
        echo " [OK]      $cmd found"
    fi
}

check_optional() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo " [MISSING] $cmd not found (optional)"
    else
        echo " [OK]      $cmd found (optional)"
    fi
}

# REQUIRED binaries:
check_required rocminfo
check_required rocm-smi

# OPTIONAL:
check_optional hipinfo

echo

if [[ $missing_critical -eq 1 ]]; then
    echo "ERROR: Mandatory ROCm utilities missing (rocminfo and/or rocm-smi)."
    echo "Please install/repair ROCm before continuing:"
    echo "  https://rocm.docs.amd.com/projects/install-on-linux/en/latest/"
    echo
    exit 1
fi

echo "==> Testing rocm-smi basic GPU visibility..."
if ! rocm-smi -i >/dev/null 2>&1; then
    echo "ERROR: rocm-smi could not query any GPU. ROCm appears non-functional."
    exit 1
fi
echo " [OK] rocm-smi can query GPU."
echo

echo "==> Running rocminfo (non-fatal, Ryzen AI often shows warnings/errors)..."
if ! rocminfo >/dev/null 2>&1; then
    echo " [WARN] rocminfo returned a non-zero status."
    echo "        On Ryzen AI / gfx11.5x this is common and does not necessarily"
    echo "        prevent HIP/PyTorch from working. Installation will continue."
else
    echo " [OK] rocminfo executed successfully."
fi
echo

echo "==> Checking amdgpu kernel module (informational)..."
if lsmod | grep -q amdgpu; then
    echo " [OK] amdgpu kernel module is loaded."
else
    echo " [WARN] amdgpu kernel module not visible in lsmod."
    echo "        If PyTorch HIP fails later, this is a likely root cause."
fi
echo

# ---------------------------------------------------------------------------
# 2. Install system dependencies
# ---------------------------------------------------------------------------

echo "==> Installing system dependencies (git, python venv, build tools)..."

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y git python3.11 python3.11-venv python3.11-dev python3-venv python3-dev build-essential
elif command -v dnf >/dev/null 2>&1; then
  sudo dnf install -y git python3.11 python3-venv python3-devel @development-tools
elif command -v pacman >/dev/null 2>&1; then
  sudo pacman -Sy --needed git python python-virtualenv base-devel
else
  echo "WARNING: Unknown package manager. Install git + python venv tools manually."
fi

echo

# ---------------------------------------------------------------------------
# 3. Clone or update ComfyUI
# ---------------------------------------------------------------------------

if [ -d "$COMFY_DIR/.git" ]; then
  echo "==> Updating existing ComfyUI installation..."
  cd "$COMFY_DIR"
  git pull
else
  echo "==> Cloning ComfyUI into $COMFY_DIR ..."
  git clone https://github.com/comfyanonymous/ComfyUI.git "$COMFY_DIR"
  cd "$COMFY_DIR"
fi

echo

# ---------------------------------------------------------------------------
# 4. Create and activate venv
# ---------------------------------------------------------------------------

echo "==> Creating Python virtual environment..."

if [ ! -d "venv" ]; then
  "$PYTHON_BIN" -m venv venv
fi

# shellcheck disable=SC1091
source venv/bin/activate

pip install --upgrade pip wheel setuptools

echo

# ---------------------------------------------------------------------------
# 5. Remove any wrong PyTorch / CUDA wheels in venv
# ---------------------------------------------------------------------------

echo "==> Removing any existing torch / CUDA / ROCm wheels from venv (if present)..."
pip uninstall -y torch torchvision torchaudio triton pytorch-triton-rocm xformers 2>/dev/null || true
pip uninstall -y $NVIDIA_PKGS 2>/dev/null || true
pip uninstall -y rocm rocm-sdk rocm-sdk-core rocm-sdk-devel rocm-sdk-libraries-gfx1151 2>/dev/null || true
echo

# ---------------------------------------------------------------------------
# 6. Install ROCm-enabled PyTorch (gfx1151-specific wheels)
# ---------------------------------------------------------------------------

echo "==> Installing gfx1151 PyTorch (self-contained wheel from scottt)..."

# The CloudFront nightly wheels have a broken rocm_sdk that tries to load
# hipsparselt which doesn't exist for gfx1151. Use scottt's self-contained
# wheel instead which bundles all ROCm libraries correctly.
#
# Source: https://github.com/scottt/rocm-TheRock/releases/tag/v6.5.0rc-pytorch
# Discussion: https://github.com/ROCm/TheRock/discussions/655

echo "    Downloading and installing PyTorch from scottt's release..."
pip install "$TORCH_WHEEL_URL"

# Install torchvision and torchaudio from PyPI (standard ROCm builds)
# IMPORTANT: Use --no-deps to prevent pip from replacing our torch wheel
echo "    Installing torchvision and torchaudio (without replacing torch)..."
pip install --no-deps torchvision torchaudio --index-url "$ROCM_INDEX_URL" || {
    echo " [WARN] torchvision/torchaudio install from ROCm index failed."
    echo "        Trying standard PyPI versions (may be CPU-only)..."
    pip install --no-deps torchvision torchaudio || true
}

# Install torchvision/torchaudio dependencies (except torch)
pip install pillow numpy || true

echo

# ---------------------------------------------------------------------------
# 7. Install ComfyUI Python requirements
# ---------------------------------------------------------------------------

echo "==> Installing ComfyUI dependencies..."

# ---------------------------------------------------------------------------
# STRATEGY: Install ALL dependencies with --no-deps first, then manually
# install only the pure-Python dependencies we actually need.
# This prevents ANY package from pulling in CUDA torch.
# ---------------------------------------------------------------------------

echo "    Phase 1: Installing packages without dependency resolution..."

# Install all top-level packages WITHOUT letting pip resolve torch
pip install --no-deps -r requirements.txt 2>/dev/null || true

# Install ComfyUI extra packages (all with --no-deps to prevent torch pulls)
pip install --no-deps kornia spandrel torchsde einops transformers tokenizers \
    sentencepiece safetensors aiohttp yarl pyyaml scipy tqdm psutil alembic \
    SQLAlchemy pydantic pydantic-settings av huggingface-hub \
    comfyui-frontend-package comfyui-workflow-templates comfyui-embedded-docs \
    opencv-python-headless 2>/dev/null || true

echo "    Phase 2: Installing pure-Python dependencies (no torch)..."

# Now install the actual dependencies these packages need (but NOT torch)
# These are all pure-Python packages that don't depend on torch
pip install packaging numpy pillow typing-extensions sympy networkx \
    filelock fsspec jinja2 markupsafe mpmath requests certifi charset-normalizer \
    idna urllib3 regex tqdm pyyaml aiohttp yarl multidict frozenlist aiosignal \
    attrs async-timeout annotated-types pydantic-core python-dotenv greenlet \
    Mako alembic SQLAlchemy trampoline 2>/dev/null || true

# Install additional dependencies that --no-deps misses
pip install typing-inspection kornia_rs httpx anyio h11 httpcore 2>/dev/null || true

# Pin huggingface-hub to compatible version (transformers requires <1.0)
pip install "huggingface-hub<1.0,>=0.34.0" 2>/dev/null || true

# Install scipy separately (large package, pure Python for our purposes)
pip install scipy 2>/dev/null || true

# ---------------------------------------------------------------------------
# CRITICAL: Remove any NVIDIA/CUDA packages that may have snuck in
# ---------------------------------------------------------------------------
echo ""
echo "==> Removing any NVIDIA/CUDA packages..."
pip uninstall -y $NVIDIA_PKGS triton 2>/dev/null || true

# ---------------------------------------------------------------------------
# CRITICAL: Force reinstall our gfx1151 torch wheel (MUST BE LAST)
# ---------------------------------------------------------------------------
echo ""
echo "==> Force reinstalling gfx1151 PyTorch wheel (final step)..."
pip uninstall -y torch torchvision torchaudio 2>/dev/null || true
pip install --force-reinstall --no-deps "$TORCH_WHEEL_URL"

# Reinstall torchvision/torchaudio from ROCm index (without dependencies)
echo "    Installing torchvision and torchaudio..."
pip install --no-deps torchvision torchaudio --index-url "$ROCM_INDEX_URL" 2>/dev/null || true

# ---------------------------------------------------------------------------
# VERIFY: Check torch version
# ---------------------------------------------------------------------------
echo ""
echo "==> Verifying PyTorch version (should be 2.7.0a0+gitbfd8155)..."
TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "UNKNOWN")
echo "    Installed torch version: $TORCH_VERSION"

# Check for wrong versions: CUDA (cu*) or wrong ROCm (rocm6.1) or generic (no suffix)
if [[ "$TORCH_VERSION" == *"cu"* ]] || [[ "$TORCH_VERSION" == *"rocm6.1"* ]] || [[ "$TORCH_VERSION" == "2.6.0" ]]; then
    echo " [ERROR] Wrong torch version detected!"
    echo "         Expected: 2.7.0a0+gitbfd8155 (scottt's gfx1151 wheel)"
    echo "         Got: $TORCH_VERSION"
    echo ""
    echo "         Attempting one more reinstall..."
    pip uninstall -y torch 2>/dev/null || true
    pip install --force-reinstall --no-deps "$TORCH_WHEEL_URL"
    TORCH_VERSION=$(python -c "import torch; print(torch.__version__)" 2>/dev/null || echo "UNKNOWN")
    echo "    After retry: $TORCH_VERSION"
    if [[ "$TORCH_VERSION" != "2.7.0a0"* ]]; then
        echo " [ERROR] Still wrong version. Manual fix required:"
        echo "         pip uninstall torch && pip install $TORCH_WHEEL_URL"
        exit 1
    fi
fi

if [[ "$TORCH_VERSION" == "2.7.0a0"* ]]; then
    echo " [OK] Correct gfx1151 PyTorch wheel installed."
else
    echo " [WARN] Unexpected torch version: $TORCH_VERSION"
    echo "        Expected 2.7.0a0+gitbfd8155. Proceeding anyway..."
fi
echo

# ---------------------------------------------------------------------------
# 8. Create AMD-safe launcher
# ---------------------------------------------------------------------------

echo "==> Creating AMD-safe launcher run_comfy_amd_ryzen_ai.sh ..."

cat > run_comfy_amd_ryzen_ai.sh << 'EOF'
#!/usr/bin/env bash
#
# AMD/ROCm launch script for ComfyUI (Ryzen AI Max 395 / gfx1151)
#

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Activate venv
source "$SCRIPT_DIR/venv/bin/activate"

# AMD GPU configuration for HIP/ROCm
# CRITICAL: Unset CUDA_VISIBLE_DEVICES - if set to empty (even from .bashrc),
# it hides the GPU from PyTorch because ROCm uses CUDA API names internally!
unset CUDA_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0        # Use first AMD GPU

# Performance tuning for gfx1151 (Strix Halo)
export AMD_LOG_LEVEL=0              # Reduce log noise
export GPU_MAX_HEAP_SIZE=100        # Allow full VRAM usage
export GPU_MAX_ALLOC_PERCENT=100    # Allow large allocations

# Uncomment for debugging kernel issues:
# export AMD_SERIALIZE_KERNEL=3
# export HIP_LAUNCH_BLOCKING=1

python "$SCRIPT_DIR/main.py" --listen 0.0.0.0 --port 8188
EOF

chmod +x run_comfy_amd_ryzen_ai.sh
echo

# ---------------------------------------------------------------------------
# 9. PyTorch / HIP sanity check
# ---------------------------------------------------------------------------

echo "==> Performing PyTorch HIP sanity check..."
python - << 'EOF'
import torch

print("Torch version:", torch.__version__)
print("ROCm HIP version:", getattr(torch.version, "hip", None))

try:
    n = torch.cuda.device_count()
    print("HIP-visible devices:", n)
    if n > 0:
        print("Device 0:", torch.cuda.get_device_name(0))
        x = torch.randn(2, device="cuda")
        print("HIP compute OK, sample tensor on GPU:", x)
    else:
        print("WARNING: No HIP-visible devices detected by PyTorch.")
        print("If ROCm tools see the GPU but PyTorch does not,")
        print("check permissions to /dev/dri and consider:")
        print("  sudo usermod -aG video,render \"$USER\"  (then re-login)")
except Exception as e:
    print("PyTorch HIP error:", e)
EOF

echo
echo "=============================================================="
echo "   ComfyUI Installation Complete (AMD Ryzen AI + ROCm)"
echo "=============================================================="
echo " To start ComfyUI:"
echo "   cd \"$COMFY_DIR\""
echo "   ./run_comfy_amd_ryzen_ai.sh"
echo
echo " Then open in your browser:"
echo "   http://localhost:8188/"
echo "=============================================================="
