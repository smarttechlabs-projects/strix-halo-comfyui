# Running ComfyUI on AMD Ryzen AI Max 395: A Deep Dive into GPU Acceleration on Linux

*How we cracked the code on getting AI image generation working on AMD's newest APU architecture*

---

## The Promise and the Problem

AMD's Ryzen AI Max 395 represents a significant step going forward in integrated graphics performance. With up to a 96GB of shared memory (a typical but not binding value for a system with 128 GByte of shared memory) and the RDNA 3.5 architecture (codenamed Strix Halo), it's theoretically capable of running large AI models that would choke lesser hardware. But there's a catch: Linux support for this bleeding-edge silicon is... complicated. Expect a lot of additional steps to get anything more complex running - some setups might be unstable or even not possible to run. But the hope is that time helps the teams to catch up. In short: ROCm support is availble, probably for your tools but YMMV.

If you've tried running ComfyUI—the popular node-based interface for Stable Diffusion—on a Ryzen AI Max 395 system, you've probably encountered something like this:

```
RuntimeError: No HIP GPUs are available
```

Or perhaps this cryptic message:

```
HIP error: invalid device function
```

Or even this head-scratcher:

```
ModuleNotFoundError: Unknown rocm library 'hipsparselt'
```

After a lot of debugging, community collaboration, and diving deep into the ROCm stack, we've found a solution that actually works. This article documents the journey and provides a battle-tested installation toolkit. It shall be noted that the desribed hack is hopefully a time-capsule showing the "early times". The hope is that the Strix Halo platform gets the support it deserves sooner than later.

---

## Understanding the Hardware

Before we dive into the fix, let's understand what we're working with. The available hardware is a GMKtec EVO-X2 system with 128 GByte shared memory and a 2 TByte SSD. The cost of this device (2199 US $ - sometimes reduced to 1699 US $) is around half of the other kid on the block, which is the NVidia DGX Spark. We plan to compare both platforms in future articles since both are running here side-by-side.

| Component | Details |
|-----------|---------|
| **APU** | AMD Ryzen AI Max 395 |
| **GPU Architecture** | RDNA 3.5 (gfx1151) |
| **GPU Name** | AMD Radeon Graphics (Strix Halo) |
| **Device ID** | 0x1586 |
| **Shared Memory** | Typically up to 96GB (system RAM) |

The key identifier here is **gfx1151**. This GPU architecture ID determines which pre-compiled kernels PyTorch can use. And here's the rub: official PyTorch ROCm wheels don't include gfx1151 yet.

---

## The ROCm Stack: A Layer Cake of Compatibility

To understand why this is broken—and how to fix it—we need to understand the ROCm software stack:

```
Layer                          Status on gfx1151
─────────────────────────────────────────────────────
Kernel Driver (amdgpu)         ✅ Working
Display/OpenGL (Mesa)          ✅ Working
ROCm SMI (rocm-smi)            ✅ Working
HSA Runtime (rocminfo)         ⚠️  May show errors
HIP Compute                    ❌ "invalid device function"
PyTorch                        ❌ Wrong kernel binaries
```

The stack works bottom-up. The kernel driver sees the GPU fine. Display works. Even `rocm-smi` can query temperatures and clock speeds. But when you try to run compute workloads through HIP (AMD's CUDA equivalent), things fall apart.

### Why Standard Wheels Fail

Official PyTorch ROCm wheels from `download.pytorch.org/whl/rocm6.x` are compiled for these architectures:
- gfx900, gfx906, gfx908, gfx90a (Vega/MI datacenter)
- gfx1030 (RDNA 2)
- gfx1100 (RDNA 3)

Notice what's missing? **gfx1151 is not in the list.**

When PyTorch tries to execute a kernel on gfx1151 using binaries compiled for gfx1100, the GPU instruction set doesn't match. Hence: `invalid device function`.

---

## The Solution: Self-Contained Wheels

The fix comes from the community. Developer **@scottt** has published self-contained PyTorch wheels that:

1. Include kernels compiled specifically for gfx1151
2. Bundle all required ROCm libraries internally
3. Don't rely on potentially broken system packages

### Why "Self-Contained" Matters

There's actually another wheel source—CloudFront nightly builds at `d2awnip2yjpvqn.cloudfront.net`—that includes gfx1151 support. But these have a critical bug: they try to load `hipsparselt`, a library that doesn't exist for gfx1151.

The self-contained approach solves this by bundling everything the wheel needs, eliminating external dependencies that might not exist or might be broken.

| Wheel Source | Status | Python | Issue |
|--------------|--------|--------|-------|
| `pytorch.org/whl/rocm6.x` | ❌ Broken | Any | No gfx1151 kernels |
| `d2awnip2yjpvqn.cloudfront.net` | ❌ Broken | 3.12 | hipsparselt missing |
| **scottt/rocm-TheRock** | ✅ Working | **3.11** | Self-contained |

---

## The Python 3.11 Requirement

Here's an important constraint: the working wheel requires **Python 3.11**. Not 3.12, not 3.13—specifically 3.11.

If you're on Ubuntu 24.04, which ships with Python 3.12 by default, you'll need to install 3.11 from the deadsnakes PPA:

```bash
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev
```

---

## The Dependency Hell Problem

Even after finding the right wheel, there's another trap waiting: **dependency resolution**.

### Problem 1: ComfyUI's requirements.txt

ComfyUI's `requirements.txt` includes:
```
torch
torchvision
torchaudio
```

When pip installs these, it pulls from PyPI by default, giving you `torch==2.6.0+rocm6.1`—the broken wheel without gfx1151 support. All your careful wheel installation gets overwritten.

### Problem 2: Transitive Dependencies

Even after filtering torch from requirements.txt, packages like **kornia** declare `torch>=2.0.0` as a dependency. When pip resolves kornia's dependencies, it helpfully downloads CUDA torch from PyPI:

```
Collecting torch>=2.0.0 (from kornia>=0.7.1...)
  Downloading torch-2.6.0-cp311-cp311-manylinux1_x86_64.whl
```

This gives you a CUDA wheel that fails with:
```
RuntimeError: Found no NVIDIA driver on your system
```

### The Solution/Hack: Strategic --no-deps Usage

The installation script handles this with a multi-phase approach:

1. **Install the correct wheel first** (scottt's gfx1151 wheel)
2. **Use `--no-deps`** when installing torchvision/torchaudio
3. **Filter torch packages** from requirements.txt
4. **Install problematic packages like kornia with `--no-deps`**
5. **Force reinstall the correct wheel as the FINAL step**
6. **Verify the version** and fail if wrong

This defensive approach ensures that no matter what dependency chains get triggered, the correct torch wheel ends up installed.

---

## The CUDA_VISIBLE_DEVICES Trap

There's one more gotcha that has tripped up countless users. PyTorch ROCm uses CUDA API names internally (for compatibility). This means if you have:

```bash
export CUDA_VISIBLE_DEVICES=""
```

...anywhere in your shell configuration (common for NVIDIA setups that want to hide GPUs from certain applications), **PyTorch ROCm will also respect this variable and hide your AMD GPU**. Outch.

The fix is explicit:

```bash
unset CUDA_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
```

The launcher script handles this automatically, but if you're debugging interactively, remember this quirk.

---

## Installation Walkthrough

### Prerequisites

1. **Ubuntu 22.04 or 24.04 LTS** (or compatible Linux)
2. **ROCm tools installed** (rocminfo, rocm-smi)
3. **User in video and render groups**: `sudo usermod -aG video,render $USER`
4. **Our installer script** installed

### Quick Start

```bash
# Install Python 3.11
sudo add-apt-repository -y ppa:deadsnakes/ppa
sudo apt update
sudo apt install -y python3.11 python3.11-venv python3.11-dev

# Clone the installer
git clone <repository-url> ~/Projects/comfyui
cd ~/Projects/comfyui

# Remove any existing broken venv
rm -rf ~/ComfyUI/venv

# Run the installer
chmod +x install_comfyui_amd_ryzen.sh
./install_comfyui_amd_ryzen.sh
```

### What the Script Does

The installer follows a **carefully ordered sequence**:

1. **Validates Python 3.11** is available
2. **Checks ROCm installation** (rocminfo, rocm-smi)
3. **Tests GPU visibility** via rocm-smi
4. **Clones/updates ComfyUI** from official GitHub
5. **Creates isolated Python 3.11 venv**
6. **Removes conflicting packages** (torch, CUDA wheels, NVIDIA packages)
7. **Installs scottt's self-contained wheel** directly from GitHub
8. **Installs dependencies with `--no-deps`** to prevent torch replacement
9. **Force reinstalls the correct wheel** as final step
10. **Creates launcher script** with proper environment variables
11. **Validates PyTorch HIP** to confirm GPU visibility

### Running ComfyUI

```bash
cd ~/ComfyUI
./run_comfy_amd_ryzen_ai.sh
```

Then open your browser to: **http://localhost:8188/**

---

## Troubleshooting Guide

### "No HIP GPUs are available"

**Most common cause**: `CUDA_VISIBLE_DEVICES` set to empty.

```bash
# Check if the variable exists (even empty)
echo ${CUDA_VISIBLE_DEVICES+set}

# If it shows "set", that's the problem
unset CUDA_VISIBLE_DEVICES
export HIP_VISIBLE_DEVICES=0
```

Also verify:
- User groups: `groups $USER` should include `video` and `render`
- Device permissions: `ls -la /dev/dri/`
- ROCm visibility: `rocm-smi -i`

### "invalid device function"

**Cause**: Wrong PyTorch wheel installed.

```bash
source ~/ComfyUI/venv/bin/activate
python -c "import torch; print(torch.__version__)"

# Should show: 2.7.0a0+gitbfd8155
# NOT: 2.6.0+rocm6.1 (wrong ROCm) or 2.6.0+cu124 (CUDA)
```

Fix by reinstalling the correct wheel:

```bash
pip uninstall -y torch
pip install --force-reinstall --no-deps \
  https://github.com/scottt/rocm-TheRock/releases/download/v6.5.0rc-pytorch/torch-2.7.0a0+gitbfd8155-cp311-cp311-linux_x86_64.whl
```

### "Unknown rocm library 'hipsparselt'"

**Cause**: Using CloudFront nightly wheels instead of self-contained wheels.

Solution: Delete venv and reinstall using the provided script.

### torchaudio errors (libhipblas.so.2 not found)

The ROCm 6.1 torchaudio package expects a different library version than what scottt's wheel provides. This breaks audio features (ACE model, MMAudio VAE, Whisper) but **all image/video generation works normally**.

To suppress warnings:
```bash
pip uninstall -y torchaudio
```

---

## Architecture Deep Dive

### GPU Architecture Comparison

| Architecture | Family | Examples | ROCm Support |
|-------------|--------|----------|--------------|
| gfx900 | Vega | Vega 56/64 | Official |
| gfx906 | Vega | MI50 | Official |
| gfx908 | CDNA | MI100 | Official |
| gfx90a | CDNA2 | MI210/250 | Official |
| gfx1030 | RDNA2 | RX 6800 | Official |
| gfx1100 | RDNA3 | RX 7900 | Official |
| **gfx1151** | **RDNA3.5** | **Strix Halo** | **Community** |

### Self-Contained vs SDK-Based Wheels

| Aspect | Self-Contained (scottt) | SDK-Based (CloudFront) |
|--------|------------------------|------------------------|
| ROCm Libraries | Bundled in wheel | External rocm_sdk package |
| hipsparselt | Not required | Required (but missing) |
| Size | Larger (~700MB) | Smaller wheel + SDK |
| Python | 3.11 only | 3.12 |
| Status | ✅ Working | ❌ Broken |

### AOTriton Support

The gfx1151 wheels include AOTriton with experimental gfx1151 support, enabling:
- `torch.nn.functional.scaled_dot_product_attention`
- Flash Attention (experimental)
- Optimized transformer operations

---

## Known Limitations

1. **Python 3.11 required** - The working wheel is only built for 3.11
2. **VRAM limitation** - Some users report PyTorch can only use ~32GB even with 64GB available
3. **hipBLASLt fallback** - Performance may be reduced as hipBLASLt falls back to hipBLAS
4. **Flash Attention** - Experimental support, may not work for all models
5. **torchaudio incompatibility** - Audio features disabled, image/video generation works
6. **Venv corruption risk** - Installing additional packages can overwrite the correct wheel

---

## The Bigger Picture

The Ryzen AI Max 395 represents AMD's push into the AI-capable APU market. With massive shared memory pools and powerful integrated graphics, these chips are positioned for on-device AI inference. This is the promise.

But the software ecosystem is still catching up. Official ROCm support for gfx1151 is expected to improve, and when it does, much of this complexity will disappear. Until then, the community has stepped up to fill the gap.

This toolkit—built through trial, error, and collaboration—represents the current state of the art for running ComfyUI on these systems. It's not elegant, but it works.

---

## Resources

### Official Documentation
- [ROCm Installation Guide](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/)
- [ComfyUI GitHub](https://github.com/comfyanonymous/ComfyUI)

### Community Resources
- [ROCm/TheRock Discussion #655](https://github.com/ROCm/TheRock/discussions/655) - Self-contained wheels discussion
- [scottt/rocm-TheRock Releases](https://github.com/scottt/rocm-TheRock/releases/tag/v6.5.0rc-pytorch) - Working wheel downloads
- [Strix Halo LLM Tracker](https://llm-tracker.info/_TOORG/Strix-Halo) - Community status tracking

### Direct Download

```bash
# Linux (Python 3.11) - Working wheel
pip install https://github.com/scottt/rocm-TheRock/releases/download/v6.5.0rc-pytorch/torch-2.7.0a0+gitbfd8155-cp311-cp311-linux_x86_64.whl
```

### Ze Script

This is the current version of the script. It will hopefully enable you to get ComfyUI running and that capable hardware.

```bash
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


```


---

## Conclusion

Getting ComfyUI running on AMD's Ryzen AI Max 395 under Linux requires navigating a maze of wheel compatibility, dependency resolution, and environment variable quirks. But with the right approach—self-contained wheels, strategic `--no-deps` usage, and proper environment setup—it works.

The installation toolkit provided here automates all of this, turning a multi-hour debugging session into a single script execution. As AMD improves official gfx1151 support, this complexity will diminish. Until then, the community-driven solution stands ready.

Happy generating!

---

*This article is based on the ComfyUI AMD Ryzen AI Max 395 Installation Toolkit. The toolkit includes automated installation scripts, diagnostic utilities, and cleanup tools for recovering from broken installations.*

**Last Updated**: 13 December 2025
**Tested On**: AMD Ryzen AI Max 395, Ubuntu 24.04, ROCm 6.5/7.1, Python 3.11
**Status**: ✅ ComfyUI running with GPU acceleration on gfx1151
