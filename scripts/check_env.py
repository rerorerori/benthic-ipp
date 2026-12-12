"""Environment diagnostic script for benthic-ipp (M0)."""

from __future__ import annotations

import platform
import sys

import gpytorch
import matplotlib
import numpy
import rasterio
import scipy
import sklearn
import torch


def main() -> None:
    """Print runtime, CUDA, and core library versions."""
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else "N/A"

    print(f"Python:            {sys.version.split()[0]} ({platform.platform()})")
    print(f"torch:             {torch.__version__} (cuda={torch.version.cuda})")
    print(f"CUDA available:    {cuda_available}")
    print(f"GPU name:          {gpu_name}")
    print(f"gpytorch:          {gpytorch.__version__}")
    print(f"rasterio:          {rasterio.__version__}")
    print(f"numpy:             {numpy.__version__}")
    print(f"scipy:             {scipy.__version__}")
    print(f"scikit-learn:      {sklearn.__version__}")
    print(f"matplotlib:        {matplotlib.__version__}")


if __name__ == "__main__":
    main()
