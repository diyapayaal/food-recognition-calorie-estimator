"""
Utility script to check GPU availability and PyTorch configuration.
Verifies CUDA support and GPU properties.
"""

import torch


def check_gpu() -> None:
    """Check GPU availability and print system information."""
    print("="*60)
    print("GPU Information")
    print("="*60)
    
    # Check CUDA availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\nGPU {i}:")
            print(f"  Name: {torch.cuda.get_device_name(i)}")
            print(f"  Capability: {torch.cuda.get_device_capability(i)}")
            print(f"  Total Memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.2f} GB")
    else:
        print("⚠️ CUDA not available. Training will use CPU (slower).")
    
    # PyTorch Information
    print(f"\nPyTorch Version: {torch.__version__}")
    print(f"Device: {torch.device('cuda' if cuda_available else 'cpu')}")
    print("="*60)


if __name__ == "__main__":
    check_gpu()
