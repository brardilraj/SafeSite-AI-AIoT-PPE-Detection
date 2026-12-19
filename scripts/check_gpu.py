
import torch
import sys

print("=" * 50)
print("AIOT CONSTRUCTION PPE - GPU CHECK")
print("=" * 50)

print("Python Version:", sys.version)
print("PyTorch Version:", torch.__version__)

print("CUDA Available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU Name:", torch.cuda.get_device_name(0))

    properties = torch.cuda.get_device_properties(0)

    print(
        "GPU Memory:",
        round(properties.total_memory / (1024 ** 3), 2),
        "GB"
    )

    print("CUDA Version:", torch.version.cuda)

    # Perform a small GPU calculation
    device = torch.device("cuda")

    a = torch.rand(1000, 1000, device=device)
    b = torch.rand(1000, 1000, device=device)

    result = torch.matmul(a, b)

    print("GPU Calculation: SUCCESS")
    print("Result Shape:", result.shape)

else:
    print("ERROR: CUDA GPU not detected!")

print("=" * 50)
