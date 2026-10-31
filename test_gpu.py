import torch

device = torch.device("cuda")

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"PyTorch CUDA version: {torch.version.cuda}")

a = torch.randn(4096, 4096, device=device)
b = torch.randn(4096, 4096, device=device)

c = a @ b

torch.cuda.synchronize()

print(f"Result device: {c.device}")
print(f"Result shape: {c.shape}")
print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")