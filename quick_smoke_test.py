import torch
torch.manual_seed(0)
for d in [4, 64, 1024]:
    s = (torch.randn(10000, d) * torch.randn(10000, d)).sum(-1)
    print(d, round(s.std().item(), 2), round((s / d**0.5).std().item(), 2))

x = torch.randn(8)
for scale in [1, 10, 30]:
    print(scale, torch.softmax(x * scale, -1).max().item())