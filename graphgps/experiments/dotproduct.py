import torch

n = 100
m = 200
p = 50
A = torch.rand((n,m,p))
B = torch.rand((n,m,p))

A_flat = A.view(-1, n)
B_flat = B.view(n, -1)

C_flat = A @ B

