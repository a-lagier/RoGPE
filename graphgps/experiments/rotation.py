import torch 
import numpy as np


Q = torch.tensor([[1., 0., 2., 1.], [1., 1., 3., 1.]], dtype=torch.float).reshape(2, 2, 2)

angles = torch.tensor([[np.pi, np.pi/3], [np.pi/2, np.pi]], dtype=torch.float)

print(Q.shape)
print(angles.shape)

angles = angles.repeat_interleave(2, dim=1).reshape(Q.shape)
cos_pos = torch.cos(angles)
sin_pos = torch.sin(angles)
q2 = torch.stack([-Q[..., 1::2], Q[..., ::2]], dim=2)
q2 = q2.reshape(Q.shape)
# rotation
Q = Q * cos_pos + q2 * sin_pos

print(Q)