import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from jaxtyping import Float
from scipy.signal import lfilter
from collections.abc import Callable
from typing import Optional, Any
from math import cos, pi, sqrt, log


def exp_linear_regress(x: np.ndarray, y: np.ndarray, gamma: float = 0.9) -> np.ndarray:
	assert len(x) == len(y)
	def exp_accum(val: np.ndarray, gamma: float = 0.9) -> np.ndarray:
		return np.concatenate(([0.0], lfilter([1.0], [1.0, -gamma], val)))
	# so:
	# L_t(a,b)=\frac{1}{2}\sum_{t'=0}^t\gamma^{t-t'}(y_{t'}-ax_{t'}-b)^2\\
	# L_t(a,b)=\frac{1}{2}(y_t-ax_t-b)^2+\gamma L_{t-1}(a,b)\\
	# L_{t,a}(a,b)=x_t(ax_t+b-y_t)+\gamma L_{t-1,a}(a,b)\\
	# L_{t,b}(a,b)=(ax_t+b-y_t)+\gamma L_{t-1,b}(a,b)\\
	# L_{-1,a}(a,b)=L_{-1,b}(a,b)=0\\
	# L_{t,a}(a,b)=aX'_t+bY'_t-Z'_t\\
	# L_{t,b}(a,b)=aX_t+bY_t-Z_t\\
	# X'_t=\gamma X'_{t-1}+x_t^2\\
	# Y'_t=\gamma Y'_{t-1}+x_t\\
	# Z'_t=\gamma Z'_{t-1}+x_ty_t\\
	# X_t=\gamma X_{t-1}+x_t\\
	# Y_t=\gamma Y_{t-1}+1\\
	# Z_t=\gamma Z_{t-1}+y_t\\
	X_0: np.ndarray = exp_accum(x * x, gamma)
	Y_0: np.ndarray = exp_accum(x, gamma)
	Z_0: np.ndarray = exp_accum(x * y, gamma)
	X_1: np.ndarray = Y_0
	Y_1: np.ndarray = exp_accum(np.ones(len(x)), gamma)
	Z_1: np.ndarray = exp_accum(y, gamma)
	det: np.ndarray = (X_0 * Y_1 - X_1 * Y_0)[2:]
	# this is getting out of hand, like really out of hand
	# [[X_0, Y_0], [X_1, Y_1]] @ [[a], [b]] = [[Z_0], [Z_1]]
	# [[a], [b]] = [[Y_1, -Y_0], [-X_1, X_0]] @ [[Z_0], [Z_1]] / det
	return np.stack(((Y_1 * Z_0 - Y_0 * Z_1)[2:] / det, (-X_1 * Z_0 + X_0 * Z_1)[2:] / det)).T

class t_loss(nn.Module):
	def __init__(self, in_size: int, out_size: int) -> None:
		super().__init__()
		self.lin_reg = nn.Linear(in_size, out_size)
		self.off_diag = nn.Parameter(torch.randn(out_size, out_size))
		self.log_diag = nn.Parameter(torch.randn(out_size))
		self.p = out_size
		self.nu = 2
	def inv_chol(self) -> Float[torch.Tensor, "out_size out_size"]:
		return torch.tril(self.off_diag, diagonal = -1) + torch.diag(self.log_diag.exp())
	def forward(self, x: Float[torch.Tensor, "t in_size"], y: Float[torch.Tensor, "t out_size"]) -> Float[torch.Tensor, "()"]:
		residual: Float[torch.Tensor, "t out_size"] = (y - self.lin_reg(x)) @ self.inv_chol().T
		cross_residual: Float[torch.Tensor, "t"] = (residual.unsqueeze(dim = -2) @ residual.unsqueeze(dim = -2).transpose(-2, -1)).squeeze(dim = -1).squeeze(dim = -1)
		return (0.5 * (self.nu + self.p) * torch.log1p(cross_residual / self.nu)).mean() - self.log_diag.sum()

def _robust_scale(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
	center = np.median(a, axis = 0)
	scale = np.median(np.abs(a - center), axis = 0)
	return center, np.where(scale > 0, scale, 1.0)

def t_linear_regression(x: np.ndarray, y: np.ndarray, lr: float = 0.01, momentum: float = 0.01, weight_decay: float = 0.0, steps: int = 4000, debug: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	model: t_loss = t_loss(x.shape[1], y.shape[1]).float().to("mps")
	optimiser: optim.Optimizer = optim.SGD(model.parameters(), lr = lr, momentum = momentum, weight_decay = weight_decay)
	x_centre, x_scale = _robust_scale(x)
	y_centre, y_scale = _robust_scale(y)
	x1 = torch.tensor((x - x_centre) / x_scale, dtype = torch.float32, device = "mps")
	y1 = torch.tensor((y - y_centre) / y_scale, dtype = torch.float32, device = "mps")
	model.train()
	for step in range(steps):
		loss: torch.Tensor = model(x1, y1)
		loss.backward()
		optimiser.step()
		optimiser.zero_grad()
	A = model.lin_reg.weight.detach().cpu().double().numpy() * y_scale[:, None] / x_scale
	b = model.lin_reg.bias.detach().cpu().double().numpy() * y_scale + y_centre - A @ x_centre
	L = model.inv_chol().detach().cpu().double().numpy()
	vol = np.linalg.inv(L.T @ L) * np.outer(y_scale, y_scale)
	return (A, b, vol)

# what we're REALLY going to have to use is this:
# let A = U∑(Vt), U, V orthogonal matrices, ∑ a (basically) diagonal matrix
# let A' = V(∑'-1)(Ut), ∑'-1 the matrix that is ∑t and all nonzero values on its diagonal being inverted
# we compute log t_p(|(I - A'A)v|^2/o) - log o and then minimise over the EV of this.
# ggs

class lin_autoencoder(nn.Module):
	def __init__(self, real_dims: int, hidden_dims: int) -> None:
		super().__init__()
		self.real_dims: int = real_dims
		self.hidden_dims: int = hidden_dims
		self.eps: float = 1e-8
		self.A: nn.Parameter = nn.Parameter(torch.linalg.qr(torch.randn(real_dims, hidden_dims)).Q)
		self.sigma: nn.Parameter = nn.Parameter(torch.randn(()))
		self.nu: float = 2
		self.p: float = float(real_dims)
	def forward(self, x: Float[torch.Tensor, "t real_dims"]) -> Float[torch.Tensor, ""]:
		orthog: Float[torch.Tensor, "hidden_dims real_dims"] = torch.linalg.qr(self.A).Q
		residual: Float[torch.Tensor, "t real_dims"] = x @ (torch.eye(self.real_dims, device = self.A.device) - orthog @ orthog.T).T / self.sigma.exp()
		cross_residual: Float[torch.Tensor, "t"] = residual.pow(2).sum(dim = tuple(i for i in range(x.ndim) if i != 0))
		return (0.5 * (self.nu + self.p) * torch.log1p(cross_residual / self.nu)).mean() + self.p * self.sigma

def lr_cosine_schedule(t: int, amin: float, amax: float, Tw: int, Tc: int) -> float:
	if t < Tw:
		return (t * amax / Tw)
	elif t < Tc:
		return amin + 0.5 * (1 + cos((t - Tw) * pi /(Tc - Tw))) * (amax - amin)
	else:
		return amin

class orthog_sgd(optim.Optimizer):
	def __init__(self, params, lr: float = 1e-3):
		if lr < 0:
			raise ValueError(f"Invalid learning rate: {lr}")
		defaults = {"lr" : lr}
		super().__init__(params, defaults)
	def step(self, closure: Optional[Callable] = None, scheduler: Optional[Callable] = None):
		for group in self.param_groups:
			loss = None if closure is None else closure()
			schedule_func = scheduler if scheduler is not None else lambda x, _: x
			lr = group["lr"]
			p: torch.Tensor
			for p in group["params"]:
				if p.grad is None:
					continue
				state = self.state[p]
				t = state.get("t", 0)
				lr = schedule_func(lr, t)
				grad = p.grad.data
				p.data -= lr * grad
				p.data = torch.linalg.qr(p.data).Q
				state["t"] = t + 1
		return None

def t_pca(x: np.ndarray, hidden_dim: int, lr: float = 0.01, momentum: float = 0.01, weight_decay: float = 0.0, steps: int = 4000, debug: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
	model: lin_autoencoder = lin_autoencoder(x.shape[1], hidden_dim).float().to("mps")
	optimiser: optim.Optimizer = orthog_sgd(model.parameters(), lr = lr)
	x_centre, _ = _robust_scale(x)
	x1 = torch.tensor((x - x_centre), dtype = torch.float32, device = "mps")
	model.train()
	for step in range(steps):
		loss: torch.Tensor = model(x1)
		loss.backward()
		optimiser.step()
		optimiser.zero_grad()
	A = model.A.detach().cpu().double().numpy()
	b = x_centre
	vol = model.sigma.detach().cpu().double().numpy()
	return (A, b, vol)