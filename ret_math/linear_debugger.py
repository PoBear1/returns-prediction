import torch, time
import torch.optim as optim
import numpy as np
import pandas as pd
import einx, wandb
from functools import partial
from collections.abc import Callable
from typing import Optional, Any
from math import cos, pi, sqrt, log

def lr_cosine_schedule(t: int, astart: float, amin: float, amax: float, Tw: int, Tc: int) -> float:
	if t < Tw:
		return (t * amax / Tw) + ((Tw - t) * astart / Tw)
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
				p.data -= lr * grad / sqrt(0.1 * t + 1)
				p.data = torch.linalg.qr(p.data).Q
				state["t"] = t + 1
		return None

class orthog_adamw(optim.Optimizer):
	def __init__(self, params, lr: float, betas: tuple[float, float], eps: float, weight_decay: float):
		if lr < 0:
			raise ValueError(f"Invalid learning rate: {lr}")
		defaults = {
			"alpha": lr, 
			"beta": betas, 
			"eps": eps, 
			"lmbd": weight_decay
		}
		super().__init__(params, defaults)
	def step(self, closure: Optional[Callable] = None, scheduler: Optional[Callable] = None):
		loss = None if closure is None else closure()
		schedule_func = scheduler if scheduler is not None else lambda x, _: x
		for group in self.param_groups:
			base_alpha: float = group["alpha"]
			beta: tuple[float, float] = group["beta"]
			eps: float = group["eps"]
			lmbd: float = group["lmbd"]
			p: torch.Tensor
			for p in group["params"]:
				if p.grad is None:
					continue
				state: dict[str, Any] = self.state[p]
				t = state.get("t", 1)
				base_alpha = schedule_func(base_alpha, t)
				grad = p.grad.data
				alpha = base_alpha * np.sqrt(1 - pow(beta[1], t)) / (1 - pow(beta[0], t))
				p.data *= (1 - base_alpha * lmbd)
				m1: torch.Tensor = state.get("m1", torch.zeros_like(p, requires_grad = False))
				m2: torch.Tensor = state.get("m2", torch.zeros_like(p, requires_grad = False))
				m1 = beta[0] * m1 + (1 - beta[0]) * grad
				m2 = beta[1] * m2 + (1 - beta[1]) * grad.pow(2)
				p.data -= alpha * m1 / (m2.sqrt() + eps)
				p.data = torch.linalg.qr(p.data).Q
				state["t"] = t + 1
				state["m1"] = m1
				state["m2"] = m2
		return loss

config = dict(
	num_vecs = 500000,
	hidden_dim = 10,
	real_dim = 100,
	num_its = 10000,
	warmup_its = 300,
	decay_its = 2000,
	lr_min = 1e-6,
	lr_max = 1e-4, 
	lr_start = 1e-3
)

num_vecs = config["num_vecs"]
hidden_dim = config["hidden_dim"]
real_dim = config["real_dim"]
num_its = config["num_its"]
warmup_its = config["warmup_its"]
decay_its = config["decay_its"]
lr_min = config["lr_min"]
lr_max = config["lr_max"]
lr_start = config["lr_start"]

dev = "mps"

x: torch.Tensor = torch.linalg.qr(torch.randn(real_dim, hidden_dim, device = dev)).Q.requires_grad_()
base_vecs: torch.Tensor = torch.randn(hidden_dim, num_vecs, device = x.device)
noise_vecs: torch.Tensor = torch.randn(real_dim - hidden_dim, num_vecs, device = x.device)
full_rot: torch.Tensor = torch.linalg.qr(torch.randn(real_dim, real_dim, device = dev)).Q
# M: torch.Tensor = full_rot[:, : hidden_dim]
M: torch.Tensor = torch.linalg.qr(torch.randn(real_dim, hidden_dim, device = dev)).Q
N: torch.Tensor = full_rot[:, hidden_dim: ]
scaling: torch.Tensor = torch.randn(hidden_dim, device = dev).pow(2) * 100
noise_scaling: torch.Tensor = torch.randn(real_dim - hidden_dim, device = dev).pow(2) * 1e-3
vecs: torch.Tensor = M @ torch.diag_embed(scaling) @ base_vecs + 0 * N @ torch.diag_embed(noise_scaling) @ noise_vecs
optimiser: optim.Optimizer = orthog_sgd([x], lr = 3e-4)
# optimiser: optim.Optimizer = orthog_adamw([x], lr = 1e-3, weight_decay = 0e-0, betas = (0.99, 0.995), eps = 1e-8)
lr_scheduler = lambda _, t: lr_cosine_schedule(t, lr_start, lr_min, lr_max, warmup_its, decay_its)
print("Beginning...", end = "", flush = True)
time.sleep(0.5)
wandb_logger = wandb.init(project = "linear_debugger_t_pca_noisy", name = f"Max lr = 1e-{-round(10 * log(lr_max, 10)) / 10:.1f}, min lr = 1e-{-round(10 * log(lr_min, 10)) / 10:.1f}, Tw = {warmup_its}, Td = {decay_its}, total running time = {num_its}", config = config)
for i in range(num_its):
	# print(f"\r\033[2KStarting step #{i + 1:06}", end = "", flush = True)
	residual: torch.Tensor = einx.dot("(a) b, (a) b -> b", vecs, ((torch.eye(real_dim, device = x.device) - x @ x.T) @ vecs))
	cross_residual: torch.Tensor = residual.pow(2).mean()
	cross_residual.backward()
	# optimiser.step(scheduler = None)
	# optimiser.step()
	optimiser.step(scheduler = lr_scheduler)
	if (i + 1) % 1 == 0:
		grad_norm: torch.Tensor = x.grad.data.pow(2).sum()
		wandb_logger.log({"loss": cross_residual.sqrt().item(), "lr": lr_scheduler(optimiser.param_groups[0]["lr"], optimiser.state[optimiser.param_groups[0]["params"][0]].get("t", 1)), "grad_norm": grad_norm.item()})
		print(f"\r\033[2KStep #{i + 1:06}: {cross_residual.sqrt().item():.10f}", end = "", flush = True)
	optimiser.zero_grad()


print("\r\033[2K" + 20 * "---")
print(einx.dot("(a) b, (a) b -> b", vecs, ((torch.eye(real_dim, device = x.device) - x @ x.T) @ vecs)).max())
print(einx.dot("(a) b, (a) b -> b", vecs, ((torch.eye(real_dim, device = x.device) - M @ M.T) @ vecs)).max())
print(x, M, x - M, (x.T @ vecs).pow(2).mean(dim = -1).sqrt().sum(), (torch.diag_embed(scaling) @ base_vecs).pow(2).mean(dim = -1).sqrt().sum(), sep = "\n")

# y: torch.Tensor = torch.linalg.qr(torch.randn(hidden_dim, hidden_dim, device = dev)).Q.requires_grad_()
# optimiser: optim.Optimizer = orthog_adamw([y], lr = 1e-4, weight_decay = 1e-4, betas = (0.99, 0.995), eps = 1e-8)
# for i in range(1000):
# 	y: torch.Tensor = torch.linalg.qr(torch.randn(hidden_dim, hidden_dim, device = dev)).Q
# 	print(f"{(((x @ y).T) @ vecs).pow(2).sum().item() - (((x).T) @ vecs).pow(2).sum().item():.5f}")
print("Second part...", end = "", flush = True)
time.sleep(0.5)
pow_hyper = 1
factors: torch.Tensor = ((x.T @ vecs))
covar = factors @ factors.T
# for i in range(num_its):
# 	residual: torch.Tensor = ((y.T @ x.T @ vecs).pow(2).mean(dim = -1).pow(pow_hyper / 2) - (M.T @ vecs).pow(2).mean(dim = -1).pow(pow_hyper / 2)).sum()
# 	print(f"\r\033[2KStep #{i + 1:06}: {residual.item():.10f}", end = "", flush = True)
# 	residual.backward()
# 	optimiser.step(scheduler = lr_scheduler)
# 	optimiser.zero_grad()
y: torch.Tensor
_, y = torch.linalg.eigh(covar)

print("\r\033[2K" + 20 * "---")
print(einx.dot("(a) b, (a) b -> b", vecs, ((torch.eye(real_dim, device = x.device) - (x @ y) @ (x @ y).T) @ vecs)).max())
print(x @ x.T - (x @ y) @ (x @ y).T)
print(einx.dot("(a) b, (a) b -> b", vecs, ((torch.eye(real_dim, device = x.device) - M @ M.T) @ vecs)).max())
print((x @ y), M, (x @ y) - M, ((x @ y).T @ vecs).pow(2).mean(dim = -1).sqrt().sort(), (torch.diag_embed(scaling) @ base_vecs).pow(2).mean(dim = -1).sqrt().sort(), sep = "\n")