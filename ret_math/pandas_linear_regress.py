import pandas as pd
import numpy as np
from scipy.signal import lfilter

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

