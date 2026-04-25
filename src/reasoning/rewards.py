
import numpy as np

def mse_value(y_true, y_pred) -> float:
    return float(np.mean((y_true - y_pred) ** 2))

def mae_value(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def mse_reward(y_true, y_pred, lam: float = 1.0) -> float:
    return 1.0 / (lam * mse_value(y_true, y_pred) + 1e-8)
