"""
Metricas matematicas formais para o Artigo 3A (implementadas em NumPy puro
para reprodutibilidade independente de backend):
- Effective Rank via SVD: Roy & Vetterli (2007); Dohare et al. (Nature, 2024)
- Fracao de Neuronios Dormentes (tau = 0.01)
- Backward Transfer (BWT) para esquecimento catastrofico
- Resumo de plasticidade ao longo de T tarefas nao-estacionarias
"""

from __future__ import annotations

import numpy as np


def compute_effective_rank(activations: np.ndarray, eps: float = 1e-12) -> float:
    """
    Calcula o Effective Rank da matriz de ativacoes H (n_amostras x d_unidades):
        p_k = sigma_k / sum_j(sigma_j)
        erank(H) = exp(-sum_k p_k * ln(p_k))
    """
    H = np.asarray(activations, dtype=np.float64)
    if H.ndim != 2 or H.size == 0:
        return 0.0
    H_centered = H - H.mean(axis=0, keepdims=True)
    singular_vals = np.linalg.svd(H_centered, compute_uv=False)
    total = float(np.sum(singular_vals))
    if total <= eps:
        return 0.0
    p = singular_vals / total
    p = p[p > eps]
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def compute_dormant_fraction(activations: np.ndarray, tau: float = 0.01) -> float:
    """
    Proporcao de unidades ocultas cuja magnitude media de ativacao e <= tau * media global da camada.
    """
    H = np.asarray(activations, dtype=np.float64)
    if H.ndim != 2 or H.size == 0:
        return 0.0
    unit_means = np.mean(np.abs(H), axis=0)
    layer_mean = float(np.mean(unit_means))
    if layer_mean <= 1e-12:
        return 1.0
    return float(np.mean(unit_means <= tau * layer_mean))


def compute_backward_transfer(acc_matrix: np.ndarray) -> float:
    """
    Dada a matriz R (T x T) onde R[j, i] e a acuracia na tarefa i apos treinar ate a tarefa j:
        BWT = (1 / (T - 1)) * sum_{i=0}^{T-2} (R[T-1, i] - R[i, i])
    """
    R = np.asarray(acc_matrix, dtype=np.float64)
    T = R.shape[0]
    if T < 2:
        return 0.0
    diffs = [R[T - 1, i] - R[i, i] for i in range(T - 1)]
    return float(np.mean(diffs))


def compute_plasticity_summary(task_accuracies: list[float] | np.ndarray, window: int = 10) -> dict[str, float]:
    """Calcula media inicial, media final, delta de plasticidade e inclinacao linear."""
    arr = np.asarray(task_accuracies, dtype=np.float64)
    w = min(window, max(1, len(arr) // 3))
    early = float(np.mean(arr[:w]))
    late = float(np.mean(arr[-w:]))
    t = np.arange(len(arr), dtype=np.float64)
    slope = float(np.polyfit(t, arr, 1)[0]) if len(arr) >= 2 else 0.0
    return {
        "early_mean": round(early, 4),
        "late_mean": round(late, 4),
        "delta_plasticity": round(late - early, 4),
        "slope_per_task": round(slope, 6),
    }
