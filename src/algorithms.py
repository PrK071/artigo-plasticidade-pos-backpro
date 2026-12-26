"""
Implementacao comparativa em PyTorch dos 4 paradigmas de treinamento continuo do Artigo 3A:
1. StandardBackpropTrainer  : MLP padrao com Adam/SGD (baseline de colapso de plasticidade).
2. ContinualBackpropTrainer : Dohare et al. (Nature, 2024) — rastreia utilidade EMA de cada
                              neuronio oculto e reinicializa seletivamente unidades dormentes.
3. FastWeightsTTTTrainer    : Pesos lentos + camada de memoria rapida adaptativa (Test-Time Training)
                              modulada por sinal de surpresa/erro durante o fluxo de tarefas.
4. MonoForwardTrainer       : Gong et al. (2025) — aprendizado estritamente layer-local com
                              cabecas de projecao locais e `h.detach()` entre camadas (sem grafo global).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        h3 = F.relu(self.fc3(h2))
        logits = self.head(h3)
        return logits, [h1, h2, h3]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_hidden(x)[0]


class StandardBackpropTrainer:
    name = "bp_adam"

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, lr: float, device: torch.device) -> None:
        self.device = device
        self.model = StandardMLP(input_dim, hidden_dim, num_classes).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self.opt.step()
        return float(loss.item())

    @torch.no_grad()
    def eval_and_hidden(self, loader: Any) -> tuple[float, np.ndarray]:
        self.model.eval()
        correct, total = 0, 0
        hiddens = []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits, hs = self.model.forward_with_hidden(x)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
            hiddens.append(hs[-1].cpu().numpy())
        return correct / max(total, 1), np.concatenate(hiddens, axis=0)


class ContinualBackpropTrainer(StandardBackpropTrainer):
    """
    Continual Backpropagation (Dohare et al., Nature 2024):
    - Mantem media movel de utilidade u_i = |a_i| * ||W_out[:, i]||_1 / ||W_in[i, :]||_1
    - Mantem idade (maturity) de cada unidade; unidades maduras de menor utilidade sao
      reinicializadas periodicamente (taxa replacement_rate) com pesos de saida zerados.
    """

    name = "cbp"

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_classes: int,
        lr: float,
        device: torch.device,
        replacement_rate: float = 2e-3,
        maturity_threshold: int = 30,
        decay: float = 0.99,
    ) -> None:
        super().__init__(input_dim, hidden_dim, num_classes, lr, device)
        self.replacement_rate = replacement_rate
        self.maturity_threshold = maturity_threshold
        self.decay = decay
        self.layers = [
            (self.model.fc1, self.model.fc2),
            (self.model.fc2, self.model.fc3),
            (self.model.fc3, self.model.head),
        ]
        self.ages = [torch.zeros(hidden_dim, device=device) for _ in self.layers]
        self.utilities = [torch.zeros(hidden_dim, device=device) for _ in self.layers]
        self.accum_repl = [0.0 for _ in self.layers]

    @torch.no_grad()
    def _update_and_replace(self, h_list: list[torch.Tensor]) -> None:
        for idx, ((l_in, l_out), h) in enumerate(zip(self.layers, h_list)):
            self.ages[idx] += 1
            out_mag = l_out.weight.abs().sum(dim=0)
            in_mag = l_in.weight.abs().sum(dim=1).clamp_min(1e-6)
            inst_util = h.abs().mean(dim=0) * (out_mag / in_mag)
            self.utilities[idx] = self.decay * self.utilities[idx] + (1.0 - self.decay) * inst_util

            eligible = self.ages[idx] >= self.maturity_threshold
            n_elig = int(eligible.sum().item())
            if n_elig == 0:
                continue
            self.accum_repl[idx] += n_elig * self.replacement_rate
            n_replace = int(self.accum_repl[idx])
            if n_replace <= 0:
                continue
            self.accum_repl[idx] -= n_replace

            masked_u = self.utilities[idx].clone()
            masked_u[~eligible] = float("inf")
            worst_idx = torch.topk(masked_u, k=min(n_replace, n_elig), largest=False).indices

            bound = math.sqrt(6.0 / l_in.weight.shape[1])
            l_in.weight[worst_idx].uniform_(-bound, bound)
            if l_in.bias is not None:
                l_in.bias[worst_idx].zero_()
            l_out.weight[:, worst_idx].zero_()
            self.ages[idx][worst_idx] = 0
            self.utilities[idx][worst_idx] = 0

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        logits, hs = self.model.forward_with_hidden(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self.opt.step()
        self._update_and_replace([h.detach() for h in hs])
        return float(loss.item())


class FastWeightsTTTModel(nn.Module):
    """
    Combina espinha dorsal lenta + matriz de memoria rapida M (Fast Weights / Test-Time Training)
    atualizada online por regra de surpresa (magnitude do gradiente/erro) com decaimento controlado.
    """

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, fast_decay: float = 0.90, fast_lr: float = 0.15) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_classes)
        self.fast_decay = fast_decay
        self.fast_lr = fast_lr
        self.register_buffer("fast_M", torch.zeros(hidden_dim, hidden_dim))

    def forward_with_hidden(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h1 = F.relu(self.fc1(x))
        h2 = F.relu(self.fc2(h1))
        h3_slow = F.relu(self.fc3(h2))
        h3_mem = h3_slow + 0.25 * (h3_slow @ self.fast_M)
        h3 = F.relu(self.norm(h3_mem))
        logits = self.head(h3)
        return logits, h3

    @torch.no_grad()
    def update_fast_memory(self, h3: torch.Tensor, surprise_scalar: float) -> None:
        h_norm = F.normalize(h3, dim=-1)
        delta = (h_norm.T @ h_norm) / max(h_norm.size(0), 1)
        eta = min(self.fast_lr * surprise_scalar, 0.35)
        self.fast_M.mul_(self.fast_decay).add_(delta, alpha=eta)
        # Normalizacao espectral O(d^2) via 2 passos de Power Iteration (evita SVD por lote)
        v = torch.ones(self.fast_M.shape[1], 1, device=self.fast_M.device)
        for _ in range(2):
            u = F.normalize(self.fast_M @ v, dim=0)
            v = F.normalize(self.fast_M.T @ u, dim=0)
        spec = (u.T @ self.fast_M @ v).abs().clamp_min(1.0)
        self.fast_M.div_(spec)


class FastWeightsTTTTrainer:
    name = "fast_weights_ttt"

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, lr: float, device: torch.device) -> None:
        self.device = device
        self.model = FastWeightsTTTModel(input_dim, hidden_dim, num_classes).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=lr)

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        logits, h3 = self.model.forward_with_hidden(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        self.opt.step()
        self.model.update_fast_memory(h3.detach(), float(loss.item()))
        return float(loss.item())

    @torch.no_grad()
    def eval_and_hidden(self, loader: Any) -> tuple[float, np.ndarray]:
        self.model.eval()
        correct, total = 0, 0
        hiddens = []
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits, h3 = self.model.forward_with_hidden(x)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
            hiddens.append(h3.cpu().numpy())
        return correct / max(total, 1), np.concatenate(hiddens, axis=0)


class MonoForwardTrainer:
    """
    Mono-Forward (Gong et al., 2025):
    Treinamento estritamente local por camada (3 camadas ocultas, sem backward pass global!).
    Cada camada k otimiza sua propria projecao local e libera o grafo antes de passar `h.detach()`
    para a camada k+1, reduzindo drasticamente o pico simultaneo de ativacoes salvas.
    """

    name = "mono_forward"

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, lr: float, device: torch.device) -> None:
        self.device = device
        dims = [input_dim, hidden_dim, hidden_dim, hidden_dim]
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]).to(device) for i in range(3)])
        self.projs = nn.ModuleList([nn.Linear(hidden_dim, num_classes).to(device) for _ in range(3)])
        self.opts = [
            torch.optim.Adam(list(self.layers[i].parameters()) + list(self.projs[i].parameters()), lr=lr)
            for i in range(3)
        ]

    def train_step(self, x: torch.Tensor, y: torch.Tensor) -> float:
        h = x
        total_loss = 0.0
        for i in range(3):
            self.opts[i].zero_grad(set_to_none=True)
            h_out = F.relu(self.layers[i](h))
            loss_i = F.cross_entropy(self.projs[i](h_out), y)
            loss_i.backward()
            self.opts[i].step()
            total_loss += float(loss_i.item())
            h = h_out.detach()
        return total_loss / 3.0

    @torch.no_grad()
    def eval_and_hidden(self, loader: Any) -> tuple[float, np.ndarray]:
        correct, total = 0, 0
        hiddens = []
        for x, y in loader:
            h = x.to(self.device)
            y = y.to(self.device)
            for i in range(3):
                h = F.relu(self.layers[i](h))
            logits = self.projs[-1](h)
            correct += int((logits.argmax(dim=1) == y).sum().item())
            total += int(y.size(0))
            hiddens.append(h.cpu().numpy())
        return correct / max(total, 1), np.concatenate(hiddens, axis=0)


def build_trainer(algo_name: str, input_dim: int, hidden_dim: int, num_classes: int, lr: float, device: torch.device):
    mapping = {
        "bp_adam": StandardBackpropTrainer,
        "cbp": ContinualBackpropTrainer,
        "fast_weights_ttt": FastWeightsTTTTrainer,
        "mono_forward": MonoForwardTrainer,
    }
    if algo_name not in mapping:
        raise ValueError(f"Algoritmo desconhecido: {algo_name}")
    return mapping[algo_name](input_dim, hidden_dim, num_classes, lr, device)
