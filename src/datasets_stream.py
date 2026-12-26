"""
Gerador deterministico de fluxos continuos nao-estacionarios (T = 50 tarefas)
para o Artigo 3A em PyTorch:
  - permuted_fmnist : Fashion-MNIST com permutacao fixa de pixels por tarefa (mudanca de dominio)
  - cifar10_shift   : CIFAR-10 achatado/normalizado com rotacao aleatoria de classes + projecao
  - synthetic       : fluxo sintetico nao-linear (10 classes, 128-D) p/ testes rapidos sem download
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np


def build_task_stream(stream_name: str, num_tasks: int, seed: int, data_root: Path, n_train: int = 4000, n_test: int = 1000):
    import torch
    from torch.utils.data import TensorDataset

    rng = np.random.default_rng(seed)

    if stream_name == "synthetic":
        input_dim, num_classes = 128, 10
        base_x_tr = rng.standard_normal((n_train, input_dim)).astype(np.float32)
        base_x_te = rng.standard_normal((n_test, input_dim)).astype(np.float32)

        def _gen() -> Iterator[tuple[int, TensorDataset, TensorDataset]]:
            for t in range(num_tasks):
                W = rng.standard_normal((input_dim, num_classes)).astype(np.float32) / np.sqrt(input_dim)
                W2 = rng.standard_normal((input_dim, num_classes)).astype(np.float32) / np.sqrt(input_dim)
                y_tr = np.argmax(np.tanh(base_x_tr @ W) + 0.5 * (base_x_tr @ W2), axis=1).astype(np.int64)
                y_te = np.argmax(np.tanh(base_x_te @ W) + 0.5 * (base_x_te @ W2), axis=1).astype(np.int64)
                yield (
                    t,
                    TensorDataset(torch.from_numpy(base_x_tr), torch.from_numpy(y_tr)),
                    TensorDataset(torch.from_numpy(base_x_te), torch.from_numpy(y_te)),
                )

        return input_dim, num_classes, _gen()

    from torchvision import datasets, transforms

    if stream_name == "permuted_fmnist":
        tr_ds = datasets.FashionMNIST(root=str(data_root), train=True, download=True, transform=transforms.ToTensor())
        te_ds = datasets.FashionMNIST(root=str(data_root), train=False, download=True, transform=transforms.ToTensor())
        x_tr = (tr_ds.data.float().view(-1, 784) / 255.0)[:n_train]
        y_tr = tr_ds.targets[:n_train]
        x_te = (te_ds.data.float().view(-1, 784) / 255.0)[:n_test]
        y_te = te_ds.targets[:n_test]
        input_dim, num_classes = 784, 10

        def _gen_fmnist() -> Iterator[tuple[int, TensorDataset, TensorDataset]]:
            for t in range(num_tasks):
                perm = torch.from_numpy(rng.permutation(input_dim))
                yield t, TensorDataset(x_tr[:, perm], y_tr), TensorDataset(x_te[:, perm], y_te)

        return input_dim, num_classes, _gen_fmnist()

    if stream_name == "cifar10_shift":
        tr_ds = datasets.CIFAR10(root=str(data_root), train=True, download=True)
        te_ds = datasets.CIFAR10(root=str(data_root), train=False, download=True)
        x_tr = torch.from_numpy(tr_ds.data[:n_train]).float().view(n_train, -1) / 255.0
        y_tr_base = torch.tensor(tr_ds.targets[:n_train], dtype=torch.long)
        x_te = torch.from_numpy(te_ds.data[:n_test]).float().view(n_test, -1) / 255.0
        y_te_base = torch.tensor(te_ds.targets[:n_test], dtype=torch.long)
        input_dim, num_classes = x_tr.shape[1], 10

        def _gen_cifar() -> Iterator[tuple[int, TensorDataset, TensorDataset]]:
            for t in range(num_tasks):
                label_perm = torch.from_numpy(rng.permutation(num_classes))
                yield t, TensorDataset(x_tr, label_perm[y_tr_base]), TensorDataset(x_te, label_perm[y_te_base])

        return input_dim, num_classes, _gen_cifar()

    raise ValueError(f"Stream desconhecido: {stream_name}")
