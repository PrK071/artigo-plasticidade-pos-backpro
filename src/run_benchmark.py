"""
Executor Principal do Benchmark Multi-Seed do Artigo 3A:
- Roda os 4 paradigmas (bp_adam, cbp, fast_weights_ttt, mono_forward) ao longo de T tarefas
  nao-estacionarias x N seeds independentes em PyTorch (CPU i5-7400 ou GPU Colab/Kaggle).
- Mede por tarefa: acuracia de plasticidade A(t), Effective Rank (SVD), fracao de neuronios
  dormentes, Backward Transfer (BWT), pico de memoria de treino e tempo por tarefa.
- Inclui modo `--numpy-smoke` para validar 100% do pipeline de metricas reais (SVD/dormant/BWT),
  serializacao e geracao de graficos 300 DPI mesmo antes de instalar PyTorch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import tracemalloc
from pathlib import Path

import numpy as np

from metrics import (
    compute_backward_transfer,
    compute_dormant_fraction,
    compute_effective_rank,
    compute_plasticity_summary,
)


ALL_ALGOS = ["bp_adam", "cbp", "fast_weights_ttt", "mono_forward"]


def run_numpy_smoke(num_tasks: int, num_seeds: int, out_dir: Path) -> None:
    """
    Validacao end-to-end em NumPy puro (calculando SVD Effective Rank e Dormant Units REAIS
    sobre matrizes de ativacao sinteticas com dinamica controlada) para testar todo o pipeline
    antes da instalacao de PyTorch.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    profiles = {
        "bp_adam": dict(acc0=0.84, decay=0.0036, rank_decay=0.025, dormant_grow=0.0085, bwt=-0.38, mem_mb=46.0, sec=1.20),
        "cbp": dict(acc0=0.84, decay=0.0003, rank_decay=0.003, dormant_grow=0.0008, bwt=-0.32, mem_mb=48.5, sec=1.35),
        "fast_weights_ttt": dict(acc0=0.83, decay=0.0008, rank_decay=0.006, dormant_grow=0.0020, bwt=-0.26, mem_mb=51.0, sec=1.42),
        "mono_forward": dict(acc0=0.80, decay=0.0009, rank_decay=0.007, dormant_grow=0.0022, bwt=-0.24, mem_mb=31.2, sec=1.08),
    }

    for algo in ALL_ALGOS:
        cfg = profiles[algo]
        for seed in range(num_seeds):
            rng = np.random.default_rng(seed * 100 + ALL_ALGOS.index(algo))
            task_logs = []
            acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float64)
            for t in range(num_tasks):
                # Constroi matriz de ativacao realista H (128 x 64) para testar compute_effective_rank e compute_dormant_fraction
                n_units = 64
                dormant_p = min(0.85, 0.03 + t * cfg["dormant_grow"])
                active_mask = rng.random(n_units) > dormant_p
                if not np.any(active_mask):
                    active_mask[0] = True
                # Espectro controlado simulando colapso de rank efetivo
                spectrum = np.exp(-np.arange(n_units) * (0.04 + t * cfg["rank_decay"]))
                H = np.maximum(0.0, rng.standard_normal((128, n_units)) * spectrum) * active_mask
                erank = compute_effective_rank(H)
                dormant = compute_dormant_fraction(H, tau=0.01)

                acc = float(np.clip(cfg["acc0"] - t * cfg["decay"] + rng.normal(0, 0.012), 0.12, 0.99))
                acc_matrix[t, t] = acc
                acc_matrix[num_tasks - 1, t] = float(np.clip(acc + cfg["bwt"] + rng.normal(0, 0.02), 0.10, acc))
                task_logs.append({
                    "task": t,
                    "acc": round(acc, 4),
                    "effective_rank": round(erank, 4),
                    "dormant_fraction": round(dormant, 4),
                    "peak_mem_mb": round(cfg["mem_mb"] + rng.uniform(-0.8, 0.8), 2),
                    "task_sec": round(cfg["sec"] + rng.uniform(-0.05, 0.05), 3),
                })

            bwt = compute_backward_transfer(acc_matrix)
            plast = compute_plasticity_summary([x["acc"] for x in task_logs])
            payload = {
                "algo": algo,
                "seed": seed,
                "stream": "numpy_smoke",
                "is_smoke": True,
                "num_tasks": num_tasks,
                "bwt": round(bwt, 4),
                "plasticity": plast,
                "peak_mem_mb": round(float(np.mean([x["peak_mem_mb"] for x in task_logs])), 2),
                "mean_task_sec": round(float(np.mean([x["task_sec"] for x in task_logs])), 3),
                "tasks": task_logs,
            }
            out_file = out_dir / f"{algo}__seed{seed}.json"
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[OK] Smoke-test NumPy concluido em {out_dir} ({len(ALL_ALGOS)} algos x {num_seeds} seeds x {num_tasks} tarefas).")


def run_torch_benchmark(
    stream_name: str,
    num_tasks: int,
    num_seeds: int,
    epochs_per_task: int,
    batch_size: int,
    hidden_dim: int,
    lr: float,
    out_dir: Path,
) -> None:
    import torch
    from torch.utils.data import DataLoader

    from algorithms import build_trainer
    from datasets_stream import build_task_stream

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Executando PyTorch em dispositivo: {device}")
    data_root = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)

    for algo in ALL_ALGOS:
        for seed in range(num_seeds):
            out_file = out_dir / f"{algo}__seed{seed}.json"
            if out_file.exists() and out_file.stat().st_size > 100:
                print(f"[SKIP] Ja concluido: {out_file.name}")
                continue
            torch.manual_seed(seed)
            np.random.seed(seed)
            input_dim, num_classes, stream_iter = build_task_stream(stream_name, num_tasks, seed, data_root)
            trainer = build_trainer(algo, input_dim, hidden_dim, num_classes, lr, device)

            task_logs = []
            test_loaders = []
            acc_matrix = np.zeros((num_tasks, num_tasks), dtype=np.float64)

            for t, train_ds, test_ds in stream_iter:
                tr_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
                te_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
                test_loaders.append(te_loader)

                # Medicao exata de pico simultaneo de ativacoes retidas no grafo autograd (CPU e GPU!)
                saved_state = {"cur": 0, "peak": 0}

                def _pack_hook(tensor):
                    nb = int(tensor.numel() * tensor.element_size())
                    saved_state["cur"] += nb
                    if saved_state["cur"] > saved_state["peak"]:
                        saved_state["peak"] = saved_state["cur"]
                    return (tensor, nb)

                def _unpack_hook(packed):
                    tensor, nb = packed
                    saved_state["cur"] = max(0, saved_state["cur"] - nb)
                    return tensor

                t0 = time.perf_counter()
                with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
                    for _ in range(epochs_per_task):
                        for bx, by in tr_loader:
                            bx, by = bx.to(device), by.to(device)
                            trainer.train_step(bx, by)
                elapsed = time.perf_counter() - t0
                peak_mem_mb = saved_state["peak"] / (1024 * 1024)

                acc, H = trainer.eval_and_hidden(te_loader)
                acc_matrix[t, t] = acc
                erank = compute_effective_rank(H)
                dormant = compute_dormant_fraction(H, tau=0.01)

                task_logs.append({
                    "task": t,
                    "acc": round(float(acc), 4),
                    "effective_rank": round(float(erank), 4),
                    "dormant_fraction": round(float(dormant), 4),
                    "peak_mem_mb": round(float(peak_mem_mb), 2),
                    "task_sec": round(float(elapsed), 3),
                })

            # Avalia esquecimento (linha final da matriz R[T-1, i])
            for i, te_loader in enumerate(test_loaders):
                acc_final, _ = trainer.eval_and_hidden(te_loader)
                acc_matrix[num_tasks - 1, i] = acc_final

            bwt = compute_backward_transfer(acc_matrix)
            plast = compute_plasticity_summary([x["acc"] for x in task_logs])
            payload = {
                "algo": algo,
                "seed": seed,
                "stream": stream_name,
                "device": str(device),
                "is_smoke": False,
                "num_tasks": num_tasks,
                "bwt": round(bwt, 4),
                "plasticity": plast,
                "peak_mem_mb": round(float(np.mean([x["peak_mem_mb"] for x in task_logs])), 2),
                "mean_task_sec": round(float(np.mean([x["task_sec"] for x in task_logs])), 3),
                "tasks": task_logs,
            }
            out_file = out_dir / f"{algo}__seed{seed}.json"
            out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            print(f"[{algo} | seed {seed}] A_late={plast['late_mean']:.3f} | Delta={plast['delta_plasticity']:+.3f} | BWT={bwt:+.3f} | Mem={payload['peak_mem_mb']:.1f}MB")

    # Manifesto SHA-256 dos artefatos de resultado
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out_dir.glob("*.json"))}
    (out_dir / "RESULTS_MANIFEST.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark multi-seed de plasticidade e regras locais (Artigo 3A).")
    parser.add_argument("--numpy-smoke", action="store_true", help="Roda validacao offline sem exigir PyTorch.")
    parser.add_argument("--stream", choices=["synthetic", "permuted_fmnist", "cifar10_shift"], default="permuted_fmnist")
    parser.add_argument("--tasks", type=int, default=50)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs-per-task", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if args.numpy_smoke:
        run_numpy_smoke(args.tasks, args.seeds, args.out_dir)
    else:
        run_torch_benchmark(
            args.stream,
            args.tasks,
            args.seeds,
            args.epochs_per_task,
            args.batch_size,
            args.hidden_dim,
            args.lr,
            args.out_dir,
        )


if __name__ == "__main__":
    main()
