"""
Motor Estatistico Multi-Seed e Gerador de Graficos (300 DPI) do Artigo 3A:
- Intervalos de confianca Student-t exatos entre seeds (df = N_seeds - 1)
- Testes t-pareados exatos entre algoritmos (CBP, Fast-Weights, Mono-Forward vs. BP padrao)
  com correcao de Holm-Bonferroni
- Correlacao de Pearson entre queda de acuracia e Effective Rank (H1)
- Avaliacao automatica H1, H2 e H3 + tabela Markdown + 3 graficos 300 DPI
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


LABELS = {
    "bp_adam": "Backprop Padrão (Adam)",
    "cbp": "Continual Backprop (CBP)",
    "fast_weights_ttt": "Fast-Weights / TTT",
    "mono_forward": "Mono-Forward (Local)",
}
COLORS = {
    "bp_adam": "#C0392B",
    "cbp": "#1B365D",
    "fast_weights_ttt": "#2E8B57",
    "mono_forward": "#D35400",
}


def student_t_mean_ci(vals: np.ndarray) -> tuple[float, float]:
    n = len(vals)
    m = float(np.mean(vals))
    if n < 2:
        return m, 0.0
    se = float(np.std(vals, ddof=1) / np.sqrt(n))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return m, t_crit * se


def holm_bonferroni(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - idx))
        running_max = max(running_max, adj)
        adjusted[k] = round(running_max, 6)
    return adjusted


def main() -> None:
    parser = argparse.ArgumentParser(description="Analise estatistica e graficos do Artigo 3A.")
    parser.add_argument("--results-dir", type=Path, required=True)
    args = parser.parse_args()

    by_algo: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in sorted(args.results_dir.glob("*__seed*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        by_algo[data["algo"]].append(data)

    if not by_algo:
        raise SystemExit(f"Nenhum arquivo *__seed*.json encontrado em {args.results_dir}")

    for algo in by_algo:
        by_algo[algo].sort(key=lambda d: d["seed"])

    summary: dict[str, Any] = {}
    for algo, runs in by_algo.items():
        early = np.array([r["plasticity"]["early_mean"] for r in runs])
        late = np.array([r["plasticity"]["late_mean"] for r in runs])
        delta = np.array([r["plasticity"]["delta_plasticity"] for r in runs])
        bwt = np.array([r["bwt"] for r in runs])
        mem = np.array([r["peak_mem_mb"] for r in runs])
        erank_end = np.array([r["tasks"][-1]["effective_rank"] for r in runs])
        dorm_end = np.array([r["tasks"][-1]["dormant_fraction"] for r in runs])

        m_late, ci_late = student_t_mean_ci(late)
        m_delta, ci_delta = student_t_mean_ci(delta)
        m_bwt, ci_bwt = student_t_mean_ci(bwt)
        m_mem, ci_mem = student_t_mean_ci(mem)
        m_erank, ci_erank = student_t_mean_ci(erank_end)
        m_dorm, ci_dorm = student_t_mean_ci(dorm_end)

        summary[algo] = {
            "n_seeds": len(runs),
            "early_mean": round(float(np.mean(early)), 4),
            "late_mean": round(m_late, 4),
            "late_ci95": round(ci_late, 4),
            "delta_plasticity": round(m_delta, 4),
            "delta_ci95": round(ci_delta, 4),
            "bwt_mean": round(m_bwt, 4),
            "bwt_ci95": round(ci_bwt, 4),
            "final_erank": round(m_erank, 2),
            "final_erank_ci95": round(ci_erank, 2),
            "final_dormant": round(m_dorm, 4),
            "final_dormant_ci95": round(ci_dorm, 4),
            "peak_mem_mb": round(m_mem, 2),
            "peak_mem_ci95": round(ci_mem, 2),
        }

    # Testes pareados contra bp_adam
    hypotheses: dict[str, Any] = {}
    if "bp_adam" in by_algo:
        bp_runs = by_algo["bp_adam"]
        bp_late = np.array([r["plasticity"]["late_mean"] for r in bp_runs])
        bp_delta = np.array([r["plasticity"]["delta_plasticity"] for r in bp_runs])
        bp_acc_curve = np.mean([[t["acc"] for t in r["tasks"]] for r in bp_runs], axis=0)
        bp_erank_curve = np.mean([[t["effective_rank"] for t in r["tasks"]] for r in bp_runs], axis=0)
        r_corr, _ = stats.pearsonr(bp_acc_curve, bp_erank_curve)
        _, p_h1 = stats.ttest_1samp(bp_delta, 0.0)
        hypotheses["H1_bp_collapse"] = {
            "bp_delta_mean": round(float(np.mean(bp_delta)), 4),
            "p_ttest_vs_0": round(float(p_h1), 6),
            "pearson_acc_erank": round(float(r_corr), 4),
            "sustained": (float(np.mean(bp_delta)) <= -0.05) and (float(p_h1) < 0.05) and (float(r_corr) > 0.60),
        }

        raw_pvals = {}
        gains = {}
        for other in ("cbp", "fast_weights_ttt", "mono_forward"):
            if other not in by_algo:
                continue
            oth_late = np.array([r["plasticity"]["late_mean"] for r in by_algo[other]])
            diff = oth_late - bp_late
            _, pval = stats.ttest_rel(oth_late, bp_late)
            m_diff, ci_diff = student_t_mean_ci(diff)
            raw_pvals[other] = float(pval)
            gains[other] = {"gain_vs_bp": round(m_diff, 4), "ci95": round(ci_diff, 4), "p_raw": round(float(pval), 6)}

        adj = holm_bonferroni(raw_pvals)
        for other in gains:
            gains[other]["p_holm"] = adj[other]

        hypotheses["H2_plasticity_rescue"] = {
            "comparisons_vs_bp": gains,
            "sustained": all(
                other in gains and gains[other]["gain_vs_bp"] >= 0.05 and (gains[other]["gain_vs_bp"] - gains[other]["ci95"] > 0)
                for other in ("cbp", "fast_weights_ttt")
            ),
        }

        if "mono_forward" in summary:
            mem_red = 1.0 - (summary["mono_forward"]["peak_mem_mb"] / max(summary["bp_adam"]["peak_mem_mb"], 1e-6))
            hypotheses["H3_local_memory"] = {
                "memory_reduction_ratio": round(mem_red, 4),
                "mono_late_mean": summary["mono_forward"]["late_mean"],
                "bp_late_mean": summary["bp_adam"]["late_mean"],
                "sustained": (mem_red >= 0.20) and (summary["mono_forward"]["late_mean"] >= summary["bp_adam"]["late_mean"] - 0.02),
            }

    (args.results_dir / "estatisticas.json").write_text(
        json.dumps({"summary": summary, "hypotheses": hypotheses}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Tabela Markdown
    md = [
        "# Tabela Resumo — Experimento Artigo 3A",
        "",
        "| Algoritmo | A_inicial | A_final (±IC95) | Delta Plast. | BWT | Effective Rank Final | % Dormentes | Pico Mem (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for algo, s in summary.items():
        md.append(
            f"| **{LABELS.get(algo, algo)}** | {s['early_mean']:.3f} | "
            f"{s['late_mean']:.3f} ± {s['late_ci95']:.3f} | {s['delta_plasticity']:+.3f} | "
            f"{s['bwt_mean']:+.3f} | {s['final_erank']:.1f} ± {s['final_erank_ci95']:.1f} | "
            f"{s['final_dormant']*100:.1f}% | {s['peak_mem_mb']:.1f} |"
        )
    (args.results_dir / "tabela_resumo.md").write_text("\n".join(md), encoding="utf-8")

    # Fig 1: Curvas de Plasticidade A(t) com faixas IC 95%
    plt.figure(figsize=(7.6, 4.5), dpi=300)
    for algo, runs in by_algo.items():
        mat = np.array([[t["acc"] for t in r["tasks"]] for r in runs])
        T = mat.shape[1]
        xs = np.arange(1, T + 1)
        means = mat.mean(axis=0)
        if mat.shape[0] > 1:
            t_crit = float(stats.t.ppf(0.975, df=mat.shape[0] - 1))
            ci = t_crit * mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0])
        else:
            ci = np.zeros_like(means)
        plt.plot(xs, means * 100, label=LABELS.get(algo, algo), color=COLORS.get(algo, "#333"), linewidth=2.0)
        plt.fill_between(xs, (means - ci) * 100, (means + ci) * 100, color=COLORS.get(algo, "#333"), alpha=0.15)
    plt.xlabel("Índice da Tarefa Sequencial (t)")
    plt.ylabel("Acurácia na Nova Tarefa (%)")
    plt.title("Curvas de Plasticidade em Fluxo Não-Estacionário (Média ± IC 95% Student-t)")
    plt.grid(alpha=0.3)
    plt.legend(frameon=False, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(args.results_dir / "fig1_curva_plasticidade.png", dpi=300)
    plt.close()

    # Fig 2: Effective Rank e Neuronios Dormentes (2 paineis)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2), dpi=300)
    for algo, runs in by_algo.items():
        er = np.mean([[t["effective_rank"] for t in r["tasks"]] for r in runs], axis=0)
        dm = np.mean([[t["dormant_fraction"] * 100 for t in r["tasks"]] for r in runs], axis=0)
        xs = np.arange(1, len(er) + 1)
        ax1.plot(xs, er, label=LABELS.get(algo, algo), color=COLORS.get(algo, "#333"), linewidth=2.0)
        ax2.plot(xs, dm, label=LABELS.get(algo, algo), color=COLORS.get(algo, "#333"), linewidth=2.0)
    ax1.set_title("(a) Evolução do Effective Rank (SVD)")
    ax1.set_xlabel("Tarefa (t)")
    ax1.set_ylabel("Effective Rank erank(H)")
    ax1.grid(alpha=0.3)
    ax2.set_title("(b) Acúmulo de Neurônios Dormentes (%)")
    ax2.set_xlabel("Tarefa (t)")
    ax2.set_ylabel("Unidades Dormentes (%)")
    ax2.grid(alpha=0.3)
    ax2.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    plt.savefig(args.results_dir / "fig2_effective_rank_dormentes.png", dpi=300)
    plt.close()

    # Fig 3: Trade-off Memoria de Treino vs Plasticidade Final
    plt.figure(figsize=(7.4, 4.4), dpi=300)
    mems = [s["peak_mem_mb"] for s in summary.values()]
    accs = [s["late_mean"] * 100 for s in summary.values()]
    offsets = {
        "mono_forward": (10, 6, "left"),
        "cbp": (-10, 8, "right"),
        "bp_adam": (-10, -4, "right"),
        "fast_weights_ttt": (-8, 10, "right"),
    }
    for algo, s in summary.items():
        mx, my = s["peak_mem_mb"], s["late_mean"] * 100
        plt.scatter(mx, my, s=150, color=COLORS.get(algo, "#333"), label=LABELS.get(algo, algo), zorder=3)
        dx, dy, ha = offsets.get(algo, (8, 6, "left"))
        plt.annotate(LABELS.get(algo, algo), (mx, my), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.8, fontweight="bold")
    plt.xlim(min(mems) - 0.18, max(mems) + 0.22)
    plt.ylim(min(accs) - 0.22, max(accs) + 0.28)
    plt.xlabel("Pico Exato de Memória de Ativações no Autograd (MB)")
    plt.ylabel("Acurácia Média nas 10 Tarefas Finais (%)")
    plt.title("Fronteira de Pareto: Memória de Ativações vs. Plasticidade Final")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(args.results_dir / "fig3_memoria_vs_plasticidade.png", dpi=300)
    plt.close()

    print(f"[OK] Analise multi-seed e 3 graficos (300 DPI) gerados em {args.results_dir}")
    print(json.dumps(hypotheses, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
