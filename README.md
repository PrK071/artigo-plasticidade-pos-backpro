# Além do Backpropagation Estático: Plasticidade, Memória Rápida (TTT) e Regras Locais sob Fluxos Não-Estacionários

Repositório oficial de código, protocolo pré-registrado e resultados experimentais do estudo comparativo sobre **perda de plasticidade**, **esquecimento catastrófico**, **geometria interna de representações (*Effective Rank* via SVD)** e **eficiência de memória de treinamento** sob fluxos contínuos não-estacionários (50 tarefas sequenciais × 5 *seeds* independentes).

> **Periódico-alvo:** Revista Conecta (`ISSN 2675-004X`) / Revista Datapoint (`eISSN 3086-433X`) — Fatec Baixada Santista (Rubens Lara).

---

## Principais Resultados Empíricos (*Permuted Fashion-MNIST*, 50 tarefas × 5 *seeds*)

| Algoritmo | $A_{\text{inicial}}$ (T1–10) | $A_{\text{final}}$ (T41–50 ± IC95) | $\Delta$ Plasticidade | BWT *(esquecimento)* | Effective Rank Final | % Dormentes | Pico Mem. Autograd |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Backprop Padrão (Adam)** | 74,5% | 73,0% ± 0,9% | -1,5 pp *(p=0,011)* | -0,493 | 25,4 ± 2,8 | 34,9% | 1,65 MB |
| **Continual Backprop (CBP)** | 73,7% | 73,4% ± 0,6% | -0,3 pp | -0,499 | 25,9 ± 3,0 | 37,6% | 1,65 MB |
| **Fast-Weights / TTT** | **76,5%** | 73,5% ± 0,5% | -3,0 pp | -0,518 | 28,7 ± 2,1 | 59,5% | 2,16 MB |
| **Mono-Forward (Local)** | 71,9% | **74,3% ± 0,7%** | **+2,5 pp** | **-0,405** | **37,1 ± 1,9** | **27,7%** | **0,65 MB (-60,6%)** |

### Achados Centrais
1. **Domínio de Pareto do *Mono-Forward* (Regra Local Pós-Backpropagation):** superou estatisticamente o Backpropagation padrão nas 10 tarefas finais (**+1,32 pp ± 0,71 pp**, $p_{\text{Holm}} = 0{,}0198$), reduziu o pico exato de memória de ativações no grafo *autograd* em **60,6%** (medido via `torch.autograd.graph.saved_tensors_hooks`), apresentou o **menor esquecimento catastrófico** ($\mathrm{BWT} = -0{,}405$), manteve o maior ***Effective Rank*** (`37,1` vs. `25,4`) e a menor fração de **neurônios dormentes** (`27,7%`).
2. **Saturação no *Fast-Weights / TTT*:** atinge a maior acurácia inicial (`76,5%`), mas o acúmulo Hebbiano sem reinicialização conduz `59,5%` dos neurônios à dormência e derruba o *rank* efetivo de ~65 para `28,7`.
3. **Transparência sobre H1/H2:** a perda de plasticidade do Backpropagation padrão foi real e significativa ($-1{,}52\text{ pp}$, $p = 0{,}0106$), porém moderada no horizonte de 50 tarefas × 2 épocas (abaixo do limiar pré-registrado de $-5\text{ pp}$), demonstrando que mecanismos de reinicialização como CBP demandam horizontes ainda mais severos para se destacarem.

---

## Figuras Experimentais (300 DPI)

### Curvas de Plasticidade ao Longo de 50 Tarefas (Média ± IC 95% Student-$t$)
![Curvas de Plasticidade](results/oficial_fmnist_50t_5s/fig1_curva_plasticidade.png)

### Dinâmica Geométrica Interna: *Effective Rank* (SVD) e Neurônios Dormentes
![Effective Rank e Neurônios Dormentes](results/oficial_fmnist_50t_5s/fig2_effective_rank_dormentes.png)

### Fronteira de Pareto: Memória de Ativações vs. Plasticidade Final
![Fronteira de Pareto](results/oficial_fmnist_50t_5s/fig3_memoria_vs_plasticidade.png)

---

## Estrutura do Repositório

```text
.
├── config/protocolo_preregistro.json      # Hipóteses H1-H3 e hiperparâmetros congelados
├── notebooks/Colab_Artigo3A_Runner.ipynb  # Execução 1-clique em GPU T4 (Colab/Kaggle)
├── results/oficial_fmnist_50t_5s/         # 20 JSONs por seed, estatisticas.json, tabelas e figuras 300 DPI
└── src/
    ├── algorithms.py                      # BP Adam, Continual BP, Fast-Weights/TTT e Mono-Forward
    ├── datasets_stream.py                 # Fluxos contínuos não-estacionários (50 tarefas)
    ├── metrics.py                         # Effective Rank (SVD), Dormant Units e BWT
    ├── run_benchmark.py                   # Executor multi-seed c/ retomada automática e SHA-256
    └── analyze.py                         # Student-t exato, Holm-Bonferroni e gráficos 300 DPI
```

## Como Reproduzir

```bash
pip install -r requirements.txt
python src/run_benchmark.py --stream permuted_fmnist --tasks 50 --seeds 5 --epochs-per-task 2 --hidden-dim 256 --out-dir results/oficial_fmnist_50t_5s
python src/analyze.py --results-dir results/oficial_fmnist_50t_5s
```

## Referências Principais
- **Dohare et al. (2024)** — *Loss of plasticity in deep continual learning* (*Nature*, v. 632).
- **Behrouz, Zhong & Mirrokni (2025)** — *Titans: Learning to Memorize at Test Time* (arXiv:2501.00663).
- **Gong et al. (2025)** — *Mono-Forward: Backprop-free local learning with layer-wise classification objectives*.
- **Hinton (2022)** — *The Forward-Forward Algorithm* (arXiv:2212.13345).
- **Roy & Vetterli (2007)** — *The Effective Rank: A Measure of Effective Dimensionality* (EUSIPCO).
