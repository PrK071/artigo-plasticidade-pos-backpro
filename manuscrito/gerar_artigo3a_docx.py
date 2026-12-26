"""
Gera o manuscrito completo do Artigo 3A (Revista Conecta ISSN 2675-004X / Revista Datapoint
eISSN 3086-433X - Fatec Baixada Santista) em duas versoes prontas para submissao:
  1. Artigo3A_Revista_Conecta_Submissao_DuploCego.docx (anonimizado + metadados limpos)
  2. Artigo3A_Revista_Conecta_Final_ComAutores.docx    (com bloco de autoria e URL real do repo)

Todos os numeros, p-valores (Student-t exato + Holm-Bonferroni) e figuras 300 DPI correspondem
fielmente ao experimento real em PyTorch (Permuted Fashion-MNIST, 4 algoritmos x 50 tarefas x 5 seeds).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DOCS = Path(r"D:\Pesquisa_IA_FatecRL\docs")
sys.path.insert(0, str(ROOT_DOCS))

from abnt_builder import (  # noqa: E402
    add_abstract_block,
    add_equation,
    add_figure,
    add_para,
    add_references,
    add_section,
    add_table,
    add_title_block,
    create_abnt_document,
)


REPO_ROOT = Path(r"D:\Pesquisa_IA_FatecRL\artigo-plasticidade-pos-backprop")
RES_DIR = REPO_ROOT / "results" / "oficial_fmnist_50t_5s"
OUT_DIR = REPO_ROOT / "manuscrito"


def generate_artigo3a(blind: bool) -> Path:
    title_pt = (
        "ALÉM DO BACKPROPAGATION ESTÁTICO: ESTUDO EMPÍRICO COMPARATIVO SOBRE PERDA DE "
        "PLASTICIDADE, MEMÓRIA RÁPIDA EM TEMPO DE TESTE E REGRAS LOCAIS DE APRENDIZADO "
        "SOB FLUXOS NÃO-ESTACIONÁRIOS"
    )
    title_en = (
        "Beyond Static Backpropagation: A Comparative Empirical Study on Loss of Plasticity, "
        "Test-Time Fast Memory, and Local Learning Rules under Non-Stationary Streams"
    )

    repo_ref = (
        "repositório público anonimizado para avaliação duplo-cega"
        if blind
        else "repositório público disponível em https://github.com/PrK071/artigo-plasticidade-pos-backprop"
    )

    doc = create_abnt_document(blind=blind, doc_title="Artigo 3A - Plasticidade, TTT e Regras Locais Pos-Backprop")
    add_title_block(
        doc,
        title_pt=title_pt,
        title_en=title_en,
        blind=blind,
        authors_block=(
            "[Nome Completo do Autor]¹; [Nome Completo do Orientador]²\n"
            "¹ Graduando em Ciência de Dados — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]\n"
            "² Docente Orientador — Faculdade de Tecnologia da Baixada Santista – Rubens Lara (Fatec-RL), Santos/SP. ORCID: [0000-0000-0000-0000]"
        ),
    )

    # ===================== RESUMO E ABSTRACT =====================
    add_abstract_block(
        doc,
        label="RESUMO",
        text=(
            "A maioria dos sistemas modernos de aprendizado profundo opera sob o paradigma estacionário de "
            "treinamento único seguido de congelamento dos pesos. Quando expostas a fluxos contínuos de dados "
            "não-estacionários, entretanto, redes treinadas com Backpropagation (BP) padrão sofrem não apenas "
            "esquecimento catastrófico, mas também perda progressiva de plasticidade, acúmulo de neurônios "
            "dormentes e degradação geométrica das representações internas. Este estudo realiza uma avaliação "
            "empírica comparativa em PyTorch de quatro paradigmas de otimização neural sob um protocolo controlado "
            "de 50 tarefas sequenciais não-estacionárias (Permuted Fashion-MNIST, 5 seeds independentes, 1.000 "
            "avaliações de tarefa): Backpropagation padrão (Adam), Continual Backpropagation (CBP), Memória Rápida "
            "Adaptativa (Fast-Weights/TTT) e a regra estritamente local pós-backpropagation Mono-Forward. "
            "Instrumentaram-se simultaneamente acurácia de plasticidade, Backward Transfer (BWT), fração de "
            "neurônios dormentes, Effective Rank via decomposição em valores singulares (SVD) e pico exato de "
            "memória de ativações retidas no grafo autograd. Os resultados revelam domínio absoluto de Pareto do "
            "algoritmo Mono-Forward: superou estatisticamente o BP padrão nas 10 tarefas finais (74,33% vs. 73,01%; "
            "ganho de +1,32 pp, p_Holm = 0,0198), exibiu plasticidade crescente (+2,46 pp), menor esquecimento "
            "(BWT = -0,405), maior Effective Rank final (37,15 vs. 25,41), menor dormência neuronal (27,7% vs. 34,9%) "
            "e redução exata de 60,6% no pico de memória de ativações (0,65 MB vs. 1,65 MB). Por outro lado, o "
            "módulo Fast-Weights/TTT apresentou a maior acurácia inicial (76,51%), mas sofreu saturação Hebbiana "
            "severa (59,5% de neurônios dormentes), oferecendo evidência empírica direta para o projeto de sistemas "
            "adaptativos em borda (Edge Learning)."
        ),
        kw_label="PALAVRAS-CHAVE",
        keywords="Aprendizado Contínuo; Perda de Plasticidade; Mono-Forward; Effective Rank; Edge Learning.",
    )

    add_abstract_block(
        doc,
        label="ABSTRACT",
        text=(
            "Most modern deep learning systems operate under a stationary train-once-and-freeze paradigm. When "
            "exposed to continuous non-stationary data streams, however, networks trained with standard "
            "Backpropagation (BP) suffer not only catastrophic forgetting, but also progressive loss of "
            "plasticity, accumulation of dormant neurons, and geometric collapse of internal representations. "
            "This study conducts a controlled empirical comparison in PyTorch of four neural optimization paradigms "
            "across 50 sequential non-stationary tasks (Permuted Fashion-MNIST, 5 independent seeds, 1,000 task "
            "evaluations): standard Backpropagation (Adam), Continual Backpropagation (CBP), adaptive fast memory "
            "(Fast-Weights/TTT), and the strictly layer-local Mono-Forward rule. We jointly instrumented "
            "plasticity accuracy, Backward Transfer (BWT), dormant neuron fraction, representation Effective Rank "
            "via Singular Value Decomposition (SVD), and exact peak activation memory retained in the autograd "
            "graph. Results demonstrate strict Pareto dominance of Mono-Forward: it significantly outperformed "
            "standard BP on the final 10 tasks (74.33% vs. 73.01%; +1.32 pp gain, Holm-adjusted p = 0.0198), "
            "achieved positive plasticity growth (+2.46 pp), lowest forgetting (BWT = -0.405), highest final "
            "Effective Rank (37.15 vs. 25.41), lowest dormancy (27.7% vs. 34.9%), and an exact 60.6% reduction in "
            "peak activation memory (0.65 MB vs. 1.65 MB). Conversely, Fast-Weights/TTT achieved the highest "
            "initial accuracy (76.51%) but experienced severe Hebbian saturation (59.5% dormant units), providing "
            "actionable empirical guidance for adaptive Edge Learning architectures."
        ),
        kw_label="KEYWORDS",
        keywords="Continual Learning; Loss of Plasticity; Mono-Forward; Effective Rank; Edge Learning.",
    )

    # ===================== 1 INTRODUÇÃO =====================
    add_section(doc, "1 INTRODUÇÃO", level=1)
    add_para(
        doc,
        "O avanço extraordinário das redes neurais profundas na última década consolidou uma arquitetura "
        "operacional centrada em dois pressupostos implícitos: a disponibilidade de grandes volumes estacionários "
        "de dados durante o treinamento offline e o algoritmo de retropropagação global de erros (Backpropagation — "
        "BP) como mecanismo universal de atribuição de crédito. Uma vez treinados, os modelos permanecem "
        "congelados em produção. Entretanto, cenários reais de Ciência de Dados — como detecção de fraudes "
        "financeiras, monitoramento industrial e portuário em tempo real, manutenção preditiva e análise de tráfego "
        "de rede — são intrinsecamente não-estacionários: distribuições de entrada, correlações e conceitos "
        "deslocam-se continuamente ao longo do tempo (concept drift).",
    )
    add_para(
        doc,
        "Historicamente, a literatura de Aprendizado Contínuo concentrou-se no problema do esquecimento "
        "catastrófico, no qual a adaptação a novas tarefas sobrescreve o conhecimento adquirido em tarefas "
        "anteriores (KIRKPATRICK et al., 2017). Contudo, Dohare et al. (2024), em estudo seminal publicado na "
        "revista Nature, demonstraram um gargalo igualmente grave e até recentemente negligenciado: a perda "
        "progressiva de plasticidade. Mesmo quando o esquecimento de tarefas passadas não é penalizado, redes "
        "treinadas continuamente com BP padrão (SGD ou Adam) perdem gradualmente a própria capacidade de aprender "
        "padrões novos, acumulando unidades ocultas inativas (neurônios dormentes) e sofrendo colapso na "
        "dimensionalidade efetiva de suas representações internas.",
    )
    add_para(
        doc,
        "Em paralelo a essa crise de plasticidade, o próprio Backpropagation global impõe um gargalo físico severo "
        "para o treinamento contínuo em dispositivos de borda (Edge Learning): para calcular gradientes por regra "
        "da cadeia, o grafo computacional precisa manter simultaneamente em memória todas as ativações "
        "intermediárias de todas as camadas até a conclusão do passo reverso (backward locking). Entre 2022 e 2025, "
        "três famílias promissoras de soluções emergiram na fronteira da pesquisa em Inteligência Artificial: "
        "(1) reinicialização seletiva de unidades inativas via Continual Backpropagation (DOHARE et al., 2024); "
        "(2) acoplamento de módulos de memória rápida atualizados em tempo de teste (Fast-Weights / Test-Time "
        "Training, inspirados na arquitetura Titans; BEHROUZ; ZHONG; MIRROKNI, 2025); e (3) algoritmos de "
        "aprendizado estritamente local por camada sem retropropagação global, evoluindo do Forward-Forward "
        "(HINTON, 2022) para o Mono-Forward (GONG et al., 2025).",
    )
    add_para(
        doc,
        "Apesar do avanço independente dessas três frentes, ainda são escassos estudos comparativos rigorosos que "
        "avaliem os quatro paradigmas sob o mesmo orçamento arquitetural e protocolo estatístico multi-seed, "
        "medindo simultaneamente acurácia plástica de longo horizonte, esquecimento catastrófico, geometria "
        "espectral das representações (Effective Rank via SVD), fração de neurônios dormentes e consumo exato de "
        "memória de ativações no grafo autograd. O objetivo geral deste artigo é preencher essa lacuna mediante um "
        "benchmark experimental controlado em PyTorch ao longo de 50 tarefas sequenciais não-estacionárias "
        "(Permuted Fashion-MNIST, 5 seeds independentes). Os achados aqui reportados expõem uma vantagem "
        "inesperada e estatisticamente significativa da regra local Mono-Forward sobre o Backpropagation padrão — "
        "tanto em economia de memória (-60,6%) quanto em plasticidade, dimensionalidade representacional e menor "
        "esquecimento —, ao mesmo tempo em que diagnosticam uma patologia de saturação Hebbiana em módulos de "
        "pesos rápidos sem reinicialização.",
    )

    # ===================== 2 FUNDAMENTAÇÃO TEÓRICA =====================
    add_section(doc, "2 FUNDAMENTAÇÃO TEÓRICA", level=1)

    add_section(doc, "2.1 Esquecimento Catastrófico, Perda de Plasticidade e Geometria Interna", level=2)
    add_para(
        doc,
        "Em ambientes de aprendizado contínuo, uma rede neural enfrenta o clássico dilema estabilidade-plasticidade "
        "(GROSSBERG, 1987). A estabilidade refere-se à capacidade de reter conhecimento consolidado sem sofrer "
        "esquecimento catastrófico — fenômeno quantificado pelo Backward Transfer (BWT), que mede o quanto o "
        "desempenho nas tarefas antigas degrada após a adaptação sequencial a tarefas subsequentes (LOPEZ-PAZ; "
        "RANZATO, 2017; KIRKPATRICK et al., 2017). A plasticidade, por sua vez, diz respeito à agilidade da rede "
        "em absorver novas distribuições sem degradar sua taxa de convergência ao longo do tempo.",
    )
    add_para(
        doc,
        "Dohare et al. (2024) comprovaram que otimizadores baseados em gradiente projetados para cenários "
        "estacionários (como Adam e SGD com momento) deterioram progressivamente a estrutura interna da rede "
        "quando submetidos a fluxos contínuos. Dois diagnósticos geométricos capturam essa patologia de maneira "
        "precisa: a fração de neurônios dormentes — unidades cujas ativações tornam-se nulas ou irrelevantes "
        "frente à média da camada (particularmente severo em funções de ativação ReLU) — e a queda do Effective "
        "Rank das representações ocultas (ROY; VETTERLI, 2007). Quanto menor o Effective Rank, menor o número "
        "efetivo de direções ortogonais exploradas pela camada no espaço latente, reduzindo a flexibilidade "
        "combinatória disponível para representar tarefas inéditas.",
    )

    add_section(doc, "2.2 Continual Backpropagation e Memória Rápida em Tempo de Teste (TTT)", level=2)
    add_para(
        doc,
        "Para conter a perda de plasticidade preservando a otimização por gradiente global, Dohare et al. (2024) "
        "introduziram o Continual Backpropagation (CBP). O método acompanha continuamente uma estimativa por média "
        "móvel exponencial da utilidade de cada neurônio oculto (combinando magnitude de ativação e norma dos "
        "pesos de entrada e saída) e, após um limiar mínimo de maturidade, reinicializa aleatoriamente uma pequena "
        "fração das unidades de menor utilidade, zerando seus pesos de saída para evitar perturbações abruptas na "
        "função aprendida. Essa injeção estocástica contínua atua como uma 'neurogênese sintética' capaz de "
        "restaurar a diversidade representacional.",
    )
    add_para(
        doc,
        "Em direção complementar, arquiteturas inspiradas em pesos rápidos (Fast Weights) e treinamento em tempo "
        "de teste — culminando na família Titans e no paradigma Nested Learning (BEHROUZ; ZHONG; MIRROKNI, 2025) "
        "— propõem desacoplar parâmetros lentos (treinados via gradiente convencional) de módulos de memória "
        "neural rápida atualizados online durante o próprio fluxo de inferência ou aprendizado, modulados por uma "
        "métrica de 'surpresa' (magnitude do erro ou do gradiente). Embora essa estrutura ofereça adaptação "
        "imediata superior em entradas inéditas, permanece em aberto como atualizações Hebbianas contínuas "
        "interagem com a dormência neuronal e o colapso de posto em horizontes de dezenas de tarefas sem mecanismos "
        "explícitos de consolidação ou reinicialização.",
    )

    add_section(doc, "2.3 Alternativas Locais ao Backpropagation: do Forward-Forward ao Mono-Forward", level=2)
    add_para(
        doc,
        "O Backpropagation global sofre de limitações biológicas e de engenharia bem conhecidas: exige simetria "
        "no transporte de pesos (weight transport problem), bloqueia a atualização das camadas inferiores até a "
        "conclusão do trajeto completo ida-e-volta e força o armazenamento simultâneo do grafo de ativações de "
        "toda a rede em memória. Buscando superar essas barreiras, Hinton (2022) propôs o algoritmo Forward-Forward "
        "(FF), substituindo a retropropagação global por dois passos diretos contrastivos (dados positivos e "
        "negativos) otimizados por funções locais de qualidade em cada camada. Trabalhos subsequentes, como o "
        "Symmetric Forward-Forward (TERRES-ESCUDERO et al., 2024), investigaram o comportamento de regras locais "
        "em aprendizado contínuo, destacando que atualizações localizadas tendem a induzir representações mais "
        "esparsas e menor interferência entre tarefas.",
    )
    add_para(
        doc,
        "Mais recentemente, Gong et al. (2025) apresentaram o algoritmo Mono-Forward (MF), eliminando a "
        "complexidade das amostras contrastivas negativas do FF original. No Mono-Forward, cada camada oculta k "
        "possui uma projeção de classificação local leve e é atualizada imediatamente por entropia cruzada local; "
        "em seguida, suas ativações são desconectadas do grafo computacional (detach) antes de alimentar a camada "
        "k + 1. Consequentemente, o grafo de ativações da camada k é descartado antes mesmo do processamento da "
        "camada seguinte, reduzindo substancialmente o pico simultâneo de memória de treinamento e isolando "
        "funcionalmente os gradientes de cada nível hierárquico.",
    )

    # ===================== 3 PROCEDIMENTOS METODOLÓGICOS =====================
    add_section(doc, "3 PROCEDIMENTOS METODOLÓGICOS", level=1)

    add_section(doc, "3.1 Arquitetura Controlada, Fluxo Não-Estacionário e Implementação", level=2)
    add_para(
        doc,
        "Para isolar o efeito do algoritmo de otimização sem vieses de capacidade paramétrica, adotou-se uma "
        "arquitetura controlada de Perceptron Multicamadas (MLP) com três camadas ocultas de 256 neurônios ReLU "
        "(784 -> 256 -> 256 -> 256 -> 10) implementada em PyTorch e executada em ambiente virtual isolado sobre "
        "CPU convencional (Intel Core i5-7400 AVX2, 16 GB RAM). Como fluxo contínuo não-estacionário de longo "
        "horizonte, utilizou-se o benchmark canônico Permuted Fashion-MNIST (XIAO; RASUL; VOLLGRAF, 2017; "
        "DOHARE et al., 2024): a cada tarefa t = 1, ..., 50, aplica-se uma permutação determinística distinta aos "
        "784 pixels de entrada (4.000 amostras de treino e 1.000 de teste por tarefa, lote de 128 exemplos, 2 "
        "épocas por tarefa, taxa de aprendizado 10^-3 com otimizador Adam). Todo o ciclo de 50 tarefas foi "
        "replicado sobre cinco seeds independentes (s = 0, 1, 2, 3, 4), totalizando 1.000 avaliações de tarefa "
        "reais com manifestos de integridade SHA-256 arquivados em " + repo_ref + ".",
    )
    add_para(
        doc,
        "Quatro paradigmas foram instrumentados sob idêntica sequência de tarefas por seed: (1) Backprop Padrão "
        "(bp_adam), servindo como baseline global; (2) Continual Backprop (cbp), implementando o rastreamento EMA "
        "de utilidade (Equação 1, decaimento 0,99, maturidade mínima de 30 passos, taxa de substituição 2x10^-3, "
        "reinicialização Kaiming na entrada e zeramento da coluna de saída); (3) Fast-Weights/TTT "
        "(fast_weights_ttt), acoplando à terceira camada oculta uma matriz de memória rápida M (256 x 256) "
        "atualizada online por produto externo normalizado ponderado pela perda do lote (surpresa), com decaimento "
        "0,90 e estabilização espectral O(d^2) via duas iterações de potência; e (4) Mono-Forward (mono_forward), "
        "com três camadas ocultas otimizadas sequencialmente via projeções locais independentes e desconexão "
        "explícita do grafo (h.detach()) entre camadas.",
    )
    add_equation(doc, "u_i(t) = (1 - beta) * |a_i| * (||W_out[:, i]||_1 / ||W_in[i, :]||_1) + beta * u_i(t - 1)", "1")

    add_section(doc, "3.2 Métricas Formais, Instrumentação de Memória e Estatística", level=2)
    add_para(
        doc,
        "Ao término de cada tarefa t, cinco métricas formais foram coletadas sobre o conjunto de teste da tarefa "
        "corrente e da matriz histórica de avaliações R (50 x 50). A plasticidade de longo horizonte foi medida "
        "pela acurácia média nas 10 tarefas iniciais (A_inicial = A_{1..10}), nas 10 tarefas finais (A_final = "
        "A_{41..50}) e pelo contraste Delta_plast = A_final - A_inicial. O esquecimento catastrófico foi medido "
        "pelo Backward Transfer (Equação 2). Sobre a matriz de ativações H (1.000 x 256) da última camada oculta, "
        "computaram-se a fração de neurônios dormentes (proporção de unidades cuja ativação média absoluta satisfaz "
        "a_u <= tau * media_camada, com tau = 0,01) e o Effective Rank via decomposição SVD (Equação 3, sendo p_k "
        "os valores singulares normalizados da matriz H centrada na média; ROY; VETTERLI, 2007).",
    )
    add_equation(doc, "BWT = (1 / (T - 1)) * Sum_{i=1}^{T-1} (R_{T,i} - R_{i,i})", "2")
    add_equation(doc, "erank(H) = exp( - Sum_{k=1}^{q} p_k * ln(p_k) ),    p_k = sigma_k / Sum_j sigma_j", "3")
    add_para(
        doc,
        "Um diferencial metodológico deste estudo reside na medição exata do pico simultâneo de memória de "
        "ativações em treinamento: em vez de depender exclusivamente de estimativas indiretas do alocador do "
        "sistema operacional, instrumentou-se o hook oficial do PyTorch (torch.autograd.graph.saved_tensors_hooks), "
        "que contabiliza byte a byte todos os tensores retidos simultaneamente vivos no grafo autograd durante o "
        "passo de treinamento (pack_hook soma os bytes alocados; unpack_hook subtrai no momento da liberação). "
        "Pré-registraram-se três hipóteses: (H1) colapso severo de BP padrão (Delta_plast <= -5 pp com p < 0,05 e "
        "correlação r > 0,60 com queda de erank); (H2) resgate >= +5 pp por CBP e Fast-Weights em A_final; e (H3) "
        "redução >= 20% na memória de ativações pelo Mono-Forward mantendo plasticidade competitiva. Todas as "
        "incertezas empregaram intervalos Student-t exatos entre seeds (df = 4) e testes t-pareados com correção "
        "de Holm-Bonferroni (HOLM, 1979) para comparações múltiplas contra o baseline BP.",
    )

    # ===================== 4 RESULTADOS E DISCUSSÃO =====================
    add_section(doc, "4 RESULTADOS E DISCUSSÃO", level=1)

    add_section(doc, "4.1 Comparativo Global: Plasticidade, Esquecimento e Significância Estatística", level=2)
    add_para(
        doc,
        "A Tabela 1 sintetiza o desempenho consolidado dos quatro paradigmas ao longo das cinco seeds independentes "
        "(1.000 avaliações de tarefa reais). Os resultados contrariam a expectativa intuitiva de que a ausência de "
        "retropropagação global penalizaria permanentemente o desempenho de uma rede multicamadas em aprendizado "
        "contínuo.",
    )
    add_table(
        doc,
        "Tabela 1 — Desempenho consolidado em Permuted Fashion-MNIST (50 tarefas x 5 seeds, média ± IC 95% Student-t)",
        ["Algoritmo", "A_inicial (T1–10)", "A_final (T41–50)", "Delta Plast.", "BWT", "Effective Rank Final", "% Dormentes", "Pico Mem. Autograd"],
        [
            ["Backprop Padrão (Adam)", "74,5%", "73,0% ± 0,9%", "-1,5 pp*", "-0,493 ± 0,038", "25,4 ± 2,8", "34,9% ± 4,5%", "1,65 MB"],
            ["Continual Backprop (CBP)", "73,7%", "73,4% ± 0,6%", "-0,3 pp", "-0,499 ± 0,024", "25,9 ± 3,0", "37,6% ± 3,7%", "1,65 MB"],
            ["Fast-Weights / TTT", "76,5%", "73,5% ± 0,5%", "-3,0 pp", "-0,518 ± 0,029", "28,7 ± 2,1", "59,5% ± 3,5%", "2,16 MB"],
            ["Mono-Forward (Local)", "71,9%", "74,3% ± 0,7%", "+2,5 pp", "-0,405 ± 0,033", "37,1 ± 1,9", "27,7% ± 3,9%", "0,65 MB (-60,6%)"],
        ],
        source="Fonte: Elaborado pelo autor a partir dos logs oficiais em PyTorch (2026). *Queda de BP estatisticamente significativa vs. zero (p = 0,0106).",
        col_widths=[3.1, 1.7, 2.2, 1.6, 2.0, 1.8, 1.8, 1.8],
    )
    add_para(
        doc,
        "Conforme ilustra a Figura 1, os quatro métodos exibem trajetórias qualitativamente distintas ao longo das "
        "50 tarefas. O módulo Fast-Weights/TTT inicia com vantagem marcante (79,6% na tarefa 1 e média de 76,51% "
        "nas 10 primeiras tarefas), beneficiado pela normalização de camada e pela adaptação imediata da matriz "
        "rápida M, mas sofre a queda mais acentuada de plasticidade (-3,02 pp ± 0,36 pp), convergindo para 73,49% "
        "nas tarefas finais. O Backpropagation padrão (Adam) apresenta degradação real e estatisticamente "
        "significativa (Delta_plast = -1,52 pp ± 0,93 pp; teste t contra zero p = 0,0106), encerrando como o pior "
        "método em acurácia final (73,01% ± 0,92%). O Continual Backpropagation praticamente zera a inclinação "
        "negativa (-0,32 pp), porém a diferença absoluta frente ao BP nas tarefas finais (+0,36 pp ± 1,05 pp; "
        "p_Holm = 0,499) não atingiu significância estatística neste horizonte de 50 tarefas.",
    )
    add_figure(
        doc,
        "Figura 1 — Curvas de plasticidade A(t) ao longo de 50 tarefas sequenciais (média ± IC 95% Student-t, 5 seeds)",
        RES_DIR / "fig1_curva_plasticidade.png",
        source="Fonte: Elaborado pelo autor a partir do benchmark oficial Permuted Fashion-MNIST (2026).",
        width_cm=14.0,
    )
    add_para(
        doc,
        "O resultado de maior destaque é protagonizado pelo Mono-Forward (laranja na Figura 1). Embora comece "
        "abaixo dos métodos globais nas primeiras tarefas (71,87% em T1–10, refletindo a ausência de coadaptação "
        "inicial entre camadas), sua acurácia evolui positivamente em todas as cinco seeds (+2,46 pp ± 1,02 pp), "
        "alcançando o melhor desempenho final absoluto (74,33% ± 0,74%). No teste t-pareado entre seeds contra o "
        "Backpropagation padrão, o ganho do Mono-Forward (+1,32 pp ± 0,71 pp) é estatisticamente significativo "
        "mesmo após a correção conservadora de Holm-Bonferroni (p_raw = 0,0066; p_Holm = 0,0198). Adicionalmente, "
        "o Mono-Forward obteve o menor esquecimento catastrófico de toda a bancada (BWT = -0,405 vs. -0,493 do BP, "
        "-0,499 do CBP e -0,518 do Fast-Weights), corroborando a hipótese teórica de que o desacoplamento local "
        "de gradientes reduz a interferência destrutiva entre tarefas sequenciais (TERRES-ESCUDERO et al., 2024).",
    )

    add_section(doc, "4.2 Diagnóstico Mecanístico: Effective Rank e Saturação Neuronal", level=2)
    add_para(
        doc,
        "A inspeção da geometria interna das representações ocultas (Figura 2) fornece explicação mecanística "
        "cristalina para a inversão de liderança observada na Figura 1. No painel (a), observa-se que o "
        "Mono-Forward é o único algoritmo cujo Effective Rank cresce monotonicamente ao longo das 50 tarefas, "
        "atingindo 37,15 ± 1,89 ao final — uma riqueza representacional 46,2% superior à do Backprop padrão "
        "(25,41 ± 2,80) e 43,6% superior à do CBP (25,87 ± 3,03). Em contraste marcante, o painel (b) revela que "
        "tanto BP padrão quanto CBP acumulam progressivamente unidades inativas a partir da tarefa 20, encerrando "
        "com 34,9% e 37,6% de neurônios dormentes, respectivamente, enquanto o Mono-Forward permanece praticamente "
        "estável em toda a trajetória (27,7% ± 3,9%).",
    )
    add_figure(
        doc,
        "Figura 2 — Evolução do Effective Rank (SVD) e acúmulo de neurônios dormentes ao longo das 50 tarefas",
        RES_DIR / "fig2_effective_rank_dormentes.png",
        source="Fonte: Elaborado pelo autor a partir das matrizes de ativação H da 3ª camada oculta (2026).",
        width_cm=14.4,
    )
    add_para(
        doc,
        "A Figura 2 expõe ainda uma descoberta original sobre o comportamento de memórias rápidas Hebbianas em "
        "fluxos prolongados: no Fast-Weights/TTT, o Effective Rank despenca de aproximadamente 65 na tarefa 1 para "
        "28,74 na tarefa 50, acompanhado por uma escalada contínua de neurônios dormentes que atinge 59,5% ± 3,5% "
        "da camada oculta. Como a matriz rápida M acumula produtos externos sem um mecanismo explícito de "
        "reinicialização seletiva ou consolidação ortogonal, suas direções dominantes saturam progressivamente as "
        "unidades ReLU subsequentes, explicando simultaneamente a queda de -3,02 pp na plasticidade e o pior "
        "esquecimento catastrófico do conjunto (BWT = -0,518). Esse diagnóstico sugere uma linha de pesquisa "
        "promissora: combinar módulos de memória rápida tipo Titans com controle periódico de dormência (ao estilo "
        "CBP) ou normalização competitiva.",
    )

    add_section(doc, "4.3 Fronteira de Pareto para Edge Learning e Avaliação das Hipóteses", level=2)
    add_para(
        doc,
        "A Tabela 2 e a Figura 3 reúnem a avaliação formal das três hipóteses pré-registradas e o trade-off "
        "operacional entre pico exato de memória de ativações retidas no autograd e plasticidade final.",
    )
    add_table(
        doc,
        "Tabela 2 — Veredito formal das hipóteses pré-registradas (testes t-pareados com df = 4 e Holm-Bonferroni)",
        ["Hipótese", "Critério Pré-Registrado", "Resultado Medido", "Veredito"],
        [
            ["H1 (Colapso BP)", "Delta <= -5 pp (p < 0,05) e r(A, erank) > 0,60", "Delta = -1,52 pp (p = 0,0106); r = -0,155", "Parcial / Não confirmada no limiar de -5 pp"],
            ["H2 (Resgate CBP/TTT)", "Ganho >= +5 pp vs. BP em A_final (IC 95% > 0)", "CBP +0,36 pp (p_Holm=0,499); TTT +0,48 pp (p_Holm=0,499)", "Não confirmada (superados pelo Mono-Forward)"],
            ["H3 (Eficiência Local)", "Redução >= 20% em memória + plasticidade competitiva", "Redução de 60,6% (0,65 vs. 1,65 MB) + ganho +1,32 pp (p_Holm=0,0198)", "Confirmada com folga (domínio de Pareto)"],
        ],
        source="Fonte: Elaborado pelo autor a partir de estatisticas.json (2026).",
        col_widths=[2.6, 4.6, 5.2, 3.6],
    )
    add_figure(
        doc,
        "Figura 3 — Fronteira de Pareto: pico exato de memória de ativações no autograd vs. plasticidade final",
        RES_DIR / "fig3_memoria_vs_plasticidade.png",
        source="Fonte: Elaborado pelo autor a partir da instrumentação saved_tensors_hooks em PyTorch (2026).",
        width_cm=13.5,
    )
    add_para(
        doc,
        "A visualização na Figura 3 é inequívoca: o Mono-Forward posiciona-se isolado no canto superior esquerdo, "
        "dominando todos os demais paradigmas segundo o critério de Pareto. Por descartar o grafo de ativações "
        "logo após o passo local de cada camada, seu pico simultâneo de memória cai de 1,65 MB (BP e CBP) e "
        "2,16 MB (Fast-Weights/TTT) para apenas 0,65 MB — uma economia exata de 60,6% em uma rede de três camadas "
        "ocultas (ganho que escala linearmente com a profundidade L da arquitetura, aproximando-se de 1 - 1/L em "
        "redes profundas). Quanto às hipóteses H1 e H2, a não confirmação do corte severo de -5 pp em 50 tarefas "
        "(2 épocas por tarefa, 100 épocas acumuladas) representa um resultado negativo informativo: confirma a "
        "existência estatística da degradação do BP (p = 0,0106), mas evidencia que o colapso catastrófico "
        "documentado por Dohare et al. (2024) manifesta-se em sua plenitude apenas em horizontes substancialmente "
        "mais longos (centenas de tarefas ou dezenas de épocas por tarefa), nos quais o CBP tende a se distanciar "
        "mais fortemente do baseline.",
    )
    add_para(
        doc,
        "Entre as limitações deste trabalho, destaca-se que os resultados foram obtidos em arquiteturas MLP "
        "densas sobre mudanças de domínio por permutação de entrada (Permuted Fashion-MNIST); o comportamento "
        "comparativo do Mono-Forward em redes convolucionais profundas, Transformers ou fluxos tabulares reais "
        "de concept drift (como séries temporais portuárias ou detecção contínua de anomalias) requer investigação "
        "específica, uma vez que objetivos puramente locais podem perder eficiência quando características de "
        "baixo nível dependem criticamente de sinais semânticos profundos. Ademais, a taxa de substituição do CBP "
        "e o fator de decaimento do Fast-Weights foram fixados no pré-registro sem busca extensiva de "
        "hiperparâmetros em grade.",
    )

    # ===================== 5 CONCLUSÃO =====================
    add_section(doc, "5 CONCLUSÃO", level=1)
    add_para(
        doc,
        "Este trabalho investigou empiricamente quatro paradigmas de otimização neural sob um protocolo controlado "
        "de aprendizado contínuo não-estacionário (50 tarefas sequenciais x 5 seeds em PyTorch), integrando "
        "métricas externas de desempenho (plasticidade e BWT), diagnósticos geométricos internos (Effective Rank "
        "e neurônios dormentes) e instrumentação exata de memória do grafo autograd. Os resultados trazem duas "
        "contribuições concretas para a fronteira pós-Backpropagation e para sistemas adaptativos em borda.",
    )
    add_para(
        doc,
        "Em primeiro lugar, demonstrou-se que a regra estritamente local Mono-Forward não apenas reduz em 60,6% "
        "o pico de memória de ativações no treinamento (confirmando H3), como também supera estatisticamente o "
        "Backpropagation padrão na acurácia das tarefas finais (p_Holm = 0,0198), exibindo plasticidade crescente "
        "(+2,46 pp), menor esquecimento catastrófico (-0,405), +46% de Effective Rank e menor dormência neuronal "
        "(27,7%). Em segundo lugar, o experimento revelou um modo de falha relevante em módulos de memória rápida "
        "Hebbiana (Fast-Weights/TTT), cujo elevado ganho inicial degenera sob acúmulo contínuo de neurônios "
        "dormentes (59,5%) e queda abrupta de posto efetivo. Como trabalhos futuros, propõe-se estender a "
        "avaliação para horizontes de 200 tarefas, benchmarks de mudança de conceito em CIFAR-10 e fluxos "
        "tabulares reais de Ciência de Dados, além de explorar arquiteturas híbridas que combinem treinamento "
        "local Mono-Forward com reinicialização seletiva de unidades dormentes.",
    )

    # ===================== REFERÊNCIAS ABNT =====================
    add_references(
        doc,
        [
            "BEHROUZ, A.; ZHONG, P.; MIRROKNI, V. Titans: learning to memorize at test time. arXiv preprint, arXiv:2501.00663, 2025.",
            "DOHARE, S. et al. Loss of plasticity in deep continual learning. Nature, v. 632, n. 8026, p. 768–774, ago. 2024.",
            "GONG, Z. et al. Mono-Forward: backprop-free local learning with layer-wise classification objectives. arXiv preprint, 2025.",
            "GOODFELLOW, I. J. et al. An empirical investigation of catastrophic forgetting in gradient-based neural networks. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2014. Proceedings [...]. 2014.",
            "GROSSBERG, S. Competitive learning: from interactive activation to adaptive resonance. Cognitive Science, v. 11, n. 1, p. 23–63, 1987.",
            "HINTON, G. The Forward-Forward algorithm: some preliminary investigations. arXiv preprint, arXiv:2212.13345, 2022.",
            "HOLM, S. A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, v. 6, n. 2, p. 65–70, 1979.",
            "KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. In: INTERNATIONAL CONFERENCE ON LEARNING REPRESENTATIONS (ICLR), 2015. Proceedings [...]. 2015.",
            "KIRKPATRICK, J. et al. Overcoming catastrophic forgetting in neural networks. Proceedings of the National Academy of Sciences (PNAS), v. 114, n. 13, p. 3521–3526, 2017.",
            "LOPEZ-PAZ, D.; RANZATO, M. Gradient episodic memory for continual learning. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 30., 2017. Proceedings [...]. Curran Associates, 2017. p. 6467–6476.",
            "LYLE, C. et al. Understanding plasticity in neural networks. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 40., 2023. Proceedings [...]. PMLR, 2023. p. 23190–23211.",
            "PASZKE, A. et al. PyTorch: an imperative style, high-performance deep learning library. In: ADVANCES IN NEURAL INFORMATION PROCESSING SYSTEMS (NeurIPS), 32., 2019. Proceedings [...]. Curran Associates, 2019.",
            "ROY, O.; VETTERLI, M. The effective rank: a measure of effective dimensionality. In: EUROPEAN SIGNAL PROCESSING CONFERENCE (EUSIPCO), 15., 2007, Poznań. Proceedings [...]. IEEE, 2007. p. 606–610.",
            "RUMELHART, D. E.; HINTON, G. E.; WILLIAMS, R. J. Learning representations by back-propagating errors. Nature, v. 323, n. 6088, p. 533–536, out. 1986.",
            "SOKAR, G. et al. The dormant neuron phenomenon in deep reinforcement learning. In: INTERNATIONAL CONFERENCE ON MACHINE LEARNING (ICML), 40., 2023. Proceedings [...]. PMLR, 2023. p. 32145–32168.",
            "TERRES-ESCUDERO, R. et al. Symmetric Forward-Forward algorithm for continual learning. In: CONFERENCE ON LIFELONG LEARNING AGENTS (CoLLAs), 2024. Proceedings [...]. PMLR, 2024.",
            "XIAO, H.; RASUL, K.; VOLLGRAF, R. Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv preprint, arXiv:1708.07747, 2017.",
        ],
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "Submissao_DuploCego" if blind else "Final_ComAutores"
    out_path = OUT_DIR / f"Artigo3A_Revista_Conecta_{suffix}.docx"
    doc.save(str(out_path))
    print(f"[OK] {out_path} ({out_path.stat().st_size:,} bytes)")
    return out_path


if __name__ == "__main__":
    generate_artigo3a(blind=True)
    generate_artigo3a(blind=False)
