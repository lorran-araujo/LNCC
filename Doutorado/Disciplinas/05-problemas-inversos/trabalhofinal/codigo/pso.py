"""PSO gbest síncrono, em coordenadas físicas."""
import numpy as np


def configurar_pso(ag, hiperparametros):
    """Pareia os limites, as sementes e o orçamento de avaliações do AG."""
    populacao = ag["tamanho_populacao"]
    descendentes = populacao - ag["elitismo"]
    orcamento = populacao + descendentes * ag["max_geracoes"]
    n = hiperparametros["n_particulas"]
    if not isinstance(n, int) or not 1 <= n <= orcamento:
        raise ValueError("n_particulas deve ser positivo e caber no orçamento do AG.")
    return {
        **hiperparametros,
        "limites": ag["limites"], "n_execucoes": ag["n_execucoes"],
        "seed_base": ag["seed_base"], "tolerancia": ag["tolerancia"],
        "max_iteracoes": orcamento // n - 1,
        "orcamento_ag": orcamento,
        "paciencia_avaliacoes": descendentes * ag["paciencia"],
    }


def avancar(posicoes, velocidades, melhores, global_, rng, w, c1, c2, lo, hi, vmax):
    r1, r2 = rng.uniform(size=(2, *posicoes.shape))
    velocidades = np.clip(
        w * velocidades + c1 * r1 * (melhores - posicoes) + c2 * r2 * (global_ - posicoes),
        -vmax, vmax,
    )
    posicoes = posicoes + velocidades
    fora = (posicoes < lo) | (posicoes > hi)
    velocidades[fora] = 0.0
    return np.clip(posicoes, lo, hi), velocidades


def executar_pso(objetivo, configuracao, seed):
    """Avalia o enxame inicial e executa as atualizações até um critério de parada."""
    c = configuracao
    n, max_iteracoes = c["n_particulas"], c["max_iteracoes"]
    limites = np.asarray(c["limites"], dtype=float)
    if n < 1 or max_iteracoes < 0 or limites.ndim != 2 or limites.shape[1] != 2:
        raise ValueError("Enxame, número de iterações ou formato dos limites inválido.")
    lo, hi = limites.T
    hiper = [c[chave] for chave in ("c1", "c2", "w_max", "w_min", "frac_v", "tolerancia")]
    if (not np.isfinite(limites).all() or np.any(lo >= hi)
            or not np.isfinite(hiper).all() or min(hiper) < 0
            or c["w_max"] < c["w_min"] or c["paciencia_avaliacoes"] <= 0):
        raise ValueError("Limites ou hiperparâmetros inválidos.")
    rng = np.random.default_rng(seed)
    vmax = c["frac_v"] * (hi - lo)
    forma = (n, len(lo))
    posicoes = rng.uniform(lo, hi, forma)
    inicial = posicoes.copy()
    velocidades = rng.uniform(-vmax, vmax, forma)
    custos = np.array([objetivo(x) for x in posicoes])
    melhores, custos_pessoais = posicoes.copy(), custos.copy()
    historico_melhor, historico_medio = [], []
    referencia, sem_melhoria = np.inf, 0

    for iteracao in range(max_iteracoes + 1):
        indice = np.argmin(custos_pessoais)
        global_ = melhores[indice].copy()
        melhor = float(custos_pessoais[indice])
        historico_melhor.append(melhor)
        historico_medio.append(float(custos.mean()))

        if melhor < referencia - c["tolerancia"]:
            referencia, sem_melhoria = melhor, 0
        else:
            sem_melhoria += n
        teto = iteracao == max_iteracoes
        estagnacao = sem_melhoria >= c["paciencia_avaliacoes"]
        if teto or estagnacao:
            break

        w = c["w_max"] - (c["w_max"] - c["w_min"]) * iteracao / max(1, max_iteracoes - 1)
        posicoes, velocidades = avancar(posicoes, velocidades, melhores, global_, rng, w,
                                        c["c1"], c["c2"], lo, hi, vmax)
        custos = np.array([objetivo(x) for x in posicoes])
        melhorou = custos < custos_pessoais
        melhores[melhorou] = posicoes[melhorou]
        custos_pessoais[melhorou] = custos[melhorou]

    motivo = "Ambos os critérios" if teto and estagnacao else (
        "Limite de iterações" if teto else "Paciência"
    )
    return {
        "parametros": global_, "objetivo": melhor, "metodo": "PSO",
        "historico_melhor": np.asarray(historico_melhor),
        "historico_medio": np.asarray(historico_medio),
        "avaliacoes": n * (iteracao + 1), "geracao_final": iteracao, "iteracoes": iteracao,
        "motivo_parada": motivo, "seed": seed,
        "populacao_inicial": inicial, "populacao_final": posicoes,
        "custos_populacao_final": custos,
    }
