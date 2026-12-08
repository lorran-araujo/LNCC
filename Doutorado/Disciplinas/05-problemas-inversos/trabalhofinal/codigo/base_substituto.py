"""Modelo direto numérico e base determinística para o substituto MIMO."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import qmc

from data import rosenzweig_macarthur


def simular_numerico(parametros, t_span, y0, tempos, inversao):
    """Retorna uma trajetória (tempo, população) ou None para integração inválida."""
    try:
        solucao = solve_ivp(
            rosenzweig_macarthur, t_span, y0, t_eval=tempos,
            args=tuple(np.asarray(parametros, dtype=float)), **inversao,
        )
    except (FloatingPointError, OverflowError, ValueError):
        return None
    if not solucao.success or solucao.y.shape != (2, len(tempos)):
        return None
    predicao = solucao.y.T
    if not np.all(np.isfinite(predicao)) or np.any(predicao < 0.0):
        return None
    return predicao


def contexto_direto(limites, t_span, y0, tempos, inversao):
    """Identifica o domínio e a discretização usados para treinar o substituto."""
    return {
        "modelo": "rosenzweig_macarthur",
        "parametros": ["r", "K", "a", "h", "e", "m"],
        "limites": np.asarray(limites).tolist(),
        "t_span": list(t_span),
        "y0": np.asarray(y0).tolist(),
        "tempos": np.asarray(tempos).tolist(),
        "inversao": {chave: float(valor) if np.isfinite(valor) else None
                     for chave, valor in inversao.items() if chave != "method"}
                    | {"method": inversao["method"]},
    }


def resolver_contexto(theta, contexto):
    inversao = {chave: np.inf if valor is None else valor
                for chave, valor in contexto["inversao"].items()}
    return simular_numerico(theta, contexto["t_span"], contexto["y0"],
                            contexto["tempos"], inversao)


def _resolver_amostra(theta, contexto):
    inicio = perf_counter()
    return resolver_contexto(theta, contexto), perf_counter() - inicio


def gerar_base(pasta, contexto, n_simulacoes=5000, semente=7400, n_jobs=-1):
    """Gera e salva os dados válidos e identifica as amostras rejeitadas."""
    import json
    from joblib import Parallel, cpu_count, delayed, parallel_config
    from threadpoolctl import threadpool_limits

    if n_simulacoes < 7 or (n_jobs != -1 and n_jobs < 1):
        raise ValueError("Use pelo menos sete simulações e n_jobs positivo ou -1.")
    pasta = Path(pasta)
    destino = pasta / "base.npz"
    if destino.exists():
        raise FileExistsError(f"{destino} já existe. Reutilize a base ou escolha outra pasta.")
    inicio = perf_counter()
    limites = np.asarray(contexto["limites"])
    amostra = qmc.LatinHypercube(d=len(limites), seed=semente).random(n_simulacoes)
    x = qmc.scale(amostra, limites[:, 0], limites[:, 1])
    processos = min(n_simulacoes, cpu_count(), cpu_count() if n_jobs == -1 else n_jobs)
    with threadpool_limits(limits=1), parallel_config(
        backend="loky", n_jobs=processos, inner_max_num_threads=1,
    ):
        resultados = Parallel()(delayed(_resolver_amostra)(theta, contexto) for theta in x)

    validos = np.array([y is not None for y, _ in resultados])
    meta = {
        "contexto": contexto, "semente": semente, "simulacoes": n_simulacoes,
        "validas": int(validos.sum()), "falhas": int((~validos).sum()), "n_jobs": processos,
        "tempo_base_segundos": perf_counter() - inicio,
    }
    pasta.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_name("base.tmp.npz")
    y = np.stack([y for y, _ in resultados if y is not None]) if validos.any() else np.empty(
        (0, len(contexto["tempos"]), 2),
    )
    np.savez_compressed(temporario, x=x[validos], y=y, x_falhas=x[~validos],
                        indices_falhas=np.flatnonzero(~validos),
                        tempos_integracao=np.array([tempo for _, tempo in resultados]),
                        metadados=json.dumps(meta, allow_nan=False))
    temporario.replace(destino)
    return meta
