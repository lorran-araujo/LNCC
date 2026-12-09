"""Métricas, diagnóstico físico, figuras e tempos no conjunto de teste."""
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from base_substituto import resolver_contexto
from mlp_mimo import carregar_mlp, ler_base, prever


def carregar_teste(pasta, dispositivo="cpu"):
    """Prediz somente as trajetórias reservadas para teste no checkpoint."""
    pasta = Path(pasta)
    arquivo = str((pasta / "modelo.pt").resolve())
    _, modelo = carregar_mlp(arquivo, dispositivo)
    x, y, meta = ler_base(pasta)
    if meta != modelo["base"]:
        raise ValueError("A base informada difere da base associada ao checkpoint.")
    indices = modelo["indices"]["teste"]
    x, y = x[indices], y[indices]
    previsto = prever(arquivo, x, dispositivo)
    if not np.isfinite(previsto).all():
        raise ValueError("A MLP produziu valores não finitos no conjunto de teste.")

    return modelo, np.asarray(indices), x, y, previsto


def metricas_teste(modelo, x, y, previsto):
    """Resume os erros e as violações físicas por população."""
    contexto = modelo["contexto"]
    erros = previsto - y
    relatorio = {"n_teste": len(x), "metricas": {}, "diagnostico_fisico": {}}
    for i, nome in enumerate(("presas", "predadores")):
        real, aproximado, erro = y[:, :, i], previsto[:, :, i], erros[:, :, i]
        rmse = np.sqrt(np.mean(erro ** 2))
        amplitude = np.ptp(real)
        sst = np.sum((real - real.mean()) ** 2)
        relatorio["metricas"][nome] = {
            "MAE": float(np.mean(np.abs(erro))), "RMSE": float(rmse),
            "NRMSE_amplitude": float(rmse / amplitude) if amplitude > 0 else None,
            "R2": float(1 - np.sum(erro ** 2) / sst) if sst > 0 else None,
        }
        relatorio["diagnostico_fisico"][nome] = {
            "valores_negativos": int((aproximado < 0).sum()),
            "trajetorias_com_negativos": int((aproximado < 0).any(axis=1).sum()),
            "mae_condicao_inicial": float(np.mean(np.abs(aproximado[:, 0] - contexto["y0"][i]))),
        }
    teto_presas = np.maximum(x[:, contexto["parametros"].index("K")], contexto["y0"][0])
    acima_teto = previsto[:, :, 0] > teto_presas[:, None] * (1 + 1e-6)
    relatorio["diagnostico_fisico"]["presas"]["trajetorias_acima_de_max_N0_K"] = int(
        acima_teto.any(axis=1).sum(),
    )

    return relatorio


def avaliar(pasta, dispositivo="cpu", n_tempos=32):
    pasta = Path(pasta)
    modelo, indices, x, y, previsto = carregar_teste(pasta, dispositivo)
    arquivo = str((pasta / "modelo.pt").resolve())
    contexto = modelo["contexto"]
    erros = previsto - y
    relatorio = metricas_teste(modelo, x, y, previsto)
    amostra = x[:max(1, n_tempos)]
    with threadpool_limits(limits=1):
        inicio = perf_counter()
        for theta in amostra:
            if resolver_contexto(theta, contexto) is None:
                raise RuntimeError("Falha ao reproduzir uma trajetória válida do teste.")
        tempo_edo = perf_counter() - inicio
        prever(arquivo, amostra[:1], dispositivo)
        inicio = perf_counter()
        for theta in amostra:
            prever(arquivo, theta, dispositivo)
        tempo_individual = perf_counter() - inicio
        inicio = perf_counter()
        prever(arquivo, amostra, dispositivo)
        tempo_lote = perf_counter() - inicio
    relatorio["tempos"] = {
        "n_trajetorias": len(amostra), "dispositivo_mlp": dispositivo,
        "edo_individual_medio_s": tempo_edo / len(amostra),
        "edo_total_lote_serial_s": tempo_edo,
        "mlp_individual_medio_s": tempo_individual / len(amostra),
        "mlp_total_lote_s": tempo_lote, "mlp_lote_por_trajetoria_s": tempo_lote / len(amostra),
    }

    pasta_figuras = pasta / "figuras_teste"
    pasta_figuras.mkdir(exist_ok=True)

    def salvar(fig, nome):
        fig.savefig(pasta_figuras / f"{nome}.png", dpi=160)
        plt.close(fig)

    fig, ax = plt.subplots(layout="constrained")
    for chave, curva in modelo["historico"].items():
        ax.plot(np.arange(1, len(curva) + 1), curva, label=chave)
    ax.axvline(modelo["melhor_epoca"], ls="--", color="0.4", label="Melhor época")
    tipo_perda = modelo["treino"].get("perda", "mse").upper()
    ax.set(xlabel="Época", ylabel=f"{tipo_perda} padronizado")
    ax.legend()
    salvar(fig, "perdas")

    nomes = ("Presas", "Predadores")
    fig, eixos = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    for i, nome in enumerate(nomes):
        eixos[i, 0].hist(erros[:, :, i].ravel(), bins=40)
        eixos[i, 0].set(xlabel=f"Erro de predição · {nome}", ylabel="Frequência")
        real, estimado = y[:, :, i].ravel(), previsto[:, :, i].ravel()
        lo, hi = min(real.min(), estimado.min()), max(real.max(), estimado.max())
        eixos[i, 1].scatter(real, estimado, s=4, alpha=0.18)
        eixos[i, 1].plot([lo, hi], [lo, hi], "--", color="0.4")
        eixos[i, 1].set(xlabel=f"Numérico · {nome}", ylabel=f"Predito · {nome}")
    salvar(fig, "erros_e_dispersao")

    erro_trajetoria = np.mean((erros / modelo["escalas"]["y_dp"]) ** 2, axis=(1, 2))
    ordem = np.argsort(erro_trajetoria)
    fig, eixos = plt.subplots(3, 2, figsize=(10, 8), layout="constrained", sharex=True)
    relatorio["exemplos"] = {}
    for linha, (rotulo, posicao) in enumerate(zip(("baixo", "mediano", "elevado"),
                                                (0, len(ordem) // 2, len(ordem) - 1))):
        idx = ordem[posicao]
        relatorio["exemplos"][rotulo] = int(indices[idx])
        for i, nome in enumerate(nomes):
            ax = eixos[linha, i]
            ax.plot(contexto["tempos"], y[idx, :, i], label="Numérico")
            ax.plot(contexto["tempos"], previsto[idx, :, i], "--", label="MLP")
            ax.set(title=f"{nome} · erro {rotulo}", ylabel="População", xlabel="Tempo")
    eixos[0, 0].legend()
    salvar(fig, "trajetorias_teste")
    (pasta / "avaliacao_teste.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
    )
    return relatorio
