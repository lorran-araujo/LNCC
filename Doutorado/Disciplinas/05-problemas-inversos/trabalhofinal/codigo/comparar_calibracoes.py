"""Compare dois experimentos completos e pareados, numérico e MIMO."""
import argparse
import json
from math import ceil
from pathlib import Path

import numpy as np

from base_substituto import simular_numerico
from persistencia_ag import carregar_experimento


def _identidade(rodada):
    return tuple(rodada[chave] for chave in ("ruido", "realizacao", "execucao", "seed", "seed_dados"))


def _resumir(experimento, tipo):
    meta = experimento["metadados"]
    rodadas = experimento["resultados"]
    direto = meta.get("modelo_direto", {})
    if direto.get("tipo", "numerical") != tipo:
        raise ValueError(f"Esperado um experimento {tipo}.")
    theta_true = np.asarray(meta["theta_true"])
    tempos = meta["dados_visualizacao"]["t"]
    inversao = dict(meta["inversao"])
    inversao["method"] = inversao.pop("metodo")
    inversao["max_step"] = inversao.get("max_step", np.inf)
    construcao = direto.get("tempo_base_segundos", 0.) + direto.get("tempo_treino_segundos", 0.)
    computacao = meta.get("execucao_computacional", {})
    parede = computacao.get("tempo_total_segundos")
    if parede is None:
        raise ValueError("Este experimento não registrou tempo de campanha. Execute uma nova comparação.")

    metricas = []
    for rodada in rodadas:
        parametros = rodada["parametros"]
        erros = np.abs((parametros - theta_true) / theta_true)
        if tipo == "surrogate":
            predicao = rodada["trajetoria_numerica_validacao"]
        else:
            predicao = simular_numerico(parametros, meta["config_dados"]["t_span"],
                                        meta["y0"], tempos, inversao)
        metricas.append({
            "ruido": rodada["ruido"], "erro_relativo_maximo": float(erros.max()),
            "erro_relativo_medio": float(erros.mean()),
            "sucesso": bool(erros.max() <= rodada["tolerancia_sucesso"]),
            "objetivo_numerico": rodada.get("objetivo_numerico", rodada["objetivo"]),
            "objetivo_substituto": rodada.get("objetivo_substituto"),
            "rmse_observacoes": float(np.sqrt(np.mean((predicao - rodada["observacoes"]) ** 2)))
            if predicao is not None else None,
            "rmse_referencia": float(np.sqrt(np.mean((predicao - rodada["referencia"]) ** 2)))
            if predicao is not None else None,
        })

    def resumir_lote(lote):
        def media(chave):
            valores = [r[chave] for r in lote if r[chave] is not None]
            return float(np.mean(valores)) if valores else None

        return {"n": len(lote), **{chave: media(chave) for chave in (
            "erro_relativo_maximo", "erro_relativo_medio", "sucesso", "objetivo_numerico",
            "objetivo_substituto", "rmse_observacoes", "rmse_referencia",
        )}}

    def contar(chave):
        return sum(r[chave] for r in rodadas) if all(chave in r for r in rodadas) else None

    return {
        "medias": resumir_lote(metricas),
        "por_ruido": {ruido: resumir_lote([r for r in metricas if r["ruido"] == ruido])
                      for ruido in sorted({r["ruido"] for r in metricas})},
        "n_jobs": computacao.get("n_jobs"), "dispositivo_mlp": direto.get("dispositivo"),
        "tempo_calibracao_medio_s": float(np.mean([r["tempo_segundos"] for r in rodadas])),
        "tempo_busca_medio_s": float(np.mean([r.get("tempo_busca_segundos", r["tempo_segundos"])
                                            for r in rodadas])),
        "tempo_campanha_s": parede, "tempo_construcao_s": construcao,
        "tempo_base_s": direto.get("tempo_base_segundos", 0.),
        "tempo_treino_s": direto.get("tempo_treino_segundos", 0.),
        "tempo_total_com_construcao_s": parede + construcao,
        "resolucoes_edo_base": direto.get("resolucoes_edo_base", 0),
        "resolucoes_edo_busca": contar("resolucoes_edo"),
        "resolucoes_edo_validacao": contar("resolucoes_edo_validacao"),
        "inferencias_substituto_busca": contar("inferencias_substituto"),
        "lotes_substituto_busca": contar("lotes_substituto"),
        "inferencias_substituto_validacao": sum(r.get("inferencias_substituto_validacao", 0)
                                               for r in rodadas),
    }


def comparar(pasta_numerica, pasta_mlp):
    direto = carregar_experimento(pasta_numerica)
    mlp = carregar_experimento(pasta_mlp)
    if not direto["completo"] or not mlp["completo"]:
        raise ValueError("Use dois experimentos completos.")
    for chave in ("config_ag", "config_protocolo", "config_dados", "inversao", "theta_true",
                  "y0", "normalizar_residuos", "modelo"):
        if direto["metadados"][chave] != mlp["metadados"][chave]:
            raise ValueError(f"Experimentos com {chave} diferente.")

    a = sorted(direto["resultados"], key=_identidade)
    b = sorted(mlp["resultados"], key=_identidade)
    if [_identidade(r) for r in a] != [_identidade(r) for r in b]:
        raise ValueError("As calibrações não possuem as mesmas identificações e sementes.")
    for x, y in zip(a, b):
        if not all(np.array_equal(x[c], y[c]) for c in ("observacoes", "referencia")):
            raise ValueError(f"Dados diferentes na calibração {_identidade(x)}.")

    num, substituto = _resumir(direto, "numerical"), _resumir(mlp, "surrogate")
    economia_por_calibracao = (num["tempo_campanha_s"] - substituto["tempo_campanha_s"]) / len(a)
    return {
        "numerical": num, "surrogate": substituto,
        "speedup_campanha": num["tempo_campanha_s"] / substituto["tempo_campanha_s"],
        "speedup_incluindo_construcao":
            num["tempo_campanha_s"] / substituto["tempo_total_com_construcao_s"],
        "calibracoes_para_amortizar_estimativa":
            ceil(substituto["tempo_construcao_s"] / economia_por_calibracao)
            if economia_por_calibracao > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numerical", type=Path)
    parser.add_argument("surrogate", type=Path)
    parser.add_argument("--saida", type=Path, help="Arquivo JSON opcional para guardar a comparação.")
    args = parser.parse_args()
    texto = json.dumps(comparar(args.numerical, args.surrogate), indent=2, allow_nan=False)
    if args.saida:
        args.saida.write_text(texto + "\n", encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
