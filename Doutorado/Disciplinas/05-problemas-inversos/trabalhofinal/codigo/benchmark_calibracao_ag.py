"""Compare a execução da campanha do notebook usando lotes temporários."""
import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from joblib import cpu_count


from configuracao_notebook import carregar_codigo


def rodar_lote(pasta, n_jobs, validacao=False):
    ambiente = carregar_codigo()
    config = {
        **ambiente["CONFIG_AG"], "tamanho_populacao": 32, "max_geracoes": 5,
        "n_execucoes": 2 if validacao else 16,
    }
    protocolo = {
        **ambiente["CONFIG_PROTOCOLO"], "niveis_ruido": (0.0, 0.02, 0.05),
        "n_realizacoes": 1,
    }
    if validacao:
        # Força o teste da parada por estagnação antes do teto de gerações.
        config.update(paciencia=2, tolerancia=1e9)

    inicio = perf_counter()
    resultados = ambiente["executar_experimento"](config, protocolo, pasta, n_jobs=n_jobs)
    tempo = perf_counter() - inicio
    assert len(resultados) == len(protocolo["niveis_ruido"]) * config["n_execucoes"]
    geracao_esperada = config["paciencia"] if validacao else config["max_geracoes"]
    assert all(rodada["geracao_final"] == geracao_esperada for rodada in resultados)

    theta_true = ambiente["theta_true"]
    metricas = []
    for rodada in resultados:
        erros = np.abs(rodada["parametros"] - theta_true) / np.abs(theta_true)
        predicao = ambiente["simular_modelo"](rodada["parametros"])
        rmse = np.sqrt(np.mean((predicao - rodada["referencia"]) ** 2))
        parada = "teto" if rodada["geracao_final"] == config["max_geracoes"] else "estagnacao"
        metricas.append([*erros, rmse, bool(erros.max() <= protocolo["tolerancia_sucesso"]), parada])
    (pasta / "benchmark.json").write_text(json.dumps({"tempo": tempo, "metricas": metricas}),
                                         encoding="utf-8")


def comparar(pasta_sequencial, pasta_paralela):
    def ler(pasta, arquivo):
        return json.loads((pasta / arquivo).read_text(encoding="utf-8"))

    base = ler(pasta_sequencial, "experimento.json")
    paralelo = ler(pasta_paralela, "experimento.json")
    assert base["completo"] and paralelo["completo"]
    assert len(base["resultados"]) == len(paralelo["resultados"])
    maior_diferenca = 0.0
    for a, b in zip(base["resultados"], paralelo["resultados"]):
        assert a.keys() == b.keys()
        for chave in a.keys() - {"tempo_segundos"}:
            if isinstance(a[chave], (float, list)):
                np.testing.assert_allclose(a[chave], b[chave], rtol=1e-12, atol=1e-14)
                maior_diferenca = max(maior_diferenca, float(np.max(np.abs(
                    np.asarray(a[chave]) - np.asarray(b[chave]),
                ))))
            else:
                assert a[chave] == b[chave], chave
    for a, b in zip(ler(pasta_sequencial, "benchmark.json")["metricas"],
                    ler(pasta_paralela, "benchmark.json")["metricas"]):
        np.testing.assert_allclose(a[:-2], b[:-2], rtol=1e-12, atol=1e-14)
        assert a[-2:] == b[-2:]
    return maior_diferenca


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lote", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--n-jobs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--validacao", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.lote is not None:
        with redirect_stdout(sys.stderr):
            rodar_lote(args.lote, args.n_jobs, args.validacao)
        return

    cpus = cpu_count()
    configuracoes = [n for n in (1, 4, 8, 16, 32) if n <= cpus]
    print(f"CPUs disponíveis: {cpu_count(only_physical_cores=True)} físicas, {cpus} lógicas.",
          flush=True)
    with TemporaryDirectory(prefix="benchmark-ag-") as diretorio:
        raiz = Path(diretorio)

        def executar(n_jobs, pasta, *, validacao=False):
            comando = [sys.executable, str(Path(__file__).resolve()), "--lote", str(pasta),
                       "--n-jobs", str(n_jobs)]
            if validacao:
                comando.append("--validacao")
            subprocess.run(comando, check=True)

        if cpus >= 2:
            executar(1, raiz / "validacao-1", validacao=True)
            executar(2, raiz / "validacao-2", validacao=True)
            diferenca = comparar(raiz / "validacao-1", raiz / "validacao-2")
            print(f"Validação com 6 rodadas e parada por estagnação. Diferença máxima: {diferenca:g}.",
                  flush=True)

        tempos = {}
        for processos in configuracoes:
            pasta = raiz / str(processos)
            executar(processos, pasta)
            dados = json.loads((pasta / "benchmark.json").read_text(encoding="utf-8"))
            tempos[processos] = dados["tempo"]
            if processos > 1:
                diferenca = comparar(raiz / "1", pasta)
                print(f"n_jobs={processos}: diferenças máximas nos resultados = {diferenca:g}",
                      flush=True)

        base = tempos[1]
        print("\n| Processos | Tempo (s) | Speedup | Eficiência | Redução | Calibrações/s |")
        print("|---:|---:|---:|---:|---:|---:|")
        for processos, tempo in tempos.items():
            speedup = base / tempo
            print(f"| {processos} | {tempo:.3f} | {speedup:.2f}× | {speedup/processos:.1%} "
                  f"| {1 - tempo/base:.1%} | {len(dados['metricas'])/tempo:.2f} |")
        print(f"Menor tempo: n_jobs={min(tempos, key=tempos.get)}")


if __name__ == "__main__":
    main()
