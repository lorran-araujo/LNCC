"""Acesse as definições da calibração sem executar a campanha."""
import json
from pathlib import Path


def carregar_codigo():
    """Carrega as definições do notebook sem disparar a campanha ou os gráficos."""
    notebook = Path(__file__).with_name("calibracao_ag.ipynb")
    ambiente = {"__name__": "__main__", "display": lambda *_: None}
    definicoes = (
        "from time import perf_counter", 'MODO = ', "experimento_carregado =",
        "def simular_modelo(", "def executar_ag(", "def calibrar_tarefa(",
    )
    celulas = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for trecho in definicoes:
        codigo = next(
            "".join(celula["source"]) for celula in celulas
            if celula["cell_type"] == "code" and trecho in "".join(celula["source"])
        )
        if trecho == 'MODO = ':
            linhas = codigo.splitlines()
            codigo = "\n".join(
                'MODO = "optimize"' if linha.startswith("MODO = ") else
                'MODELO_DIRETO = "numerical"' if linha.startswith("MODELO_DIRETO = ") else linha
                for linha in linhas
            )
        exec(compile(codigo, str(notebook), "exec"), ambiente)
    return ambiente
