"""Pré-processamento, treinamento e inferência em lote da MLP MIMO."""
from functools import lru_cache
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn


def criar_mlp(n_entradas, n_saidas, ocultas, ativacao):
    tipos = {"silu": nn.SiLU, "tanh": nn.Tanh}
    camadas = []
    for n in ocultas:
        camadas.extend((nn.Linear(n_entradas, n), tipos[ativacao]()))
        n_entradas = n
    return nn.Sequential(*camadas, nn.Linear(n_entradas, n_saidas))


def dividir_base(n, semente):
    if n < 7:
        raise ValueError("A base precisa de pelo menos sete trajetórias válidas.")
    ordem = np.random.default_rng(semente).permutation(n)
    n_treino, n_validacao = int(0.70 * n), int(0.15 * n)
    return np.split(ordem, [n_treino, n_treino + n_validacao])


def ajustar_escalas(x, y):
    x_min = x.min(axis=0)
    x_amp = x.max(axis=0) - x_min
    y_media = y.mean(axis=(0, 1))
    y_dp = y.std(axis=(0, 1))
    return {
        "x_min": x_min.tolist(), "x_amp": np.where(x_amp > 0, x_amp, 1).tolist(),
        "y_media": y_media.tolist(), "y_dp": np.where(y_dp > 0, y_dp, 1).tolist(),
    }


def ler_base(pasta):
    with np.load(Path(pasta) / "base.npz", allow_pickle=False) as base:
        return base["x"], base["y"], json.loads(base["metadados"].item())


def treinar(pasta, *, ocultas=(128, 256, 128), ativacao="silu", lr=0.001,
            batch_size=128, epocas=1000, paciencia=50, semente=7500, dispositivo="cpu",
            otimizador_nome="adam", perda_nome="mse"):
    pasta = Path(pasta)
    destino = pasta / "modelo.pt"
    if destino.exists():
        raise FileExistsError(f"{destino} já existe. Reutilize o modelo ou escolha outra pasta.")
    if min(batch_size, epocas, paciencia) <= 0 or lr <= 0:
        raise ValueError("Batch size, épocas, paciência e taxa de aprendizado devem ser positivos.")
    if dispositivo.startswith("cuda"):
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(1)
    torch.manual_seed(semente)
    torch.use_deterministic_algorithms(True)
    inicio = perf_counter()
    x, y, meta = ler_base(pasta)
    indices_treino, indices_val, indices_teste = dividir_base(len(x), semente)
    escalas = ajustar_escalas(x[indices_treino], y[indices_treino])
    forma = y.shape[1:]

    def tensores(indices):
        # Só treino e validação entram na seleção do checkpoint.
        x_norm = (x[indices] - escalas["x_min"]) / escalas["x_amp"]
        y_norm = (y[indices] - escalas["y_media"]) / escalas["y_dp"]
        return (torch.as_tensor(x_norm, dtype=torch.float32, device=dispositivo),
                torch.as_tensor(y_norm.reshape(len(indices), -1), dtype=torch.float32,
                                device=dispositivo))

    x_treino, y_treino = tensores(indices_treino)
    x_val, y_val = tensores(indices_val)
    rede = criar_mlp(x.shape[1], int(np.prod(forma)), ocultas, ativacao).to(dispositivo)
    otimizadores = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}
    perdas = {"mse": nn.MSELoss, "mae": nn.L1Loss}
    otimizador = otimizadores[otimizador_nome](rede.parameters(), lr=lr)
    perda = perdas[perda_nome]()
    sorteio = torch.Generator().manual_seed(semente)
    historico = {"treino": [], "validacao": []}
    melhor, melhor_epoca = np.inf, 0
    estado = None
    for epoca in range(1, epocas + 1):
        rede.train()
        soma = 0.0
        for lote in torch.randperm(len(x_treino), generator=sorteio).split(batch_size):
            otimizador.zero_grad()
            erro = perda(rede(x_treino[lote]), y_treino[lote])
            erro.backward()
            otimizador.step()
            soma += erro.item() * len(lote)
        rede.eval()
        with torch.inference_mode():
            erro_val = perda(rede(x_val), y_val).item()
        if not np.isfinite(erro_val):
            raise RuntimeError("A perda de validação da MLP deixou de ser finita.")
        historico["treino"].append(soma / len(x_treino))
        historico["validacao"].append(erro_val)
        if erro_val < melhor:
            melhor, melhor_epoca = erro_val, epoca
            estado = {chave: tensor.detach().cpu().clone() for chave, tensor in rede.state_dict().items()}
        if epoca - melhor_epoca >= paciencia:
            break

    checkpoint = {
        "versao": 1, "estado": estado, "escalas": escalas, "forma": list(forma),
        "ocultas": list(ocultas), "ativacao": ativacao, "contexto": meta["contexto"],
        "base": meta, "historico": historico, "melhor_epoca": melhor_epoca,
        "perda_validacao": melhor, "tempo_treino_segundos": perf_counter() - inicio,
        "treino": {"lr": lr, "batch_size": batch_size, "epocas_max": epocas,
                   "otimizador": otimizador_nome, "perda": perda_nome,
                   "paciencia": paciencia, "semente": semente, "dispositivo": str(dispositivo)},
        "indices": {"treino": indices_treino.tolist(), "validacao": indices_val.tolist(),
                    "teste": indices_teste.tolist()},
    }
    temporario = destino.with_suffix(".tmp")
    torch.save(checkpoint, temporario)
    temporario.replace(destino)
    return checkpoint


@lru_cache(maxsize=2)
def carregar_mlp(arquivo, dispositivo="cpu"):
    """Mantém uma instância por checkpoint e dispositivo em cada processo."""
    torch.set_num_threads(1)
    checkpoint = torch.load(arquivo, map_location="cpu", weights_only=True)
    if checkpoint["versao"] != 1:
        raise ValueError("Versão de checkpoint MIMO não suportada.")
    forma = checkpoint["forma"]
    rede = criar_mlp(len(checkpoint["escalas"]["x_min"]), int(np.prod(forma)),
                     checkpoint["ocultas"], checkpoint["ativacao"])
    rede.load_state_dict(checkpoint["estado"])
    return rede.to(dispositivo).eval(), checkpoint


def prever(arquivo, parametros, dispositivo="cpu"):
    rede, checkpoint = carregar_mlp(arquivo, dispositivo)
    x = np.atleast_2d(parametros)
    escalas = checkpoint["escalas"]
    x_norm = (x - escalas["x_min"]) / escalas["x_amp"]
    with torch.inference_mode():
        y = rede(torch.as_tensor(x_norm, dtype=torch.float32, device=dispositivo))
        y = y.cpu().numpy().reshape(len(x), *checkpoint["forma"])
    return y * escalas["y_dp"] + escalas["y_media"]
