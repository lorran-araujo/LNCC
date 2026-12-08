"""Custo de calibração compartilhado pelos modelos numérico e MIMO."""
from dataclasses import dataclass

import numpy as np

from base_substituto import resolver_contexto


@dataclass
class ObjetivoCalibracao:
    observacoes: np.ndarray
    contexto: dict
    normalizar: bool
    penalidade: float
    arquivo_mlp: str | None = None
    dispositivo: str = "cpu"

    def __post_init__(self):
        self.observacoes = np.asarray(self.observacoes, dtype=float).copy()
        amplitude = np.ptp(self.observacoes, axis=0)
        self.escala = np.where(
            amplitude > 0, amplitude, np.maximum(np.max(np.abs(self.observacoes), axis=0), 1.0),
        )
        self.limites = np.asarray(self.contexto["limites"])
        self.contagens = {"resolucoes_edo": 0, "inferencias_substituto": 0, "lotes_substituto": 0}

    def _validos(self, parametros):
        return (np.isfinite(parametros).all(axis=-1)
                & (parametros >= self.limites[:, 0]).all(axis=-1)
                & (parametros <= self.limites[:, 1]).all(axis=-1))

    def _custo(self, trajetorias):
        residuos = trajetorias - self.observacoes
        if self.normalizar:
            residuos = residuos / self.escala
        mse = np.mean(residuos ** 2, axis=(-2, -1))
        validas = (np.isfinite(mse) & np.isfinite(trajetorias).all(axis=(-2, -1))
                    & (trajetorias >= 0).all(axis=(-2, -1)))
        return np.where(validas, mse, self.penalidade)

    def __call__(self, parametros):
        parametros = np.asarray(parametros, dtype=float)
        if parametros.shape != (len(self.limites),) or not self._validos(parametros):
            return self.penalidade
        if self.arquivo_mlp is not None:
            return float(self.avaliar_lote(parametros[None, :])[0])
        self.contagens["resolucoes_edo"] += 1
        predicao = resolver_contexto(parametros, self.contexto)
        return self.penalidade if predicao is None else float(self._custo(predicao))

    def avaliar_lote(self, parametros):
        if self.arquivo_mlp is None:
            return np.asarray([self(theta) for theta in parametros])
        from mlp_mimo import prever

        parametros = np.asarray(parametros, dtype=float)
        validos = self._validos(parametros)
        custos = np.full(len(parametros), self.penalidade)
        if validos.any():
            predicoes = prever(self.arquivo_mlp, parametros[validos], self.dispositivo)
            self.contagens["inferencias_substituto"] += int(validos.sum())
            self.contagens["lotes_substituto"] += 1
            custos[validos] = self._custo(predicoes)
        return custos

    def validar_melhor(self, parametros, custo_busca):
        """Confere o vencedor com o integrador original e preserva as duas trajetórias."""
        if self.arquivo_mlp is None:
            return {"objetivo_numerico": custo_busca, "resolucoes_edo_validacao": 0}

        from mlp_mimo import prever

        aproximada = prever(self.arquivo_mlp, parametros, self.dispositivo)[0]
        numerica = resolver_contexto(parametros, self.contexto)
        return {
            "objetivo_substituto": custo_busca,
            "objetivo_numerico": self.penalidade if numerica is None else float(self._custo(numerica)),
            "trajetoria_substituto": aproximada if np.isfinite(aproximada).all() else None,
            "trajetoria_numerica_validacao": numerica,
            "resolucoes_edo_validacao": 1,
            "inferencias_substituto_validacao": 1,
            "validacao_numerica_ok": numerica is not None,
        }
