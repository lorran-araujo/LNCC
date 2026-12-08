"""Gere a base, treine a MLP ou avalie o checkpoint, uma etapa por comando."""
import argparse
import json
from pathlib import Path

from base_substituto import contexto_direto, gerar_base


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pasta", type=Path, help="Diretório compartilhado pelas três etapas.")
    etapa = parser.add_subparsers(dest="etapa", required=True)
    gerar = etapa.add_parser("gerar")
    gerar.add_argument("--simulacoes", type=int, default=5000)
    gerar.add_argument("--seed", type=int, default=7400)
    gerar.add_argument("--n-jobs", type=int, default=-1)
    treino = etapa.add_parser("treinar")
    treino.add_argument("--ocultas", type=int, nargs="+", default=[128, 256, 128])
    treino.add_argument("--ativacao", choices=["silu", "tanh"], default="silu")
    treino.add_argument("--lr", type=float, default=0.001)
    treino.add_argument("--otimizador", choices=["adam", "adamw"], default="adam")
    treino.add_argument("--perda", choices=["mse", "mae"], default="mse")
    treino.add_argument("--batch-size", type=int, default=128)
    treino.add_argument("--epocas", type=int, default=1000)
    treino.add_argument("--paciencia", type=int, default=50)
    treino.add_argument("--seed", type=int, default=7500)
    treino.add_argument("--dispositivo", default="cpu")
    teste = etapa.add_parser("avaliar")
    teste.add_argument("--dispositivo", default="cpu")
    teste.add_argument("--amostras-tempo", type=int, default=32)
    args = parser.parse_args()

    if args.etapa == "gerar":
        from configuracao_notebook import carregar_codigo

        ambiente = carregar_codigo()
        contexto = contexto_direto(
            ambiente["LIMITES"], ambiente["CONFIG_DADOS"]["t_span"], ambiente["y0"],
            ambiente["t_obs"], ambiente["CONFIG_INVERSAO"],
        )
        resultado = gerar_base(args.pasta, contexto, args.simulacoes, args.seed, args.n_jobs)
    elif args.etapa == "treinar":
        from mlp_mimo import treinar

        modelo = treinar(args.pasta, ocultas=args.ocultas, ativacao=args.ativacao, lr=args.lr,
                       batch_size=args.batch_size, epocas=args.epocas, paciencia=args.paciencia,
                       semente=args.seed, dispositivo=args.dispositivo,
                       otimizador_nome=args.otimizador, perda_nome=args.perda)
        resultado = {chave: modelo[chave] for chave in (
            "melhor_epoca", "perda_validacao", "tempo_treino_segundos",
        )}
    else:
        from avaliar_substituto import avaliar

        resultado = avaliar(args.pasta, args.dispositivo, args.amostras_tempo)
    print(json.dumps(resultado, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
