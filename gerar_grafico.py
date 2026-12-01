"""Consolida os JSONs diários e gera 3 gráficos analíticos para o artigo."""

import json
from collections import Counter, defaultdict
from pathlib import Path
import matplotlib.pyplot as plt

PASTA_RESULTADOS = Path("resultados")

CLASSES = ("favoravel", "contrario", "neutro")
ROTULOS = {
    "favoravel": "Favorável",
    "contrario": "Contrário",
    "neutro": "Neutro",
    "indeterminado": "Indeterminado",
}
CORES = {
    "favoravel": "#2e7d32",
    "contrario": "#c62828",
    "neutro": "#546e7a",
    "indeterminado": "#ef6c00",
}


def carregar_json(caminho, padrao):
    if not caminho.exists():
        return padrao
    try:
        return json.loads(caminho.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return padrao


def gerar_grafico_temporal(por_dia, alvo):
    dias = sorted(por_dia.keys())
    fig, ax = plt.subplots(figsize=(10, 5.5))

    base = [0] * len(dias)
    for classe in CLASSES:
        valores = [por_dia[d][classe] for d in dias]
        barras = ax.bar(
            dias,
            valores,
            bottom=base,
            width=0.48,
            label=ROTULOS[classe],
            color=CORES[classe],
            edgecolor="white",
            linewidth=1,
        )
        for idx, (barra, val) in enumerate(zip(barras, valores)):
            if val > 0:
                total_dia = sum(por_dia[dias[idx]].values())
                pct = (val / total_dia * 100) if total_dia else 0
                ax.text(
                    barra.get_x() + barra.get_width() / 2,
                    base[idx] + val / 2,
                    f"{val} ({pct:.0f}%)",
                    ha="center",
                    va="center",
                    color="white",
                    fontweight="bold",
                    fontsize=10,
                )
        base = [b + v for b, v in zip(base, valores)]

    titulo = "Evolução Diária do Posicionamento (Stance Detection)"
    if alvo:
        titulo += f"\nAlvo: {alvo}"

    ax.set_title(titulo, fontsize=12, pad=14)
    ax.set_xlabel("Data da Coleta")
    ax.set_ylabel("Quantidade de Notícias Validadas")
    ax.set_ylim(0, max(base + [1]) + 1.5)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    plt.tight_layout()
    saida = Path("grafico_1_evolucao_temporal.png")
    plt.savefig(saida, dpi=150)
    plt.close(fig)
    print(f"[OK] Gerado: {saida.resolve()}")


def gerar_grafico_fontes(por_fonte):
    fontes = ["google_news", "bing_news"]
    nomes_fontes = ["Google News", "Bing News"]
    categorias = ("favoravel", "contrario", "neutro", "indeterminado")

    x = list(range(len(fontes)))
    largura = 0.18
    deslocamentos = [-1.5 * largura, -0.5 * largura, 0.5 * largura, 1.5 * largura]

    fig, ax = plt.subplots(figsize=(9, 5))

    max_val = 1
    for cat, offset in zip(categorias, deslocamentos):
        valores = [por_fonte[f][cat] for f in fontes]
        max_val = max(max_val, max(valores))
        posicoes = [pos + offset for pos in x]
        barras = ax.bar(
            posicoes,
            valores,
            width=largura,
            label=ROTULOS[cat],
            color=CORES[cat],
        )
        for barra, val in zip(barras, valores):
            ax.text(
                barra.get_x() + barra.get_width() / 2,
                val + 0.15,
                str(val),
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    ax.set_title("Distribuição de Posicionamento por Agregador de Notícias", fontsize=12, pad=14)
    ax.set_xticks(x)
    ax.set_xticklabels(nomes_fontes, fontsize=11)
    ax.set_ylabel("Quantidade de Notícias Validada")
    ax.set_ylim(0, max_val + 2)
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=True)

    plt.tight_layout()
    saida = Path("grafico_2_comparativo_fontes.png")
    plt.savefig(saida, dpi=150)
    plt.close(fig)
    print(f"[OK] Gerado: {saida.resolve()}")


def gerar_grafico_funil(totais_funil):
    etapas = [
        "1. Candidatos avaliados (RSS)",
        "2. Artigos inéditos extraídos",
        "3. Classificações validadas (IA)",
    ]
    valores = [
        totais_funil["candidatos"],
        totais_funil["extraidos"],
        totais_funil["validados"],
    ]
    cores_funil = ["#1565c0", "#00838f", "#2e7d32"]

    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    y_pos = list(range(len(etapas)))
    barras = ax.barh(y_pos, valores, color=cores_funil, height=0.52)

    base_total = valores[0] if valores[0] > 0 else 1
    for barra, val in zip(barras, valores):
        pct = val / base_total * 100
        ax.text(
            val + max(valores + [1]) * 0.02,
            barra.get_y() + barra.get_height() / 2,
            f"{val} ({pct:.1f}%)",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(etapas, fontsize=10.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(valores + [1]) * 1.22)
    ax.set_xlabel("Quantidade Acumulada de Itens")
    ax.set_title("Funil de Coleta, Extração e Validação Literal do Pipeline", fontsize=12, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    saida = Path("grafico_3_funil_pipeline.png")
    plt.savefig(saida, dpi=150)
    plt.close(fig)
    print(f"[OK] Gerado: {saida.resolve()}")


def main():
    arquivos = sorted(PASTA_RESULTADOS.glob("*/classificacoes.json"))
    if not arquivos:
        print("Nenhum arquivo classificacoes.json encontrado em 'resultados/'.")
        return

    por_dia = defaultdict(lambda: Counter())
    por_fonte = defaultdict(lambda: Counter())
    totais_funil = Counter()
    alvo = ""

    for arquivo in arquivos:
        pasta_execucao = arquivo.parent
        dados = carregar_json(arquivo, {})
        artigos = carregar_json(pasta_execucao / "artigos.json", [])
        diagnostico = carregar_json(pasta_execucao / "diagnostico.json", {})

        dia = dados.get("data_coleta") or (
            f"{pasta_execucao.name[:4]}-{pasta_execucao.name[4:6]}-{pasta_execucao.name[6:8]}"
        )
        alvo = dados.get("alvo", alvo)

        contagens = dados.get("metricas", {}).get("contagens", {})
        for classe in CLASSES:
            por_dia[dia][classe] += contagens.get(classe, 0)

        origem_por_id = {a.get("id"): a.get("origem", "desconhecida") for a in artigos}
        validas = dados.get("classificacoes_validadas", [])
        for item in validas:
            origem = origem_por_id.get(item.get("id"), "desconhecida")
            pos = item.get("posicionamento", "indeterminado")
            por_fonte[origem][pos] += 1

        totais_funil["candidatos"] += (
            diagnostico.get("candidatos_google_news", 0)
            + diagnostico.get("candidatos_bing_news", 0)
        )
        totais_funil["extraidos"] += len(artigos)
        totais_funil["validados"] += len(validas)

    gerar_grafico_temporal(por_dia, alvo)
    gerar_grafico_fontes(por_fonte)
    gerar_grafico_funil(totais_funil)


if __name__ == "__main__":
    main()