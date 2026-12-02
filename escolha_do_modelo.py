# Escolhendo o modelo pelo propósito
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
pd.set_option( "display.width" , 130)
pd.set_option( "display.max_columns" , 16)
CORES_INVERSORES = { "INV-01": "#257de0", "INV-03": "#f47230", "INV-05": "#00b894"}

#Lendo os dados da usina 
usina = pd.read_csv("usina_serra_azul_set2026.csv", parse_dates=["data_hora"])
print(usina.shape)
print(usina[["data_hora", "inversor", "irradiancia_poa_wm2", "temperatura_modulo_c",
 "potencia_ativa_kw", "pr_intervalo", "baixa_performance"]].head())



#Calculo da energia de cada intervalo de 15 min (0,25) em kwh
usina["energia_intervalo_kwh"] = usina["potencia_ativa_kw"] * 0.25
print("Energia total gerada (kwh): ", usina["energia_intervalo_kwh"].sum())

#Energia do mês (kwh) e produtividade(kwh/kWp) por inversor
retrato_inversores=usina.groupby("inversor").agg(potencia_instalada_kwp=("potencia_instalada_kwp", "first"),
energia_mes_kwh=("energia_intervalo_kwh", "sum"))
retrato_inversores["produtividade_kwh_kWp"] = (retrato_inversores["energia_mes_kwh"] / retrato_inversores["potencia_instalada_kwp"])
print("--Energia do mês (kwh) e produtividade(kwh/kWp) por inversor--")
print (retrato_inversores.round(2))

#Percentual (%) de baixa performance por hora no INV-03
inv03 = usina[usina["inversor"]=="INV-03"].copy()
inv03["hora"] = inv03["data_hora"].dt.hour
baixa_performance_por_hora = (inv03.groupby("hora")["baixa_performance"]
.agg(total_intervalos="count",
intervalos_baixa_performance="sum",
pct_baixa_performaqnce=lambda s: s.mean()*100,)
.round(2))
print("--Percentual (%) de baixa performance por hora no INV-03--")
print(baixa_performance_por_hora)

# Para cada coluna preditora, encontrar o limite com menor Gini ponderado e montar um ranking
def impureza_gini(rotulos_do_grupo):
    proporcoes = rotulos_do_grupo.value_counts(normalize=True)
    return 1 - (proporcoes ** 2).sum()


def gini_do_corte(coluna, limite):
    lado_esquerdo = usina.loc[usina[coluna] <= limite, "baixa_performance"]
    lado_direito = usina.loc[usina[coluna] > limite, "baixa_performance"]
    if len(lado_esquerdo) == 0 or len(lado_direito) == 0:
        return 1.0  # evita divisões vazias nos extremos
    peso_esquerdo = len(lado_esquerdo) / len(usina)
    return (
        peso_esquerdo * impureza_gini(lado_esquerdo)
        + (1 - peso_esquerdo) * impureza_gini(lado_direito)
    )


# Apenas colunas preditoras (sem vazamento: fora potencia_ativa_kw e pr_intervalo)
colunas_preditoras = [
    "irradiancia_poa_wm2",
    "temperatura_ambiente_c",
    "temperatura_modulo_c",
    "vento_ms",
    "hora_decimal",
    "potencia_instalada_kwp",
    "tensao_dc_v",
    "temperatura_interna_c",
    "isolamento_kohm",
    "frequencia_rede_hz",
]

gini_inicial = impureza_gini(usina["baixa_performance"])
resultados_ranking = []

for coluna in colunas_preditoras:
    # Testa 100 cortes candidatos distribuídos ao longo da coluna
    limites_candidatos = np.linspace(
        usina[coluna].quantile(0.01),
        usina[coluna].quantile(0.99),
        100,)
    melhor_gini = 1.0
    melhor_limite = None

    for limite in limites_candidatos:
        gini_atual = gini_do_corte(coluna, limite)
        if gini_atual < melhor_gini:
            melhor_gini = gini_atual
            melhor_limite = limite

    resultados_ranking.append(
        {
            "coluna": coluna,
            "melhor_limite": round(melhor_limite, 2),
            "gini_ponderado": round(melhor_gini, 4),
            "ganho_gini": round(gini_inicial - melhor_gini, 4),
        })

ranking_gini = (
    pd.DataFrame(resultados_ranking)
    .sort_values("gini_ponderado", ascending=True)
    .reset_index(drop=True))

print(f"\nGini inicial (grupo inteiro): {gini_inicial:.4f}")
print("--- Ranking das Colunas Preditoras pelo Menor Gini Ponderado ---")
print(ranking_gini)