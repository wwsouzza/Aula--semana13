# Bibliotecas a serem utilizadas
from collections import Counter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# Arquivos a serem utilizados 
usina = pd.read_csv("usina_serra_azul_set2026.csv", parse_dates=["data_hora"])
previsao_tempo = pd.read_csv("previsao_tempo_2026-10-01.csv")

# SEPARANDO ATRIBUTOS E RÓTULO
colunas_preditoras = ["irradiancia_poa_wm2", "temperatura_ambiente_c", "temperatura_modulo_c", "vento_ms",
 "hora_decimal", "potencia_instalada_kwp", "tensao_dc_v", "frequencia_rede_hz"]
colunas_proibidas = ["potencia_ativa_kw", "pr_intervalo"]
atributos = usina[colunas_preditoras]
rotulos = usina["baixa_performance"]
print("atributos:", atributos.shape, "| rotulos:", rotulos.shape)
print("Fora do modelo (carregam a própria geração):", colunas_proibidas)

# Treino e ts=este com stratify para manter a proporção de classes
atributos_treino, atributos_teste, rotulos_treino, rotulos_teste = train_test_split(atributos, rotulos, test_size=0.25, random_state=42, stratify=rotulos
)
print("Treino:", atributos_treino.shape, "| Teste:", atributos_teste.shape)
print("Primeiros índices do teste:", list(atributos_teste.index[:6]))

#KNN dentro de um pi´peline com StandardScaler para normalizar os dados
modelo_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=9))
modelo_knn.fit(atributos_treino, rotulos_treino)
print(modelo_knn)
etapa_knn = modelo_knn.named_steps["kneighborsclassifier"]
print("Intervalos guardados na memória do KNN:", etapa_knn.n_samples_fit_)
print("Classes que ele conhece:", etapa_knn.classes_.tolist())

# Prevendo para o conjunto de teste e obtendo as probabilidades de baixa performance
previsoes_knn = modelo_knn.predict(atributos_teste)
probabilidades_knn = modelo_knn.predict_proba(atributos_teste)[:, 1]
amostra_teste = pd.DataFrame({ "inversor" : usina.loc[atributos_teste.index, "inversor" ],
 "real": rotulos_teste, "previsto_knn" : previsoes_knn,
"prob_baixa_perf" : probabilidades_knn})
print(pd.concat([amostra_teste[amostra_teste[ "real"] == 0].head(4),
amostra_teste[amostra_teste[ "real"] == 1].head(4)]))

# Treinando o modelo de árvore de decisão para classificação
modelo_arvore = DecisionTreeClassifier(max_depth=8, random_state=42)
modelo_arvore.fit(atributos_treino, rotulos_treino)
print(modelo_arvore)
print("Profundidade:", modelo_arvore.get_depth(), "| Folhas:", modelo_arvore.get_n_leaves())
print("Previsões para os 8 primeiros do teste:", modelo_arvore.predict(atributos_teste.iloc[:8]).tolist())


# Importância das colunas preditoras no modelo de árvore de decisão
importancias = pd.Series(modelo_arvore.feature_importances_,
index=colunas_preditoras).sort_values(ascending=False)
print(importancias.round(3))

# Separando os dados de clima para regressão
colunas_clima = ["irradiancia_poa_wm2", "temperatura_ambiente_c", "temperatura_modulo_c", "vento_ms",
 "hora_decimal", "potencia_instalada_kwp"]
clima_treino, clima_teste, potencia_treino, potencia_teste = train_test_split(
 usina[colunas_clima], usina["potencia_ativa_kw"], test_size=0.25, random_state=42
)
print("Treino:", clima_treino.shape, "| Teste:", clima_teste.shape)
print("Sem stratify: o alvo é um número, não uma classe.")

# Treinando os modelos de regressão KNN e Árvore de Decisão
regressor_knn = make_pipeline(StandardScaler(),
KNeighborsRegressor(n_neighbors= 9)).fit(clima_treino, potencia_treino)
regressor_arvore = DecisionTreeRegressor(max_depth= 8, random_state= 42).fit(clima_treino,
potencia_treino)
comparacao_regressao = pd.DataFrame({
 "inversor" : usina.loc[clima_teste.index[: 6], "inversor" ],
 "irradiancia" : clima_teste[ "irradiancia_poa_wm2" ].iloc[:6],
 "real_kw": potencia_teste.iloc[: 6],
 "knn_kw": regressor_knn.predict(clima_teste.iloc[: 6]).round(2),
 "arvore_kw" : regressor_arvore.predict(clima_teste.iloc[: 6]).round(2),
})
print(comparacao_regressao)

# Obter a potência instalada (kWp) de cada inversor automaticamente
capacidades = (usina.groupby("inversor")["potencia_instalada_kwp"].first()
.sort_index()
)

resultados_energia = []

# Calculando a energia esperada para cada inversor no dia 01/10/2026 usando os dois modelos
for inversor, kwp in capacidades.items():
    entrada_amanha = previsao_tempo.assign(potencia_instalada_kwp=kwp)[colunas_clima]

    potencia_knn_kw = regressor_knn.predict(entrada_amanha)
    potencia_arvore_kw = regressor_arvore.predict(entrada_amanha)

    energia_knn_kwh = potencia_knn_kw.sum() * 0.25
    energia_arvore_kwh = potencia_arvore_kw.sum() * 0.25

    resultados_energia.append(
        {   "inversor": inversor,
            "potencia_instalada_kwp": kwp,
            "energia_knn_kwh": round(energia_knn_kwh, 1),
            "energia_arvore_kwh": round(energia_arvore_kwh, 1),
            "diferenca_kwh": round(energia_arvore_kwh - energia_knn_kwh, 1),
        })

df_energia_modelos = pd.DataFrame(resultados_energia)

print("\n--- Energia Esperada no Dia (01/10/2026) por Inversor: KNN vs. Árvore ---")
print(df_energia_modelos.to_string(index=False))

print(f"\nTotal Usina -> KNN: {df_energia_modelos['energia_knn_kwh'].sum():.1f} kWh |"
f"Árvore: {df_energia_modelos['energia_arvore_kwh'].sum():.1f} kWh")