import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from openai import OpenAI
from dotenv import load_dotenv
import os

# CONFIGURAÇÕES

load_dotenv()

client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)

MODELO_PATH = "modelo_diabetes.pkl"

# CARREGAR DATASET

print("Carregando dataset...")


df = pd.read_csv("diabetes.csv")

print(df.head())

# FEATURES E TARGET

X = df.drop("Outcome", axis=1)
y = df["Outcome"]

# DIVISÃO TREINO/TESTE

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# TREINAMENTO DO MODELO

print("Treinando modelo...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# MÉTRICAS

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, pred)
auc = roc_auc_score(y_test, proba)

print("\n===== MÉTRICAS =====")
print(f"Accuracy: {accuracy:.2f}")
print(f"AUC: {auc:.2f}")

# SALVAR MODELO

joblib.dump(model, MODELO_PATH)

print("Modelo salvo com sucesso!")

# FERRAMENTA 1
# PREVISÃO DO MODELO


def prever_modelo(dados: dict):

    entrada = pd.DataFrame([dados])

    probabilidade = model.predict_proba(entrada)[0][1]

    classificacao = (
        "ALTO RISCO"
        if probabilidade >= 0.5
        else "BAIXO RISCO"
    )

    return {
        "probabilidade": round(probabilidade * 100, 2),
        "classificacao": classificacao
    }

# FERRAMENTA 2
# BUSCA DE CONTEXTO


def buscar_contexto(query: str):

    contextos = {
        "glucose": "Níveis elevados de glicose aumentam significativamente o risco de diabetes tipo 2.",

        "bmi": "IMC elevado pode indicar obesidade, um dos principais fatores de risco para diabetes.",

        "age": "A idade pode aumentar o risco de desenvolvimento de diabetes tipo 2.",

        "insulin": "Alterações na insulina podem indicar resistência insulínica.",

        "bloodpressure": "Pressão arterial elevada pode estar associada a complicações metabólicas.",

        "pregnancies": "Histórico de múltiplas gestações pode influenciar alterações metabólicas."
    }

    return contextos.get(
        query.lower(),
        "Contexto médico não encontrado."
    )

# AGENTE REACT

def agente(pergunta_usuario: str, dados_paciente: dict, max_steps: int = 5):

    historico = []

    system_prompt = f"""
Você é um agente especialista em saúde preventiva.

Seu objetivo é:
1. Utilizar ferramentas para prever risco de diabetes.
2. Explicar os fatores de risco em linguagem simples.
3. Responder de forma acessível para agentes comunitários de saúde.

Você possui duas ferramentas:
- prever_modelo
- buscar_contexto

Sempre explique:
- nível de risco
- principais fatores encontrados
- recomendação preventiva

Limite máximo de passos: {max_steps}
"""

    for step in range(max_steps):

        print(f"\n===== STEP {step + 1} =====")

        # THOUGHT
        pensamento = f"Analisando dados da paciente para responder: {pergunta_usuario}"

        print("Thought:", pensamento)

        historico.append({
            "step": step + 1,
            "thought": pensamento
        })

        # ACTION
        print("Action: prever_modelo")

        resultado_modelo = prever_modelo(dados_paciente)

        print("Observation:", resultado_modelo)

        fatores = []

        if dados_paciente["Glucose"] > 140:
            fatores.append(buscar_contexto("glucose"))

        if dados_paciente["BMI"] > 30:
            fatores.append(buscar_contexto("bmi"))

        if dados_paciente["Age"] > 45:
            fatores.append(buscar_contexto("age"))

        if dados_paciente["BloodPressure"] > 80:
            fatores.append(buscar_contexto("bloodpressure"))

        contexto_final = "\n".join(fatores)

        prompt_final = f"""
Pergunta do usuário:
{pergunta_usuario}

Resultado do modelo:
{resultado_modelo}

Contexto médico:
{contexto_final}

Explique os resultados de forma simples para um agente comunitário de saúde.
Fale:
- risco da paciente
- fatores importantes
- recomendação preventiva
"""

        resposta = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    "role": "user",
                    "content": prompt_final
                }
            ]
        )

        return resposta.choices[0].message.content

    return "Limite de passos atingido."


# TESTE DO AGENTE

paciente = {
    "Pregnancies": 6,
    "Glucose": 170,
    "BloodPressure": 92,
    "SkinThickness": 35,
    "Insulin": 180,
    "BMI": 36.5,
    "DiabetesPedigreeFunction": 0.8,
    "Age": 52
}

pergunta = "Qual o risco dessa paciente desenvolver diabetes tipo 2?"

resposta_final = agente(
    pergunta_usuario=pergunta,
    dados_paciente=paciente
)

print("\n===== RESPOSTA FINAL DO AGENTE =====")
print(resposta_final)