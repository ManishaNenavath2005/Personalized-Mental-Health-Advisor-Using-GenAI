import joblib
import pandas as pd
import threading
import time
from tqdm import tqdm
from llama_cpp import Llama

model = joblib.load("mental_health_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")
features = joblib.load("features.pkl")

llm = Llama(
    model_path="llama3-8b-instruct-Q5_K_M.gguf",
    n_ctx=4096,
    n_threads=8,
    verbose=False
)

questions = {
    "Gender": "What is your gender?",
    "Country": "Which country do you live in?",
    "Occupation": "What is your occupation?",
    "self_employed": "Are you self-employed? (Yes/No)",
    "family_history": "Family history of mental illness? (Yes/No)",
    "treatment": "Have you taken mental health treatment? (Yes/No)",
    "Days_Indoors": "How many days do you stay indoors?",
    "Growing_Stress": "Is your stress increasing? (Yes/No)",
    "Changes_Habits": "Changes in daily habits? (Yes/No)",
    "Mental_Health_History": "Past mental health issues? (Yes/No)",
    "Mood_Swings": "Mood swings level? (Low/Medium/High)",
    "Coping_Struggles": "Difficulty coping? (Yes/No)",
    "Work_Interest": "Lost interest in work? (Yes/No)",
    "Social_Weakness": "Feeling socially withdrawn? (Yes/No)",
    "mental_health_interview": "Comfortable discussing mental health? (Yes/No/Maybe)"
}

print("\nMental Health Chatbot (LLaMA-3)\n")

user_data = {}
for feature in features:
    ans = input(questions.get(feature, feature) + "\n> ").strip()
    user_data[feature] = ans

df = pd.DataFrame([user_data])

for col, le in label_encoders.items():
    if col in df.columns:
        if df[col].iloc[0] in le.classes_:
            df[col] = le.transform(df[col])
        else:
            df[col] = 0

df = df[features]

pred = model.predict(df)[0]
care_label = target_encoder.inverse_transform([pred])[0]

print("\nPrediction Result:")
print("Care option:", care_label)

def loading_bar(stop_event):
    with tqdm(total=100, desc="LLaMA thinking", bar_format="{l_bar}{bar}|", leave=False) as pbar:
        while not stop_event.is_set():
            time.sleep(0.2)
            pbar.update(1)
            if pbar.n >= 100:
                pbar.n = 0
                pbar.refresh()

prompt = f"""
<|begin_of_text|>
<|system|>
You are a compassionate mental health chatbot.
You do not diagnose medical conditions.
You provide emotional support and simple coping advice.
<|end_of_system|>

<|user|>
Mental health screening result: {care_label}

Please respond kindly, encouragingly, and briefly.
Offer practical coping strategies.
<|end_of_user|>

<|assistant|>
"""

stop_event = threading.Event()
loader = threading.Thread(target=loading_bar, args=(stop_event,))
loader.start()

response = llm(
    prompt,
    max_tokens=200,
    temperature=0.8,
    top_p=0.95,
    repeat_penalty=1.1,
    seed=-1
)

stop_event.set()
loader.join()

reply = response["choices"][0]["text"].strip()

print("\nChatbot Response:\n")
print(reply)
