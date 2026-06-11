from flask import Flask, render_template, request, session, jsonify
import joblib
import pandas as pd
from llama_cpp import Llama

app = Flask(__name__)
app.secret_key = "supersecret"

model = joblib.load("mental_health_model.pkl")
label_encoders = joblib.load("label_encoders.pkl")
target_encoder = joblib.load("target_encoder.pkl")
features = joblib.load("features.pkl")

llm = Llama(
    model_path="tinyllama-1.1b-chat-v1.0.Q2_K.gguf",
    n_ctx=1024,
    n_threads=8,
    verbose=False
)

questions = [
    "What is your gender?",
    "Which country do you live in?",
    "What is your occupation?",
    "Are you self-employed? (Yes/No)",
    "Family history of mental illness? (Yes/No)",
    "Have you taken mental health treatment? (Yes/No)",
    "How many days do you stay indoors?",
    "Is your stress increasing? (Yes/No)",
    "Changes in daily habits? (Yes/No)",
    "Past mental health issues? (Yes/No)",
    "Mood swings level? (Low/Medium/High)",
    "Difficulty coping? (Yes/No)",
    "Lost interest in work? (Yes/No)",
    "Feeling socially withdrawn? (Yes/No)",
    "Comfortable discussing mental health? (Yes/No/Maybe)"
]

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message", "").strip()
    session_id = request.json.get("session_id")

    if "session_id" not in session or session["session_id"] != session_id:
        session["session_id"] = session_id
        session["answers"] = []
        session["q_index"] = 0

    if session["q_index"] < len(questions):
        session["answers"].append(user_input)
        session["q_index"] += 1

    if session["q_index"] < len(questions):
        return jsonify({
            "type": "question",
            "text": questions[session["q_index"]]
        })

    df = pd.DataFrame([session["answers"]], columns=features)

    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = df[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

    df = df[features]

    pred = model.predict(df)[0]
    care_label = target_encoder.inverse_transform([pred])[0]
    qa_summary = ""
    for q, a in zip(questions, session["answers"]):
        qa_summary += f"- {q} Answer: {a}\n"

    prompt = f"""
    You are a compassionate and supportive mental health assistant.
    You do NOT diagnose illnesses or replace a therapist.
    You provide emotional support and practical coping advice.

    Below is a mental health screening and user responses:

    User Responses:
    {qa_summary}

    Based on this information:
    - Speak kindly and respectfully
    - Acknowledge the user's feelings
    - Give simple, practical mental health advice
    - Suggest healthy coping strategies
    - Encourage seeking professional help if needed
    - Keep the response short and supportive
    """
    print(prompt)


    response = llm(
        prompt,
        max_tokens=180,
        temperature=0.7,
        top_p=0.9,
        repeat_penalty=1.1
    )


    reply = response["choices"][0]["text"].strip()

    return jsonify({
        "type": "result",
        "prediction": care_label,
        "text": reply
    })

if __name__ == "__main__":
    app.run(debug=True)
