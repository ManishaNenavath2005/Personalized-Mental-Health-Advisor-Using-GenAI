# Personalized Mental Health Advisor Using Generative AI

## Overview

Personalized Mental Health Advisor is an AI-powered web application designed to provide emotional support and preliminary mental health guidance. The system combines Machine Learning and Generative AI to analyze user responses and generate personalized coping strategies in a supportive and non-judgmental manner.

This project aims to improve accessibility to mental health support by providing timely assistance and encouraging users to seek professional help when required.

---

## Features

- AI-based mental health risk assessment
- Personalized coping strategies
- Generative AI-based empathetic responses
- Interactive questionnaire system
- User-friendly web interface
- Ethical and non-diagnostic guidance
- Real-time conversational support

---

## Technologies Used

### Programming Language
- Python

### Framework
- Flask

### Machine Learning
- XGBoost Classifier
- Scikit-learn

### Generative AI
- TinyLlama

### Libraries
- Pandas
- Joblib
- NumPy
- llama-cpp-python

### Frontend
- HTML
- CSS
- JavaScript

---

## Project Workflow

1. User answers mental health-related questions.
2. User responses are preprocessed and encoded.
3. The trained XGBoost model predicts potential mental health concerns.
4. Generative AI produces supportive and context-aware responses.
5. The system provides personalized coping strategies and encourages professional consultation when necessary.

---

## Folder Structure

```
Personalized-Mental-Health-Advisor-Using-GenAI
│
├── static/
├── templates/
├── app.py
├── chatbot.py
├── train.py
├── predict.py
├── dataset.csv
├── features.pkl
├── label_encoders.pkl
├── mental_health_model.pkl
├── target_encoder.pkl
├── requirements.txt
└── README.md
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/Personalized-Mental-Health-Advisor-Using-GenAI.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python app.py
```

---

## Future Enhancements

- Voice-based interaction
- Multilingual support
- Mobile application development
- Integration with healthcare professionals
- Enhanced AI models for improved personalization

---

## Disclaimer

This system is intended for educational and supportive purposes only. It does not diagnose mental illnesses or replace professional medical advice. Users are encouraged to consult qualified healthcare professionals when necessary.

---

## Author

**Your Name**

B.Tech Computer Science and Engineering

Final Year Project
