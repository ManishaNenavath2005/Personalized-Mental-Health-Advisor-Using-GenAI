const chatBox = document.getElementById("chat-box");
const userInput = document.getElementById("user-input");

const session_id = Math.random().toString(36).substring(2);

function appendMessage(text, className) {
    const div = document.createElement("div");
    div.textContent = text;
    div.className = `message ${className}`;
    chatBox.appendChild(div);
    chatBox.scrollTop = chatBox.scrollHeight;
}

appendMessage("Hello! Let's start the mental health screening.", "bot-msg");
fetchNextQuestion("");

userInput.addEventListener("keypress", function(e) {
    if (e.key === "Enter" && userInput.value.trim() !== "") {
        const msg = userInput.value.trim();
        appendMessage(msg, "user-msg");
        fetchNextQuestion(msg);
        userInput.value = "";
    }
});

function fetchNextQuestion(message) {
    fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
            session_id: session_id,
            message: message
        })
    })
    .then(res => res.json())
    .then(data => {
        if (data.type === "question") {
            appendMessage(data.text, "bot-msg");
        } else if (data.type === "result") {
            appendMessage("Prediction: " + data.prediction, "bot-msg");
            appendMessage(data.text, "bot-msg");
            userInput.disabled = true;
            userInput.placeholder = "Screening complete. Refresh to start over.";
        }
    });
}
