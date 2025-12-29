from flask import Flask, request, render_template_string
from services.ai_service import train_model, predict_sentiment
from utils.json_loader import load_json

app = Flask(__name__)

# Load data training dari JSON
train_data = load_json("data/train.json")
model = train_model(train_data)

HTML = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="UTF-8">
  <title>Sentiment AI</title>
  <style>
    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, #667eea, #764ba2);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
    }

    .card {
      background: #ffffff;
      width: 420px;
      padding: 25px;
      border-radius: 12px;
      box-shadow: 0 15px 30px rgba(0,0,0,0.15);
      animation: fadeIn 0.6s ease-in-out;
    }

    h2 {
      text-align: center;
      margin-bottom: 20px;
      color: #333;
    }

    textarea {
      width: 100%;
      height: 100px;
      padding: 12px;
      border-radius: 8px;
      border: 1px solid #ccc;
      resize: none;
      font-size: 14px;
    }

    textarea:focus {
      outline: none;
      border-color: #667eea;
    }

    button {
      width: 100%;
      margin-top: 15px;
      padding: 12px;
      background: #667eea;
      color: white;
      font-size: 15px;
      border: none;
      border-radius: 8px;
      cursor: pointer;
      transition: background 0.3s;
    }

    button:hover {
      background: #5563c1;
    }

    .result {
      margin-top: 20px;
      padding: 15px;
      border-radius: 8px;
      text-align: center;
      font-weight: bold;
      font-size: 16px;
    }

    .positive {
      background: #e6fffa;
      color: #0f766e;
    }

    .negative {
      background: #fee2e2;
      color: #991b1b;
    }

    @keyframes fadeIn {
      from { opacity: 0; transform: translateY(15px); }
      to { opacity: 1; transform: translateY(0); }
    }

    footer {
      text-align: center;
      margin-top: 15px;
      font-size: 12px;
      color: #777;
    }
  </style>
</head>
<body>

  <div class="card">
    <h2>🍽️ Analisis Sentimen Review Makanan</h2>

    <form method="post">
      <textarea name="review" placeholder="Contoh: makanannya enak dan pelayanannya cepat"></textarea>
      <button type="submit">🔍 Analisis Sentimen</button>
    </form>

    {% if result %}
      <div class="result {{ result }}">
        {% if result == 'positive' %}
          😊 Sentimen Positif
        {% else %}
          😠 Sentimen Negatif
        {% endif %}
      </div>
    {% endif %}

    <footer>
      Sistem AI • Machine Learning • JSON
    </footer>
  </div>

</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        review = request.form["review"]
        result = predict_sentiment(model, review)
    return render_template_string(HTML, result=result)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=True)
