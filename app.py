from services.ai_service import train_model, predict_sentiment
from utils.json_loader import load_json, save_json

train_data = load_json("data/train.json")
model = train_model(train_data)

review = input("Masukkan review makanan: ")
result = predict_sentiment(model, review)

print("\n=== HASIL ANALISIS AI ===")
print("Review   :", review)
print("Sentimen :", result)

save_json("data/output.json", {
    "review": review,
    "sentiment": result
})
