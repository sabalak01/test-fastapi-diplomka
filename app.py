from flask import Flask, request, jsonify
import requests
import os

app = Flask(__name__)

# Временная папка для сохранения полученных фото
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/upload", methods=["POST"])
def upload_photo():
    try:
        # Проверяем, есть ли файл в запросе
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
        
        file = request.files['file']
        callback_url = request.form.get('callback_url')

        if not file or file.filename == '':
            return jsonify({"error": "No selected file"}), 400
        
        if not callback_url:
            return jsonify({"error": "Missing callback_url"}), 400

        # Сохраняем файл временно
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        file.save(file_path)

        # 🧠 Здесь можно вставить свою логику классификации
        # Например, пока просто возвращаем фейковую категорию
        category = "cat" if "cat" in file.filename.lower() else "unknown"

        # 📤 Отправляем результат обратно на callback URL
        result = {"category": category}
        requests.post(callback_url, json=result)

        return jsonify({"status": "success", "category": category})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True)
