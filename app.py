import aiohttp
from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import torch.nn.functional as F
import io

app = FastAPI(title="CityFix - AI Image Classifier (form-data version)")

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.3

# Загружаем модель
model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
processor = CLIPProcessor.from_pretrained(MODEL_NAME)

CATEGORIES = [
    ("road_problem", "A photo of a damaged road or pothole"),
    ("lamp_problem", "A photo of a broken or non-working street light"),
    ("garbage_problem", "A photo showing garbage or trash on the street"),
    ("graffiti", "A photo with graffiti or vandalism"),
    ("other", "A random photo not related to city problems"),
]

def classify_image(image: Image.Image):
    texts = [c[1] for c in CATEGORIES]
    inputs = processor(text=texts, images=image, return_tensors="pt", padding=True).to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        image_emb = F.normalize(outputs.image_embeds, p=2, dim=-1)
        text_emb = F.normalize(outputs.text_embeds, p=2, dim=-1)
        sims = (image_emb @ text_emb.T)[0]
        probs = F.softmax(sims * 20, dim=0)
        idx = torch.argmax(probs).item()
        return {
            "category": CATEGORIES[idx][0],
            "confidence": float(probs[idx].cpu().numpy())
        }

@app.post("/classify")
async def classify_endpoint(
    file: UploadFile = File(...),
    callback_url: str = Form(...)
):
    """
    Принимает изображение через form-data (multipart/form-data)
    и callback_url для отправки результата.
    """
    try:
        # Читаем байты и конвертируем в Pillow Image
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        # Классификация
        result = classify_image(image)
        category = result["category"] if result["confidence"] >= THRESHOLD else "not_suitable"
        payload = {"category": category, "confidence": result["confidence"]}

        # Отправляем обратно в callback_url
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(callback_url, json=payload) as resp:
                    print(f"Callback sent to {callback_url}, status={resp.status}")
        except Exception as e:
            print(f"Failed to send callback: {e}")

        return JSONResponse({"status": "ok", "result": payload})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    return {"status": "running", "device": DEVICE}
