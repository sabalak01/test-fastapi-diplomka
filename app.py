import io
import aiohttp
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import torch
import torch.nn.functional as F

app = FastAPI(title="CityFix - Minimal AI Classifier")

MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
THRESHOLD = 0.3

# --- Safe model loading ---
try:
    print("🔄 Loading CLIP model...")
    model = CLIPModel.from_pretrained(MODEL_NAME, use_safetensors=True).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    print(f"✅ Model loaded successfully on {DEVICE.upper()}")
except Exception as e:
    print(f"⚠️ Warning: Failed to load CLIP model safely: {e}")
    print("   Trying fallback load method...")
    try:
        model = CLIPModel.from_pretrained(MODEL_NAME).to(DEVICE)
        processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        print("✅ Fallback model load successful")
    except Exception as inner_e:
        print(f"❌ Model failed to load completely: {inner_e}")
        model = None
        processor = None


CATEGORIES = [
    ("road_problem", "A photo of a damaged road or pothole"),
    ("lamp_problem", "A photo of a broken or non-working street light"),
    ("garbage_problem", "A photo showing garbage or trash on the street"),
    ("graffiti", "A photo with graffiti or vandalism"),
    ("other", "A random photo not related to city problems"),
]

# --- helper: download image ---
async def download_image(image_url: str) -> Image.Image:
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(image_url) as resp:
                if resp.status != 200:
                    raise Exception(f"Can't download image, status: {resp.status}")
                content = await resp.read()
                return Image.open(io.BytesIO(content)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Image download failed: {e}")

# --- helper: classify image ---
def classify_image(image: Image.Image):
    if not model or not processor:
        raise HTTPException(status_code=500, detail="Model not loaded. Restart server with internet connection.")
    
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

# --- main endpoint ---
@app.post("/classify")
async def classify_endpoint(request: Request):
    """
    Принимает image_url и callback_url
    Работает и с form-data, и с JSON.
    """
    try:
        # Определяем тип данных
        if request.headers.get("content-type", "").startswith("application/json"):
            data = await request.json()
            image_url = data.get("image_url")
            callback_url = data.get("callback_url")
        else:
            form = await request.form()
            image_url = form.get("image_url")
            callback_url = form.get("callback_url")

        if not image_url or not callback_url:
            raise HTTPException(status_code=400, detail="Missing image_url or callback_url")

        image = await download_image(image_url)
        result = classify_image(image)

        category = result["category"] if result["confidence"] >= THRESHOLD else "not_suitable"
        payload = {"category": category, "confidence": result["confidence"]}

        # Отправляем обратно на Spring callback
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(callback_url, json=payload) as resp:
                    print(f"📤 Sent result to {callback_url}, status={resp.status}")
        except Exception as e:
            print(f"⚠️ Failed to send callback: {e}")

        return JSONResponse({"status": "ok", "result": payload})

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health():
    model_status = "loaded" if model else "not_loaded"
    return {"status": "running", "device": DEVICE, "model": model_status}
