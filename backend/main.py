from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
from uuid import uuid4

from src.prediction.predict import predict_animal
from src.prediction.predict_general import predict_general_animal


app = FastAPI(
    title="AI-Based Animal Classification System",
    description="Automatic Buffalo, Cattle and General Animal Classification API",
    version="2.1"
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

NON_ANIMAL_MESSAGE = (
    "Not an animal image or no matching animal found"
)

app.mount(
    "/static",
    StaticFiles(directory=str(FRONTEND_DIR)),
    name="static"
)


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "message": "Animal Classification API is running",
        "version": "2.1"
    }


@app.get("/app")
def frontend():
    return FileResponse(FRONTEND_DIR / "index.html")


async def save_uploaded_image(file: UploadFile):
    extension = Path(file.filename or "").suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, JPEG, PNG and WEBP images are allowed."
        )

    image_data = await file.read()

    if not image_data:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    if len(image_data) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Maximum image size is 10 MB."
        )

    file_path = UPLOAD_DIR / f"{uuid4().hex}{extension}"
    file_path.write_bytes(image_data)

    return file_path


@app.post("/predict")
async def predict_buffalo_cattle(file: UploadFile = File(...)):
    file_path = await save_uploaded_image(file)

    try:
        label, confidence = predict_animal(str(file_path))

        return {
            "model": "Buffalo-Cattle",
            "prediction": label,
            "confidence": round(float(confidence) * 100, 2)
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

    finally:
        await file.close()


@app.post("/predict/general")
async def predict_general(file: UploadFile = File(...)):
    file_path = await save_uploaded_image(file)

    try:
        label, confidence = predict_general_animal(str(file_path))

        return {
            "model": "General Animal",
            "prediction": label,
            "confidence": round(float(confidence) * 100, 2)
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

    finally:
        await file.close()


@app.post("/predict/auto")
async def predict_auto(file: UploadFile = File(...)):
    file_path = await save_uploaded_image(file)

    try:
        # Step 1: General model checks the uploaded image
        general_label, general_confidence = predict_general_animal(
            str(file_path)
        )

        # Step 2: Existing non-animal rejection
        if general_label == NON_ANIMAL_MESSAGE:
            return {
                "model": "General Animal",
                "prediction": general_label,
                "confidence": round(float(general_confidence) * 100, 2)
            }

        # Step 3: Route Buffalo and Cow to specialized model
        if general_label.lower() in ["buffalo", "cow"]:

            label, confidence = predict_animal(str(file_path))

            return {
                "model": "Buffalo-Cattle",
                "prediction": label,
                "confidence": round(float(confidence) * 100, 2)
            }

        # Step 4: All other animals use General model
        return {
            "model": "General Animal",
            "prediction": general_label,
            "confidence": round(float(general_confidence) * 100, 2)
        }

    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error))

    except Exception as error:
        raise HTTPException(status_code=500, detail=str(error))

    finally:
        await file.close()
