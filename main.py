from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import shutil
import uuid

from masking.utils.masking import process_image_or_pdf

app = FastAPI()

# Folder to store uploads
UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# Mount static files so we can serve them
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")

@app.post("/mask")
async def mask_document(file: UploadFile = File(...)):
    try:
        file_ext = file.filename.split(".")[-1]
        uid = str(uuid.uuid4())

        input_path = UPLOAD_DIR / f"{uid}_input.{file_ext}"
        output_path = UPLOAD_DIR / f"{uid}_masked.{file_ext}"

        # Save uploaded file
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Process masking
        masked_any, details = process_image_or_pdf(str(input_path), str(output_path))

        return {
            "success": True,
            "original_url": f"/uploads/{input_path.name}",
            "masked_url": f"/uploads/{output_path.name}",
            "details": details
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "error": str(e)})
