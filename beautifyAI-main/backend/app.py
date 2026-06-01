import os
import sys
import uuid
import time
import shutil
import base64
import threading
import asyncio
from typing import Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from PIL import Image
from contextlib import asynccontextmanager

# Load environment variables
load_dotenv()

# Setup system path for model imports
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BACKEND_DIR, "model")
CODEFORMER_DIR = os.path.join(BACKEND_DIR, "CodeFormer-master")

if MODEL_DIR not in sys.path:
    sys.path.insert(0, MODEL_DIR)

# ── Global ML Model Cache ─────────────────────────────────────────────
generator_model = None
device = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global generator_model, device
    
    # 1. Warm-load PyTorch Model
    try:
        import torch
        try:
            from model.generator import Generator
        except ImportError:
            # pyrefly: ignore [missing-import]
            from generator import Generator
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint_path = os.path.join(MODEL_DIR, "checkpoint", "checkpoint_epoch_24.pth")
        
        print(f"[FastAPI] Warm-loading deep learning model onto {device}...")
        if os.path.exists(checkpoint_path):
            gen = Generator(style_dim=512).to(device)
            state_dict = torch.load(checkpoint_path, map_location=device)
            if 'generator' in state_dict:
                gen.load_state_dict(state_dict['generator'])
            else:
                gen.load_state_dict(state_dict)
            gen.eval()
            generator_model = gen
            print("[FastAPI] Deep-learning model loaded successfully and cached in memory!")
        else:
            print(f"[FastAPI] Checkpoint not found at {checkpoint_path}. Operating in Pillow-fallback mode.")
    except Exception as e:
        print(f"[FastAPI] Failed to warm load PyTorch model: {e}. Operating in Pillow-fallback mode.")

    # 2. Start Automated Cleanup Thread
    start_cleanup_daemon()
    
    yield

# Initialize FastAPI App
app = FastAPI(title="BeautifyAI Image Processing API", version="1.0.0", lifespan=lifespan)

# Setup CORS to allow React Frontend and Express server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Automatic Temp Folder Cleanup ─────────────────────────────────────
def start_cleanup_daemon():
    cleanup_period = float(os.getenv("TEMP_CLEANUP_PERIOD_SECONDS", "300"))
    temp_dir = os.path.join(BACKEND_DIR, "temp_images")
    
    def clean_loop():
        print(f"[Cleanup Daemon] Sweeping temp files older than {cleanup_period}s every 60s.")
        while True:
            try:
                if os.path.exists(temp_dir):
                    now = time.time()
                    for item in os.listdir(temp_dir):
                        item_path = os.path.join(temp_dir, item)
                        # Check if it is an isolated request directory (UUID)
                        if os.path.isdir(item_path):
                            mtime = os.path.getmtime(item_path)
                            if now - mtime > cleanup_period:
                                shutil.rmtree(item_path, ignore_errors=True)
                                print(f"[Cleanup Daemon] Removed expired request directory: {item}")
            except Exception as err:
                print(f"[Cleanup Daemon Error] {err}")
            time.sleep(60)

    thread = threading.Thread(target=clean_loop, daemon=True)
    thread.start()


# ── Image Utility Helpers ─────────────────────────────────────────────
def check_has_face(image_path: str) -> bool:
    """Uses OpenCV Haar Cascades to check if a human face is present in the image."""
    try:
        import cv2
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        if not os.path.exists(cascade_path):
            print(f"[Face Check] Warning: XML not found at {cascade_path}. Skipping check.")
            return True
            
        face_cascade = cv2.CascadeClassifier(cascade_path)
        image = cv2.imread(image_path)
        if image is None:
            return False
            
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
        return len(faces) > 0
    except Exception as e:
        print(f"[Face Check Error] {e}. Defaulting to assuming face exists.")
        return True


def pillow_enhance(input_path: str, output_path: str, intensity: float):
    """Pillow fallback enhancement (no deep-learning required)"""
    from PIL import ImageEnhance
    img = Image.open(input_path).convert("RGB")
    factor = 1.0 + intensity * 0.5
    img = ImageEnhance.Brightness(img).enhance(1.0 + intensity * 0.15)
    img = ImageEnhance.Contrast(img).enhance(factor)
    img = ImageEnhance.Sharpness(img).enhance(factor)
    img = ImageEnhance.Color(img).enhance(1.0 + intensity * 0.2)
    img.save(output_path, quality=95)
    print(f"[Fallback] Pillow enhancement saved to {output_path}")


def base64_encode_file(file_path: str) -> str:
    with open(file_path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode("utf-8")
        ext = os.path.splitext(file_path)[1].lower()
        mime_type = "image/png" if ext == ".png" else "image/jpeg"
        return f"data:{mime_type};base64,{encoded}"


# ── API Endpoints ─────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "message": "FastAPI Image Processing Server is running OK",
        "model_ready": generator_model is not None,
        "device": str(device) if device else "none"
    }


@app.post("/beautify")
def beautify_endpoint(
    image: UploadFile = File(...),
    intensity: float = Form(0.5)
):
    # 1. Generate unique request isolation directory
    req_uuid = uuid.uuid4().hex
    req_dir = os.path.join(BACKEND_DIR, "temp_images", req_uuid)
    os.makedirs(req_dir, exist_ok=True)
    
    input_path = os.path.join(req_dir, "input.jpg")
    output_path = os.path.join(req_dir, "output.jpg")
    
    try:
        # Save uploaded file
        with open(input_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
            
        # 2. Face Detection validation
        if not check_has_face(input_path):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No human face detected in the image. Please upload a clear photo of a person."
            )
            
        # 3. Model Inference (FIBGAN)
        if generator_model is not None:
            try:
                import torch
                from torchvision import transforms
                
                # Load & transform image
                img = Image.open(input_path).convert("RGB")
                orig_size = img.size
                
                transform = transforms.Compose([
                    transforms.Resize((512, 512)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
                
                x = transform(img).unsqueeze(0).to(device)
                
                # Inference
                with torch.no_grad():
                    raw_out = generator_model(x, intensity=intensity)
                    alpha = float(intensity) * 0.5
                    out = x * (1.0 - alpha) + raw_out * alpha
                
                # Save result
                out_tensor = (out.squeeze(0) + 1) / 2
                out_tensor = torch.clamp(out_tensor, 0, 1)
                res_img = transforms.ToPILImage()(out_tensor.cpu())
                res_img = res_img.resize(orig_size, Image.LANCZOS)
                res_img.save(output_path, quality=95)
                
                encoded_url = base64_encode_file(output_path)
                return {
                    "success": True,
                    "fallback": False,
                    "message": f"AI beautification applied at intensity {intensity}",
                    "image_url": encoded_url,
                    "status": "success"
                }
            except Exception as e:
                print(f"[FastAPI] Deep-learning beautification failed: {e}. Triggering Pillow fallback.")
                pillow_enhance(input_path, output_path, intensity)
                encoded_url = base64_encode_file(output_path)
                return {
                    "success": False,
                    "fallback": True,
                    "message": f"AI inference failed: {e}. Applied standard enhancement.",
                    "image_url": encoded_url,
                    "status": "fallback"
                }
        else:
            # Pillow Fallback
            pillow_enhance(input_path, output_path, intensity)
            encoded_url = base64_encode_file(output_path)
            return {
                "success": False,
                "fallback": True,
                "message": "AI model not loaded. Applied standard enhancement fallback.",
                "image_url": encoded_url,
                "status": "fallback"
            }
            
    except HTTPException:
        # Re-raise HTTPExceptions (like face checks)
        raise
    except Exception as e:
        print(f"[FastAPI] Critical error in `/beautify`: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal image processing error: {e}"
        )


@app.post("/api/beautify")
async def api_beautify_endpoint(
    image: UploadFile = File(...),
    intensity: float = Form(0.5)
):
    # 1. Generate unique request isolation directory
    req_uuid = uuid.uuid4().hex
    req_dir = os.path.join(BACKEND_DIR, "temp_images", req_uuid)
    os.makedirs(req_dir, exist_ok=True)
    
    before_path = os.path.join(req_dir, "before.jpg")
    after_path = os.path.join(req_dir, "after.jpg")
    
    try:
        # Save uploaded file
        with open(before_path, "wb") as buffer:
            shutil.copyfileobj(image.file, buffer)
            
        # 2. Face Detection validation
        if not check_has_face(before_path):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No human face detected in the image. Please upload a clear photo of a person."
            )
            
        # 3. Model Inference (CodeFormer)
        # Execute CodeFormer script inside an async subprocess to maximize CPU scalability
        if os.path.exists(CODEFORMER_DIR):
            try:
                fidelity_weight = max(0.5, min(1.0, 1.0 - (float(intensity) * 0.5)))
                
                # CodeFormer outputs to a request-specific subfolder in its output path
                # To keep request separation safe, we run the command referencing our isolated paths
                cmd = [
                    sys.executable, "inference_codeformer.py",
                    "-w", str(fidelity_weight),
                    "-i", before_path,
                    "-o", req_dir
                ]
                
                env = os.environ.copy()
                existing_pypath = env.get("PYTHONPATH", "")
                env["PYTHONPATH"] = CODEFORMER_DIR + (os.pathsep + existing_pypath if existing_pypath else "")
                
                print(f"[FastAPI] Launching CodeFormer process: {' '.join(cmd)}")
                process = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=CODEFORMER_DIR,
                    env=env,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                
                stdout, stderr = await process.communicate()
                
                # Check for output image in the generated `final_results` subfolder
                cf_output = os.path.join(req_dir, "final_results", "before.png")
                
                if process.returncode == 0 and os.path.exists(cf_output):
                    # Move to standard `after.jpg`
                    shutil.move(cf_output, after_path)
                    
                    before_url = base64_encode_file(before_path)
                    after_url = base64_encode_file(after_path)
                    
                    return {
                        "success": True,
                        "message": "Skin beautification completed using FIBGAN_FINAL",
                        "before_url": before_url,
                        "after_url": after_url
                    }
                else:
                    err_msg = stderr.decode().strip() if stderr else "Unknown CodeFormer error."
                    print(f"[FastAPI] CodeFormer process failed (code {process.returncode}): {err_msg}")
                    raise Exception("CodeFormer execution returned non-zero code or did not write output.")
                    
            except Exception as e:
                print(f"[FastAPI] CodeFormer process error: {e}. Executing Pillow fallback.")
                pillow_enhance(before_path, after_path, intensity)
                
                before_url = base64_encode_file(before_path)
                after_url = base64_encode_file(after_path)
                
                return {
                    "success": True,
                    "fallback": True,
                    "message": "Enhancement applied (fallback mode)",
                    "before_url": before_url,
                    "after_url": after_url
                }
        else:
            # Pillow Fallback if CodeFormer directory doesn't exist
            print("[FastAPI] CodeFormer-master directory not found. Executing Pillow fallback.")
            pillow_enhance(before_path, after_path, intensity)
            
            before_url = base64_encode_file(before_path)
            after_url = base64_encode_file(after_path)
            
            return {
                "success": True,
                "fallback": True,
                "message": "Enhancement applied (fallback mode)",
                "before_url": before_url,
                "after_url": after_url
            }
            
    except HTTPException:
        raise
    except Exception as e:
        print(f"[FastAPI] Critical error in `/api/beautify`: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal image processing error: {e}"
        )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
