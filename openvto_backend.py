#!/usr/bin/env python3
"""
OpenVTO Backend - Avatar Generation & Virtual Try-On
Uses OpenVTO library with Google Vertex AI (gemini-1.5-flash)

Workflow:
1. generate-avatar: Selfie + Posture photo → Studio-quality avatar
2. change-outfit: Avatar + Garment images → Try-on result
3. generate-video: Avatar + Motion mode → 360° video loop
"""

from flask import Flask, request, send_file, jsonify
from werkzeug.exceptions import RequestEntityTooLarge
from flask_cors import CORS
import os
import tempfile
import time
import sys
from io import BytesIO
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image
import base64
import json


def _load_uploaded_image(file_storage, label: str) -> Image.Image:
    """Safely load an uploaded file into a PIL Image.

    Returns a decoded PIL image, or raises ValueError with a user-friendly
    message when the payload isn't an image (e.g. HTML from a 404 page).
    """
    if file_storage is None:
        raise ValueError(f"Missing {label}")

    try:
        file_storage.stream.seek(0)
    except Exception:
        pass

    data = file_storage.read()
    if not data:
        raise ValueError(f"Empty {label} upload")

    # Common failure mode: frontend uploads a non-image blob (HTML error page)
    if data.lstrip().startswith(b"<"):
        raise ValueError(f"{label} is not an image (looks like HTML)")

    try:
        img = Image.open(BytesIO(data))
        img.load()
        return img
    except Exception as e:
        raise ValueError(f"Cannot decode {label} as an image: {e}")

def _load_env():
    explicit = os.getenv('OPENVTO_ENV_FILE')
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    # Prefer env file next to this script
    candidates.append(Path(__file__).with_name('.env'))
    # Common layout: repo root has server/.env
    candidates.append(Path(__file__).resolve().parent / 'server' / '.env')
    # Fallback: default behavior (current working directory)

    for path in candidates:
        try:
            if path and path.exists():
                load_dotenv(dotenv_path=path, override=False)
                print(f"🔧 Loaded env from: {path}", file=sys.stderr)
                return
        except Exception:
            pass

    load_dotenv(override=False)


_load_env()

GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')
PROJECT_ID = os.getenv('GOOGLE_CLOUD_PROJECT', 'charismatic-girder-fbzck')
LOCATION = os.getenv('GOOGLE_CLOUD_LOCATION', 'us-central1')

# Vertex / credentials handling
USE_VERTEXAI_RAW = os.getenv('OPENVTO_USE_VERTEXAI', os.getenv('GOOGLE_GENAI_USE_VERTEXAI', 'true'))
USE_VERTEXAI = str(USE_VERTEXAI_RAW).strip().lower() in ('1', 'true', 'yes', 'y', 'on')

CREDS_ENV = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
DEFAULT_CREDS_PATH = Path(__file__).with_name('credentials.json')

def _normalize_creds_path(p: str | None) -> str | None:
    if not p:
        return None
    try:
        return str(Path(p).expanduser())
    except Exception:
        return p


def _read_creds_type(path: str | None) -> str | None:
    if not path:
        return None
    try:
        p = Path(path)
        if not p.exists():
            return None
        with p.open('r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get('type')
    except Exception:
        return None


# Prefer explicit env var if set. Only export GOOGLE_APPLICATION_CREDENTIALS if it's a service account.
normalized_env_creds = _normalize_creds_path(CREDS_ENV)
env_creds_type = _read_creds_type(normalized_env_creds)

GOOGLE_APPLICATION_CREDENTIALS = None
if normalized_env_creds and env_creds_type == 'service_account':
    GOOGLE_APPLICATION_CREDENTIALS = normalized_env_creds
    os.environ['GOOGLE_APPLICATION_CREDENTIALS'] = GOOGLE_APPLICATION_CREDENTIALS
else:
    # If the file is authorized_user/other, do NOT set GOOGLE_APPLICATION_CREDENTIALS.
    # This allows Google libraries to fall back to ADC (e.g. gcloud application-default credentials).
    if 'GOOGLE_APPLICATION_CREDENTIALS' in os.environ:
        del os.environ['GOOGLE_APPLICATION_CREDENTIALS']

if USE_VERTEXAI and not GOOGLE_APPLICATION_CREDENTIALS:
    # VertexAI requires OAuth credentials (service account or ADC). We allow ADC (no env var) here.
    pass

print(f"🔧 OpenVTO Configuration:", file=sys.stderr)
print(f"   Mode: {'VertexAI' if USE_VERTEXAI else 'Google GenAI API'}", file=sys.stderr)
print(f"   Project ID: {PROJECT_ID}", file=sys.stderr)
print(f"   Location: {LOCATION}", file=sys.stderr)
print(f"   API Key: {GOOGLE_API_KEY[:15]}..." if GOOGLE_API_KEY else "   API Key: NOT SET", file=sys.stderr)
print(f"   Credentials: {GOOGLE_APPLICATION_CREDENTIALS if GOOGLE_APPLICATION_CREDENTIALS else 'NOT SET'}", file=sys.stderr)

# Set environment variables for OpenVTO
if GOOGLE_API_KEY:
    os.environ['GOOGLE_API_KEY'] = GOOGLE_API_KEY
os.environ['GOOGLE_CLOUD_PROJECT'] = PROJECT_ID
os.environ['GOOGLE_CLOUD_LOCATION'] = LOCATION
os.environ['GOOGLE_GENAI_USE_VERTEXAI'] = 'true' if USE_VERTEXAI else 'false'

# Now import OpenVTO
try:
    import openvto
    print("📦 Importing OpenVTO from GitHub: https://github.com/Prompt-Haus/OpenVTO", file=sys.stderr)
    
    image_model = os.getenv('OPENVTO_IMAGE_MODEL', 'gemini-2.5-flash-image')

    vto_client = openvto.OpenVTO(
        image_model=image_model
    )
    print(f"✅ OpenVTO initialized successfully", file=sys.stderr)
    print(f"   Provider: {vto_client.provider_name}", file=sys.stderr)
    print(f"   Image model: {vto_client.image_model}", file=sys.stderr)
    print(f"   Video model: {vto_client.video_model}", file=sys.stderr)
    OPENVTO_READY = True
except Exception as e:
    print(f"❌ OpenVTO initialization failed: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    OPENVTO_READY = False
    vto_client = None

app = Flask(__name__)

# Allow larger multipart uploads (avatar + garment images). 413 errors are often caused by
# a too-low max body size in a reverse proxy (nginx) OR in the application.
# This setting covers the application side.
try:
    max_mb = int(os.getenv('OPENVTO_MAX_CONTENT_LENGTH_MB', '50'))
except Exception:
    max_mb = 50
app.config['MAX_CONTENT_LENGTH'] = max_mb * 1024 * 1024


@app.errorhandler(RequestEntityTooLarge)
def handle_request_too_large(e):
    return jsonify({
        'error': 'Request Entity Too Large',
        'message': 'Upload too large. Reduce image size or increase proxy/app body limit.',
        'max_mb': max_mb,
    }), 413

CORS(app, resources={r"/*": {"origins": [
    "http://localhost:5173",
    "http://localhost:5174",
    "http://localhost:4173",
    "http://localhost:3000",
    "https://*",
    "http://*"
]}})

# Create output directories
OUTPUT_DIR = './openvto_output'
AVATAR_DIR = os.path.join(OUTPUT_DIR, 'avatars')
RESULT_DIR = os.path.join(OUTPUT_DIR, 'results')
VIDEO_DIR = os.path.join(OUTPUT_DIR, 'videos')

os.makedirs(AVATAR_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(VIDEO_DIR, exist_ok=True)


@app.route('/health', methods=['GET'])
@app.route('/openvto/health', methods=['GET'])
@app.route('/openvto/openvto/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'ok' if OPENVTO_READY else 'error',
        'service': 'openvto-backend',
        'version': '2.0',
        'openvto_ready': OPENVTO_READY,
        'provider': vto_client.provider_name if OPENVTO_READY else 'not-ready',
        'image_model': vto_client.image_model if OPENVTO_READY else 'not-ready',
        'video_model': vto_client.video_model if OPENVTO_READY else 'not-ready',
    }), 200 if OPENVTO_READY else 503


@app.route('/openvto/generate-avatar', methods=['POST'])
@app.route('/openvto/openvto/generate-avatar', methods=['POST'])
def generate_avatar():
    """
    Generate studio-quality avatar from face and body posture photos
    
    Expected form data:
    - face_photo: Selfie image (JPEG/PNG) - clear face photo
    - posture_photo: Full body posture image (JPEG/PNG) - full body showing desired pose
    - lighting: (optional) 'studio', 'soft', 'natural' (default: 'studio')
    - background: (optional) 'white', 'transparent', 'colored' (default: 'white')
    
    Returns:
    - PNG image of generated avatar
    """
    
    if not OPENVTO_READY:
        return jsonify({
            'error': 'OpenVTO not configured',
            'message': 'Check Google Vertex AI credentials'
        }), 503
    
    try:
        # Validate inputs
        if 'face_photo' not in request.files:
            return jsonify({'error': 'Missing face_photo'}), 400
        
        if 'posture_photo' not in request.files:
            return jsonify({'error': 'Missing posture_photo'}), 400
        
        face_file = request.files['face_photo']
        posture_file = request.files['posture_photo']
        
        timestamp = int(time.time() * 1000)
        
        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print("🎨 AVATAR GENERATION REQUEST", file=sys.stderr, flush=True)
        print(f"{'='*70}", file=sys.stderr, flush=True)
        
        # Load images as PIL Images
        try:
            face_image = _load_uploaded_image(face_file, 'face_photo')
            posture_image = _load_uploaded_image(posture_file, 'posture_photo')
            print(f"  ✓ Face photo: {face_image.size}", file=sys.stderr, flush=True)
            print(f"  ✓ Posture photo: {posture_image.size}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"  ❌ Failed to load images: {e}", file=sys.stderr, flush=True)
            return jsonify({'error': 'Failed to load images', 'details': str(e)}), 400
        
        # Get optional parameters
        lighting = request.form.get('lighting', 'studio')
        background = request.form.get('background', 'white')
        
        print(f"  Lighting: {lighting}", file=sys.stderr, flush=True)
        print(f"  Background: {background}", file=sys.stderr, flush=True)
        print(f"  Calling OpenVTO.generate_avatar()...", file=sys.stderr, flush=True)
        
        # Generate avatar using OpenVTO
        # Format: vto.generate_avatar(selfie=..., posture=..., return_type="pil")
        avatar_pil = vto_client.generate_avatar(
            selfie=face_image,
            posture=posture_image,
            return_type='pil'
        )
        
        print(f"✅ Avatar generated: {avatar_pil.size}", file=sys.stderr, flush=True)
        
        # Save avatar to output directory
        avatar_filename = f'avatar_{timestamp}.png'
        avatar_path = os.path.join(AVATAR_DIR, avatar_filename)
        avatar_pil.save(avatar_path, 'PNG')
        
        print(f"✅ Avatar saved to: {avatar_path}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)
        
        # Return the generated avatar as PNG
        return send_file(avatar_path, mimetype='image/png')
        
    except Exception as e:
        print(f"❌ ERROR in avatar generation: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        return jsonify({
            'error': 'Avatar generation failed',
            'details': str(e)
        }), 500


@app.route('/openvto/change-outfit', methods=['POST'])
@app.route('/openvto/openvto/change-outfit', methods=['POST'])
def change_outfit():
    """
    Apply clothing items to an avatar using virtual try-on
    
    Expected form data:
    - avatar_image: Previously generated avatar (PNG)
    - garment_image: Single clothing item image (JPEG/PNG)
    - garment_type: (optional) 'top', 'bottom', 'full_body' (default: 'full_body')
    
    Returns:
    - PNG image of avatar wearing the garment
    """
    
    if not OPENVTO_READY:
        return jsonify({
            'error': 'OpenVTO not configured',
            'message': 'Check Google Vertex AI credentials'
        }), 503
    
    try:
        # Validate inputs
        if 'avatar_image' not in request.files:
            return jsonify({'error': 'Missing avatar_image'}), 400
        
        if 'garment_image' not in request.files:
            return jsonify({'error': 'Missing garment_image'}), 400
        
        avatar_file = request.files['avatar_image']
        garment_file = request.files['garment_image']
        
        timestamp = int(time.time() * 1000)
        
        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print("👕 OUTFIT TRY-ON REQUEST", file=sys.stderr, flush=True)
        print(f"{'='*70}", file=sys.stderr, flush=True)
        
        # Load images as PIL Images
        try:
            avatar_image = _load_uploaded_image(avatar_file, 'avatar_image')
            garment_image = _load_uploaded_image(garment_file, 'garment_image')
            print(f"  ✓ Avatar: {avatar_image.size}", file=sys.stderr, flush=True)
            print(f"  ✓ Garment: {garment_image.size}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"  ❌ Failed to load images: {e}", file=sys.stderr, flush=True)
            return jsonify({'error': 'Failed to load images', 'details': str(e)}), 400
        
        garment_type = request.form.get('garment_type', 'full_body')
        print(f"  Garment type: {garment_type}", file=sys.stderr, flush=True)
        print(f"  Calling OpenVTO.generate_tryon()...", file=sys.stderr, flush=True)
        
        # Generate try-on using OpenVTO
        # Format: vto.generate_tryon(avatar=..., clothes=[...], return_type="pil")
        tryon_pil = vto_client.generate_tryon(
            avatar=avatar_image,
            clothes=[garment_image],  # List of PIL Images
            return_type='pil'
        )
        
        print(f"✅ Try-on generated: {tryon_pil.size}", file=sys.stderr, flush=True)
        
        # Save result to output directory
        result_filename = f'result_{timestamp}.png'
        result_path = os.path.join(RESULT_DIR, result_filename)
        tryon_pil.save(result_path, 'PNG')
        
        print(f"✅ Result saved to: {result_path}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)
        
        # Return the try-on result
        return send_file(result_path, mimetype='image/png')
        
    except Exception as e:
        print(f"❌ ERROR in try-on: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        return jsonify({
            'error': 'Try-on generation failed',
            'details': str(e)
        }), 500


@app.route('/openvto/batch-outfit-change', methods=['POST'])
@app.route('/openvto/openvto/batch-outfit-change', methods=['POST'])
def batch_outfit_change():
    """
    Apply multiple clothing items to an avatar in one try-on
    
    Expected form data:
    - avatar_image: Previously generated avatar (PNG)
    - garments: Multiple clothing item images (can upload multiple)
    
    Returns:
    - PNG image of avatar wearing all garments
    """
    
    if not OPENVTO_READY:
        return jsonify({'error': 'OpenVTO not configured'}), 503
    
    try:
        if 'avatar_image' not in request.files:
            return jsonify({'error': 'Missing avatar_image'}), 400
        
        # Get all garment files
        garment_files = request.files.getlist('garments')
        if not garment_files or len(garment_files) == 0:
            return jsonify({'error': 'Missing garments'}), 400
        
        avatar_file = request.files['avatar_image']
        timestamp = int(time.time() * 1000)
        
        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print(f"👕 BATCH OUTFIT TRY-ON ({len(garment_files)} items)", file=sys.stderr, flush=True)
        print(f"{'='*70}", file=sys.stderr, flush=True)
        
        # Load avatar
        try:
            avatar_image = _load_uploaded_image(avatar_file, 'avatar_image')
            print(f"  ✓ Avatar: {avatar_image.size}", file=sys.stderr, flush=True)
        except Exception as e:
            return jsonify({'error': 'Failed to load avatar', 'details': str(e)}), 400
        
        # Load all garments
        garment_images = []
        for idx, gf in enumerate(garment_files):
            try:
                gi = _load_uploaded_image(gf, f'garment_{idx+1}')
                garment_images.append(gi)
                print(f"  ✓ Garment {idx+1}: {gi.size}", file=sys.stderr, flush=True)
            except Exception as e:
                print(f"  ❌ Failed to load garment {idx+1}: {e}", file=sys.stderr, flush=True)
                return jsonify({'error': f'Failed to load garment {idx+1}', 'details': str(e)}), 400
        
        print(f"  Calling OpenVTO.generate_tryon() with {len(garment_images)} items...", file=sys.stderr, flush=True)
        
        # Generate batch try-on
        tryon_pil = vto_client.generate_tryon(
            avatar=avatar_image,
            clothes=garment_images,  # All PIL Images
            return_type='pil'
        )
        
        print(f"✅ Batch try-on generated: {tryon_pil.size}", file=sys.stderr, flush=True)
        
        # Save result
        result_filename = f'result_{timestamp}.png'
        result_path = os.path.join(RESULT_DIR, result_filename)
        tryon_pil.save(result_path, 'PNG')
        
        print(f"✅ Result saved to: {result_path}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)
        
        return send_file(result_path, mimetype='image/png')
        
    except Exception as e:
        print(f"❌ ERROR in batch try-on: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        return jsonify({
            'error': 'Batch try-on failed',
            'details': str(e)
        }), 500


@app.route('/openvto/generate-video', methods=['POST'])
def generate_video():
    """
    Generate 360° rotating video loop from avatar with outfits
    
    Expected form data:
    - avatar_image: Avatar or try-on result (PNG)
    - mode: (optional) 'turn_360', 'turn_180', 'nod', 'smile' (default: 'turn_360')
    
    Returns:
    - Base64-encoded MP4 video
    """
    
    if not OPENVTO_READY:
        return jsonify({'error': 'OpenVTO not configured'}), 503
    
    try:
        if 'avatar_image' not in request.files:
            return jsonify({'error': 'Missing avatar_image'}), 400
        
        avatar_file = request.files['avatar_image']
        timestamp = int(time.time() * 1000)
        
        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print("🎬 VIDEO GENERATION REQUEST", file=sys.stderr, flush=True)
        print(f"{'='*70}", file=sys.stderr, flush=True)
        
        # Load avatar
        try:
            avatar_image = Image.open(avatar_file.stream)
            print(f"  ✓ Avatar: {avatar_image.size}", file=sys.stderr, flush=True)
        except Exception as e:
            return jsonify({'error': 'Failed to load avatar', 'details': str(e)}), 400
        
        motion_mode = request.form.get('mode', 'turn_360')
        print(f"  Motion: {motion_mode}", file=sys.stderr, flush=True)
        print(f"  Calling OpenVTO.generate_videoloop()...", file=sys.stderr, flush=True)
        
        # Generate video loop
        video_b64 = vto_client.generate_videoloop(
            static_image=avatar_image,
            mode=motion_mode,
            return_type='b64'
        )
        
        print(f"✅ Video generated: {len(video_b64)} bytes", file=sys.stderr, flush=True)
        
        # Save video
        video_filename = f'video_{timestamp}.mp4'
        video_path = os.path.join(VIDEO_DIR, video_filename)
        video_bytes = base64.b64decode(video_b64)
        with open(video_path, 'wb') as f:
            f.write(video_bytes)
        
        print(f"✅ Video saved to: {video_path}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)
        
        # Return base64-encoded video
        return jsonify({
            'success': True,
            'video': video_b64,
            'filename': video_filename,
            'size': len(video_bytes),
            'mode': 'base64'
        }), 200
        
    except Exception as e:
        print(f"❌ ERROR in video generation: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
        
        return jsonify({
            'error': 'Video generation failed',
            'details': str(e)
        }), 500


@app.route('/openvto/recolor', methods=['POST'])
@app.route('/openvto/openvto/recolor', methods=['POST'])
def recolor_garment():
    """
    Recolor a specific garment part in a try-on result image.

    Expected form data:
    - image: Current try-on result image (PNG/JPEG)
    - garment_part: Which part to recolor ('skirt', 'pants', 'top', 'jacket', 'dress', 'shoes', 'bag')
    - color: Target color name (e.g. 'red', 'navy blue', 'emerald green')

    Returns:
    - PNG image with recolored garment
    """

    if not OPENVTO_READY:
        return jsonify({'error': 'OpenVTO not configured'}), 503

    try:
        if 'image' not in request.files:
            return jsonify({'error': 'Missing image'}), 400

        garment_part = request.form.get('garment_part', '')
        color = request.form.get('color', '')

        if not garment_part or not color:
            return jsonify({'error': 'Missing garment_part or color'}), 400

        image_file = request.files['image']
        timestamp = int(time.time() * 1000)

        print(f"\n{'='*70}", file=sys.stderr, flush=True)
        print(f"🎨 RECOLOR REQUEST", file=sys.stderr, flush=True)
        print(f"{'='*70}", file=sys.stderr, flush=True)
        print(f"  Part: {garment_part}", file=sys.stderr, flush=True)
        print(f"  Color: {color}", file=sys.stderr, flush=True)

        # Load image
        try:
            source_image = Image.open(image_file.stream)
            print(f"  ✓ Image: {source_image.size}", file=sys.stderr, flush=True)
        except Exception as e:
            return jsonify({'error': 'Failed to load image', 'details': str(e)}), 400

        # Convert PIL to bytes for Gemini API
        img_bytes = BytesIO()
        source_image.save(img_bytes, format='PNG')
        img_bytes = img_bytes.getvalue()

        # Use Google GenAI directly for image editing with recolor prompt
        from google import genai
        from google.genai import types

        use_vertex = os.environ.get('GOOGLE_GENAI_USE_VERTEXAI', '').lower() == 'true'

        if use_vertex:
            client = genai.Client(
                vertexai=True,
                project=PROJECT_ID,
                location=LOCATION,
            )
        else:
            client = genai.Client(api_key=GOOGLE_API_KEY)

        prompt = f"Change only the color of the {garment_part} to {color}. Keep everything else exactly the same - same person, same pose, same background, same other clothing items. Only change the {garment_part} color to {color}."

        print(f"  Prompt: {prompt}", file=sys.stderr, flush=True)
        print(f"  Calling Gemini image edit...", file=sys.stderr, flush=True)

        response = client.models.generate_content(
            model="gemini-2.5-flash-image",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part(
                            inline_data=types.Blob(
                                mime_type="image/png",
                                data=img_bytes,
                            )
                        ),
                        types.Part(text=prompt),
                    ],
                )
            ],
            config=types.GenerateContentConfig(
                temperature=1,
                top_p=0.95,
                response_modalities=["IMAGE"],
                image_config=types.ImageConfig(
                    image_size="1K",
                ),
            ),
        )

        # Extract image from response
        result_data = None
        if response.candidates:
            for part in response.candidates[0].content.parts:
                if part.inline_data and part.inline_data.mime_type.startswith('image/'):
                    result_data = part.inline_data.data
                    break

        if not result_data:
            raise Exception("No image returned from Gemini")

        # Save result
        result_image = Image.open(BytesIO(result_data))
        result_filename = f'recolor_{timestamp}.png'
        result_path = os.path.join(RESULT_DIR, result_filename)
        result_image.save(result_path, 'PNG')

        print(f"✅ Recolor done: {result_image.size}", file=sys.stderr, flush=True)
        print(f"✅ Saved to: {result_path}", file=sys.stderr, flush=True)
        print(f"{'='*70}\n", file=sys.stderr, flush=True)

        return send_file(result_path, mimetype='image/png')

    except Exception as e:
        print(f"❌ ERROR in recolor: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)

        return jsonify({
            'error': 'Recolor failed',
            'details': str(e)
        }), 500


@app.route('/openvto/debug', methods=['GET'])
@app.route('/openvto/openvto/debug', methods=['GET'])
def debug_info():
    """Debug endpoint to check system status"""

    creds_path = os.getenv('GOOGLE_APPLICATION_CREDENTIALS')
    creds_exists = bool(creds_path) and os.path.exists(creds_path)
    creds_type = None
    if creds_path and creds_exists:
        try:
            with open(creds_path, 'r', encoding='utf-8') as f:
                creds_type = json.load(f).get('type')
        except Exception:
            creds_type = 'unknown'
    
    return jsonify({
        'service': 'openvto-backend',
        'status': 'ready' if OPENVTO_READY else 'error',
        'openvto': {
            'initialized': OPENVTO_READY,
            'provider': vto_client.provider_name if OPENVTO_READY else 'not-ready',
            'image_model': vto_client.image_model if OPENVTO_READY else 'not-ready',
            'video_model': vto_client.video_model if OPENVTO_READY else 'not-ready',
        },
        'google_cloud': {
            'project_id': PROJECT_ID,
            'location': LOCATION,
            'use_vertexai': os.getenv('GOOGLE_GENAI_USE_VERTEXAI'),
            'google_api_key_set': bool(os.getenv('GOOGLE_API_KEY')),
            'google_application_credentials': creds_path or None,
            'credentials_file_exists': creds_exists,
            'credentials_type': creds_type,
            'auth_mode_hint': 'service_account_file' if creds_path else 'adc (gcloud application-default credentials)',
        },
        'directories': {
            'avatars': AVATAR_DIR,
            'results': RESULT_DIR,
            'videos': VIDEO_DIR,
            'avatars_exist': os.path.exists(AVATAR_DIR),
            'results_exist': os.path.exists(RESULT_DIR),
            'videos_exist': os.path.exists(VIDEO_DIR),
        },
        'endpoints': {
            'generate_avatar': '/openvto/generate-avatar (POST)',
            'change_outfit': '/openvto/change-outfit (POST)',
            'batch_outfit': '/openvto/batch-outfit-change (POST)',
            'generate_video': '/openvto/generate-video (POST)',
            'health': '/health (GET)',
            'debug': '/openvto/debug (GET)',
        }
    }), 200


if __name__ == '__main__':
    port = int(os.getenv('FLASK_PORT', 5002))
    print(f"\n{'='*70}", file=sys.stderr, flush=True)
    print(f"🚀 OpenVTO Backend Starting on port {port}", file=sys.stderr, flush=True)
    print(f"   GitHub: https://github.com/Prompt-Haus/OpenVTO", file=sys.stderr, flush=True)
    if OPENVTO_READY:
        print(f"✅ OpenVTO ready", file=sys.stderr, flush=True)
        print(f"   Provider: {vto_client.provider_name}", file=sys.stderr, flush=True)
        print(f"   Image: {vto_client.image_model}", file=sys.stderr, flush=True)
        print(f"   Video: {vto_client.video_model}", file=sys.stderr, flush=True)
    else:
        print("❌ OpenVTO NOT READY - check Google Cloud credentials", file=sys.stderr, flush=True)
    print(f"{'='*70}\n", file=sys.stderr, flush=True)
    
    app.run(host='0.0.0.0', port=port, debug=False)
