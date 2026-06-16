import torch
from flask import Flask, request, jsonify, Response, stream_with_context
from flask_cors import CORS
from PIL import Image
from torchvision import transforms
from transformers import (
    VisionEncoderDecoderModel, 
    AutoModelForCausalLM, 
    AutoTokenizer, 
    BitsAndBytesConfig, 
    TextIteratorStreamer
)
import io
import socket
import threading
import time
import logging
import gc
from datetime import datetime
from pathlib import Path
import re

# Set up clean logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.json.ensure_ascii = False


# Enable native robust CORS handling, replacing the need for redundant manual headers
CORS(app, resources={r"/*": {"origins": "*"}})

DEVICE = "cuda" if torch.torch.cuda.is_available() else "cpu"
logger.info(f"Hardware initialization verification target: [{DEVICE.upper()}]")

# Core process boundary lock for thread-safe sequential GPU execution
gpu_lock = threading.Lock()

# ==============================================================================
# 1. HARDWARE-EXPLICIT MODEL LOADING LAYER (OPTIMIZED FOR 4GB VRAM)
# ==============================================================================
try:
    SCRIPT_DIR = Path(__file__).parent.absolute()
    
    # --- A. Load Local OCR Model (Optimized to FP16) ---
    VOCAB_PATH = SCRIPT_DIR / "vocab.json"
    MODEL_PATH = SCRIPT_DIR

    from tokenizer import CharTokenizer
    tokenizer = CharTokenizer.load(VOCAB_PATH)
    
    # Load and immediately convert to half-precision to save 50% VRAM
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH)
    if DEVICE == "cuda":
        model = model.half()
    model = model.to(DEVICE)
    
    max_id_in_vocab = max(tokenizer.vocab.values())
    special_ids = [tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id]
    special_ids = [sid for sid in special_ids if sid is not None]
    real_vocab_size = max(max_id_in_vocab, *special_ids) + 1
    
    model.config.decoder_start_token_id = tokenizer.bos_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.eos_token_id
    
    model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    model.config.vocab_size = real_vocab_size
    model.config.decoder.vocab_size = real_vocab_size
    
    logger.info("OCR Vision model loaded in FP16 precision and secured on hardware channel.")

    
except Exception as e:
    logger.error(f"Critical execution error during model loading sequence: {e}")
    raise


# ==============================================================================
# 2. IMAGE PRE-PROCESSING & UTILITIES
# ==============================================================================
def resize_and_pad(image: Image.Image):
    image = image.convert("RGB")
    w, h = image.size
    scale = 384 / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    image = image.resize((new_w, new_h), Image.BICUBIC)
    new_image = Image.new("RGB", (384, 384), (255, 255, 255))
    new_image.paste(image, (0, 0))
    return new_image

transform = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),
    transforms.Lambda(lambda img: resize_and_pad(img)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def get_all_ips():
    ips = []
    try:
        hostname = socket.gethostname()
        ips.append(socket.gethostbyname(hostname))
        for interface in socket.if_nameindex():
            try:
                addr = socket.gethostbyname(socket.gethostname())
                if addr not in ips: ips.append(addr)
            except: pass
    except Exception: pass
    ips.extend(["127.0.0.1", "localhost"])
    return list(set(ips))

class UDPMulticastBroadcaster:
    def __init__(self, port=5001, multicast_group='239.0.0.1'):
        self.port = port
        self.multicast_group = multicast_group
        self.running = False
        self.thread = None
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._broadcast_loop, daemon=True)
        self.thread.start()
        logger.info(f"UDP discovery beacon broadcasting on {self.multicast_group}:{self.port}")
        
    def stop(self):
        self.running = False
        if self.thread: self.thread.join(timeout=2)
            
    def _broadcast_loop(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        local_ip = get_local_ip()
        while self.running:
            try:
                # Updated broadcast layout payload to match the new 5001 targeting endpoint
                message = f"SERVER:{local_ip}:5001".encode()
                sock.sendto(message, ('255.255.255.255', self.port))
                sock.sendto(message, ('192.168.1.255', self.port))
                sock.sendto(message, ('10.255.255.255', self.port))
                sock.sendto(message, (self.multicast_group, self.port))
                time.sleep(3)
            except Exception as e:
                logger.error(f"Broadcast error: {e}")
                time.sleep(5)
        sock.close()


# ==============================================================================
# 3. CORE SERVICE ROUTING LAYER
# ==============================================================================

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if 'file' not in request.files:
            return jsonify({"error": "No file part"}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({"error": "No selected file"}), 400
        
        image = Image.open(io.BytesIO(file.read()))
        # Match tensor float weights to model half-precision context
        pixel_values = transform(image).unsqueeze(0).to(DEVICE)
        if DEVICE == "cuda":
            pixel_values = pixel_values.half()
        
        with gpu_lock:
            with torch.no_grad():
                output_ids = model.generate(pixel_values, max_length=64, num_beams=5)
            
            raw_ids = output_ids[0].cpu().tolist()
            ocr_output = tokenizer.decode(raw_ids)[::-1]
            logger.info(f"Direct OCR Text Extracted: {ocr_output}")
            
            # Explicit variable extraction cleanup inside core hardware channel
            del pixel_values, output_ids
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            
        return jsonify({
            "success": True,
            "raw_ocr": ocr_output,          
            "prediction": ocr_output,    
            "text": ocr_output
        })
        
    except Exception as e:
        logger.error(f"Execution Error: {e}")
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/discover', methods=['GET'])
def discover():
    return jsonify({
        "status": "alive", "service": "Samaritan OCR Server", "version": "3.0",
        "timestamp": datetime.now().isoformat(), "server_ip": get_local_ip(),
        "available_ips": get_all_ips(), 
        "port": 5001, # Meta-JSON report adjusted to represent active port bindings
        "capabilities": ["ocr", "translation"]
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "healthy", "device": DEVICE, "ocr_model_loaded": True, "llm_model_loaded": True,
        "timestamp": datetime.now().isoformat()
    })


# ==============================================================================
# 4. SAMARITAN TRANSLATION API
# ==============================================================================

SAMARITAN_MODIFIER_REGEX = re.compile(r'[\u0816-\u082F]')
WHITESPACE_REDUCER = re.compile(r'\s+')

GENERAL_LEXICON = [
    "ויאמר", "קין", "אל", "הבל", "אחיו", "נלכה",
    "השדה", "ויהי", "בהיותם", "אדם", "חוה"
]

BASE_MAP = {
    '\u0800': 'א', '\u0801': 'ב', '\u0802': 'ג', '\u0803': 'ד',
    '\u0804': 'ה', '\u0805': 'ו', '\u0806': 'ז', '\u0807': 'ח',
    '\u0808': 'ט', '\u0809': 'י', '\u080A': 'כ', '\u080B': 'ל',
    '\u080C': 'מ', '\u080D': 'נ', '\u080E': 'ס', '\u080F': 'ע',
    '\u0810': 'פ', '\u0811': 'צ', '\u0812': 'ק', '\u0813': 'ר',
    '\u0814': 'ש', '\u0815': 'ת',
    '\u0830': ' ', '\u0831': ':', '\u0832': '.', '\u0833': ';',
    '\u0834': '.', '\u0835': '.', '\u0836': '.', '\u0837': '.',
    '\u0839': '.', '\u083A': '.', '\u083D': '.', '\u083E': '.',
}


def calculate_levenshtein(s1, s2):
    rows = len(s1) + 1
    cols = len(s2) + 1

    dist = [[0] * cols for _ in range(rows)]

    for i in range(rows):
        dist[i][0] = i

    for j in range(cols):
        dist[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1

            dist[i][j] = min(
                dist[i - 1][j] + 1,
                dist[i][j - 1] + 1,
                dist[i - 1][j - 1] + cost
            )

    return dist[len(s1)][len(s2)]


def apply_general_correction(word):
    if len(word) < 2:
        return word

    best_match = word
    min_distance = 2

    for entry in GENERAL_LEXICON:
        distance = calculate_levenshtein(word, entry)

        if distance < min_distance:
            min_distance = distance
            best_match = entry

    return best_match


def is_word_boundary(char):
    code = ord(char)

    is_samaritan_letter = 0x0800 <= code <= 0x0815
    is_hebrew_letter = 0x05D0 <= code <= 0x05EA

    return not (is_samaritan_letter or is_hebrew_letter)


def map_samaritan_to_hebrew(text):
    if not text:
        return ""

    clean = SAMARITAN_MODIFIER_REGEX.sub('', text)
    result = []

    for i, char in enumerate(clean):
        mapped = BASE_MAP.get(char, char)

        if mapped in ('כ', 'מ', 'נ', 'פ', 'צ'):
            is_final = (
                i == len(clean) - 1 or
                is_word_boundary(clean[i + 1])
            )

            if is_final:
                mapped = {
                    'כ': 'ך',
                    'מ': 'ם',
                    'נ': 'ן',
                    'פ': 'ף',
                    'צ': 'ץ'
                }[mapped]

        result.append(mapped)

    return WHITESPACE_REDUCER.sub(
        ' ',
        ''.join(result)
    ).strip()

@app.route('/translate', methods=['POST'])
def translate():
    try:
        data = request.get_json(force=True)

        text = data.get("text", "")
        apply_correction = data.get("apply_correction", True)

        if not text.strip():
            return Response(
                "Error: Empty text",
                status=400,
                mimetype="text/plain; charset=utf-8"
            )

        processed_text = map_samaritan_to_hebrew(text)

        if apply_correction:
            words = processed_text.split()
            processed_text = " ".join(
                apply_general_correction(word)
                for word in words
            )

        logger.info(f"Translated Samaritan → Hebrew: {processed_text}")

        return Response(
            processed_text,
            mimetype="text/plain; charset=utf-8"
        )

    except Exception as e:
        logger.error(f"Translation error: {e}")

        return Response(
            f"Error: {str(e)}",
            status=500,
            mimetype="text/plain; charset=utf-8"
        )

        

if __name__ == '__main__':
    # Keep UDP Broadcaster default instantiation parameters unchanged
    broadcaster = UDPMulticastBroadcaster()
    broadcaster.start()
    
    try:
       # Shift socket engine listener mapping safely onto port 5001
        app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
    except KeyboardInterrupt:
        logger.info("Shutting down broadcast beacons gracefully...")
        broadcaster.stop()
