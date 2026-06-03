import torch
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from torchvision import transforms
from transformers import VisionEncoderDecoderModel
import io
import socket
import threading
import time
import logging
from datetime import datetime
from pathlib import Path
import os

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logger.info(f"Using device: {DEVICE}")

# Load tokenizer and model
try:
    # Update these paths to match your actual paths
    SCRIPT_DIR = Path(__file__).parent.absolute()

# If vocab.json is in the same directory as the server script
    VOCAB_PATH = SCRIPT_DIR / "vocab.json"
    MODEL_PATH = SCRIPT_DIR

# Or if it's in a subdirector
    
    from tokenizer import CharTokenizer
    tokenizer = CharTokenizer.load(VOCAB_PATH)
    model = VisionEncoderDecoderModel.from_pretrained(MODEL_PATH).to(DEVICE)
    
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
    
    logger.info("Model and tokenizer loaded successfully")
except Exception as e:
    logger.error(f"Error loading model: {e}")
    raise

def resize_and_pad(image: Image.Image):
    """Resize and pad image to 384x384"""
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
    """Get the local IP address of the server"""
    try:
        # Create a socket to determine the local IP
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"

def get_all_ips():
    """Get all IP addresses of the server"""
    ips = []
    try:
        hostname = socket.gethostname()
        ips.append(socket.gethostbyname(hostname))
        
        # Get all network interfaces
        for interface in socket.if_nameindex():
            try:
                addr = socket.gethostbyname(socket.gethostname())
                if addr not in ips:
                    ips.append(addr)
            except:
                pass
    except Exception:
        pass
    
    # Add localhost
    ips.append("127.0.0.1")
    ips.append("localhost")
    
    return list(set(ips))

class UDPMulticastBroadcaster:
    """Broadcast server presence via UDP multicast"""
    
    def __init__(self, port=5001, multicast_group='239.0.0.1'):
        self.port = port
        self.multicast_group = multicast_group
        self.running = False
        self.thread = None
        
    def start(self):
        """Start broadcasting server presence"""
        self.running = True
        self.thread = threading.Thread(target=self._broadcast_loop, daemon=True)
        self.thread.start()
        logger.info(f"UDP broadcast started on {self.multicast_group}:{self.port}")
        
    def stop(self):
        """Stop broadcasting"""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
            
    def _broadcast_loop(self):
        """Main broadcast loop"""
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 2)
        
        local_ip = get_local_ip()
        
        while self.running:
            try:
                # Send broadcast to different addresses
                message = f"SERVER:{local_ip}:5000".encode()
                
                # UDP Broadcast
                sock.sendto(message, ('255.255.255.255', self.port))
                sock.sendto(message, ('192.168.1.255', self.port))
                sock.sendto(message, ('10.255.255.255', self.port))
                
                # Multicast
                sock.sendto(message, (self.multicast_group, self.port))
                
                time.sleep(3)  # Broadcast every 3 seconds
            except Exception as e:
                logger.error(f"Broadcast error: {e}")
                time.sleep(5)
        
        sock.close()

@app.route('/discover', methods=['GET', 'OPTIONS'])
def discover():
    """Discovery endpoint for clients to find the server"""
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    return _build_cors_response(jsonify({
        "status": "alive",
        "service": "Samaritan OCR Server",
        "version": "1.0",
        "timestamp": datetime.now().isoformat(),
        "server_ip": get_local_ip(),
        "available_ips": get_all_ips(),
        "port": 5000,
        "capabilities": ["ocr", "text_recognition"]
    }))

@app.route('/health', methods=['GET', 'OPTIONS'])
def health():
    """Health check endpoint"""
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    return _build_cors_response(jsonify({
        "status": "healthy",
        "device": DEVICE,
        "model_loaded": True,
        "timestamp": datetime.now().isoformat()
    }))

@app.route('/server-info', methods=['GET', 'OPTIONS'])
def server_info():
    """Get detailed server information"""
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    return _build_cors_response(jsonify({
        "hostname": socket.gethostname(),
        "local_ip": get_local_ip(),
        "all_ips": get_all_ips(),
        "port": 5000,
        "device": DEVICE,
        "service": "Samaritan OCR Server"
    }))

@app.route('/predict', methods=['POST', 'OPTIONS'])
def predict():
    """OCR prediction endpoint"""
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    try:
        if 'file' not in request.files:
            return _build_cors_response(jsonify({"error": "No file part"}), 400)
        
        file = request.files['file']
        
        if file.filename == '':
            return _build_cors_response(jsonify({"error": "No selected file"}), 400)
        
        # Process image
        image = Image.open(io.BytesIO(file.read()))
        pixel_values = transform(image).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            output_ids = model.generate(pixel_values, max_length=64, num_beams=5)
        
        raw_ids = output_ids[0].cpu().tolist()
        prediction = tokenizer.decode(raw_ids)
        
        # Reverse if needed (based on your original logic)
        prediction = prediction[::-1]
        
        logger.info(f"OCR completed - Text length: {len(prediction)}")
        
        return _build_cors_response(jsonify({
            "success": True,
            "prediction": prediction,
            "text": prediction,
            "length": len(prediction)
        }))
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return _build_cors_response(jsonify({
            "success": False,
            "error": str(e)
        }), 500)

@app.route('/batch-predict', methods=['POST', 'OPTIONS'])
def batch_predict():
    """Batch OCR prediction for multiple images"""
    if request.method == 'OPTIONS':
        return _build_cors_preflight_response()
    
    try:
        if 'files' not in request.files:
            return _build_cors_response(jsonify({"error": "No files part"}), 400)
        
        files = request.files.getlist('files')
        results = []
        
        for file in files:
            try:
                image = Image.open(io.BytesIO(file.read()))
                pixel_values = transform(image).unsqueeze(0).to(DEVICE)
                
                with torch.no_grad():
                    output_ids = model.generate(pixel_values, max_length=64, num_beams=5)
                
                raw_ids = output_ids[0].cpu().tolist()
                prediction = tokenizer.decode(raw_ids)
                prediction = prediction[::-1]
                
                results.append({
                    "filename": file.filename,
                    "success": True,
                    "text": prediction
                })
            except Exception as e:
                results.append({
                    "filename": file.filename,
                    "success": False,
                    "error": str(e)
                })
        
        return _build_cors_response(jsonify({
            "success": True,
            "results": results,
            "total": len(results)
        }))
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return _build_cors_response(jsonify({
            "success": False,
            "error": str(e)
        }), 500)

def _build_cors_preflight_response():
    """Build CORS preflight response"""
    response = jsonify({"status": "ok"})
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "*")
    response.headers.add("Access-Control-Allow-Methods", "*")
    return response

def _build_cors_response(response, status_code=200):
    """Add CORS headers to response"""
    response.headers.add("Access-Control-Allow-Origin", "*")
    response.headers.add("Access-Control-Allow-Headers", "*")
    response.headers.add("Access-Control-Allow-Methods", "*")
    return response, status_code

def print_server_info():
    """Print server information on startup"""
    print("\n" + "="*60)
    print("SAMARITAN OCR SERVER")
    print("="*60)
    print(f"Device: {DEVICE}")
    print(f"Local IP: {get_local_ip()}")
    print("\nAccess URLs:")
    print(f"  • Local:   http://localhost:5000")
    print(f"  • Local:   http://127.0.0.1:5000")
    print(f"  • Network: http://{get_local_ip()}:5000")
    print("\nEndpoints:")
    print("  • GET  /discover     - Service discovery")
    print("  • GET  /health       - Health check")
    print("  • GET  /server-info  - Server information")
    print("  • POST /predict      - OCR prediction")
    print("  • POST /batch-predict - Batch OCR prediction")
    print("="*60)
    print("\nServer is running and broadcasting for discovery...")
    print("Press Ctrl+C to stop\n")

if __name__ == '__main__':
    # Start UDP broadcast service
    broadcaster = UDPMulticastBroadcaster()
    broadcaster.start()
    
    # Print server information
    print_server_info()
    
    try:
        # Run Flask server
        app.run(
            host='0.0.0.0',  # Listen on all interfaces
            port=5000,
            debug=False,
            threaded=True
        )
    except KeyboardInterrupt:
        print("\nShutting down server...")
        broadcaster.stop()
        print("Server stopped")

# Optional: Create a simple client test script
def test_server():
    """Test script to verify server is working"""
    import requests
    
    server_url = "http://localhost:5000"
    
    print("Testing server connection...")
    
    # Test discovery
    try:
        response = requests.get(f"{server_url}/discover")
        print(f"Discovery: {response.json()}")
    except Exception as e:
        print(f"Discovery failed: {e}")
    
    # Test health
    try:
        response = requests.get(f"{server_url}/health")
        print(f"Health: {response.json()}")
    except Exception as e:
        print(f"Health check failed: {e}")

if __name__ == "__main__":
    # Run the server
    app.run(host='0.0.0.0', port=5000, debug=False)