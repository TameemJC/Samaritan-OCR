import torch
from PIL import Image
from torchvision import transforms
from transformers import VisionEncoderDecoderModel
from tokenizer import CharTokenizer

DEVICE =  "cpu"

tokenizer = CharTokenizer.load("")

max_id_in_vocab = max(tokenizer.vocab.values()) if hasattr(tokenizer, 'vocab') else len(tokenizer.vocab)
special_ids = [tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id]

    # Filter out None values just in case
special_ids = [sid for sid in special_ids if sid is not None]

real_vocab_size = max(max_id_in_vocab, *special_ids) + 1
model = VisionEncoderDecoderModel.from_pretrained("").to(DEVICE)
model.config.decoder_start_token_id = tokenizer.bos_token_id
model.config.pad_token_id = tokenizer.pad_token_id
model.config.eos_token_id = tokenizer.eos_token_id

model.generation_config.decoder_start_token_id = tokenizer.bos_token_id
model.generation_config.pad_token_id = tokenizer.pad_token_id
model.generation_config.eos_token_id = tokenizer.eos_token_id
model.config.vocab_size = real_vocab_size
model.config.decoder.vocab_size = real_vocab_size

def resize_and_pad(image: Image.Image):
    # Ensure RGB (ViT expects 3 channels)
    image = image.convert("RGB")
    w, h = image.size

        # Preserve aspect ratio
    scale = 384 / max(w, h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    image = image.resize((new_w, new_h), Image.BICUBIC)
    # Create white background square
    new_image = Image.new("RGB", (384, 384), (255, 255, 255))

        # Paste top-left (you can center if you prefer)
    new_image.paste(image, (0, 0))

    return new_image

transform = transforms.Compose([
    transforms.Lambda(lambda img: img.convert("RGB")),

    transforms.Lambda(lambda img: resize_and_pad(img)),  # same logic as dataset

    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5],
                         std=[0.5, 0.5, 0.5])
])

image = Image.open("")
pixel_values = transform(image).unsqueeze(0).to(DEVICE)


with torch.no_grad():
    encoder_outputs = model.get_encoder()(pixel_values)
    print("Encoder mean:", encoder_outputs.last_hidden_state.mean().item())
    output_ids = model.generate(
    pixel_values.to(DEVICE),
    max_length=64,
    num_beams=5,
)
raw_ids = output_ids[0].cpu().tolist()
prediction = tokenizer.decode(raw_ids)
print("Prediction:", prediction[::-1])


