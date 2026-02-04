import os
import torch
import numpy as np
from datasets import load_dataset
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from tqdm.auto import tqdm

def run_dataset_ocr(dataset_name="Teklia/IAM-line", output_dir="output_md", limit=20):
    # 1. Setup Local Output Directory
    # This will create a folder in the same directory as your script
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 2. Initialize TrOCR
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "microsoft/trocr-large-handwritten"
    
    print(f"--- Running on {device.upper()} ---")
    print(f"Loading model: {model_name}...")
    
    # These will be cached in your user home folder (~/.cache/huggingface)
    processor = TrOCRProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name).to(device)

    # 3. Load or Download the Dataset
    # streaming=True prevents downloading the whole 1GB+ dataset at once
    print(f"Connecting to dataset: {dataset_name}...")
    ds = load_dataset(dataset_name, split='train', streaming=True)

    print(f"Processing first {limit} images...")

    # 4. Processing Loop
    for i, entry in enumerate(tqdm(ds, total=limit)):
        if i >= limit:
            break
            
        image = entry['image'].convert("RGB")
        ground_truth = entry.get('text', 'No Label')
        
        # Perform OCR
        pixel_values = processor(image, return_tensors="pt").pixel_values.to(device)
        
        with torch.no_grad():
            generated_ids = model.generate(pixel_values)
            ocr_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # 5. Save to local Markdown files
        file_path = os.path.join(output_dir, f"line_{i:04d}.md")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(f"## Handwritten Line {i}\n\n")
            f.write(f"**TrOCR Prediction:**\n> {ocr_text}\n\n")
            f.write(f"**Original Label (Ground Truth):**\n> {ground_truth}\n")

    print(f"\n Done! Files saved to the folder: {os.path.abspath(output_dir)}")

if __name__ == "__main__":
    # If you want to download the dataset locally first, uncomment these lines:
    # print("Downloading full dataset...")
    # full_ds = load_dataset("Teklia/IAM-line")
    # full_ds.save_to_disk("iam_line_dataset_local")
    
    run_dataset_ocr(limit=20)