from config import HF_API_KEY
import requests
from PIL import Image
import io
import os
from colorama import init, Fore, Style

init(autoreset=True)

def query_hf_api(api_url, payload=None, files=None):
    headers = {"Authorization": f"Bearer {HF_API_KEY}"}

    try:
        response = requests.post(
            api_url,
            headers=headers,
            json=payload,
            files=files,
            params={"wait_for_model": "true"}
        )

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        return response.json()

    except Exception as e:
        print(f"{Fore.RED}❌ API Error: {e}")
        return None


def get_basic_caption(image, model="nlpconnect/vit-gpt2-image-captioning"):
    print(f"{Fore.YELLOW}🖼️ Generating basic caption...")

    api_url = f"https://api-inference.huggingface.co/models/{model}"

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)

    result = query_hf_api(
        api_url,
        files={"file": buffer}
    )

    if not result or isinstance(result, dict) and "error" in result:
        return f"[Error] {result.get('error', 'Unknown error')}"

    return result[0].get("generated_text", "No caption generated.")


def expand_caption(caption):
    api_url = "https://api-inference.huggingface.co/models/gpt2"

    result = query_hf_api(
        api_url,
        payload={
            "inputs": f"Expand this image caption into a 30-word description:\n{caption}",
            "parameters": {"max_new_tokens": 40}
        }
    )

    if not result or isinstance(result, dict) and "error" in result:
        return f"[Error] {result.get('error', 'Unknown error')}"

    return result[0]["generated_text"]


def main():
    image_path = input("Enter image path: ").strip()

    if not os.path.exists(image_path):
        print(f"{Fore.RED}❌ Image not found")
        return

    image = Image.open(image_path).convert("RGB")

    caption = get_basic_caption(image)
    print(f"{Fore.GREEN}✅ Caption:")
    print(caption)

    if input("Expand? (y/n): ").lower() == "y":
        long_caption = expand_caption(caption)
        print(f"{Fore.CYAN}✨ Expanded:")
        print(long_caption)


if __name__ == "__main__":
    main()

