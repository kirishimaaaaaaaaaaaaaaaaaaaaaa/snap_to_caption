from config import HF_API_KEY
import requests
from PIL import Image
import io
import os
from colorama import init, Fore, Style

init(autoreset=True)

CAPTION_MODEL = "nlpconnect/vit-gpt2-image-captioning"
TEXT_MODEL = "gpt2"

def query_hf_api(api_url, files=None, payload=None):
    headers = {
        "Authorization": f"Bearer {HF_API_KEY}"
    }

    try:
        response = requests.post(
            api_url,
            headers=headers,
            files=files,
            json=payload,
            params={"wait_for_model": "true"}
        )

        if response.status_code != 200:
            raise Exception(f"HTTP {response.status_code}: {response.text}")

        return response.json()

    except Exception as e:
        print(f"{Fore.RED}❌ API Error: {e}")
        return None


def get_basic_caption(image: Image.Image):
    print(f"{Fore.YELLOW}🖼️ Generating basic caption...")

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    buffer.seek(0)

    api_url = f"https://api-inference.huggingface.co/models/{CAPTION_MODEL}"

    result = query_hf_api(
        api_url,
        files={"file": buffer}
    )

    if not result or isinstance(result, dict) and "error" in result:
        return f"[Error] {result.get('error', 'Unknown error')}"

    return result[0].get("generated_text", "No caption generated.")


def expand_caption(caption):
    print(f"{Fore.YELLOW}📝 Expanding caption...")

    prompt = f"Expand this image caption into a vivid 30-word description:\n{caption}"

    api_url = f"https://api-inference.huggingface.co/models/{TEXT_MODEL}"

    result = query_hf_api(
        api_url,
        payload={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 40,
                "temperature": 0.8
            }
        }
    )

    if not result or isinstance(result, dict) and "error" in result:
        return f"[Error] {result.get('error', 'Unknown error')}"

    return result[0]["generated_text"]


def main():
    image_path = input("📂 Enter image path: ").strip()

    if not os.path.exists(image_path):
        print(f"{Fore.RED}❌ Image not found.")
        return

    image = Image.open(image_path).convert("RGB")

    caption = get_basic_caption(image)
    print(f"{Fore.GREEN}✅ Basic Caption:")
    print(f"{Style.BRIGHT}{caption}")

    choice = input("\n🔁 Expand to longer description? (y/n): ").lower()

    if choice == "y":
        expanded = expand_caption(caption)
        print(f"\n{Fore.CYAN}✨ Expanded Description:")
        print(f"{Style.BRIGHT}{expanded}")


if __name__ == "__main__":
    main()
