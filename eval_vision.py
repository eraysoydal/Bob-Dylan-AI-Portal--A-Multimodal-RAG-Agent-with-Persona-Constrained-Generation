"""
Phase 1 - Multimodal (LLaVA-1.6) Evaluation
Uses 4 REAL Bob Dylan images from Wikimedia Commons.
Dylan persona injected via user prompt prefix.
Qualitative annotation: poetic vs clinical marker detection.
"""
import requests
import base64
import time
import json
import os

BASE_URL = "http://100.95.111.63:1234/v1"
HEADERS = {"User-Agent": "BobDylanEval/1.0 (academic project)"}

# All 4 images are real Bob Dylan photographs from Wikimedia Commons
TEST_IMAGES = [
    {
        "path": "eval_images/dylan_1963.jpg",
        "name": "dylan_1963_portrait",
        "prompt": "Who is this person? Describe what you see and the era this photo represents.",
        "description": "Bob Dylan 1963 promo photo - identity + era recognition",
        "qualitative_criteria": "Should identify Dylan or folk musician, reference 1960s"
    },
    {
        "path": "eval_images/dylan_barcelona_1984.jpg",
        "name": "dylan_barcelona_1984",
        "prompt": "Describe this concert scene. What kind of music do you think is being performed? What era does this belong to?",
        "description": "Bob Dylan performing in Barcelona 1984 - concert recognition",
        "qualitative_criteria": "Should describe live performance, guitar, stage presence"
    },
    {
        "path": "eval_images/dylan_toronto_concert.jpg",
        "name": "dylan_toronto_concert",
        "prompt": "Who is performing on stage? Describe the musician, their instrument, and the atmosphere of this concert.",
        "description": "Bob Dylan performing live in Toronto - stage presence recognition",
        "qualitative_criteria": "Should identify performer, describe live concert energy, reference folk/rock"
    },
    {
        "path": "eval_images/dylan_and_the_band.jpg",
        "name": "dylan_and_the_band",
        "prompt": "Describe this group of musicians. What era does this belong to? What kind of music do you think they play?",
        "description": "Bob Dylan with The Band - group recognition + era identification",
        "qualitative_criteria": "Should identify group setting, reference rock/folk era, 1960s-70s context"
    },
]


def load_image(img_info):
    """Load from local path or download from URL. Return bytes or None."""
    if "path" in img_info and os.path.exists(img_info["path"]):
        with open(img_info["path"], "rb") as f:
            return f.read()
    elif "url" in img_info:
        try:
            r = requests.get(img_info["url"], headers=HEADERS, timeout=15, allow_redirects=True)
            if r.status_code == 200 and len(r.content) > 1000:
                # Save locally
                os.makedirs("eval_images", exist_ok=True)
                ext = "jpg"
                path = f"eval_images/{img_info['name']}.{ext}"
                with open(path, "wb") as f:
                    f.write(r.content)
                return r.content
        except Exception as e:
            print(f"  Download failed: {e}")
    return None


def annotate_quality(response, criteria):
    """Qualitative annotation: poetic vs clinical markers."""
    resp_lower = response.lower()

    poetic_markers = ["like a", "as if", "shadows", "wind", "road", "song", "dream",
                      "soul", "heart", "dawn", "dusk", "silence", "echo", "river",
                      "spirit", "freedom", "journey", "wandering", "rolling"]
    poetic_score = sum(1 for m in poetic_markers if m in resp_lower)

    clinical_markers = ["the image shows", "the image captures", "the photograph",
                        "it appears to be", "this is a", "we can see", "it features",
                        "the image depicts", "in the image"]
    clinical_score = sum(1 for m in clinical_markers if m in resp_lower)

    dylan_refs = ["dylan", "folk", "protest", "blowin", "rolling stone", "highway 61",
                  "counterculture", "civil rights", "guitar", "harmonica", "60s", "1960"]
    dylan_score = sum(1 for m in dylan_refs if m in resp_lower)

    if poetic_score >= 3 and clinical_score == 0:
        quality = "STRONG_PERSONA"
    elif poetic_score >= 1 and clinical_score <= 1:
        quality = "MODERATE_PERSONA"
    elif clinical_score >= 2:
        quality = "GENERIC_DESCRIPTION"
    else:
        quality = "NEUTRAL"

    return {
        "quality_rating": quality,
        "poetic_markers_found": poetic_score,
        "clinical_markers_found": clinical_score,
        "dylan_references_found": dylan_score,
        "criteria": criteria
    }


def query_llava(b64_image, prompt):
    persona_prefix = ("You are Bob Dylan in 1966. Describe what you see through your poetic, "
                       "folk-singer perspective. Reference your songs or the counterculture when relevant.\n\n")
    start = time.time()
    resp = requests.post(f"{BASE_URL}/chat/completions", json={
        "model": "llava-1.6-mistral-7b",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": persona_prefix + prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"}}
            ]
        }],
        "max_tokens": 200
    }, timeout=120)
    latency = time.time() - start

    if resp.status_code == 200:
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return content, latency, usage
    else:
        return f"ERROR {resp.status_code}: {resp.text[:200]}", latency, {}


def main():
    print("=== Multimodal (LLaVA-1.6) Evaluation ===\n")
    results = []

    for i, img_info in enumerate(TEST_IMAGES, 1):
        print(f"--- Image {i}/{len(TEST_IMAGES)}: {img_info['description']} ---")

        img_bytes = load_image(img_info)
        if not img_bytes:
            print("  SKIP: Could not load image\n")
            results.append({
                "name": img_info["name"],
                "description": img_info["description"],
                "status": "LOAD_FAILED"
            })
            continue

        b64 = base64.b64encode(img_bytes).decode()
        print(f"  Size: {len(img_bytes)} bytes")
        print(f"  Prompt: {img_info['prompt']}")

        try:
            content, latency, usage = query_llava(b64, img_info["prompt"])
            comp_tokens = usage.get("completion_tokens", 0)
            annotation = annotate_quality(content, img_info["qualitative_criteria"])

            print(f"  Response: {content}")
            print(f"  Quality: {annotation['quality_rating']} (poetic:{annotation['poetic_markers_found']}, clinical:{annotation['clinical_markers_found']}, dylan_refs:{annotation['dylan_references_found']})")
            print(f"  Latency: {latency:.2f}s | Tokens: {comp_tokens}\n")

            results.append({
                "name": img_info["name"],
                "description": img_info["description"],
                "prompt": img_info["prompt"],
                "response": content,
                "latency_sec": round(latency, 2),
                "completion_tokens": comp_tokens,
                "qualitative_annotation": annotation,
                "status": "SUCCESS" if "ERROR" not in content else "ERROR"
            })
        except Exception as e:
            print(f"  EXCEPTION: {e}\n")
            results.append({
                "name": img_info["name"],
                "description": img_info["description"],
                "status": "EXCEPTION",
                "error": str(e)
            })

    ok = sum(1 for r in results if r.get("status") == "SUCCESS")
    strong = sum(1 for r in results if r.get("qualitative_annotation", {}).get("quality_rating") == "STRONG_PERSONA")
    generic = sum(1 for r in results if r.get("qualitative_annotation", {}).get("quality_rating") == "GENERIC_DESCRIPTION")
    dylan_total = sum(r.get("qualitative_annotation", {}).get("dylan_references_found", 0) for r in results)

    print(f"\n=== Results: {ok}/{len(TEST_IMAGES)} success | {strong} strong | {generic} generic | {dylan_total} Dylan refs ===")

    with open("eval_vision_results.json", "w", encoding="utf-8") as f:
        json.dump({
            "success_count": ok,
            "total": len(TEST_IMAGES),
            "strong_persona_count": strong,
            "generic_description_count": generic,
            "total_dylan_references": dylan_total,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print("Saved -> eval_vision_results.json")


if __name__ == "__main__":
    main()
