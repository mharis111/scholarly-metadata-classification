import os
import time
import json
import requests
import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM

# ======================================================================
# DEVICE SELECTION (CUDA → MPS → CPU)
# ======================================================================

def get_best_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ======================================================================
# CATEGORY DEFINITIONS (YOUR FINAL LISTS)
# ======================================================================

CATEGORIES = {
    "industry": [
        "Technology", "Healthcare", "Logistics", "Manufacturing",
        "Finance", "Energy systems", "Construction", "Aerospace",
        "Science and education", "Social research", "Industrial products",
        "Consumer products", "IT & telecom"
    ],

    "application_area": [
        "Manufacturing processes", "Supply chain management",
        "Healthcare operations", "Business processes",
        "Transportation systems", "Strategic management",
        "Market modeling", "Asset management",
        "Epidemiology simulation", "Freight traffic modeling",
        "Communication networks", "Machine learning",
        "Management", "Risk analysis", "Project management"
    ],

    "method": [
        "Discrete event modeling", "Agent based modeling",
        "System dynamics modeling", "Multimethod modeling"
    ]
}


# ======================================================================
# UNIFIED PROMPT (Minimal, Stable, Strict)
# ======================================================================

def build_prompt(title, abstract, field):
    """Build minimal deterministic prompt."""

    categories = ", ".join(CATEGORIES[field])

    prompt = f"""
You are an expert in Modeling and Simulation domain. Identify the exactly ONE '{field}' from the following research paper.

Valid categories:
{categories}

Paper:
Title: {title}
Abstract: {abstract}

Rules:
- Output only ONE category from the list.
- Use EXACT spelling.
- NO explanations.
- NO sentences.
- NO extra text.

Answer:
""".strip()

    return prompt


# ======================================================================
# OLLAMA BACKEND
# ======================================================================

def query_ollama(model_name, prompt):
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={"model": model_name, "prompt": prompt, "temperature": 0, "num_predict": 5},
            timeout=60
        )
        data = response.json()
        print(data)
        return data.get("response", "").strip()
    except Exception as e:
        print(f"❌ Ollama error: {e}")
        return ""


# ======================================================================
# HUGGINGFACE BACKEND
# ======================================================================

class HFModelWrapper:
    def __init__(self, model_name):
        print(f"\n🔄 Loading HuggingFace model: {model_name}")

        self.device = get_best_device()
        print(f"→ Device: {self.device}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device.type in ["cuda", "mps"] else torch.float32,
            low_cpu_mem_usage=True
        ).to(self.device)

    def generate(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=5,
                temperature=0.0,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )

        text = self.tokenizer.decode(output[0], skip_special_tokens=True)
        # Remove the prompt to keep only the answer
        return text.replace(prompt, "").strip()


# ======================================================================
# CATEGORY PARSER (Guarantees ONE valid category)
# ======================================================================

def parse_category(text, field):
    if not text:
        return None

    t = text.strip().split("\n")[0].split(".")[0]
    t = t.strip()

    valid = CATEGORIES[field]

    # Exact match
    for cat in valid:
        if t.lower() == cat.lower():
            return cat

    # Partial match
    for cat in valid:
        if cat.lower() in t.lower():
            return cat

    # First 3 words fallback
    words = t.split()
    if len(words) > 3:
        t = " ".join(words[:3])

    # Try again
    for cat in valid:
        if t.lower() in cat.lower() or cat.lower() in t.lower():
            return cat

    return None


# ======================================================================
# UNIFIED CLASSIFIER (chooses backend automatically)
# ======================================================================

class UnifiedClassifier:

    def __init__(self, model_name):
        self.model_name = model_name

        if model_name.startswith("ollama:"):
            self.backend = "ollama"
            self.model_id = model_name.replace("ollama:", "")
            self.hf = None
            print(f"\n🟦 Using OLLAMA backend → {self.model_id}")

        elif model_name.startswith("hf:"):
            self.backend = "hf"
            self.model_id = model_name.replace("hf:", "")
            self.hf = HFModelWrapper(self.model_id)
            print(f"\n🟧 Using HUGGINGFACE backend → {self.model_id}")

        else:
            raise ValueError("Model name must start with 'hf:' or 'ollama:'")

    def predict(self, title, abstract, field):

        prompt = build_prompt(title, abstract, field)
        print(self.backend)
        if self.backend == "ollama":
            raw = query_ollama(self.model_id, prompt)
        else:
            raw = self.hf.generate(prompt)

        return parse_category(raw, field)


# ======================================================================
# EXPERIMENT RUNNER
# ======================================================================

def run_experiment(df, model_name, output_name):

    clf = UnifiedClassifier(model_name)

    predictions = []

    for _, row in df.iterrows():

        title = row["title"]
        abstract = row.get("abstract", "")

        #pred_ind = clf.predict(title, abstract, "industry")
        #pred_app = clf.predict(title, abstract, "application_area")
        pred_mtd = clf.predict(title, abstract, "method")

        predictions.append({
            "title": title,
            "true_industry": row["industry"],
            #"pred_industry": pred_ind,
            "true_application_area": row["application_area"],
            #"pred_application_area": pred_app,
            "true_method": row["method"],
            "pred_method": pred_mtd,
        })

    df_out = pd.DataFrame(predictions)
    df_out.to_csv(output_name, index=False)

    print(f"\n📁 Saved: {output_name}")
    return df_out


# ======================================================================
# MAIN PROGRAM
# ======================================================================

if __name__ == "__main__":

    print("\n=== Unified LLM Classification Pipeline ===\n")

    df = pd.read_csv("updated_papers_final.csv")
    print(f"Loaded {len(df)} papers.")

    print("\nSelect model:")
    print("1. ollama:llama3")
    print("2. ollama:qwen2.5")
    print("3. hf:meta-llama/Llama-3.2-3B-Instruct")
    print("4. hf:Qwen/Qwen2.5-3B-Instruct")

    choice = input("\nEnter choice: ").strip()

    model_map = {
        "1": "ollama:llama3",
        "2": "ollama:qwen2.5",
        "3": "hf:meta-llama/Llama-3.2-3B-Instruct",
        "4": "hf:Qwen/Qwen2.5-3B-Instruct"
    }

    model_name = model_map.get(choice, "ollama:llama3")
    output_file = f"results.csv"

    run_experiment(df, model_name, output_file)