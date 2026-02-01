import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import pandas as pd
from tqdm import tqdm
import time
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# MODEL WRAPPER CLASS
# ============================================================================

class LocalLLMClassifier:
    """Wrapper for HuggingFace models for classification tasks"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.device = self._get_device()
        print(f"\n{'='*70}")
        print(f"Loading: {model_name}")
        print(f"Device: {self.device}")
        print(f"{'='*70}")
        
        # Load tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            print("✓ Tokenizer loaded")
        except Exception as e:
            print(f"✗ Tokenizer error: {e}")
            raise
        
        # Load model
        try:
            model_kwargs = {
                "trust_remote_code": True,
                "low_cpu_mem_usage": True,
            }
            
            if self.device == "cuda":
                model_kwargs["torch_dtype"] = torch.float16
                model_kwargs["device_map"] = "auto"
            elif self.device == "mps":
                model_kwargs["torch_dtype"] = torch.float16
            else:
                model_kwargs["torch_dtype"] = torch.float32
            
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                **model_kwargs
            )
            
            # Move to device if not using device_map
            if self.device in ["mps", "cpu"]:
                self.model = self.model.to(self.device)
            
            print("✓ Model loaded")
        except Exception as e:
            print(f"✗ Model error: {e}")
            raise
        
        # Create pipeline
        try:
            pipeline_kwargs = {
                "task": "text-generation",
                "model": self.model,
                "tokenizer": self.tokenizer,
                "return_full_text": False,
                "pad_token_id": self.tokenizer.pad_token_id,
            }
            
            if self.device == "cuda":
                pipeline_kwargs["device"] = 0
            elif self.device == "mps":
                # MPS doesn't support device parameter in pipeline
                pass
            else:
                pipeline_kwargs["device"] = -1
            
            self.pipeline = pipeline(**pipeline_kwargs)
            print("✓ Pipeline ready")
            print(f"{'='*70}\n")
        except Exception as e:
            print(f"✗ Pipeline error: {e}")
            raise
    
    def _get_device(self) -> str:
        """Determine best available device"""
        if torch.cuda.is_available():
            return "cuda"
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    
    def generate(self, prompt: str, max_new_tokens: int = 20, temperature: float = 0.01) -> str:
        """Generate text from prompt"""
        try:
            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,  # Completely deterministic
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "num_beams": 1,  # Greedy
        }

        
        # Add stop sequences to prevent long generation
            if hasattr(self.tokenizer, 'encode'):
                stop_strings = ['\n', '.', ',', 'because', 'as it']
                # Note: stop_strings parameter may not work with all models
                # Alternative is to just use shorter max_new_tokens
        
            if temperature > 0.05:  # CHANGED threshold
                generation_kwargs["top_p"] = 0.9
                generation_kwargs["top_k"] = 50
        
            result = self.pipeline(prompt, **generation_kwargs)
        
            if result and len(result) > 0:
                generated = result[0]['generated_text'].strip()
            
                # Stop at first newline or period
                for stop_char in ['\n', '.', ',', ';']:
                    if stop_char in generated:
                        generated = generated.split(stop_char)[0].strip()
            
                return generated
            return None
        
        except Exception as e:
            print(f"    Generation error: {str(e)[:100]}")
            return None
    
    def cleanup(self):
        """Free up memory"""
        del self.model
        del self.tokenizer
        del self.pipeline
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# ============================================================================
# PROMPT TEMPLATES
# ============================================================================

def create_separate_prompt_v1(title, abstract, field, use_abstract=True):
    """Version 1: Chain-of-thought with reasoning"""
    
    categories = {
        'industry': """Technology, Healthcare, Logistics, Manufacturing, Finance, Energy systems, Construction, Aerospace, Science and education, Social research, Industrial products, Consumer products, IT & telecom""",
        
        'application_area': """Manufacturing processes, Supply chain management, Healthcare operations, Business processes, Transportation systems, Strategic management, Market modeling, Asset management, Epidemiology simulation, Freight traffic modeling, Communication networks, Machine learning, Management, Risk analysis, Project management""",
        
        'method': """Discrete event modeling, Agent based modeling, System dynamics modeling, Multimethod modeling"""
    }
    
    if use_abstract and abstract and pd.notna(abstract) and str(abstract).strip():
        context = f"Title: {title}\n\nAbstract: {abstract}"
    else:
        context = f"Title: {title}"
    
    prompt = f"""You are an expert at classifying research papers in Simulation and Modeling.

Task: Classify this paper into EXACTLY ONE {field.replace('_', ' ')} category.

Available categories:
{categories[field]}

Paper:
{context}

Instructions:
1. Read the title and abstract carefully
2. Identify the main topic and domain
3. Select the SINGLE most relevant category from the list above
4. Use the EXACT category name as written (spelling and capitalization matter)
5. Do NOT create new categories

Think step-by-step:
- What is the main subject/domain?
- What keywords indicate the category?
- Which category from the list best matches?

Your answer (category name only):"""
    
    return prompt

def create_separate_prompt_v2(title, abstract, field, use_abstract=True):
    """Version 2: Direct and explicit"""
    
    categories = {
        'industry': """Technology, Healthcare, Logistics, Manufacturing, Finance, Energy systems, Construction, Aerospace, Science and education, Social research, Industrial products, Consumer products, IT & telecom""",
        
        'application_area': """Manufacturing processes, Supply chain management, Healthcare operations, Business processes, Transportation systems, Strategic management, Market modeling, Asset management, Epidemiology simulation, Freight traffic modeling, Communication networks, Machine learning, Management, Risk analysis, Project management""",
        
        'method': """Discrete event modeling, Agent based modeling, System dynamics modeling, Multimethod modeling"""
    }
    
    if use_abstract and abstract and pd.notna(abstract) and str(abstract).strip():
        context = f"Title: {title}\n\nAbstract: {abstract}"
    else:
        context = f"Title: {title}"
    
    field_name = field.replace('_', ' ').title()
    
    prompt = f"""You are an expert classifier for Simulation and Modeling research papers.

TASK: Classify the {field_name} of this paper.

CATEGORIES (choose exactly one):
{categories[field]}

PAPER:
{context}

INSTRUCTIONS:
- Choose the MOST relevant category
- Copy the category name EXACTLY as written above
- Respond with ONLY the category name
- Do NOT add explanations, reasoning, or extra text
- Do NOT write complete sentences
- Just the category name, nothing more

{field_name}:"""
    
    return prompt

def create_separate_prompt_v3(title, abstract, field, use_abstract=True):
    """Version 3: Few-shot with examples"""
    
    categories = {
        'industry': """Technology, Healthcare, Logistics, Manufacturing, Finance, Energy systems, Construction, Aerospace, Science and education, Social research, Industrial products, Consumer products, IT & telecom""",
        
        'application_area': """Manufacturing processes, Supply chain management, Healthcare operations, Business processes, Transportation systems, Strategic management, Market modeling, Asset management, Epidemiology simulation, Freight traffic modeling, Communication networks, Machine learning, Management, Risk analysis, Project management""",
        
        'method': """Discrete event modeling, Agent based modeling, System dynamics modeling, Multimethod modeling"""
    }
    
    # Field-specific examples
    examples = {
        'industry': """Example 1:
Title: "Machine Learning in Hospital Emergency Rooms"
Answer: Healthcare

Example 2:
Title: "Supply Chain Optimization in Automotive Manufacturing"
Answer: Manufacturing""",
        
        'application_area': """Example 1:
Title: "Optimizing warehouse operations using simulation"
Answer: Manufacturing processes

Example 2:
Title: "Modeling disease spread in urban populations"
Answer: Epidemiology simulation""",
        
        'method': """Example 1:
Title: "Using discrete-event simulation to model factory operations"
Answer: Discrete event modeling

Example 2:
Title: "Combining system dynamics and agent-based approaches"
Answer: Multimethod modeling"""
    }
    
    if use_abstract and abstract and pd.notna(abstract) and str(abstract).strip():
        context = f"Title: {title}\n\nAbstract: {abstract}"
    else:
        context = f"Title: {title}"
    
    field_name = field.replace('_', ' ')
    
    prompt = f"""Classify research papers in Simulation and Modeling into {field_name} categories.

Categories:
{categories[field]}

{examples[field]}

Now classify this paper:
{context}

Rules:
- Choose EXACTLY ONE category from the list
- Use the exact spelling and capitalization
- No explanations, just the category name

Answer:"""
    
    return prompt

# ============================================================================
# CLASSIFICATION FUNCTIONS
# ============================================================================

def parse_response(response_text: str, field: str = None) -> str:
    """Clean and parse model response - extract ONLY the category"""
    
    if not response_text:
        return None
    
    text = str(response_text).strip()
    
    # Define valid categories for validation
    valid_categories = {
        'industry': ['Technology', 'Healthcare', 'Logistics', 'Manufacturing', 
                    'Finance', 'Energy systems', 'Construction', 'Aerospace', 
                    'Science and education', 'Social research', 'Industrial products', 
                    'Consumer products', 'IT & telecom'],
        'application_area': ['Manufacturing processes', 'Supply chain management', 
                            'Healthcare operations', 'Business processes', 
                            'Transportation systems', 'Strategic management', 
                            'Market modeling', 'Asset management', 
                            'Epidemiology simulation', 'Freight traffic modeling', 
                            'Communication networks', 'Machine learning', 
                            'Management', 'Risk analysis', 'Project management'],
        'method': ['Discrete event modeling', 'Agent based modeling', 
                  'System dynamics modeling', 'Multimethod modeling']
    }
    
    # Remove common prefixes
    prefixes = [
        'Answer:', 'Category:', 'Industry:', 'Application Area:', 
        'Application area:', 'Method:', 'Response:', 'Classification:', 
        'Result:', 'The category is:', 'My answer:', 'The answer is:',
        'Based on', 'According to', 'I would classify', 'This paper',
        'The most relevant', 'I classify', 'Classification:'
    ]
    
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    
    # Split by common delimiters and take first part
    for delimiter in ['\n', '.', ',', ';', ':', 'because', 'as it', 'since']:
        if delimiter in text:
            text = text.split(delimiter)[0].strip()
    
    # Remove markdown and quotes
    text = text.strip('*"`\'- ')
    
    # If field is provided, try to match against valid categories
    if field and field in valid_categories:
        text_lower = text.lower()
        
        # Try exact match (case insensitive)
        for category in valid_categories[field]:
            if text_lower == category.lower():
                return category
        
        # Try if response contains the category
        for category in valid_categories[field]:
            if category.lower() in text_lower:
                return category
        
        # Try partial match (first N words)
        text_words = text.split()
        for category in valid_categories[field]:
            category_words = category.split()
            # Check if first words match
            if len(text_words) >= len(category_words):
                if ' '.join(text_words[:len(category_words)]).lower() == category.lower():
                    return category
    
    # If still too long, take first few words (max 4 words for categories)
    words = text.split()
    if len(words) > 4:
        text = ' '.join(words[:4])
    
    # Final length check - categories shouldn't be very long
    if len(text) > 60:
        text = text[:60]
    
    return text.strip() if text else None

def classify_single_field(classifier, title, abstract, field, use_abstract=True, 
                          prompt_version="v1", max_retries=3):
    """Classify ONE field using HuggingFace model"""
    
    # Select prompt (keep existing code)
    if prompt_version == "v1":
        prompt = create_separate_prompt_v1(title, abstract, field, use_abstract)
    elif prompt_version == "v2":
        prompt = create_separate_prompt_v2(title, abstract, field, use_abstract)
    elif prompt_version == "v3":
        prompt = create_separate_prompt_v3(title, abstract, field, use_abstract)
    else:
        prompt = create_separate_prompt_v1(title, abstract, field, use_abstract)
    
    for attempt in range(max_retries):
        try:
            # Generate response
            raw_response = classifier.generate(
                prompt,
                max_new_tokens=15,  # CHANGED: Much shorter
                temperature=0.01    # CHANGED: More deterministic
            )
            
            if not raw_response:
                if attempt < max_retries - 1:
                    time.sleep(1)
                continue
            
            # Parse response with field validation
            prediction = parse_response(raw_response, field=field)  # CHANGED: Pass field
            
            # Debug: Show what was generated vs parsed
            if prediction and len(raw_response) > len(prediction) + 10:
                print(f"    [{field}] Generated: {raw_response[:50]}... → Parsed: {prediction}")
            
            if prediction:
                return prediction
            elif attempt < max_retries - 1:
                time.sleep(1)
        
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"    Retry {attempt + 1}: {str(e)[:50]}")
                time.sleep(2)
            else:
                print(f"    Failed: {str(e)[:50]}")
                return None
    
    return None

def classify_separate_prompts(classifier, title, abstract, use_abstract=True, prompt_version="v1"):
    """Classify all three fields using separate prompts"""
    
    results = {
        'industry': None,
        'application_area': None,
        'method': None
    }
    
    for field in ['industry', 'application_area', 'method']:
        prediction = classify_single_field(
            classifier, 
            title, 
            abstract, 
            field, 
            use_abstract,
            prompt_version
        )
        results[field] = prediction
    
    return results

# ============================================================================
# EXPERIMENT RUNNER
# ============================================================================

def run_experiment(df, classifier, model_display_name, use_abstract=True, 
                   prompt_version="v1", experiment_name="experiment"):
    """Run classification experiment"""
    
    print(f"\n{'='*80}")
    print(f"MODEL: {model_display_name}")
    print(f"PROMPT: {prompt_version}")
    print(f"INPUT: {'Title + Abstract' if use_abstract else 'Title Only'}")
    print(f"PAPERS: {len(df)}")
    print(f"{'='*80}\n")
    
    # Test first paper
    print("Testing with first paper...")
    test_result = classify_separate_prompts(
        classifier,
        df.iloc[0]['title'],
        df.iloc[0].get('abstract', ''),
        use_abstract,
        prompt_version
    )
    print(f"Test result: {test_result}\n")
    
    if all(v is None for v in test_result.values()):
        print("⚠️  WARNING: Test returned all empty!")
        response = input("Continue? (y/n): ")
        if response.lower() != 'y':
            return None
    
    # Run on full dataset
    results = []
    start_time = time.time()
    empty_count = 0
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=model_display_name):
        
        title = row['title']
        abstract = row.get('abstract', '')
        
        predictions = classify_separate_prompts(
            classifier, 
            title, 
            abstract, 
            use_abstract, 
            prompt_version
        )
        
        # Count empties
        if all(v is None for v in predictions.values()):
            empty_count += 1
        
        results.append({
            'title': title,
            'true_industry': row['industry'],
            'pred_industry': predictions['industry'],
            'true_application_area': row['application_area'],
            'pred_application_area': predictions['application_area'],
            'true_method': row['method'],
            'pred_method': predictions['method']
        })
        
        # Progress report every 25
        if (idx + 1) % 25 == 0:
            elapsed = time.time() - start_time
            rate = (idx + 1) / (elapsed / 60)
            remaining = (len(df) - idx - 1) / rate if rate > 0 else 0
            empty_pct = empty_count / (idx + 1) * 100
            print(f"  [{idx+1}/{len(df)}] Rate: {rate:.1f} papers/min | ETA: {remaining:.0f}min | Empty: {empty_pct:.1f}%")
    
    elapsed = time.time() - start_time
    
    # Save results
    results_df = pd.DataFrame(results)
    safe_model_name = model_display_name.replace("/", "_").replace(":", "_")
    filename = f'results_{safe_model_name}_{prompt_version}_{experiment_name}.csv'
    results_df.to_csv(filename, index=False)
    
    # Report stats
    total_preds = len(results_df) * 3
    empty_preds = (results_df['pred_industry'].isna().sum() + 
                   results_df['pred_application_area'].isna().sum() + 
                   results_df['pred_method'].isna().sum())
    
    print(f"\n{'='*80}")
    print(f"✓ Completed in {elapsed/60:.1f} minutes")
    print(f"✓ Empty predictions: {empty_preds}/{total_preds} ({empty_preds/total_preds*100:.1f}%)")
    print(f"✓ Saved: {filename}")
    print(f"{'='*80}\n")
    
    return results_df

def run_all_experiments(df, model_configs, prompt_versions=["v1"]):
    """Run all experiments across multiple models
    
    Args:
        df: DataFrame with papers
        model_configs: List of (model_path, display_name) tuples
        prompt_versions: List of prompt versions to test
    """
    
    all_results = {}
    total_start = time.time()
    
    print("\n" + "="*80)
    print("MULTI-MODEL CLASSIFICATION EXPERIMENTS")
    print("="*80)
    print(f"Dataset: {len(df)} papers")
    print(f"Models: {len(model_configs)}")
    print(f"Prompt versions: {prompt_versions}")
    print(f"Total experiments: {len(model_configs) * len(prompt_versions) * 2}")
    print("="*80)
    
    for model_name, display_name in model_configs:
        print(f"\n{'#'*80}")
        print(f"# MODEL: {model_name}")
        print(f"{'#'*80}")
        
        try:
            # Load model
            classifier = LocalLLMClassifier(model_name)
            
            for prompt_version in prompt_versions:
                # Title only
                print(f"\n>>> Title Only - {prompt_version.upper()}")
                results_title = run_experiment(
                    df, 
                    classifier,
                    display_name,
                    use_abstract=False,
                    prompt_version=prompt_version,
                    experiment_name="title_only"
                )
                
                if results_title is not None:
                    all_results[f"{display_name}_{prompt_version}_title_only"] = results_title
                
                # Title + Abstract
                print(f"\n>>> Title + Abstract - {prompt_version.upper()}")
                results_abstract = run_experiment(
                    df, 
                    classifier,
                    display_name,
                    use_abstract=True,
                    prompt_version=prompt_version,
                    experiment_name="title_abstract"
                )
                
                if results_abstract is not None:
                    all_results[f"{display_name}_{prompt_version}_title_abstract"] = results_abstract
            
            # Cleanup
            print("Cleaning up model...")
            classifier.cleanup()
            del classifier
            
        except Exception as e:
            print(f"\n✗ Error with {model_name}: {e}")
            print("Continuing with next model...\n")
            continue
    
    total_elapsed = time.time() - total_start
    
    print("\n" + "="*80)
    print("ALL EXPERIMENTS COMPLETE!")
    print("="*80)
    print(f"Total time: {total_elapsed/60:.1f} minutes ({total_elapsed/3600:.1f} hours)")
    print(f"Successful experiments: {len(all_results)}")
    print("\nGenerated files:")
    for filename in sorted([f"results_{k}.csv" for k in all_results.keys()]):
        if os.path.exists(filename):
            print(f"  ✓ {filename}")
    
    return all_results

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("\n" + "="*80)
    print("LOCAL LLM CLASSIFICATION - HUGGINGFACE TRANSFORMERS")
    print("="*80)
    
    # Check for dataset
    dataset_file = 'updated_papers_final.csv'
    if not os.path.exists(dataset_file):
        dataset_file = 'updated_papers_final.csv'
        if not os.path.exists(dataset_file):
            print("\n❌ ERROR: Dataset not found!")
            print("Looking for: updated_papers_final.csv")
            exit(1)
    
    df = pd.read_csv(dataset_file)
    print(f"\n✓ Loaded: {dataset_file}")
    print(f"✓ Papers: {len(df)}")
    
    # Check for abstracts
    has_abstracts = 'abstract' in df.columns and df['abstract'].notna().sum() > 0
    if has_abstracts:
        print(f"✓ Abstracts: {df['abstract'].notna().sum()}/{len(df)} ({df['abstract'].notna().sum()/len(df)*100:.0f}%)")
    else:
        print("⚠ No abstracts available - will run title-only experiments")
    
    # Define models
    print("\n" + "="*80)
    print("AVAILABLE MODELS:")
    print("="*80)
    print("1. Qwen/Qwen2.5-1.5B-Instruct  (Small, fast)")
    print("2. Qwen/Qwen2.5-3B-Instruct    (Medium)")
    print("3. Qwen/Qwen2.5-7B-Instruct    (Large, needs 16GB VRAM)")
    print("4. meta-llama/Llama-3.2-3B-Instruct")
    print("5. Custom (enter model path)")
    print("="*80)
    
    model_choice = input("\nSelect models (comma-separated numbers, e.g., 1,2): ").strip()
    
    model_map = {
        '1': ("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5_1.5b"),
        '2': ("Qwen/Qwen2.5-3B-Instruct", "qwen2.5_3b"),
        '3': ("Qwen/Qwen2.5-7B-Instruct", "qwen2.5_7b"),
        '4': ("meta-llama/Llama-3.2-3B-Instruct", "llama3.2_3b"),
    }
    
    model_configs = []
    for choice in model_choice.split(','):
        choice = choice.strip()
        if choice in model_map:
            model_configs.append(model_map[choice])
        elif choice == '5':
            custom_path = input("Enter model path: ").strip()
            custom_name = input("Enter display name: ").strip()
            model_configs.append((custom_path, custom_name))
    
    if not model_configs:
        print("No models selected, using Qwen 1.5B")
        model_configs = [("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5_1.5b")]
    
    print(f"\n✓ Selected models: {[m[1] for m in model_configs]}")
    
    # Select prompt versions
    print("\n" + "="*80)
    print("PROMPT VERSIONS:")
    print("="*80)
    print("1. v1 - Chain-of-thought (recommended)")
    print("2. v2 - Direct and explicit")
    print("3. v3 - Few-shot with examples")
    print("4. All versions (for comparison)")
    print("="*80)
    
    prompt_choice = input("\nSelect (1-4): ").strip()
    
    if prompt_choice == "1":
        prompt_versions = ["v1"]
    elif prompt_choice == "2":
        prompt_versions = ["v2"]
    elif prompt_choice == "3":
        prompt_versions = ["v3"]
    elif prompt_choice == "4":
        prompt_versions = ["v1", "v2", "v3"]
    else:
        print("Invalid choice, using v1")
        prompt_versions = ["v1"]
    
    print(f"\n✓ Prompt versions: {prompt_versions}")
    
    # Estimate time
    num_experiments = len(model_configs) * len(prompt_versions) * 2
    est_time_per_paper = 5  # seconds per paper per experiment
    total_est_time = (len(df) * num_experiments * est_time_per_paper) / 60
    
    # Run experiments
    try:
        all_results = run_all_experiments(df, model_configs, prompt_versions)
        
        print("\n✨ Experiments complete!")
        print(f"\nNext step: Run evaluation script")
        print(f"  python evaluate_results.py")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user")
        print("Partial results have been saved.")
    except Exception as e:
        print(f"\n\n✗ Error: {e}")
        import traceback
        traceback.print_exc()