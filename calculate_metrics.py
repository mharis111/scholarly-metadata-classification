import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
import glob
import warnings
warnings.filterwarnings('ignore')

def normalize_text(text):
    """Normalize text for comparison"""
    if pd.isna(text):
        return ""
    return str(text).strip().lower()

def calculate_metrics(true_vals, pred_vals):
    """Calculate precision, recall, F1 (both weighted and macro)"""
    
    # Clean the data
    true_clean = []
    pred_clean = []
    
    for t, p in zip(true_vals, pred_vals):
        t_norm = normalize_text(t)
        p_norm = normalize_text(p)
        
        # Take first label if multi-label (split by |)
        t_label = t_norm.split('|')[0].strip() if t_norm else 'unknown'
        p_label = p_norm.split('|')[0].strip() if p_norm else 'unknown'
        
        true_clean.append(t_label)
        pred_clean.append(p_label)
    
    # Calculate weighted metrics
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        true_clean, pred_clean, average='weighted', zero_division=0
    )
    
    # Calculate macro metrics
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        true_clean, pred_clean, average='macro', zero_division=0
    )
    
    # Calculate accuracy
    accuracy = sum([1 for t, p in zip(true_clean, pred_clean) if t == p]) / len(true_clean)
    
    return {
        'precision_weighted': precision_w * 100,
        'recall_weighted': recall_w * 100,
        'f1_weighted': f1_w * 100,
        'precision_macro': precision_m * 100,
        'recall_macro': recall_m * 100,
        'f1_macro': f1_m * 100,
        'accuracy': accuracy * 100
    }

def parse_filename(filename):
    """Extract model, prompt version, and input type from filename"""
    # Expected format: results_qwen_2.5_3b_v1_title.csv or results_qwen_2.5_3b_v1_abstract.csv
    
    base = filename.replace('results_', '').replace('.csv', '')
    parts = base.split('_')
    
    # Find model name
    if 'qwen' in base.lower():
        if '1.5b' in base.lower() or '1_5b' in base.lower():
            model = 'Qwen-1.5B'
        elif '3b' in base.lower():
            model = 'Qwen-3B'
        elif '7b' in base.lower():
            model = 'Qwen-7B'
        else:
            model = 'Qwen'
    elif 'llama' in base.lower():
        if '3b' in base.lower():
            model = 'Llama-3B'
        else:
            model = 'Llama'
    elif 'mistral' in base.lower():
        model = 'Mistral'
    else:
        model = 'Unknown'
    
    # Find prompt version
    if 'v1' in base.lower():
        prompt = 'v1'
    elif 'v2' in base.lower():
        prompt = 'v2'
    elif 'v3' in base.lower():
        prompt = 'v3'
    else:
        prompt = 'unknown'
    
    # Find input type
    if 'abstract' in base.lower():
        input_type = 'Title+Abstract'
    elif 'title' in base.lower():
        input_type = 'Title'
    else:
        input_type = 'Unknown'
    
    return model, prompt, input_type

def analyze_file(filename):
    """Analyze one results file"""
    
    df = pd.read_csv(filename)
    
    # Parse filename
    model, prompt, input_type = parse_filename(filename)
    
    # Calculate overall metrics (average across all 3 fields)
    all_true = []
    all_pred = []
    
    for field in ['industry', 'application_area', 'method']:
        all_true.extend(df[f'true_{field}'].tolist())
        all_pred.extend(df[f'pred_{field}'].tolist())
    
    overall_metrics = calculate_metrics(all_true, all_pred)
    
    # Calculate per-field metrics
    industry_metrics = calculate_metrics(df['true_industry'], df['pred_industry'])
    app_area_metrics = calculate_metrics(df['true_application_area'], df['pred_application_area'])
    method_metrics = calculate_metrics(df['true_method'], df['pred_method'])
    
    return {
        'model': model,
        'prompt': prompt,
        'input_type': input_type,
        'overall': overall_metrics,
        'industry': industry_metrics,
        'application_area': app_area_metrics,
        'method': method_metrics
    }

def main():
    print("="*80)
    print("CLASSIFICATION RESULTS ANALYSIS")
    print("="*80)
    
    # Find all result files
    result_files = glob.glob('results_*.csv')
    result_files = [f for f in result_files if 'summary' not in f and 'category' not in f]
    
    if not result_files:
        print("\n❌ No result files found!")
        return
    
    print(f"\nFound {len(result_files)} result files\n")
    
    # Analyze all files
    all_results = []
    for filename in sorted(result_files):
        print(f"  Analyzing: {filename}")
        results = analyze_file(filename)
        results['filename'] = filename
        all_results.append(results)
    
    # ============================================================
    # TABLE 1: OVERALL RESULTS
    # ============================================================
    print("\n" + "="*80)
    print("TABLE 1: OVERALL RESULTS (Averaged Across All 3 Categories)")
    print("="*80)
    
    overall_data = []
    for r in all_results:
        overall_data.append({
            'Model': r['model'],
            'Prompt': r['prompt'],
            'Input': r['input_type'],
            'F1_Weighted': f"{r['overall']['f1_weighted']:.1f}",
            'Precision_W': f"{r['overall']['precision_weighted']:.1f}",
            'Recall_W': f"{r['overall']['recall_weighted']:.1f}",
            'F1_Macro': f"{r['overall']['f1_macro']:.1f}",
            'Precision_M': f"{r['overall']['precision_macro']:.1f}",
            'Recall_M': f"{r['overall']['recall_macro']:.1f}",
            'Accuracy': f"{r['overall']['accuracy']:.1f}"
        })
    
    overall_df = pd.DataFrame(overall_data)
    overall_df = overall_df.sort_values(['Model', 'Input', 'Prompt'])
    print("\n" + overall_df.to_string(index=False))
    overall_df.to_csv('table1_overall_results.csv', index=False)
    print("\n✓ Saved to: table1_overall_results.csv")
    
    # ============================================================
    # TABLE 2: INDUSTRY RESULTS
    # ============================================================
    print("\n" + "="*80)
    print("TABLE 2: INDUSTRY CLASSIFICATION RESULTS")
    print("="*80)
    
    industry_data = []
    for r in all_results:
        industry_data.append({
            'Model': r['model'],
            'Prompt': r['prompt'],
            'Input': r['input_type'],
            'F1': f"{r['industry']['f1_weighted']:.1f}",
            'Precision': f"{r['industry']['precision_weighted']:.1f}",
            'Recall': f"{r['industry']['recall_weighted']:.1f}",
            'F1_Macro': f"{r['industry']['f1_macro']:.1f}",
            'Accuracy': f"{r['industry']['accuracy']:.1f}"
        })
    
    industry_df = pd.DataFrame(industry_data)
    industry_df = industry_df.sort_values(['Model', 'Input', 'Prompt'])
    print("\n" + industry_df.to_string(index=False))
    industry_df.to_csv('table2_industry_results.csv', index=False)
    print("\n✓ Saved to: table2_industry_results.csv")
    
    # ============================================================
    # TABLE 3: APPLICATION AREA RESULTS
    # ============================================================
    print("\n" + "="*80)
    print("TABLE 3: APPLICATION AREA CLASSIFICATION RESULTS")
    print("="*80)
    
    app_data = []
    for r in all_results:
        app_data.append({
            'Model': r['model'],
            'Prompt': r['prompt'],
            'Input': r['input_type'],
            'F1': f"{r['application_area']['f1_weighted']:.1f}",
            'Precision': f"{r['application_area']['precision_weighted']:.1f}",
            'Recall': f"{r['application_area']['recall_weighted']:.1f}",
            'F1_Macro': f"{r['application_area']['f1_macro']:.1f}",
            'Accuracy': f"{r['application_area']['accuracy']:.1f}"
        })
    
    app_df = pd.DataFrame(app_data)
    app_df = app_df.sort_values(['Model', 'Input', 'Prompt'])
    print("\n" + app_df.to_string(index=False))
    app_df.to_csv('table3_application_area_results.csv', index=False)
    print("\n✓ Saved to: table3_application_area_results.csv")
    
    # ============================================================
    # TABLE 4: METHOD RESULTS
    # ============================================================
    print("\n" + "="*80)
    print("TABLE 4: METHOD CLASSIFICATION RESULTS")
    print("="*80)
    
    method_data = []
    for r in all_results:
        method_data.append({
            'Model': r['model'],
            'Prompt': r['prompt'],
            'Input': r['input_type'],
            'F1': f"{r['method']['f1_weighted']:.1f}",
            'Precision': f"{r['method']['precision_weighted']:.1f}",
            'Recall': f"{r['method']['recall_weighted']:.1f}",
            'F1_Macro': f"{r['method']['f1_macro']:.1f}",
            'Accuracy': f"{r['method']['accuracy']:.1f}"
        })
    
    method_df = pd.DataFrame(method_data)
    method_df = method_df.sort_values(['Model', 'Input', 'Prompt'])
    print("\n" + method_df.to_string(index=False))
    method_df.to_csv('table4_method_results.csv', index=False)
    print("\n✓ Saved to: table4_method_results.csv")
    
    # ============================================================
    # SUMMARY: BEST RESULTS
    # ============================================================
    print("\n" + "="*80)
    print("SUMMARY: BEST PERFORMING CONFIGURATIONS")
    print("="*80)
    
    # Find best overall
    best_overall = max(all_results, key=lambda x: x['overall']['f1_weighted'])
    print(f"\n🏆 Best Overall F1: {best_overall['model']} | {best_overall['prompt']} | {best_overall['input_type']}")
    print(f"   F1-Weighted: {best_overall['overall']['f1_weighted']:.1f}%")
    
    # Find best per category
    best_industry = max(all_results, key=lambda x: x['industry']['f1_weighted'])
    print(f"\n🏆 Best Industry F1: {best_industry['model']} | {best_industry['prompt']} | {best_industry['input_type']}")
    print(f"   F1: {best_industry['industry']['f1_weighted']:.1f}%")
    
    best_app = max(all_results, key=lambda x: x['application_area']['f1_weighted'])
    print(f"\n🏆 Best Application Area F1: {best_app['model']} | {best_app['prompt']} | {best_app['input_type']}")
    print(f"   F1: {best_app['application_area']['f1_weighted']:.1f}%")
    
    best_method = max(all_results, key=lambda x: x['method']['f1_weighted'])
    print(f"\n🏆 Best Method F1: {best_method['model']} | {best_method['prompt']} | {best_method['input_type']}")
    print(f"   F1: {best_method['method']['f1_weighted']:.1f}%")
    
    # Title vs Abstract comparison
    print("\n" + "="*80)
    print("TITLE vs TITLE+ABSTRACT COMPARISON")
    print("="*80)
    
    title_results = [r for r in all_results if r['input_type'] == 'Title']
    abstract_results = [r for r in all_results if r['input_type'] == 'Title+Abstract']
    
    if title_results and abstract_results:
        avg_title_f1 = np.mean([r['overall']['f1_weighted'] for r in title_results])
        avg_abstract_f1 = np.mean([r['overall']['f1_weighted'] for r in abstract_results])
        improvement = avg_abstract_f1 - avg_title_f1
        
        print(f"\nAverage F1 (Title only):     {avg_title_f1:.1f}%")
        print(f"Average F1 (Title+Abstract): {avg_abstract_f1:.1f}%")
        print(f"Improvement:                 +{improvement:.1f} percentage points")
    
    # Prompt version comparison
    print("\n" + "="*80)
    print("PROMPT VERSION COMPARISON")
    print("="*80)
    
    for prompt_ver in ['v1', 'v2', 'v3']:
        prompt_results = [r for r in all_results if r['prompt'] == prompt_ver]
        if prompt_results:
            avg_f1 = np.mean([r['overall']['f1_weighted'] for r in prompt_results])
            print(f"\n{prompt_ver.upper()} Average F1: {avg_f1:.1f}%")
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  ✓ table1_overall_results.csv")
    print("  ✓ table2_industry_results.csv")
    print("  ✓ table3_application_area_results.csv")
    print("  ✓ table4_method_results.csv")
    print("\n")

if __name__ == "__main__":
    main()