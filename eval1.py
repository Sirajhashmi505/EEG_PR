import pandas as pd
import json
from pathlib import Path

def process_eval_json(file_path: Path) -> dict:
    """Reads a single JSON file and extracts key metrics."""
    model_name = file_path.parent.name
    with open(file_path, 'r') as f:
        data = json.load(f)

    metrics = {
        'model': model_name,
        'n_subjects': data.get('n_subjects'),
        'balanced_accuracy': data['primary']['balanced_accuracy']['value'],
        'bal_acc_ci_low': data['primary']['balanced_accuracy']['bca'][0],
        'bal_acc_ci_high': data['primary']['balanced_accuracy']['bca'][1],
        'macro_f1': data['primary']['macro_f1']['value'],
        'macro_f1_ci_low': data['primary']['macro_f1']['bca'][0],
        'macro_f1_ci_high': data['primary']['macro_f1']['bca'][1],
        'ece': data['secondary']['ece']['value'],
        'ece_ci_low': data['secondary']['ece']['bca'][0],
        'ece_ci_high': data['secondary']['ece']['bca'][1],
    }

    # Add all the class-wise AUROC values
    for class_name, auroc_value in data['secondary']['auroc_ovr'].items():
        metrics[f'auroc_{class_name}'] = auroc_value

    return metrics

# --- Main Logic ---

# Define the root directory of your project
project_root = Path("./")

# Find all the individual evaluation JSON files
json_files = list(project_root.glob("**/subject_eval_test.json"))

if not json_files:
    print("❌ No 'subject_eval_test.json' files found.")
    print("Please run your main evaluation script first to generate these files.")
else:
    print(f"✅ Found {len(json_files)} evaluation files to consolidate.")
    
    # Process each JSON file and collect the metrics
    all_model_metrics = [process_eval_json(f) for f in json_files]
    
    # Convert the list of metrics into a pandas DataFrame
    summary_df = pd.DataFrame(all_model_metrics)
    
    # Sort by a primary metric for easy comparison
    if 'balanced_accuracy' in summary_df.columns:
        summary_df = summary_df.sort_values(by='balanced_accuracy', ascending=False)
    
    # Save the consolidated DataFrame to a single CSV file
    output_filename = "all_models_evaluation_summary.csv"
    summary_df.to_csv(output_filename, index=False, float_format='%.4f')
    
    print(f"\nSuccessfully created summary file: '{output_filename}' ✨")
    print("\n--- Evaluation Summary ---")
    print(summary_df.to_string())