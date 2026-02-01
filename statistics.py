import pandas as pd

# Load data
df = pd.read_csv('anylogic_complete.csv')

# Filter for complete papers
df_final = df[
    df['industry'].notna() & 
    df['application_area'].notna() & 
    df['method'].notna()
].copy()

print(f"="*60)
print("FINAL DATASET FOR STUDY")
print(f"="*60)
print(f"Total papers: {len(df_final)}")

# Label distributions
print("\n=== Industry Distribution ===")
industry_counts = df_final['industry'].value_counts()
print(industry_counts)
print(f"Unique industries: {len(industry_counts)}")

print("\n=== Application Area Distribution ===")
app_counts = df_final['application_area'].value_counts()
print(app_counts.head(15))  # Show top 15
print(f"Unique application areas: {len(app_counts)}")

print("\n=== Method Distribution ===")
method_counts = df_final['method'].value_counts()
print(method_counts)
print(f"Unique methods: {len(method_counts)}")

# Check for multi-labeled papers
multi_app = df_final['application_area'].str.contains('|', regex=False, na=False).sum()
multi_method = df_final['method'].str.contains('|', regex=False, na=False).sum()
print(f"\nPapers with multiple application areas: {multi_app}")
print(f"Papers with multiple methods: {multi_method}")

# Save final dataset
df_final.to_csv('anylogic_final_dataset.csv', index=False)
print(f"\n✓ Saved to: anylogic_final_dataset.csv")

# Show sample
print("\n=== Sample Papers ===")
print(df_final[['title', 'industry', 'application_area', 'method']].head(3))