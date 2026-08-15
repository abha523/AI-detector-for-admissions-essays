import os
import pandas as pd
from datasets import load_dataset

os.makedirs("data", exist_ok=True)

print("🚀 Downloading 'ilyasoulk/ai-vs-human' dataset from Hugging Face...")

try:
    dataset = load_dataset("ilyasoulk/ai-vs-human", split="train")

    print(f"✅ Dataset loaded: {dataset}")
    print(f"Dataset columns: {dataset.column_names}")

    df = dataset.to_pandas()

    print(f"Total rows: {len(df)}")
    print(df.head())

    # Check that the expected columns exist
    if "human" not in df.columns or "ai" not in df.columns:
        raise ValueError(
            f"Expected 'human' and 'ai' columns, "
            f"but found: {list(df.columns)}"
        )

    # Remove missing values
    human_texts = df["human"].dropna().astype(str).tolist()
    ai_texts = df["ai"].dropna().astype(str).tolist()

    # Balance the dataset
    sample_size = min(150, len(human_texts), len(ai_texts))

    df_human = pd.DataFrame({
        "text": human_texts[:sample_size],
        "label": 0
    })

    df_ai = pd.DataFrame({
        "text": ai_texts[:sample_size],
        "label": 1
    })

    balanced_df = (
        pd.concat([df_human, df_ai])
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    balanced_df.to_csv("data/dataset.csv", index=False)

    print(
        f"✅ Successfully exported "
        f"{len(balanced_df)} balanced samples "
        f"to data/dataset.csv"
    )

    print("\nClass distribution:")
    print(balanced_df["label"].value_counts())

except Exception as e:
    print(f"❌ Error loading dataset: {e}")
