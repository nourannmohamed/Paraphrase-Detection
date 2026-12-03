
from datasets import load_dataset
import os

# Download PAWS-Wiki Labeled Final
dataset = load_dataset(
    "google-research-datasets/paws",
    "labeled_final"
)

# Create dataset directories
os.makedirs("dataset/raw", exist_ok=True)

# Save each official split
for split in ["train", "validation", "test"]:
    df = dataset[split].to_pandas()

    df.to_csv(
        f"dataset/raw/{split}.csv",
        index=False
    )

    print(f"{split}: {len(df)} samples")

print("\nDataset downloaded successfully!")
