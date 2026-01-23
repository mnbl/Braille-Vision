import os
import re
import sys
import pandas as pd
from PIL import Image
from multiprocessing import Pool
from tqdm import tqdm

# ============================================================
# BASIC CONFIGURATION
# ============================================================

BASE_DATA_DIR = "./data"
ORIGINAL_DATA_DIR = os.path.join(BASE_DATA_DIR, "original_data")

# Corrected: processed CSVs are saved here
CSV_OUTPUT_DIR = "./data"

DATASETS = ["train", "test", "validation"]
LANGUAGES = ["eng", "braille"]

# i9-12900H: 6 P-cores (12 threads) + 4 E-cores
WORKERS = 16
BATCH_SIZE = 64

CHAR_IMAGE_DIRS = {
    "eng": os.path.join(ORIGINAL_DATA_DIR, "eng_char"),
    "braille": os.path.join(ORIGINAL_DATA_DIR, "braille_char"),
}

# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.upper()

    if text.strip() == "UNREADABLE":
        return ""

    text = re.sub(r"[^A-Z ]+", "", text)
    text = text.strip()
    text = re.sub(r"\s{2,}", " ", text)

    return text

# ============================================================
# CSV PROCESSING
# ============================================================

def process_csv(dataset):
    csv_path = os.path.join(ORIGINAL_DATA_DIR, f"{dataset}.csv")
    df = pd.read_csv(csv_path)

    original_rows = len(df)

    if "FILENAME" in df.columns:
        df = df.drop(columns=["FILENAME"])

    df["TEXT"] = df["IDENTITY"].apply(clean_text)
    df = df.drop(columns=["IDENTITY"])

    df = df[df["TEXT"].notna()]
    df = df[df["TEXT"].str.strip() != ""]
    df = df.drop_duplicates(subset=["TEXT"])

    df = df.reset_index(drop=True)
    df["IMAGE"] = [
        f"{dataset}_{str(i + 1).zfill(6)}.png"
        for i in range(len(df))
    ]

    return df, original_rows, len(df)

# ============================================================
# IMAGE WORKER INITIALIZATION
# ============================================================

char_cache = {}

def load_char_images():
    global char_cache
    for lang, folder in CHAR_IMAGE_DIRS.items():
        char_cache[lang] = {}
        for file in os.listdir(folder):
            if file.endswith(".png"):
                key = os.path.splitext(file)[0]
                char_cache[lang][key] = Image.open(os.path.join(folder, file))

# ============================================================
# IMAGE CREATION
# ============================================================

def create_image(task):
    folder, lang, text, filename = task
    output_path = os.path.join(folder, filename)

    if os.path.exists(output_path):
        return

    images = []
    for ch in text:
        if ch == " ":
            images.append(char_cache[lang].get("space"))
        else:
            images.append(char_cache[lang].get(ch))

    images = [img for img in images if img is not None]
    if not images:
        return

    width = sum(img.width for img in images)
    height = images[0].height

    final_img = Image.new(images[0].mode, (width, height), color=255)

    x = 0
    for img in images:
        final_img.paste(img, (x, 0))
        x += img.width

    os.makedirs(folder, exist_ok=True)
    final_img.save(output_path)

# ============================================================
# USER INPUT HELPERS
# ============================================================

def ask_yes_no(message):
    while True:
        ans = input(message).strip().lower()
        if ans in ("y", "n"):
            return ans
        print("Please enter y or n.")

# ============================================================
# MAIN PIPELINE
# ============================================================

def main():
    processed = {}

    # Check if processed CSVs already exist
    csvs_exist = all(
        os.path.exists(os.path.join(CSV_OUTPUT_DIR, f"{d}.csv"))
        for d in DATASETS
    )

    if csvs_exist:
        print("\nProcessed CSV files already exist.")
        if ask_yes_no("Continue using existing CSV files? (y/n): ") == "n":
            sys.exit(0)

        for dataset in DATASETS:
            processed[dataset] = pd.read_csv(
                os.path.join(CSV_OUTPUT_DIR, f"{dataset}.csv")
            )
    else:
        print("\nCSV preview (no files written yet):\n")
        for dataset in DATASETS:
            df, before, after = process_csv(dataset)
            processed[dataset] = df
            print(f"{dataset}.csv: {before} rows → {after} rows")

        if ask_yes_no("\nSave processed CSV files? (y/n): ") == "n":
            sys.exit(0)

        for dataset, df in processed.items():
            df[["TEXT", "IMAGE"]].to_csv(
                os.path.join(CSV_OUTPUT_DIR, f"{dataset}.csv"),
                index=False
            )

    if ask_yes_no("\nGenerate images? (y/n): ") == "n":
        sys.exit(0)

    while True:
        limit_input = input(
            "How many images per dataset (0 or empty = all): "
        ).strip()
        if limit_input == "" or limit_input.isdigit():
            break
        print("Please enter a number or leave empty.")

    limit = int(limit_input) if limit_input.isdigit() else 0

    tasks_by_dataset = {}
    total_tasks = 0

    for dataset in DATASETS:
        df = processed[dataset]
        rows = df if limit == 0 else df.head(limit)

        tasks = []
        for _, row in rows.iterrows():
            for lang in LANGUAGES:
                folder = os.path.join(BASE_DATA_DIR, lang, dataset)
                tasks.append((folder, lang, row["TEXT"], row["IMAGE"]))

        tasks_by_dataset[dataset] = tasks
        total_tasks += len(tasks)

    print("\nStarting image generation...\n")

    with Pool(
        processes=WORKERS,
        initializer=load_char_images,
        maxtasksperchild=500
    ) as pool:

        # Overall progress bar (top)
        overall_bar = tqdm(
            total=total_tasks,
            desc="Overall",
            unit="image",
            position=0
        )

        # Dataset-specific progress bars
        for idx, dataset in enumerate(DATASETS, start=1):
            dataset_tasks = tasks_by_dataset[dataset]

            dataset_bar = tqdm(
                total=len(dataset_tasks),
                desc=dataset.capitalize(),
                unit="image",
                position=idx,
                leave=True
            )

            for _ in pool.imap_unordered(
                create_image, dataset_tasks, chunksize=BATCH_SIZE
            ):
                dataset_bar.update(1)
                overall_bar.update(1)

            dataset_bar.close()

        overall_bar.close()

    print("\nImage generation completed successfully.")

# ============================================================
if __name__ == "__main__":
    main()
