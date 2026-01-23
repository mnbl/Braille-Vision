# Braille and English Image-to-Text OCR using CRNN

## Overview

This project implements an OCR (Optical Character Recognition) system that converts:

- Braille images to text
- English (printed) text images to text

The system is built using a CRNN (Convolutional Recurrent Neural Network) architecture and is trained on a synthetically generated word-level dataset created by concatenating character-level images.

The project supports both modalities (Braille and English) using a shared pipeline with separate datasets.

---

## Project Structure
```
.
├── data/
│   ├── original_data/
│   │   ├── braille_char/
│   │   ├── eng_char/
│   │   ├── train.csv
│   │   ├── test.csv
│   │   └── validation.csv
│   │
│   ├── eng/
│   │   ├── train/
│   │   ├── test/
│   │   └── validation/
│   │
│   ├── braille/
│   │   ├── train/
│   │   ├── test/
│   │   └── validation/
│   │
│   ├── train.csv
│   ├── test.csv
│   └── validation.csv
│
├── create_dataset.py
├── requirements.txt
├── notebook.ipynb
└── README.md
```


## Dataset Description

### Character-Level Data

- Located in:
  - data/original_data/eng_char/
  - data/original_data/braille_char/
- 27 PNG images per folder
  - Characters: A–Z + space
- Image size:
  - 70 px (height) × 50 px (width)

---

### Word-Level Dataset

- Generated using create_dataset.py
- Word images are created by horizontally concatenating character images
- Text labels are cleaned and normalized to:
  A–Z and space only

---

### Dataset Size (Per Language)

Split        | Images
------------ | -------
Train        | 100,132
Test         | 20,259
Validation   | 20,206

Each text sample generates:
- One English image
- One Braille image

---

## Model Architecture

The project uses a CRNN (Convolutional Recurrent Neural Network) consisting of:

1. CNN layers
   - Extract spatial features from images
   - Reduce height dimension while preserving width

2. RNN layers
   - Model sequential information along the width dimension

3. CTC-compatible output
   - Enables variable-length text prediction
   - No explicit character segmentation required

---

## Environment Setup

### Create virtual environment

```
python3 -m venv venv
```

### Activate virtual environment

Linux / macOS:
```bash
source venv/bin/activate
```

Windows:
```bash
venv\Scripts\activate
```

### Install dependencies

```bash
pip3 install --upgrade pip
pip3 install -r requirements.txt
```


## Dataset Generation

To generate the processed CSV files and word-level images:

```bash
python create_dataset.py
```

The script will:
- Clean and process original CSV files
- Save processed CSVs to ./data/
- Generate word images for both English and Braille
- Store them in structured train/test/validation folders

---

## Jupyter Notebook

The included Jupyter Notebook:

- Loads the generated datasets
- Applies image preprocessing
- Encodes text labels
- Implements a CRNN model
- Trains and evaluates the OCR system

To launch the notebook:

```bash
jupyter notebook
```

---

## Key Characteristics

- Character vocabulary: A–Z + space
- Sequence-based OCR using CTC
- No character segmentation
- Supports variable-length words
- Separate datasets for English and Braille
- Fully reproducible environment via requirements.txt

---

## Notes

- This project focuses on pipeline design and implementation
- Results and accuracy are intentionally excluded
- The structure supports easy extension and experimentation

---

## License

For academic and experimental use.