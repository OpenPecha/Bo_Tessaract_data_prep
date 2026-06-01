# Data Card: Tibetan OCR Line-to-Text (Tesseract Training Format)

## Dataset Summary

This dataset is a curated subset of Tibetan OCR line-level images paired with their ground-truth text transcriptions, formatted for training and evaluating [Tesseract OCR](https://github.com/tesseract-ocr/tesseract). It is derived from the HuggingFace dataset [`openpecha/OCR-Tibetan_line_to_text_benchmark`](https://huggingface.co/datasets/openpecha/OCR-Tibetan_line_to_text_benchmark) and prepared by the [`bo_tessaract_data_prep`](https://github.com/OpenPecha/Bo_Tessaract_data_prep) pipeline.

## Source

| Field | Value |
|-------|-------|
| **Origin** | [openpecha/OCR-Tibetan_line_to_text_benchmark](https://huggingface.co/datasets/openpecha/OCR-Tibetan_line_to_text_benchmark) |
| **Language** | Tibetan (bo) |
| **Task** | Optical Character Recognition (line-level) |
| **License** | Refer to the source dataset on HuggingFace |
| **Maintainer** | [OpenPecha](https://github.com/OpenPecha) |

## Collections Included

Five historical Tibetan text collections are selected from the source dataset:

| Collection | Description |
|------------|-------------|
| **Lithang_Kanjur** | Lithang edition of the Tibetan Buddhist canon (Kangyur) |
| **Derge_Tenjur** | Derge edition of the Tengyur commentarial collection |
| **Lhasa_Kanjur** | Lhasa edition of the Kangyur |
| **KhyentseWangpo** | Writings of Jamyang Khyentse Wangpo |
| **Karmapa8** | Texts attributed to the 8th Karmapa, Mikyö Dorje |

## Data Fields

Each sample consists of:

| Field | Type | Description |
|-------|------|-------------|
| `filename` | `str` | Unique identifier for the line image (used as the file stem) |
| `label` | `str` | Ground-truth Tibetan text transcription for the line |
| `image_url` | `str` | URL of the source line image on HuggingFace |

## Output Format (Tesseract Ground Truth)

The pipeline exports data in Tesseract's expected training layout:

```
<output_dir>/
├── train-ground-truth/
│   ├── <filename>.tif        # Line image (converted to TIFF)
│   └── <filename>.gt.txt     # Corresponding ground-truth text
├── val-ground-truth/
│   ├── <filename>.tif
│   └── <filename>.gt.txt
└── test-ground-truth/
    ├── <filename>.tif
    └── <filename>.gt.txt
```

- **Images**: Source images are downloaded and converted to TIFF format (`.tif`).
- **Labels**: Each `.gt.txt` file contains the UTF-8 encoded Tibetan text transcription for the corresponding image.

## Data Splits

Each collection is independently split using stratified random sampling:

| Split | Ratio | Purpose |
|-------|-------|---------|
| **Train** | 80% | Model training |
| **Validation** | 10% | Hyperparameter tuning and early stopping |
| **Test** | 10% | Final evaluation |

- **Random seed**: `42` (for reproducibility)
- **Splitting method**: `sklearn.model_selection.train_test_split` applied per collection to maintain proportional representation across all five collections in every split.
- **Edge case**: Collections with fewer than 3 samples are placed entirely in the training split.

## Data Processing Pipeline

```
HuggingFace Hub (5 splits)
        │
        ▼
  Load datasets (authenticated or public)
        │
        ▼
  Stratified split per collection (80/10/10)
        │
        ▼
  Concurrent download & TIFF conversion
        │
        ▼
  Write .gt.txt ground-truth files
        │
        ▼
  Tesseract-ready output directory
```

### Processing Details

1. **Loading**: The five selected collection splits are loaded from the HuggingFace Hub using the `datasets` library.
2. **Splitting**: Each collection is independently split into train/val/test using scikit-learn's `train_test_split` with a fixed seed.
3. **Downloading**: Images are fetched concurrently (default 8 threads) with retry logic (3 retries, exponential backoff, respects rate limits).
4. **Conversion**: Downloaded images (typically JPEG) are converted to TIFF using Pillow.
5. **Labeling**: Ground-truth text is written to `.gt.txt` files alongside each image.
6. **Idempotent**: If an image and its `.gt.txt` already exist on disk, the download is skipped.

## Intended Use

- **Primary**: Training and fine-tuning Tesseract OCR models for Tibetan script recognition.
- **Secondary**: Benchmarking OCR systems on historical Tibetan woodblock-print and manuscript collections.
- **Research**: Studying OCR performance variation across different historical printing traditions.

## Limitations and Biases

- The dataset covers only five specific historical collections; it may not generalize to modern Tibetan printing or handwriting.
- Woodblock print quality varies across collections, which may introduce difficulty imbalance between splits.
- Collections represent Buddhist canonical texts, so the vocabulary is biased toward religious and philosophical terminology.
- Image quality depends on the digitization process of the original manuscripts.

## Citation

If you use this dataset, please cite the source:

```bibtex
@dataset{openpecha_ocr_tibetan,
  author    = {OpenPecha},
  title     = {OCR-Tibetan Line to Text Benchmark},
  year      = {2024},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/openpecha/OCR-Tibetan_line_to_text_benchmark}
}
```

## How to Reproduce

```bash
pip install bo_tessaract_data_prep

# Run the full pipeline
bo-tessaract-prep --output-dir data/tesseract --max-workers 8 --seed 42
```

Or with explicit HuggingFace authentication:

```bash
bo-tessaract-prep --output-dir data/tesseract --hf-token YOUR_TOKEN
```

## Contact

- GitHub Issues: [Bo_Tessaract_data_prep](https://github.com/OpenPecha/Bo_Tessaract_data_prep/issues)
- Email: openpecha@gmail.com
- Discord: [OpenPecha Community](https://discord.com/invite/7GFpPFSTeA)
