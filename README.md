# Named Entity Recognition (NER)

A minimal Streamlit app that extracts named entities from text using spaCy.

## Requirements

- Python 3.12+
- Virtual environment (recommended)

## Quick start

1. Activate the project venv:
   ```bash
   source .venv/bin/activate
   ```
2. Install deps and the spaCy model:
   ```bash
   pip install -U streamlit spacy
   python -m spacy download en_core_web_sm
   ```
3. Run the app:
   ```bash
   streamlit run app.py
   ```

Open http://localhost:8501 in your browser.

## Usage

- Select a spaCy model, paste text, and click **Extract Entities** to see grouped entities.

## Models (quick notes)

- **en_core_web_sm** — Small and fast, lightweight, good for quick experiments. Lower accuracy and no word vectors.
- **en_core_web_md** — Medium size with word vectors; better accuracy for similarity tasks and slightly slower.
- **en_core_web_lg** — Large model with higher accuracy and larger vectors; slower and uses more memory.
- **en_core_web_trf** — Transformer-based model (best accuracy for many NER tasks) but requires `spacy[transformers]` and a heavier install and more RAM; slower on CPU but often gives better results.

Switch models in the app by clicking one of the model buttons (Small / Medium / Large / Transformer). If you pick the Transformer model, install it with:

```bash
pip install -U "spacy[transformers]"
python -m spacy download en_core_web_trf
```

That's it — simple and ready to use.

