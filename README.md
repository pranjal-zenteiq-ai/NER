# Named Entity Recognition (NER)

A Streamlit app for extracting named entities from text using spaCy's pre-trained models.

## Features

- **Multiple Models**: Choose between small, medium, and large spaCy NER models
- **Entity Extraction**: Identify and categorize named entities (people, places, organizations, etc.)
- **Interactive UI**: User-friendly Streamlit interface for text analysis
<img width="1126" height="656" alt="Screenshot from 2026-01-09 16-41-18" src="https://github.com/user-attachments/assets/fa876522-6d4f-4f3e-9bdb-3fc744099e81" />

## Getting Started

### Prerequisites

- Python 3.12+
- Virtual environment activated

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/PranjalBisen/NER.git
   cd NER
   ```

2. Install dependencies:
   ```bash
   source venv/bin/activate
   venv/bin/pip install -r requirements.txt
   ```

### Running the App

```bash
source venv/bin/activate
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Usage

1. Select a spaCy model size (small, medium, or large)
2. Enter text in the text area
3. Click "Extract Entities" to analyze the text
4. View the extracted entities grouped by type

## Technologies

- **Streamlit** - Web app framework
- **spaCy** - NLP library for entity recognition
- **Python** - Programming language



