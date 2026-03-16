# main.py
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline
from collections import defaultdict
import time
import re

_loaded_models = {}


def _clean_token_word(token_word: str) -> str:
    """Fallback cleaning for token['word'] values (remove wordpiece/sentencepiece markers)."""
    if token_word is None:
        return ""
    # remove WordPiece marker
    token_word = token_word.replace("##", "")
    # replace sentencepiece underscore with space
    token_word = token_word.replace("▁", " ")
    # collapse multiple spaces, strip
    token_word = re.sub(r"\s+", " ", token_word).strip()
    return token_word


def get_ner_pipeline(model_name = "Venkatesh4342/NER-Indian-xlm-roberta"):
    """
    Load & cache a Hugging Face token-classification pipeline.
    Uses a fast tokenizer with accent stripping disabled (important for Indic scripts).
    """
    if model_name in _loaded_models:
        return _loaded_models[model_name], 0.0

    start = time.time()

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        strip_accents=False,  # preserve Indic diacritics / matras
        use_fast=True
    )

    model = AutoModelForTokenClassification.from_pretrained(model_name)

    # Use None aggregation to receive raw token-level outputs with start/end offsets
    ner_pipeline = pipeline(
        "token-classification",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy=None,  # we'll do robust grouping ourselves
        device=-1  # CPU by default; change if you have GPU
    )

    load_time = time.time() - start
    _loaded_models[model_name] = ner_pipeline
    return ner_pipeline, load_time


def extract_entities_grouped(text: str, model_name = "Venkatesh4342/NER-Indian-xlm-roberta"):
    """
    Process text and return grouped entities plus timings.

    Returns:
      {
        'grouped': [(label, [entities])...],
        'timings': {'load_time': float, 'inference_time': float, 'total_time': float}
      }
    """
    ner_pipeline, load_time = get_ner_pipeline(model_name)

    start_inf = time.time()
    try:
        token_results = ner_pipeline(text)
    except Exception:
        # sometimes models/pipelines behave differently; try calling without pipeline fallback
        token_results = []
    inference_time = time.time() - start_inf
    total_time = load_time + inference_time

    # Group contiguous token-level results into spans
    grouped_tmp = defaultdict(list)

    current_label = None
    current_start = None
    current_end = None

    def flush_current():
        nonlocal current_label, current_start, current_end
        if current_label is not None and current_start is not None and current_end is not None:
            # slice from original text to retain perfect Unicode spelling
            span = text[current_start:current_end]
            # normalize whitespace
            span = re.sub(r"\s+", " ", span).strip()
            if span:
                grouped_tmp[current_label].append(span)
        current_label = None
        current_start = None
        current_end = None

    # iterate through raw tokens (no aggregation)
    for tok in token_results:
        # Determine label:
        if "entity_group" in tok and tok["entity_group"] is not None:
            label = tok["entity_group"]
        else:
            # fallback to entity tag like B-PER / I-LOC or 'O'
            ent = tok.get("entity") or ""
            ent = ent.upper()
            if ent == "O" or ent == "":
                label = None
            else:
                # split B-PER -> PER
                if "-" in ent:
                    label = ent.split("-", 1)[1]
                else:
                    label = ent

        # If no label (O), flush any current group and continue
        if label is None:
            flush_current()
            continue

        # get offsets if available
        start = tok.get("start", None)
        end = tok.get("end", None)

        if start is None or end is None:
            # if no offsets, fallback to cleaned token string
            cleaned = _clean_token_word(tok.get("word", ""))
            if cleaned:
                grouped_tmp[label].append(cleaned)
            flush_current()
            continue

        # If continuing same label and contiguous (allow tiny tolerance), extend current_end
        # tolerance helps if offsets are off by 1 due to unicode normalization
        tolerance = 1
        if current_label == label and current_end is not None and start <= (current_end + tolerance):
            # extend span
            current_end = max(current_end, end)
        else:
            # new entity span begins
            flush_current()
            current_label = label
            current_start = start
            current_end = end

    # flush final
    flush_current()

    # Final cleaning: de-duplicate contiguous duplicates and tidy strings
    grouped = {}
    for label, spans in grouped_tmp.items():
        cleaned_spans = []
        last = None
        for s in spans:
            s_clean = re.sub(r"\s+", " ", s).strip()
            if s_clean and s_clean != last:
                cleaned_spans.append(s_clean)
                last = s_clean
        if cleaned_spans:
            grouped[label] = cleaned_spans

    # sort by frequency (desc)
    grouped_sorted = sorted(grouped.items(), key=lambda x: len(x[1]), reverse=True)

    timings = {"load_time": load_time, "inference_time": inference_time, "total_time": total_time}

    return {"grouped": grouped_sorted, "timings": timings}