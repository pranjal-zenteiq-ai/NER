import spacy
from collections import defaultdict
import time

_loaded_models = {}


def get_nlp(model_name):
    """Return (nlp, load_time_seconds). load_time_seconds is 0.0 if model was already loaded (cached)."""
    if model_name in _loaded_models:
        return _loaded_models[model_name], 0.0

    start = time.time()
    nlp = spacy.load(model_name)
    load_time = time.time() - start

    _loaded_models[model_name] = nlp
    return nlp, load_time


def extract_entities_grouped(text, model_name):
    """Process text with the given model and return grouped entities plus timing info.

    Returns a dict: {
        'grouped': [(label, [entities])...],
        'timings': {'load_time': float, 'inference_time': float, 'total_time': float}
    }
    """
    # get nlp and measure if model was loaded
    nlp, load_time = get_nlp(model_name)

    # measure inference time
    start_inf = time.time()
    doc = nlp(text)
    inference_time = time.time() - start_inf

    total_time = load_time + inference_time

    # labels to exclude from results (case-insensitive)
    EXCLUDE_LABELS = {"CARDINAL", "DATE", "ORDINAL", "QUANTITY", "MONEY", "TIME", "LANGUAGE", "ROMAN", "LANGUAGES"}

    grouped = defaultdict(list)
    excluded = defaultdict(int)
    for ent in doc.ents:
        label = ent.label_.upper()
        if label in EXCLUDE_LABELS:
            excluded[label] += 1
            continue
        grouped[label].append(ent.text)

    grouped_sorted = sorted(
        grouped.items(),
        key=lambda x: len(x[1]),
        reverse=True
    )

    timings = {
        "load_time": load_time,
        "inference_time": inference_time,
        "total_time": total_time,
    }

    # return excluded counts so the UI can report what was filtered out
    return {"grouped": grouped_sorted, "timings": timings, "excluded": dict(excluded)}
