import spacy
from collections import defaultdict

_loaded_models = {}

def get_nlp(model_name):
    if model_name not in _loaded_models:
        _loaded_models[model_name] = spacy.load(model_name)
    return _loaded_models[model_name]

def extract_entities_grouped(text, model_name):
    nlp = get_nlp(model_name)
    doc = nlp(text)

    grouped = defaultdict(list)

    for ent in doc.ents:
        grouped[ent.label_].append(ent.text)

    grouped_sorted = sorted(
        grouped.items(),
        key=lambda x: len(x[1]),
        reverse=True
    )

    return grouped_sorted
