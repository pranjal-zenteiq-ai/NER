import streamlit as st
from main import extract_entities_grouped
import time

st.title("spaCy NER")

st.subheader("Select NER Model")

col1, col2, col3, col4 = st.columns(4)

if col1.button("Small"):
    st.session_state.model = "en_core_web_sm"

if col2.button("Medium"):
    st.session_state.model = "en_core_web_md"

if col3.button("Large"):
    st.session_state.model = "en_core_web_lg"

if col4.button("Transformer"):
    st.session_state.model = "en_core_web_trf"

if "model" not in st.session_state:
    st.session_state.model = "en_core_web_sm"

st.write("**Current Model:**", st.session_state.model)

text = st.text_area("Enter text", height=150)

if st.button("Extract Entities"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        start = time.time()
        try:
            result = extract_entities_grouped(text, st.session_state.model)
        except Exception as e:
            st.error(f"Error loading or running model '{st.session_state.model}': {e}")
            # Give helpful install instructions for transformer model
            if "trf" in st.session_state.model:
                st.info("To install the transformer model run:\n\npip install -U 'spacy[transformers]' && python -m spacy download en_core_web_trf")
            else:
                st.info(f"Try installing the model: python -m spacy download {st.session_state.model}")
        else:
            total_elapsed = time.time() - start
            grouped = result["grouped"]
            timings = result["timings"]
            excluded = result.get("excluded", {})

            st.write("**Timings (milliseconds)**")
            load_ms = timings["load_time"] * 1000
            inf_ms = timings["inference_time"] * 1000
            total_ms = timings["total_time"] * 1000
            st.write(f"Model load time: {load_ms:.1f} ms")
            st.write(f"Inference time: {inf_ms:.1f} ms")
            st.write(f"Model total time (load+inference): {total_ms:.1f} ms")
            st.write(f"End-to-end elapsed (including app overhead): {total_elapsed*1000:.1f} ms")

            if timings["load_time"] == 0.0:
                st.write("_Model was cached (already loaded in memory)._")

            # show excluded labels summary
            if excluded:
                st.info("Some entity types are excluded from the output (e.g. CARDINAL, DATE, ORDINAL, QUANTITY, MONEY, TIME, LANGUAGE).")
                st.write("**Excluded counts:**")
                for label, count in excluded.items():
                    st.write(f"{label}: {count}")

            if not grouped:
                st.info("No entities found (after applying exclusions)")
            else:
                for label, entities in grouped:
                    st.subheader(label)
                    for ent in entities:
                        st.write(ent)
