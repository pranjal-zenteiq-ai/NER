import streamlit as st
from main import extract_entities_grouped
import time

st.title("Indic NER (ai4bharat/IndicNER)")

st.markdown("Supports Indian languages like Hindi, Tamil, Telugu, Bengali, etc.")

st.write("**Model:** ai4bharat/IndicNER")

text = st.text_area("Enter text (Hindi / Indic language)", height=150)

if st.button("Extract Entities"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        start = time.time()
        try:
            result = extract_entities_grouped(text)
        except Exception as e:
            st.error(f"Error loading or running model: {e}")
            st.info("Make sure you installed transformers:\n\npip install transformers torch")
        else:
            total_elapsed = time.time() - start
            grouped = result["grouped"]
            timings = result["timings"]

            st.write("### Timings (milliseconds)")
            load_ms = timings["load_time"] * 1000
            inf_ms = timings["inference_time"] * 1000
            total_ms = timings["total_time"] * 1000

            st.write(f"Model load time: {load_ms:.1f} ms")
            st.write(f"Inference time: {inf_ms:.1f} ms")
            st.write(f"Model total time (load+inference): {total_ms:.1f} ms")
            st.write(f"End-to-end elapsed: {total_elapsed*1000:.1f} ms")

            if timings["load_time"] == 0.0:
                st.write("_Model was cached (already loaded)._")

            if not grouped:
                st.info("No entities found.")
            else:
                for label, entities in grouped:
                    st.subheader(label)
                    for ent in entities:
                        st.write(ent)