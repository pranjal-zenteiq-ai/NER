import streamlit as st
from main import extract_entities_grouped

st.title("spaCy NER")

st.subheader("Select NER Model")

col1, col2, col3 = st.columns(3)

if col1.button("Small (sm)"):
    st.session_state.model = "en_core_web_sm"

if col2.button("Medium (md)"):
    st.session_state.model = "en_core_web_md"

if col3.button("Large (lg)"):
    st.session_state.model = "en_core_web_lg"

if "model" not in st.session_state:
    st.session_state.model = "en_core_web_sm"

st.write("**Current Model:**", st.session_state.model)

text = st.text_area("Enter text", height=150)

if st.button("Extract Entities"):
    if text.strip() == "":
        st.warning("Please enter some text")
    else:
        grouped = extract_entities_grouped(
            text, st.session_state.model
        )

        if not grouped:
            st.info("No entities found")
        else:
            for label, entities in grouped:
                st.subheader(label)
                for ent in entities:
                    st.write(ent)
