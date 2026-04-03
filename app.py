import os
import requests
import streamlit as st

# Replace with your Render URL after deployment
API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Q&A", page_icon="📚")
st.title("📚 Anthro Answers — UPSC Anthropology QRAG — Document Q&AA")
st.caption("Ask questions about your uploaded corpus.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Chunks to retrieve (k)", min_value=1, max_value=10, value=5)
    st.markdown("---")
    st.markdown(f"**API:** `{API_URL}`")

    if st.button("Health check"):
        try:
            r = requests.get(f"{API_URL}/health", timeout=5)
            st.success("API is online ✅") if r.ok else st.error("API error")
        except Exception as e:
            st.error(f"Cannot reach API: {e}")

question = st.text_input("Your question", placeholder="e.g. What is the role of kinship in social organisation?")

if st.button("Ask", type="primary") and question:
    with st.spinner("Retrieving and generating..."):
        try:
            res = requests.post(
                f"{API_URL}/ask",
                json={"question": question, "k": k},
                timeout=60
            )
            res.raise_for_status()
            data = res.json()
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API. Is the backend running?")
            st.stop()
        except Exception as e:
            st.error(f"Error: {e}")
            st.stop()

    st.markdown("### Answer")
    st.write(data["answer"])

    with st.expander(f"Retrieved chunks ({len(data['sources'])})"):
        for i, chunk in enumerate(data["sources"]):
            st.markdown(f"**Chunk {i+1}**")
            st.caption(chunk)
            st.markdown("---")
