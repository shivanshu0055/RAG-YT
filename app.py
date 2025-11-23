import streamlit as st
import numpy as np
import pandas as pd
from rag_backend import build_rag_pipeline, ask_question

st.set_page_config(page_title="YouTube RAG Assistant", layout="wide")

# Custom CSS
st.markdown("""
<style>
.big-title { font-size: 48px; font-weight: bold; text-align: center; }
.question-box { background:#f1f1f1; padding:20px; border-radius:10px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<p class='big-title'>🎥 YouTube RAG Assistant</p>", unsafe_allow_html=True)
st.write("Give me a YouTube link and I'll create an AI chatbot from its transcript!")

# -------------------------------------------
# YOUTUBE LINK FORM (runs only on Enter/button)
# -------------------------------------------
with st.form("video_form"):
    video_url = st.text_input(
        "Paste YouTube URL",
        placeholder="https://www.youtube.com/watch?v=abcdef"
    )
    submit_video = st.form_submit_button("Process Video")

# If user submitted video
if submit_video:
    with st.spinner("Fetching transcript, chunking text, building embeddings..."):
        try:
            retriever, llm, prompt, vector_store, embeddings = build_rag_pipeline(video_url)
            st.success("Video processed! You can now ask questions 👇")
            st.session_state["retriever"] = retriever
            st.session_state["llm"] = llm
            st.session_state["prompt"] = prompt
            st.session_state["vector_store"] = vector_store
            st.session_state["embeddings"] = embeddings
        except Exception as e:
            st.error(f"Error: {str(e)}")

# -------------------------------------------
# ASK QUESTION FORM (runs only on Enter/button)
# -------------------------------------------
if "retriever" in st.session_state:

    st.markdown("### ❓ Ask Questions About the Video")

    with st.form("question_form"):
        user_question = st.text_input("Your question:")
        ask = st.form_submit_button("Get Answer")

    if ask:
        with st.spinner("Thinking..."):
            response = ask_question(
                st.session_state["retriever"],
                st.session_state["llm"],
                st.session_state["prompt"],
                user_question,
                st.session_state["vector_store"],
                st.session_state["embeddings"]
            )

        st.markdown("### Top-k Chunks & Similarity Scores")
        for i, res in enumerate(response["results"], 1):
            with st.container():
                col1, col2 = st.columns([4, 1], vertical_alignment="center")

                with col1:
                    st.markdown(f"#### 📄 Chunk {i}")
                    st.code(res["content"], language="text")

                with col2:
                    similarity = res["similarity"] if res["similarity"] is not None else 0.0
                    st.metric("Similarity Score", f"{similarity:.4f}")

                # Beautiful embedding display
                if res["embedding"] is not None:
                    with st.expander(f"🔢 View Embedding Vector (Chunk {i})", expanded=False):
                        embedding = res["embedding"]
                        if isinstance(embedding, list):
                            embedding = np.array(embedding)

                        # Embedding statistics in a single centered row
                        st.markdown("")
                        stat_cols = st.columns(4, vertical_alignment="center")
                        stat_cols[0].metric("Dimensions", len(embedding))
                        stat_cols[1].metric("Min Value", f"{float(np.min(embedding)):.4f}")
                        stat_cols[2].metric("Max Value", f"{float(np.max(embedding)):.4f}")
                        stat_cols[3].metric("Mean Value", f"{float(np.mean(embedding)):.4f}")

                        st.markdown("---")

                        # Embedding preview (first 10 and last 10 values) aligned
                        prev_cols = st.columns(2, vertical_alignment="top")

                        with prev_cols[0]:
                            st.markdown("**First 10 Values:**")
                            preview_first = embedding[:10]
                            preview_df_first = pd.DataFrame(
                                {
                                    "Index": range(len(preview_first)),
                                    "Value": [f"{float(v):.6f}" for v in preview_first],
                                }
                            )
                            st.dataframe(
                                preview_df_first,
                                use_container_width=True,
                                hide_index=True,
                            )

                        with prev_cols[1]:
                            st.markdown("**Last 10 Values:**")
                            preview_last = embedding[-10:]
                            preview_df_last = pd.DataFrame(
                                {
                                    "Index": range(len(embedding) - 10, len(embedding)),
                                    "Value": [f"{float(v):.6f}" for v in preview_last],
                                }
                            )
                            st.dataframe(
                                preview_df_last,
                                use_container_width=True,
                                hide_index=True,
                            )

                        # Full embedding in a scrollable container spanning full width
                        st.markdown("**Full Embedding Vector:**")
                        embedding_str = ", ".join([f"{float(v):.6f}" for v in embedding])
                        st.text_area(
                            "Embedding values (comma-separated)",
                            value=embedding_str,
                            height=100,
                            disabled=True,
                            label_visibility="collapsed",
                        )

                        # Embedding distribution info in aligned columns
                        dist_cols = st.columns(2, vertical_alignment="top")
                        with dist_cols[0]:
                            st.write(f"**Standard Deviation:** {float(np.std(embedding)):.6f}")
                            st.write(f"**Variance:** {float(np.var(embedding)):.6f}")
                        with dist_cols[1]:
                            st.write(f"**Median:** {float(np.median(embedding)):.6f}")
                            st.write(f"**Range:** {float(np.max(embedding) - np.min(embedding)):.6f}")

            st.markdown("---")

        st.markdown("### 💡 Final Answer")
        st.success(response["answer"])
