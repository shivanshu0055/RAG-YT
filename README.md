# 🎥 RAG Based Youtube Assistant

This project provides an interactive web application that transforms any YouTube video into a conversational AI assistant. By providing a YouTube video URL, the application fetches the transcript and builds a Retrieval-Augmented Generation (RAG) pipeline, allowing you to ask detailed questions about the video's content.

The application not only provides answers but also offers a transparent look into the RAG process, displaying the retrieved text chunks, their similarity scores, and a detailed analysis of their corresponding embedding vectors.

## Features

-   **Interactive Chat Interface**: Ask questions about any YouTube video through a user-friendly Streamlit UI.
-   **Google Gemini Powered**: Utilizes Google's powerful AI models for both embedding generation (`text-embedding-004`) and chat completion (`gemini-2.5-flash`).
-   **Dynamic RAG Pipeline**: Automatically fetches transcripts, splits them into chunks, and builds a vector index for efficient retrieval.
-   **RAG Process Transparency**: For each query, the application visualizes:
    -   The top `k` most relevant text chunks retrieved from the transcript.
    -   The similarity score of each chunk relative to your question.
    -   An in-depth statistical analysis and preview of each chunk's embedding vector.
-   **Persistent Vector Store**: Uses ChromaDB to store and load embeddings, preventing reprocessing of the same video data.

## How It Works

The application follows a standard Retrieval-Augmented Generation (RAG) architecture:

1.  **Transcript Fetching**: When a user submits a YouTube URL, the backend extracts the video ID and uses the `youtube-transcript-api` to fetch the English transcript.
2.  **Text Chunking**: The full transcript text is split into smaller, manageable chunks using `RecursiveCharacterTextSplitter` from LangChain. This helps in creating focused embeddings.
3.  **Embedding**: Each text chunk is converted into a numerical vector (embedding) using Google's `text-embedding-004` model. These embeddings capture the semantic meaning of the text.
4.  **Vector Storage**: The embeddings and their corresponding text chunks are stored in a `Chroma` vector database. The database is persisted locally in a `chroma_db` directory to avoid re-computation.
5.  **Retrieval**: When a user asks a question, the question is also embedded. The application then performs a similarity search in the Chroma database to find the text chunks with embeddings most similar to the question's embedding.
6.  **Generation**: The retrieved text chunks (the "context") are combined with the user's original question into a prompt. This prompt is then sent to Google's `gemini-2.5-flash` model, which generates a comprehensive answer based *only* on the provided context.
7.  **Display**: The final answer is displayed, along with a detailed breakdown of the retrieved chunks and their embeddings, providing insight into the model's reasoning process.

## Setup and Installation

Follow these steps to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/shivanshu0055/RAG-YT.git
cd RAG-YT
```

### 2. Install Dependencies

It is recommended to use a virtual environment.

```bash
# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`

# Install the required packages
pip install -r requirements.txt langchain-google-genai
```
*Note: `langchain-google-genai` is installed separately as it's a core dependency for the backend.*

### 3. Set Up Environment Variables

This project requires a Google Gemini API key to function.

1.  Obtain an API key from [Google AI Studio](https://aistudio.google.com/app/apikey).
2.  Create a file named `.env` in the root directory of the project.
3.  Add your API key to the `.env` file in the following format:

    ```
    GOOGLE_API_KEY_DIRECT="YOUR_GOOGLE_API_KEY_HERE"
    ```

## Usage

Once the setup is complete, you can run the Streamlit application.

1.  **Run the app from your terminal:**

    ```bash
    streamlit run app.py
    ```

2.  **Open your web browser** and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).

3.  **Process a Video:**
    -   Paste a valid YouTube video URL into the text input field.
    -   Click the "Process Video" button.
    -   Wait for the application to fetch the transcript, create embeddings, and build the vector store. A success message will appear when it's ready.

4.  **Ask Questions:**
    -   Once the video is processed, the question-and-answer section will appear.
    -   Type your question about the video into the input field.
    -   Click "Get Answer" and wait for the model to generate a response.
    -   The application will display the retrieved text chunks, their similarity scores, embedding details, and the final generated answer.
