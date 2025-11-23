from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
import os
import shutil
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from typing import Tuple, Any
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Get Google API key from environment variable
GOOGLE_API_KEY_DIRECT = os.getenv("GOOGLE_API_KEY_DIRECT")

def extract_video_id(url: str) -> str | None:
   
    if "v=" in url:
        return url.split("v=")[1].split("&")[0]
    if "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0]
    return None

def build_rag_pipeline(video_url: str) -> Tuple[Any, Any, Any,Any,Any]:
   
    if not GOOGLE_API_KEY_DIRECT or GOOGLE_API_KEY_DIRECT == "PASTE_YOUR_GEMINI_API_KEY_HERE":
        raise ValueError("Please set GOOGLE_API_KEY_DIRECT in your .env file with your actual Gemini API key.")

    video_id = extract_video_id(video_url)
    if not video_id:
        raise ValueError("Could not extract a valid video ID from the URL.")
        
    api = YouTubeTranscriptApi()
    
    try:
        transcript_list_obj = api.list(video_id)
    except Exception as e:
        raise ValueError(f"Could not retrieve transcript list for video ID {video_id}. Error: {e}")

    transcript = None
    for t in transcript_list_obj:
        if t.language_code == 'en':
            transcript = t
            break
    
    if transcript is None and transcript_list_obj:
        transcript = transcript_list_obj[0]
    
    if transcript is None:
        raise ValueError("No transcript found for the video.")
        
    transcript_data = transcript.fetch()
    
    full_text = " ".join(chunk.text for chunk in transcript_data)


    # 1. Splitting: Split the document into chunks
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([full_text])

    # 2. Embeddings: Pass the key directly to the constructor
    embeddings = GoogleGenerativeAIEmbeddings(
        model="text-embedding-004",
        google_api_key=GOOGLE_API_KEY_DIRECT
    )

    # 3. Vector Store with persistence
    persist_directory = "chroma_db"
    
    # Check if persisted database exists
    if os.path.exists(persist_directory) and os.listdir(persist_directory):
        # Try to load existing persisted database
        try:
            print(f"Loading existing ChromaDB from {persist_directory}")
            vector_store = Chroma(
                persist_directory=persist_directory,
                embedding_function=embeddings
            )
            # Test if the embedding dimensions match by trying to get collection info
            _ = vector_store._collection.count()
        except Exception as e:
            # If there's a dimension mismatch or other error, recreate the database
            print(f"Error loading existing database (likely dimension mismatch): {e}")
            print(f"Recreating ChromaDB with new embeddings...")
            # Remove old database
            if os.path.exists(persist_directory):
                shutil.rmtree(persist_directory)
            # Create new database
            vector_store = Chroma.from_documents(
                chunks,
                embeddings,
                persist_directory=persist_directory
            )
    else:
        # Create new database and persist it
        print(f"Creating new ChromaDB and persisting to {persist_directory}")
        vector_store = Chroma.from_documents(
            chunks,
            embeddings,
            persist_directory=persist_directory
        )

    # 4. Retriever
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    print(f"Retriever created: {type(retriever).__name__}")

    # 5. LLM: Pass the key directly to the constructor
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.4,  
        max_output_tokens=2048,  
        google_api_key=GOOGLE_API_KEY_DIRECT 
    )

    # 6. Prompt Formatting
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful assistant that answers questions based on the provided transcript context. 
        Provide detailed, comprehensive, and thorough answers. 
        - Explain concepts clearly and in depth
        - Include relevant details and examples from the context
        - Structure your response with clear explanations
        - If the context is missing or insufficient, clearly state 'I don't know' based on the available information.
        - Be thorough but accurate, using only information from the provided context."""),
        ("user", "Context from transcript:\n{context}\n\nQuestion: {question}\n\nProvide a detailed and comprehensive answer:")
    ])

    return retriever, llm, prompt, vector_store, embeddings


def ask_question(retriever, llm, prompt, question: str, vector_store, embedding_model) -> dict:
    # Use ChromaDB's query method to get documents, scores, and embeddings directly
    collection = vector_store._collection
    query_embedding = embedding_model.embed_query(question) if embedding_model else None
    query_results = None
    docs_with_scores = []
    
    # Query ChromaDB directly to get documents, scores, and embeddings in one call
    if query_embedding and collection:
        try:
            # Query ChromaDB collection directly - returns ids, documents, embeddings, and distances
            query_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=4,
                include=['documents', 'embeddings', 'distances', 'metadatas']
            )
            
            # Extract results
            if query_results and query_results.get('ids') and len(query_results['ids'][0]) > 0:
                for i in range(len(query_results['ids'][0])):
                    doc_content = query_results['documents'][0][i] if query_results.get('documents') else None
                    # ChromaDB returns distances (lower is better), convert to similarity score
                    distance = query_results['distances'][0][i] if query_results.get('distances') else None
                    # Convert distance to similarity (1 / (1 + distance))
                    similarity = 1 / (1 + distance) if distance is not None else None
                    
                    if doc_content:
                        from langchain_core.documents import Document
                        doc = Document(page_content=doc_content)
                        docs_with_scores.append((doc, similarity if similarity else 0.0))
        except Exception:
            query_results = None
            docs_with_scores = []
    
    # If direct query didn't work, fallback to similarity_search_with_score
    if not docs_with_scores:
        docs_with_scores = vector_store.similarity_search_with_score(question, k=4)
        query_results = None  # Reset since we're using fallback method
    
    # Extract documents and scores
    docs = [doc for doc, score in docs_with_scores]
    context = "\n\n".join(doc.page_content for doc in docs)

    # Build results with embeddings and scores from ChromaDB
    results = []
    if query_results and query_results.get('embeddings') and len(docs_with_scores) > 0:
        # Use embeddings from ChromaDB query
        for i, (doc, score) in enumerate(docs_with_scores):
            chunk_embedding = None
            if i < len(query_results['embeddings'][0]):
                chunk_embedding = query_results['embeddings'][0][i]
            results.append({
                "content": doc.page_content,
                "embedding": chunk_embedding,
                "similarity": float(score) if score is not None else 0.0
            })
    else:
        # Fallback: get embeddings from model or just use scores
        for doc, score in docs_with_scores:
            chunk_embedding = embedding_model.embed_query(doc.page_content) if embedding_model else None
            results.append({
                "content": doc.page_content,
                "embedding": chunk_embedding,
                "similarity": float(score) if score is not None else 0.0
            })

    messages = prompt.invoke({"context": context, "question": question})
    answer = llm.invoke(messages)

    return {
        "answer": answer.content,
        "results": results
    }
