"""
PDF Ingestion Script for RAG Pipeline
Processes PDF files and uploads to Pinecone vector database
"""

import os
import PyPDF2
import openai
from pinecone import Pinecone, ServerlessSpec
from dotenv import load_dotenv
import tiktoken

# Load environment variables
load_dotenv()

# Configuration
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
INDEX_NAME = "rag-documents"
CHUNK_SIZE = 1000  # Number of tokens per chunk
OVERLAP = 200      # Overlap between chunks

def initialize_pinecone():
    """Initialize Pinecone client and create index if it doesn't exist"""
    pc = Pinecone(api_key=PINECONE_API_KEY)
    
    # Check if index exists, create if it doesn't
    if not pc.has_index(INDEX_NAME):
        print(f"Creating index: {INDEX_NAME}")
        pc.create_index(
            name=INDEX_NAME,
            dimension=1536,  # OpenAI text-embedding-ada-002 dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print(f"Index {INDEX_NAME} created successfully")
    else:
        print(f"Index {INDEX_NAME} already exists")
    
    return pc.Index(INDEX_NAME)

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file"""
    text = ""
    with open(pdf_path, 'rb') as file:
        reader = PyPDF2.PdfReader(file)
        for page in reader.pages:
            text += page.extract_text() + "\n"
    return text

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    """Split text into chunks with overlap"""
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)
    
    chunks = []
    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
    
    return chunks

def get_embeddings(texts):
    """Get embeddings from OpenAI"""
    client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    embeddings = []
    for text in texts:
        response = client.embeddings.create(
            input=text,
            model="text-embedding-ada-002"
        )
        embeddings.append(response.data[0].embedding)
    
    return embeddings

def ingest_pdf(pdf_path, index):
    """Main ingestion function"""
    print(f"Processing PDF: {pdf_path}")
    
    # Extract text
    text = extract_text_from_pdf(pdf_path)
    print(f"Extracted text length: {len(text)} characters")
    
    # Split into chunks
    chunks = chunk_text(text)
    print(f"Created {len(chunks)} chunks")
    
    # Get embeddings
    print("Getting embeddings...")
    embeddings = get_embeddings(chunks)
    
    # Prepare vectors for upload
    vectors = []
    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
        vectors.append({
            "id": f"{os.path.basename(pdf_path)}_chunk_{i}",
            "values": embedding,
            "metadata": {
                "text": chunk,
                "source": os.path.basename(pdf_path),
                "chunk_index": i
            }
        })
    
    # Upload to Pinecone
    print("Uploading to Pinecone...")
    index.upsert(vectors)
    print(f"Successfully uploaded {len(vectors)} vectors")

def main():
    """Main function to run ingestion"""
    # Initialize Pinecone
    index = initialize_pinecone()
    
    # Process the PDF
    pdf_path = "Techchorp_Report.pdf"
    if os.path.exists(pdf_path):
        ingest_pdf(pdf_path, index)
        print("Ingestion completed successfully!")
    else:
        print(f"PDF file not found: {pdf_path}")

if __name__ == "__main__":
    main()