from fastapi import FastAPI, HTTPException, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from pydantic import BaseModel
from typing import List, Optional
import chromadb
from chromadb import errors as chroma_errors
from sentence_transformers import SentenceTransformer, CrossEncoder
from docx import Document
import os

app = FastAPI(title="Document Search API")

# CORS settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

CACHE_DIR = "./hf_cache"
DOCS_FOLDER = "./store_docx"

# Создаем папку для документов, если её нет
os.makedirs(DOCS_FOLDER, exist_ok=True)

retriever = SentenceTransformer(model_name_or_path="./bi-encoder-russian-msmarco", cache_folder=CACHE_DIR)
reranker_model = CrossEncoder(model_name_or_path="./cross-encoder-russian-msmarco", max_length=512, cache_folder=CACHE_DIR)

client = chromadb.PersistentClient(path="./database")

def load_docx_from_folder(folder_path: str):
    texts = []
    file_names = []
    
    for filename in os.listdir(folder_path):
        if filename.endswith(".docx"):
            file_path = os.path.join(folder_path, filename)
            try:
                doc = Document(file_path)
                full_text = "\n".join([para.text for para in doc.paragraphs])
                texts.append(full_text)
                file_names.append(filename)
            except Exception as e:
                print(f"Ошибка при чтении {filename}: {str(e)}")
                
    return texts, file_names

def prepare_query(query: str) -> list:
    return retriever.encode(query).tolist()

# Функция добавления документа в коллекцию
def add_document_to_collection(file_path: str, filename: str):
    try:
        doc = Document(file_path)
        full_text = "\n".join([para.text for para in doc.paragraphs])
        
        # Создаем эмбеддинг для документа
        doc_embedding = retriever.encode(full_text).tolist()
        
        # Добавляем в коллекцию
        collection.add(
            documents=[full_text],
            embeddings=[doc_embedding],
            ids=[filename]
        )
        print(f"Документ {filename} успешно добавлен в коллекцию")
        return True
    except Exception as e:
        print(f"Ошибка при добавлении документа {filename}: {str(e)}")
        return False

# Инициализация коллекции
try:
    collection = client.get_collection("docx_collection")
    print(f"Коллекция загружена, количество элементов: {collection.count()}")
except chroma_errors.NotFoundError:
    print("Коллекция не найдена, создаем новую")
    collection = client.create_collection(
        name="docx_collection",
        metadata={"hnsw:space": "cosine"}
    )
    
    # Загружаем документы из папки
    docs_texts, docs_filenames = load_docx_from_folder(DOCS_FOLDER)
    print(f"Найдено документов: {len(docs_filenames)}")
    
    if docs_texts:
        doc_embeddings = retriever.encode(docs_texts).tolist()
        collection.add(
            documents=docs_texts,
            embeddings=doc_embeddings,
            ids=docs_filenames
        )
        print(f"В коллекцию добавлено {len(docs_filenames)} документов")
    else:
        print("Коллекция создана пустой")

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = 10

# Эндпоинт для загрузки файлов
@app.post("/upload")
async def upload_file(
    file: UploadFile = File(..., description="DOCX файл для загрузки")
):
    try:
        # Проверка формата файла
        if not file.filename.lower().endswith(".docx"):
            raise HTTPException(
                status_code=400,
                detail="Поддерживаются только файлы с расширением .docx"
            )

        # Полный путь для сохранения файла
        file_path = os.path.join(DOCS_FOLDER, file.filename)
        
        # Сохранение файла с потоковой передачей
        with open(file_path, "wb") as buffer:
            # Правильное чтение файла для FastAPI
            contents = await file.read()
            if not contents:
                raise HTTPException(400, "Файл пустой")
            buffer.write(contents)
        
        # Добавление в коллекцию
        if add_document_to_collection(file_path, file.filename):
            return {
                "filename": file.filename,
                "status": "success",
                "size": len(contents)
            }
        else:
            raise HTTPException(500, "Ошибка индексации файла")

    except Exception as e:
        raise HTTPException(500, detail=f"Ошибка сервера: {str(e)}")

@app.post("/search", response_model=List[dict])
async def search_documents(request: SearchRequest):
    try:
        if collection.count() == 0:
            return []

        query_embeddings = prepare_query(request.query)
        max_results = min(request.top_k * 10, collection.count())
        
        retrieve_results = collection.query(
            query_embeddings=[query_embeddings],
            n_results=max_results,
            include=['documents', 'distances']
        )
        
        documents_list = retrieve_results['documents'][0]
        ids_list = retrieve_results['ids'][0]
        
        if not documents_list:
            return []

        rerank_results = reranker_model.rank(
            query=request.query,
            documents=documents_list,
            top_k=min(request.top_k, len(documents_list)),
            return_documents=False
        )

        result = []
        for item in rerank_results:
            idx = item['corpus_id']
            result.append({
                'id': ids_list[idx],
                'score': float(item['score']),
            })

        return sorted(result, key=lambda x: x['score'], reverse=True)[:request.top_k]

    except Exception as e:
        print(f"Error details: {str(e)}", exc_info=True)
        raise HTTPException(500, detail=f"Search failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)