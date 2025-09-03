from sentence_transformers import SentenceTransformer, CrossEncoder, util
import chromadb
import os
from docx import Document
from datasets import load_dataset

CACHE_DIR = "./hf_cache"

retriever = SentenceTransformer(
    model_name_or_path="./bi-encoder-russian-msmarco",
    cache_folder=CACHE_DIR,
)

# Исправление для CrossEncoder: используем актуальные аргументы
reranker_model = CrossEncoder(
    model_name_or_path="./cross-encoder-russian-msmarco",  # Изменили на model_name_or_path
    max_length=512,
    cache_folder=CACHE_DIR  # Выносим `cache_dir` на верхний уровень
)

def load_docx_from_folder(folder_path: str):
    """
    Загружает все .docx файлы из указанной папки
    Возвращает список текстов и список имен файлов
    """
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

# Укажите путь к вашей папке с документами
DOCS_FOLDER = "./store_docx"

# Загружаем данные вместо Википедии
docs_texts, docs_filenames = load_docx_from_folder(DOCS_FOLDER)

# Создаем эмбеддинги для всех документов
doc_embeddings = retriever.encode(docs_texts)

# Создание коллекции (остается без изменений)
client = chromadb.PersistentClient(path="./database")

# Удаление существующей коллекции
try:
    client.delete_collection("docx_collection")
    print("Удалена существующая коллекция")
except ValueError:
    print("Создаем новую коллекцию")

collection = client.create_collection(
    name="docx_collection",
    metadata={"hnsw:space": "cosine"}
)

# Добавляем документы в коллекцию с использованием имен файлов как ID
collection.add(
    documents=docs_texts,
    embeddings=doc_embeddings.tolist(),
    ids=docs_filenames  # Используем имена файлов как идентификаторы
)

# Получить вектор запроса
def prepare_query(query: str) -> list:
    return retriever.encode(query).tolist()


def retrieve_and_rerank(query: str, top_k=10, return_only_top1=False):
    # вектор запроса
    query_embeddings = prepare_query(query)
    
    # Retrieve top-100
    retrieve_results = collection.query(
        query_embeddings=query_embeddings,
        n_results=top_k*2,
        include=['documents']  # возвращаем найденные топ-100 документов
    )
    
    # Re-Rank top-10
    rerank_results = reranker_model.rank(
        query=query,
        documents=retrieve_results['documents'][0],
        top_k=top_k
    )

    # для удобства возвращаем либо только топ-1, либо топ-10 претендентов
    return {
        'id': retrieve_results['ids'][0][rerank_results[0]['corpus_id']],
        'candidate': retrieve_results['documents'][0][rerank_results[0]['corpus_id']],
        'score': rerank_results[0]['score']
    } if return_only_top1 else [
        {
            'id': retrieve_results['ids'][0][rerank_results[i]['corpus_id']],
            'candidate': retrieve_results['documents'][0][rerank_results[i]['corpus_id']], 
            'score': rerank_results[i]['score'],
        }
        for i in range(len(rerank_results))
    ]


data = str(retrieve_and_rerank("Жадные алгоритмы и динамическое программирование",10))

with open('output.txt', 'w', encoding='utf-8') as file:
    file.write(data)