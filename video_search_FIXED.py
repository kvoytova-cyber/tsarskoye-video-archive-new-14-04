from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse
from gigachat import GigaChat
import os
import json
import re
import pickle
import faiss
from typing import Dict, List, NamedTuple
from difflib import SequenceMatcher
from dotenv import load_dotenv
from jinja2 import Template
from transformers import AutoTokenizer, AutoModel
import torch
import pandas as pd
import numpy as np

load_dotenv()

print("Все библиотеки загружены")

# Настройки
INDEX_PATH = "/Users/az/Documents/CS/faiss_index_e5"
EXCEL_FILE = "Video Transcripts.xlsx"
ENTITIES_FILE = "entities_dictionary.json"

# Классы
class SimpleDocument(NamedTuple):
    page_content: str
    metadata: dict

class SentenceAwareTextSplitter:
    def __init__(self, chunk_size=300, chunk_overlap=50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def split_text(self, text):
        if not text or len(text) == 0:
            return []
        
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return [text]
        
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            potential_length = len(current_chunk) + len(sentence) + 1
            
            if potential_length <= self.chunk_size:
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk)
                current_chunk = sentence
        
        if current_chunk:
            chunks.append(current_chunk)
        
        return chunks if chunks else [text]

# NER
print("Загрузка словаря сущностей...")

try:
    with open(ENTITIES_FILE, 'r', encoding='utf-8') as f:
        entity_dict = json.load(f)
    print("Словарь загружен")
except FileNotFoundError:
    print("Словарь не найден")
    entity_dict = {"persons": {"all": []}, "locations": {"all": []}}

def filter_entities(entities):
    filtered = []
    for e in entities:
        if len(e) < 6:
            continue
        if ' ' not in e and sum(1 for c in e[1:] if c.isupper()) > 0:
            continue
        filtered.append(e)
    return filtered

def normalize_entities(entities):
    if not entities:
        return []
    entities = sorted(set(entities), key=len, reverse=True)
    normalized = []
    seen_roots = set()
    for entity in entities:
        root = entity[:10].lower()
        is_duplicate = False
        for seen_root in seen_roots:
            if SequenceMatcher(None, root, seen_root).ratio() > 0.85:
                is_duplicate = True
                break
        if not is_duplicate:
            normalized.append(entity)
            seen_roots.add(root)
    return normalized

persons = filter_entities(entity_dict['persons']['all'])
locations = filter_entities(entity_dict['locations']['all'])

MANUAL_LOCATIONS = [
    'Янтарная комната', 'Янтарной комнаты', 'Янтарную комнату',
    'Екатерининский дворец', 'Екатерининского дворца', 'Екатерининском дворце',
    'Александровский дворец', 'Царское Село', 'Царского Села', 'Пушкин'
]

MANUAL_PERSONS = ['Путин', 'Медведев', 'Кучумов']

TV_CHANNELS = [
    'Первый канал', 'НТВ', 'Пятый канал', 'Вести',
    'НТВ Петербург', 'Санкт-Петербург'
]

persons = normalize_entities(persons + MANUAL_PERSONS)
locations = normalize_entities(locations + MANUAL_LOCATIONS)
channels = normalize_entities(TV_CHANNELS)

persons = sorted(persons, key=len, reverse=True)
locations = sorted(locations, key=len, reverse=True)
channels = sorted(channels, key=len, reverse=True)

class DictionaryNER:
    def __init__(self, persons, locations, channels):
        self.persons = persons
        self.locations = locations
        self.channels = channels
    
    def extract_entities(self, text: str) -> Dict[str, List[str]]:
        if not text or not text.strip():
            return {"persons": [], "locations": [], "channels": []}
        
        found_persons = set()
        found_locations = set()
        found_channels = set()
        
        text_lower = text.lower()
        
        for channel in self.channels:
            if channel.lower() in text_lower:
                found_channels.add(channel)
        
        for person in self.persons:
            if person.lower() in text_lower:
                found_persons.add(person)
        
        for location in self.locations:
            if location.lower() in text_lower:
                found_locations.add(location)
        
        def remove_substrings(entities):
            filtered = set()
            for e in entities:
                is_part = any(
                    other != e and e.lower() in other.lower()
                    for other in entities
                )
                if not is_part:
                    filtered.add(e)
            return filtered
        
        found_persons = remove_substrings(found_persons)
        found_locations = remove_substrings(found_locations)
        found_channels = remove_substrings(found_channels)
        
        return {
            "persons": sorted(list(found_persons))[:10],
            "locations": sorted(list(found_locations))[:10],
            "channels": sorted(list(found_channels))[:5]
        }

ner = DictionaryNER(persons, locations, channels)
print(f"NER готов: {len(persons)} персоналий, {len(locations)} мест")

# FAISS
print("Загрузка FAISS индекса...")

class CustomE5Embeddings:
    def __init__(self, model_name="intfloat/multilingual-e5-large"):
        print(f"Загрузка модели {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        print("Модель загружена")
    
    def embed_query(self, text: str) -> np.ndarray:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embeddings = outputs.last_hidden_state.mean(dim=1)
        embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)
        
        return embeddings[0].cpu().numpy()

class SimpleFAISSSearch:
    def __init__(self, index_path, excel_path, embeddings):
        self.embeddings = embeddings
        
        print("Загрузка индекса...")
        self.index = faiss.read_index(f"{index_path}/index.faiss")
        
        print("Загрузка документов...")
        df = pd.read_excel(excel_path)
        
        splitter = SentenceAwareTextSplitter(chunk_size=300, chunk_overlap=50)
        
        self.documents = []
        for idx, row in df.iterrows():
            text = str(row.get("Транскрипция", ""))
            
            if text == "nan" or not text.strip():
                continue
            
            texts = splitter.split_text(text)
            
            for i, chunk_text in enumerate(texts):
                doc = SimpleDocument(
                    page_content=chunk_text,
                    metadata={
                        "filename": str(row.get("Имя файла", f"video_{idx}")),
                        "year": str(row.get("Год", "")),
                        "folder": str(row.get("Папка", "")),
                        "chunk_id": f"{idx}_{i}",
                        "video_id": idx
                    }
                )
                self.documents.append(doc)
        
        print(f"Загружено {len(self.documents)} чанков")
    
    def similarity_search_with_score(self, query: str, k: int = 5):
        query_vector = self.embeddings.embed_query(query)
        query_vector = query_vector.reshape(1, -1)
        
        scores, indices = self.index.search(query_vector, k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1 or idx >= len(self.documents):
                continue
            
            doc = self.documents[idx]
            results.append((doc, float(score)))
        
        return results

embeddings = CustomE5Embeddings()
vector_store = SimpleFAISSSearch(INDEX_PATH, EXCEL_FILE, embeddings)

# GigaChat
print("Подключение к GigaChat...")
giga = GigaChat(
    credentials=os.getenv("GIGA_KEY"),
    verify_ssl_certs=False
)

SYSTEM_PROMPT = (
    "Ты — помощник по видеоархиву музея 'Царское Село'. "
    "На основе найденных фрагментов кратко ответь на вопрос. "
    "Если фрагменты не содержат ответа, честно скажи об этом."
)

def summarize(query: str, docs: list) -> str:
    chunks = "\n\n".join(
        f"Фрагмент {i+1} (файл: {doc.metadata.get('filename', 'N/A')}):\n{doc.page_content}"
        for i, (doc, _score) in enumerate(docs[:3])
    )
    
    prompt = f"{SYSTEM_PROMPT}\n\nВопрос: {query}\n\nКонтекст:\n{chunks}"
    
    try:
        response = giga.chat(prompt)
        return response.choices[0].message.content
    except Exception as e:
        print(f"Ошибка GigaChat: {e}")
        return "Извините, не удалось сгенерировать ответ."

def normalize_query(query: str) -> str:
    return ' '.join(query.strip().split())

# FastAPI
app = FastAPI(title="Видеоархив Царского Села")

HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Видеоархив Царского Села</title>
    <meta charset="utf-8">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, system-ui, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 40px 20px;
            background: #f8f9fa;
        }
        h1 { color: #1a1a1a; margin-bottom: 10px; }
        .search-form {
            background: white;
            padding: 20px;
            border-radius: 12px;
            margin-bottom: 30px;
        }
        input[type="text"] {
            width: 100%;
            padding: 14px;
            border: 2px solid #e9ecef;
            border-radius: 8px;
            margin-bottom: 12px;
        }
        button {
            padding: 14px 28px;
            background: #3498db;
            color: white;
            border: none;
            border-radius: 8px;
            cursor: pointer;
        }
        .ai-answer {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 24px;
            border-radius: 12px;
            margin-bottom: 30px;
        }
        .result-card {
            background: white;
            padding: 20px;
            margin-bottom: 16px;
            border-radius: 12px;
        }
        .filename { color: #3498db; font-weight: 600; }
        .tag {
            display: inline-block;
            padding: 6px 14px;
            border-radius: 16px;
            font-size: 13px;
            margin: 2px;
        }
        .tag-person { background: #fff3cd; color: #856404; }
        .tag-location { background: #d4edda; color: #155724; }
        .tag-channel { background: #e3f2fd; color: #1565c0; }
    </style>
</head>
<body>
    <h1>Видеоархив Царского Села</h1>
    
    <div class="search-form">
        <form method="POST">
            <input type="text" name="query" placeholder="Поиск..." value="{{ query }}">
            <button type="submit">Найти</button>
        </form>
    </div>

    {% if summary %}
    <div class="ai-answer">
        <strong>Ответ ИИ:</strong>
        <div>{{ summary }}</div>
    </div>
    {% endif %}

    {% if results %}
    <h2>Найдено: {{ results|length }}</h2>
    {% for doc, score, entities in results %}
    <div class="result-card">
        <div class="filename">{{ doc.metadata.filename }}</div>
        <div>{{ doc.page_content }}</div>
        <div>
            {% for person in entities.persons %}
            <span class="tag tag-person">{{ person }}</span>
            {% endfor %}
            {% for location in entities.locations %}
            <span class="tag tag-location">{{ location }}</span>
            {% endfor %}
            {% for channel in entities.channels %}
            <span class="tag tag-channel">{{ channel }}</span>
            {% endfor %}
        </div>
    </div>
    {% endfor %}
    {% endif %}
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
async def home():
    template = Template(HTML_TEMPLATE)
    return template.render(query="", results=None, summary=None)

@app.post("/", response_class=HTMLResponse)
async def search(query: str = Form("")):
    results_data = []
    summary = None
    
    if query.strip():
        normalized_query = normalize_query(query)
        print(f"Поиск: '{query}'")
        
        results = vector_store.similarity_search_with_score(normalized_query, k=5)
        print(f"Найдено: {len(results)}")
        
        if results:
            summary = summarize(query, results)
            
            for doc, score in results:
                entities = ner.extract_entities(doc.page_content)
                results_data.append((doc, score, entities))
    
    template = Template(HTML_TEMPLATE)
    return template.render(
        query=query,
        results=results_data,
        summary=summary
    )

if __name__ == "__main__":
    import uvicorn
    print("\nЗапуск сервера на http://127.0.0.1:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)

