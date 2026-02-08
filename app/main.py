import os
import uuid
from typing import List, Optional
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from neo4j import GraphDatabase

# Конфиги из окружения
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "test")
MODEL_NAME = os.getenv("MODEL_NAME", "all-MiniLM-L6-v2")
THRESHOLD = float(os.getenv("THRESHOLD", "0.7"))
TOP_K = int(os.getenv("TOP_K", "5"))

app = FastAPI(title="Semantic Graph Service")

# Инициализация модели (локально)
model = SentenceTransformer(MODEL_NAME)

# Neo4j драйвер
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# Pydantic модели
class CreateRequest(BaseModel):
    text: str
    meta: Optional[dict] = None

class CreateResponse(BaseModel):
    action: str  # "matched" или "created"
    node_id: str
    similarity: Optional[float] = None
    node_text: Optional[str] = None

# Утилиты
def find_similars(tx, embedding: List[float], k: int):
    """Поиск похожих документов через vector index"""
    res = tx.run("""
        CALL db.index.vector.queryNodes(
            'document_embedding_index',
            $k,
            $embedding
        )
        YIELD node, score
        RETURN node.id AS id, node.text AS text, score
    """, embedding=embedding, k=k)
    return [r.data() for r in res]

def create_document_with_links(tx, doc_id: str, text: str, embedding: List[float], meta: dict, similars: List[dict], threshold: float):
    """Создание узла документа и связей SEMANTIC_SIMILAR"""
    # Создаем узел документа
    tx.run("""
        CREATE (d:Document {
            id: $id,
            text: $text,
            embedding: $embedding,
            meta: $meta,
            created_at: datetime()
        })
    """, id=doc_id, text=text, embedding=embedding, meta=meta or {})
    
    # Создаем связи к похожим документам
    for sim in similars:
        if sim["score"] >= threshold:
            tx.run("""
                MATCH (a:Document {id: $new_id})
                MATCH (b:Document {id: $existing_id})
                MERGE (a)-[r:SEMANTIC_SIMILAR]->(b)
                SET r.score = $score
            """, new_id=doc_id, existing_id=sim["id"], score=float(sim["score"]))

@app.on_event("startup")
def startup():
    """Инициализация: создание constraint и vector index"""
    with driver.session() as session:
        # Создаем constraint для уникального id
        try:
            session.run(
                "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE"
            )
        except Exception as e:
            print(f"Warning: Could not create constraint: {e}")
        
        # Создаем vector index для поиска похожих документов
        try:
            session.run("""
                CREATE VECTOR INDEX document_embedding_index IF NOT EXISTS
                FOR (d:Document)
                ON (d.embedding)
                OPTIONS {
                  indexConfig: {
                    `vector.dimensions`: 384,
                    `vector.similarity_function`: 'cosine'
                  }
                }
            """)
            print("Vector index 'document_embedding_index' created or already exists")
        except Exception as e:
            print(f"Warning: Could not create vector index: {e}")
            print("Make sure you're using Neo4j 5.11+ with vector index support")

@app.post("/nodes", response_model=CreateResponse)
def create_node(req: CreateRequest):
    """Создание узла документа с автоматическим поиском похожих через vector index"""
    text = req.text
    meta = req.meta or {}
    
    # 1) Получаем embedding нового текста
    emb = model.encode(text, convert_to_numpy=True)
    emb_list = emb.tolist()  # JSON-serializable list of floats
    
    # 2) Ищем похожие документы через vector index
    with driver.session() as session:
        similars = session.execute_read(find_similars, emb_list, TOP_K)
    
    # 3) Если нашли совпадение выше порога — возвращаем существующую вершину
    if similars and similars[0]["score"] >= THRESHOLD:
        best_match = similars[0]
        return CreateResponse(
            action="matched",
            node_id=best_match["id"],
            similarity=round(best_match["score"], 6),
            node_text=best_match["text"]
        )
    
    # 4) Иначе создаём новую вершину с уникальным id и связи к похожим
    new_id = str(uuid.uuid4())
    with driver.session() as session:
        session.execute_write(
            create_document_with_links,
            new_id,
            text,
            emb_list,
            meta,
            similars,
            THRESHOLD
        )
    
    return CreateResponse(action="created", node_id=new_id, similarity=None, node_text=text)


@app.get("/health")
def health():
    return {"status": "ok", "neo4j": bool(driver) }
