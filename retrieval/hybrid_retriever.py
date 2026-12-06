import hashlib
import os
from typing import List, Optional
import jieba
import numpy as np
from openai import OpenAI
from rank_bm25 import BM25Okapi
from schemas import Chunk, RetrievalResult


class HybridRetriever:
    """
    混合检索器：BM25 (jieba 中文分词) + 稠密向量检索 + RRF 倒数排序融合。
    支持本地 numpy 缓存 Embedding，避免重复调用 API 产生额外费用。
    """

    def __init__(
        self,
        chunks: List[Chunk],
        embedding_client: Optional[OpenAI] = None,
        embedding_model: str = "text-embedding-3-small",
        cache_dir: str = ".cache/embeddings",
        rrf_k: int = 60,
    ):
        self.chunks = chunks
        self.embedding_client = embedding_client
        self.embedding_model = embedding_model
        self.cache_dir = cache_dir
        self.rrf_k = rrf_k
        os.makedirs(self.cache_dir, exist_ok=True)

        # 1. 构建 BM25 索引
        self.tokenized_corpus = [list(jieba.cut(c.content)) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if chunks else None

        # 2. 构建/加载稠密向量索引
        self.embeddings: Optional[np.ndarray] = None
        if self.embedding_client and chunks:
            self.embeddings = self._build_or_load_embeddings()

    def _get_cache_path(self) -> str:
        raw_key = "".join(c.chunk_id + c.content[:32] for c in self.chunks)
        digest = hashlib.md5(raw_key.encode("utf-8")).hexdigest()
        return os.path.join(self.cache_dir, f"{digest}.npy")

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        assert self.embedding_client is not None
        batch_size = 32
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = self.embedding_client.embeddings.create(
                model=self.embedding_model, input=batch
            )
            vectors.extend([item.embedding for item in resp.data])
        arr = np.array(vectors, dtype=np.float32)
        # L2 归一化，便于直接用点积计算余弦相似度
        norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-10
        return arr / norms

    def _build_or_load_embeddings(self) -> np.ndarray:
        cache_path = self._get_cache_path()
        if os.path.exists(cache_path):
            return np.load(cache_path)
        arr = self._embed_texts([c.content for c in self.chunks])
        np.save(cache_path, arr)
        return arr

    def retrieve(self, query: str, top_k: int = 6) -> List[RetrievalResult]:
        if not self.chunks:
            return []

        # 1. BM25 排序
        q_tokens = list(jieba.cut(query))
        bm25_scores = self.bm25.get_scores(q_tokens)
        bm25_indices = np.argsort(bm25_scores)[::-1]
        bm25_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(bm25_indices)}

        # 2. 稠密向量排序（若已配置 Embedding 客户端）
        dense_rank_map = {}
        if self.embedding_client and self.embeddings is not None:
            q_vec = self._embed_texts([query])[0]
            dense_scores = self.embeddings @ q_vec
            dense_indices = np.argsort(dense_scores)[::-1]
            dense_rank_map = {int(idx): rank + 1 for rank, idx in enumerate(dense_indices)}

        # 3. RRF 倒数排序融合
        results: List[RetrievalResult] = []
        for idx, chunk in enumerate(self.chunks):
            b_rank = bm25_rank_map.get(idx)
            d_rank = dense_rank_map.get(idx)
            score = 0.0
            if b_rank is not None:
                score += 1.0 / (self.rrf_k + b_rank)
            if d_rank is not None:
                score += 1.0 / (self.rrf_k + d_rank)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    rrf_score=score,
                    bm25_rank=b_rank,
                    dense_rank=d_rank,
                )
            )

        results.sort(key=lambda x: x.rrf_score, reverse=True)
        return results[:top_k]