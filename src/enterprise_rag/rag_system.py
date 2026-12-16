from pathlib import Path

from google import genai

# from backup.shahid_old_code.src.Final_Answer import answer_question
from enterprise_rag.embedding.gemini_embedding import Gemini_Embedding,build_store
from enterprise_rag.retrieval.hybrid import HybridRetriever

from .config import AppConfig, load_config
from .ingestion.chunking import chunk_pages
from .ingestion.documents import extract_pdfs
from .retrieval.bm25 import BM25Retriever



from google import genai

from .config import AppConfig, load_config
from .embedding.gemini_embedding import Gemini_Embedding
from .retrieval.vector import VectorStore
from .retrieval.bm25 import BM25Retriever
from .retrieval.hybrid import HybridRetriever
from .generation.answer import answer_question


class RagQueryService:

    def __init__(self, config: AppConfig | None = None):

        self.config = config or load_config()

        # STEP 1: Load previously saved FAISS index and chunks
        artifact_dir = (
            self.config.project_root
            / "artifacts"
            / "current"
        )
        
        self.store = VectorStore.load(artifact_dir)

        # STEP 2: Build BM25 using the loaded chunks
        self.bm25 = BM25Retriever(self.store.chunks)

        # STEP 3: Initialize Gemini client
        self.client = genai.Client()

        # STEP 4: Initialize Gemini embedding model
        self.embedder = Gemini_Embedding(
            self.config.embedding.model_name,
            dimension=self.config.embedding.dimension,
            cache_path=(
                self.config.project_root
                / ".cache"
                / "gemini_embeddings.sqlite3"
            ),
        )

        self.embedder.set_client(self.client)

        # STEP 5: Initialize HybridRetriever
        self.hybrid_retriever = HybridRetriever(
            self.store,
            self.bm25,
            self.embedder,
            rrf_k=self.config.retrieval.rrf_k,
        )

        self._answer_question = answer_question

    def answer_query(
        self,
        query: str,
        use_gemini_llm: bool = True,
    ) -> dict:

        retrieved = self.hybrid_retriever.search(
            query,
            candidate_k=self.config.retrieval.candidate_k,
            top_k=self.config.retrieval.top_k,
        )

        result = self._answer_question(
            query,
            retrieved,
            client=self.client if use_gemini_llm else None,
            model_name=self.config.generation.model_name,
        )

        return result




from pathlib import Path

from google import genai

from .config import AppConfig, load_config
from .ingestion.documents import extract_pdfs
from .ingestion.chunking import chunk_pages
from .embedding.gemini_embedding import (
    Gemini_Embedding,
    build_store,
)


class RagIngestionPipeline:

    def __init__(self, config: AppConfig | None = None):
        self.config = config or load_config()

    def run(self):
        # 1. Extract documents
        pages = extract_pdfs(
            Path(self.config.paths.raw_documents)
        )

        # 2. Generate chunks
        self.chunks = chunk_pages(
            pages,
            chunk_size=self.config.chunking.chunk_size,
            overlap=self.config.chunking.chunk_overlap,
        )

        if not self.chunks:
            raise ValueError("No document chunks were generated.")

        # 3. Initialize Gemini client
        self.client = genai.Client()

        # 4. Initialize embedding model
        self.embedder = Gemini_Embedding(
            self.config.embedding.model_name,
            dimension=self.config.embedding.dimension,
            cache_path=(
                self.config.project_root
                / ".cache"
                / "gemini_embeddings.sqlite3"
            ),
        )

        self.embedder.set_client(self.client)

        # 5. Generate document embeddings and build FAISS
        # store = build_store(chunks, embedder)

        self.store = build_store(self.chunks, self.embedder)

        artifact_dir = (
            self.config.project_root
            / "artifacts"
            / "current"
        )

        self.store.save(artifact_dir)

        print("FAISS index and chunks saved successfully.")

        # 6. Return artifacts for persistence
        # return {
        #     "chunks": chunks,
        #     "store": self.store,
        # }

        

    

    # def answer_query_gemini_embedding(self, query: str, use_gemini_llm: bool = True) -> dict:
    #     retrieved = search_in_store(
    #         self.store,
    #         self.embedder,
    #         query,
    #         self.config.retrieval.top_k
    #     )
    #     result = self._answer_question(
    #         query,
    #         retrieved,
    #         client=self.client if use_gemini_llm else None,
    #         model_name=self.config.generation.model_name,
    #     )
    #     print(result["answer"])
    #     # print(result["sources"])
    #     return result




    # from .retrieval.vector import SentenceTransformerEmbedder, build_store
    
            # self.embedder = SentenceTransformerEmbedder(self.config.embedding.model_name)
            # self.store = build_store(self.chunks, self.embedder)
            # self.hybrid_retriever = HybridRetriever(
                    #     self.store,
                    #     self.bm25,
                    #     self.embedder,
                    #     rrf_k=self.config.retrieval.rrf_k,
                    # )