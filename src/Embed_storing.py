from enterprise_rag.ingestion.documents import extract_pdfs
from enterprise_rag.rag_system import RagIngestionPipeline


ingesttion = RagIngestionPipeline()
ingesttion.run()

print("Completed !  ")