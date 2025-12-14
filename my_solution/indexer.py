import os
from dotenv import load_dotenv

load_dotenv()

from main import cargar_documentos, crear_vectorstore


def reindex():
    print("🔁 Reindexando knowledge base...")
    documents = cargar_documentos()
    if not documents:
        print("❌ No se encontraron documentos para indexar.")
        return

    vectorstore, embeddings = crear_vectorstore(documents)
    if vectorstore is not None:
        print("✅ Reindexación completada correctamente.")
    else:
        print("❌ La reindexación falló. Revisa los logs.")


if __name__ == "__main__":
    reindex()
