import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
import os
import pandas as pd
from langchain_community.document_loaders.directory import DirectoryLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.faiss import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains import RetrievalQA
import re

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DRIVE_BASE_PATH = os.getenv("DRIVE_BASE_PATH")
KNOWLEDGE_BASE_PATH = os.getenv("KNOWLEDGE_BASE_PATH")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH")


try:
    llm = ChatGroq(model="qwen/qwen3-32b")
except Exception as e:
    print(f"⚠️ No se pudo inicializar ChatGroq: {e}")
    llm = None

def cargar_documentos():
    try:
        print("📚 Cargando documentos de la base de conocimientos...")

        # Cargar documentos .txt
        loader = DirectoryLoader(KNOWLEDGE_BASE_PATH, glob="**/*.txt")
        documents = loader.load()

        print(f"✅ {len(documents)} documentos cargados")

        # Mostrar información de los documentos
        for i, doc in enumerate(documents):
            filename = os.path.basename(doc.metadata['source'])
            content_preview = doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            print(f"📄 Documento {i+1}: {filename}")
            print(f"   Contenido: {content_preview}")
            print()

        return documents
    except Exception as e:
        print(f"❌ Error al cargar documentos: {e}")
        return []

def crear_vectorstore(documents):
    try:
        print("🔍 Creando embeddings y vectorstore...")

        # Paso 1: Dividir documentos en chunks
        text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        texts = text_splitter.split_documents(documents)
        print(f"📝 Documentos divididos en {len(texts)} chunks")

        # Paso 2: Crear embeddings
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'}
        )
        print("✅ Modelo de embeddings inicializado")

        # Paso 3: Crear vectorstore
        vectorstore = FAISS.from_documents(texts, embeddings)
        print("✅ Vectorstore FAISS creado")

        # Paso 4: Guardar índice en Google Drive
        os.makedirs(FAISS_INDEX_PATH, exist_ok=True)
        vectorstore.save_local(FAISS_INDEX_PATH)
        print(f"💾 Índice guardado en: {FAISS_INDEX_PATH}")

        return vectorstore, embeddings
    except Exception as e:
        print(f"❌ Error al crear vectorstore: {e}")
        return None, None

def consultar_saldo(cedula):
    try:
        # Cargar datos desde Google Drive
        ruta_saldos = os.path.join(KNOWLEDGE_BASE_PATH, "saldos.csv")
        df = pd.read_csv(ruta_saldos)

        # Normalizar formato de cédula
        if not cedula.startswith("V-") and not cedula.startswith("E-"):
            cedula_alt = f"V-{cedula}"
        else:
            cedula_alt = cedula.split("-")[1] if "-" in cedula else cedula

        # Buscar saldo
        resultado = df[df["ID_Cedula"] == cedula]
        print(f"Buscando cédula: {cedula}")
        print(f"Resultado inicial: {resultado}")

        # Intentar con formato alternativo
        if resultado.empty:
            resultado = df[df["ID_Cedula"] == cedula_alt]

        # Búsqueda por dígitos
        if resultado.empty:
            solo_digitos = re.sub(r"\\D", "", cedula)
            for idx, row in df.iterrows():
                if solo_digitos in re.sub(r"\\D", "", row["ID_Cedula"]):
                    resultado = df[df["ID_Cedula"] == row["ID_Cedula"]]
                    break

        if not resultado.empty:
            nombre = resultado["Nombre"].values[0]
            balance = resultado["Balance"].values[0]
            cedula_encontrada = resultado['ID_Cedula'].values[0]
            return f"El saldo de la cuenta de {nombre} (cédula {cedula_encontrada}) es: ${balance}"
        else:
            return f"No se encontró una cuenta asociada a la cédula {cedula}"

    except Exception as e:
        return f"Error al consultar saldo: {e}"

def procesar_solicitud(pregunta):
    try:
        # Cargar índice FAISS
        vectorstore_cargado = FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )

        # Detección de consulta de saldo
        pregunta_lower = pregunta.lower()

        # Palabras clave para saldo
        keywords_saldo = ["saldo", "balance", "dinero", "cuánto"]
        es_consulta_saldo = any(keyword in pregunta_lower for keyword in keywords_saldo)

        if es_consulta_saldo:
            # Buscar cédula con regex
            cedula_match = re.search(r"[V|E]-\\d+", pregunta)
            if cedula_match:
                cedula = cedula_match.group()
                return consultar_saldo(cedula)

            # Verificar si alguna cédula del CSV está en la pregunta
            ruta_saldos = os.path.join(KNOWLEDGE_BASE_PATH, "saldos.csv")
            df = pd.read_csv(ruta_saldos)
            for cedula in df["ID_Cedula"].values:
                if cedula in pregunta:
                    return consultar_saldo(cedula)

            # Búsqueda por números (posible cédula sin formato)
            numeros = re.findall(r"\\d+", pregunta)
            for numero in numeros:
                if len(numero) >= 6:  # Cédulas tienen mínimo 6 dígitos
                    posibles_cedulas = [f"V-{numero}", numero]
                    for posible_cedula in posibles_cedulas:
                        if posible_cedula in df["ID_Cedula"].values:
                            return consultar_saldo(posible_cedula)
                        elif f"V-{posible_cedula}" in df["ID_Cedula"].values:
                            return consultar_saldo(f"V-{posible_cedula}")

        # RAG: Búsqueda en knowledge base
        qa_chain = RetrievalQA.from_chain_type(
            llm,
            retriever=vectorstore_cargado.as_retriever()
        )

        respuesta_conocimiento = qa_chain.invoke(pregunta)

        # Verificar relevancia de la respuesta
        if (
            respuesta_conocimiento["result"]
            and len(respuesta_conocimiento["result"].strip()) > 20
        ):
            return respuesta_conocimiento["result"]

        # Fallback: Respuesta general con LLM
        prompt = f"""Eres un asistente bancario amable y profesional del BANCO HENRY.

        Si la pregunta es sobre saldo o balance de una cuenta, SIEMPRE consulta la base de datos de saldos.
        Las cédulas de nuestros clientes están en el formato V-XXXXXXXX.
        Los saldos de nuestros clientes están disponibles en nuestra base de datos.

        Responde a la siguiente pregunta del cliente: {pregunta}"""

        respuesta_general = llm.invoke(prompt)
        return respuesta_general.content

    except Exception as e:
        return f"Error al procesar la solicitud: {e}. Por favor, inténtelo de nuevo."

def setup_vectorstore():
    documents = cargar_documentos()
    if documents:
        return crear_vectorstore(documents)
    else:
        print("⚠️ No se pueden crear embeddings sin documentos")
        return None, None

def chatbot_interactivo():
    print("🏦 CHATBOT BANCO HENRY - Modo Interactivo")
    print("=" * 50)
    print("Ejemplos de consultas:")
    print("• ¿Cuál es el sentido de la vida?")
    print("• ¿Cómo abro una cuenta de ahorros en el banco Henry?")
    print("• ¿Cómo puedo obtener una tarjeta de crédito en el banco Henry?")
    print("• ¿Cuál es el saldo de la cuenta con cédula V-91827364?")
    print("• ¿Cuál es el saldo de la cuenta con cédula V-18273948?")
    print("• Información sobre transferencias")
    print("\\nEscribe 'salir' para terminar")
    print("-" * 50)

    contador = 1
    while True:
        try:
            pregunta = input(f"\\n[{contador}] Tu pregunta: ")

            if pregunta.lower() in ['salir', 'exit', 'quit']:
                print("¡Gracias por usar el chatbot del BANCO HENRY! 👋")
                break

            if not pregunta.strip():
                print("Por favor, escribe una pregunta válida.")
                continue

            print("🤖 Procesando...")
            respuesta = procesar_solicitud(pregunta)
            print(f"💬 Respuesta: {respuesta}")

            contador += 1

        except KeyboardInterrupt:
            print("\\n\\n¡Hasta luego! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {e}")
            print("Inténtalo de nuevo con otra pregunta.")

def main():
    # Inicialización opcional del índice
    global vectorstore, embeddings
    vectorstore, embeddings = setup_vectorstore()

    # Ejecutar interfaz interactiva
    chatbot_interactivo()

if __name__ == "__main__":
    main()