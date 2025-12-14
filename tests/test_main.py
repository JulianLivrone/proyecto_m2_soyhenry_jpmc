import os
import csv
import importlib
import types
import pytest


@pytest.fixture(autouse=True)
def reset_env(monkeypatch, tmp_path):
    # Set KNOWLEDGE_BASE_PATH to a temporary path for each test
    monkeypatch.setenv("KNOWLEDGE_BASE_PATH", str(tmp_path))
    # Ensure FAISS_INDEX_PATH exists
    index_dir = tmp_path / "index"
    index_dir.mkdir()
    monkeypatch.setenv("FAISS_INDEX_PATH", str(index_dir))
    # Reload the module to pick up env changes
    import my_solution.main as main
    importlib.reload(main)
    return main


def write_saldos_csv(path, rows):
    csv_path = path / "saldos.csv"
    with open(csv_path, "w", newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["ID_Cedula", "Nombre", "Balance"])
        for r in rows:
            writer.writerow(r)
    return csv_path


def test_consultar_saldo_found(reset_env, tmp_path):
    main = reset_env
    write_saldos_csv(tmp_path, [["V-12345678", "Alice", "1000"], ["V-87654321", "Bob", "250"]])

    result = main.consultar_saldo("V-12345678")
    assert "Alice" in result
    assert "1000" in result


def test_consultar_saldo_not_found(reset_env, tmp_path):
    main = reset_env
    write_saldos_csv(tmp_path, [["V-12345678", "Alice", "1000"]])

    result = main.consultar_saldo("V-99999999")
    assert "No se encontró" in result


def test_procesar_solicitud_routes_to_consultar_saldo(reset_env, tmp_path, monkeypatch):
    main = reset_env
    write_saldos_csv(tmp_path, [["V-12345678", "Alice", "1000"]])

    # Patch FAISS.load_local so that it doesn't error on load
    class DummyFAISS:
        @staticmethod
        def load_local(*args, **kwargs):
            return None

    monkeypatch.setattr(main, "FAISS", DummyFAISS)

    result = main.procesar_solicitud("¿Cuál es el saldo de la cuenta V-12345678?")
    assert "Alice" in result
    assert "1000" in result


def test_procesar_solicitud_rag_response(reset_env, tmp_path, monkeypatch):
    main = reset_env

    # Patch FAISS.load_local to return dummy with as_retriever
    class DummyVS:
        def as_retriever(self):
            return "retriever"

    class DummyFAISS:
        @staticmethod
        def load_local(*args, **kwargs):
            return DummyVS()

    monkeypatch.setattr(main, "FAISS", DummyFAISS)

    # Patch RetrievalQA.from_chain_type to return a dummy chain with invoke
    class DummyChain:
        def invoke(self, pregunta):
            return {"result": "Respuesta desde KB que es suficientemente larga para pasar la verificación."}

    monkeypatch.setattr(main.RetrievalQA, "from_chain_type", staticmethod(lambda *args, **kwargs: DummyChain()))

    result = main.procesar_solicitud("¿Cómo abro una cuenta de ahorros?")
    assert "Respuesta desde KB" in result
