import asyncio
import edge_tts
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import OllamaLLM
from langchain.chains.summarize import load_summarize_chain

# --- Configuración ---
PDF_PATH = ""
OUTPUT_AUDIO = ""
VOZ = ""  

def extraer_y_resumir(pdf_path: str) -> str:
    print("📄 Cargando PDF...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    print("🤖 Resumiendo con Llama3...")
    llm = OllamaLLM(model="llama3")
    chain = load_summarize_chain(llm, chain_type="map_reduce")
    resumen = chain.invoke(docs)
    return resumen["output_text"]

async def texto_a_audio(texto: str, output: str, voz: str):
    print("🔊 Generando audio con edge-tts...")
    comunicar = edge_tts.Communicate(texto, voz)
    await comunicar.save(output)
    print(f"✅ Audio guardado en: {output}")

async def main():
    resumen = extraer_y_resumir(PDF_PATH)
    print(f"\n📝 Resumen generado:\n{resumen}\n")
    await texto_a_audio(resumen, OUTPUT_AUDIO, VOZ)

if __name__ == "__main__":
    asyncio.run(main())