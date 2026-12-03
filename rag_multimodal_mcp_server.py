"""Local demo MCP server exposing a multimodal RAG tool for printer manuals."""

from langchain_community.retrievers import BM25Retriever
from langchain_ollama import ChatOllama
from mcp.server.fastmcp import FastMCP


server = FastMCP("rag-multimodal-local", host="127.0.0.1", port=8000)

# Fictional sample passages and figure metadata; replace them with real manuals.
manual_pages = [
    (
        "Manuel PX-200 (exemple fictif), section 4.2, p. 31, figure 4-3: "
        "Le pictogramme d'une goutte clignotante signale un niveau d'encre faible. "
        "Vérifier la cartouche indiquée par l'écran avant de la remplacer."
    ),
    (
        "Manuel PX-200 (exemple fictif), section 6.1, p. 52: "
        "Si le voyant continue de clignoter après vérification de la cartouche, "
        "consulter le tableau des voyants ou contacter le service après-vente."
    ),
]
manual_retriever = BM25Retriever.from_texts(manual_pages, k=3)

manual_figures = {
    "img_px200_01": (
        "Description fictive de la figure 4-3 du manuel PX-200: "
        "pictogramme de goutte d'encre clignotante. "
        "Source: Manuel PX-200 (exemple fictif), p. 31, figure 4-3."
    )
}

rag_model = ChatOllama(
    model="qwen2.5:7b",
    base_url="http://localhost:11434",
    temperature=0,
)


@server.tool()
def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Search manual passages and figure descriptions, then answer with citations."""
    if not question.strip():
        raise ValueError("La question ne peut pas être vide.")

    # BM25 finds relevant manual passages; an image reference adds indexed figure context.
    passages = manual_retriever.invoke(question)
    evidence = [passage.page_content for passage in passages]
    if image_ref:
        figure = manual_figures.get(image_ref)
        if figure:
            evidence.append(figure)
        else:
            evidence.append(f"Aucune figure indexée sous la référence {image_ref}.")

    context = "\n\n".join(evidence)
    prompt = f"""Tu es un agent RAG pour le service après-vente.
Réponds en français, uniquement à partir des extraits ci-dessous.
N'invente ni diagnostic ni source. Cite le manuel, la page et la figure
quand ces références sont présentes. Si les éléments sont insuffisants,
indique-le et demande une précision.

Question: {question}
Référence image: {image_ref or "aucune"}

Extraits et informations de figure:
{context}
"""
    response = rag_model.invoke(prompt)
    if not isinstance(response.content, str) or not response.content.strip():
        raise RuntimeError("Le modèle RAG n'a retourné aucune réponse textuelle.")
    return response.content


if __name__ == "__main__":
    server.run(transport="streamable-http")