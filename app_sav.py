import asyncio
import json
import os
from datetime import date
from typing import Literal, TypedDict

import streamlit as st
from pydantic import BaseModel
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph


# Configuration de la page Streamlit
st.set_page_config(
    page_title="Agent SAV Multimodal — PX-200",
    page_icon="🖨️",
    layout="wide",
)


# Un seul modèle local sert à classifier et à faire répondre les agents.
@st.cache_resource
def charger_modele():
    return ChatOllama(
        model="qwen2.5:7b",
        base_url="http://localhost:11434",
        temperature=0,
    )


modele_sav = charger_modele()


class ClassementSAV(BaseModel):
    # Le type littéral garantit qu'une demande n'obtient qu'une catégorie.
    categorie: Literal["documentation", "garantie"]


class EtatSAV(TypedDict, total=False):
    demande: str
    image_ref: str
    numero_serie: str
    categorie: Literal["documentation", "garantie"]
    agent_selectionne: Literal["agent_depanneur", "agent_garantie"]
    outil_utilise: str
    reponse_finale: str


classificateur_sav = modele_sav.with_structured_output(ClassementSAV)


# Fixture fictive pour la démo; le tool ne fait que lire ce registre.
REGISTRE_GARANTIE_DEMO = {
    "PX200-0042": {
        "modele": "PX-200",
        "fin_garantie": "2027-12-31",
    }
}


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Consulte en lecture seule le statut de garantie d'un numéro de série."""
    numero = numero_serie.strip().upper()
    fiche = REGISTRE_GARANTIE_DEMO.get(numero)
    if fiche is None:
        return json.dumps(
            {
                "trouve": False,
                "numero_serie": numero,
                "message": "Numéro absent du registre de démonstration.",
            },
            ensure_ascii=False,
        )

    date_fin = date.fromisoformat(fiche["fin_garantie"])
    return json.dumps(
        {
            "trouve": True,
            "numero_serie": numero,
            "modele": fiche["modele"],
            "fin_garantie": fiche["fin_garantie"],
            "statut": "active" if date_fin >= date.today() else "expiree",
            "source": "registre de démonstration",
        },
        ensure_ascii=False,
    )


# L'agent garantie doit consulter le registre avant d'annoncer un statut.
agent_garantie_llm = create_agent(
    model=modele_sav,
    tools=[consulter_garantie],
    system_prompt=(
        "Tu es l'agent de garantie du service après-vente. "
        "Appelle toujours consulter_garantie avec le numéro de série fourni. "
        "Base ta réponse uniquement sur le résultat du registre; ne devine jamais. "
        "Si le numéro manque ou est inconnu, demande-le ou explique que le registre ne le connaît pas."
    ),
)


def orchestrateur(etat: EtatSAV) -> dict:
    # Au retour d'un agent, une réponse finale signifie que le graphe peut s'arrêter.
    if etat.get("reponse_finale"):
        return {}

    demande_a_classer = (
        f"Demande : {etat.get('demande', '')}\n"
        f"Référence image éventuelle : {etat.get('image_ref', 'aucune')}\n"
        f"Numéro de série éventuel : {etat.get('numero_serie', 'aucun')}\n"
        "Choisis documentation pour un dépannage, un voyant ou une question sur le manuel. "
        "Choisis garantie seulement si la demande porte sur l'éligibilité ou le statut de garantie."
    )
    classement = classificateur_sav.invoke(demande_a_classer)
    agent = (
        "agent_depanneur"
        if classement.categorie == "documentation"
        else "agent_garantie"
    )
    return {"categorie": classement.categorie, "agent_selectionne": agent}


async def agent_depanneur(etat: EtatSAV) -> dict:
    # L'import est différé pour que l'agent garantie reste utilisable sans le paquet MCP.
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ModuleNotFoundError as erreur:
        raise ModuleNotFoundError(
            "La branche dépannage/documentation nécessite le paquet langchain-mcp-adapters."
        ) from erreur

    mcp_url = os.environ.get("RAG_MCP_URL", "http://127.0.0.1:8000/mcp")
    if not mcp_url:
        raise ValueError("Configurez RAG_MCP_URL avec l'URL du serveur MCP des manuels.")

    client_mcp = MultiServerMCPClient(
        {"manuels": {"transport": "http", "url": mcp_url}}
    )
    outils_mcp = await client_mcp.get_tools()
    outil_rag = next(
        (outil for outil in outils_mcp if outil.name == "rag_multimodal"), None
    )
    if outil_rag is None:
        outils_disponibles = [outil.name for outil in outils_mcp]
        raise LookupError(
            f"Le serveur MCP n'expose pas rag_multimodal; outils trouvés : {outils_disponibles}"
        )

    # Le serveur MCP effectue la recherche multimodale et fournit les passages/figures sources.
    agent_docs = create_agent(
        model=modele_sav,
        tools=[outil_rag],
        system_prompt=(
            "Tu es l'agent dépanneur. Appelle rag_multimodal pour chaque dépannage. "
            "Transmets la question et la référence d'image fournie. "
            "Réponds uniquement à partir des passages et figures retournés et cite leurs sources. "
            "Si les sources ne suffisent pas, dis-le clairement."
        ),
    )
    message = (
        f"Question du client : {etat.get('demande', '')}\n"
        f"Référence de la photo jointe : {etat.get('image_ref', 'aucune')}"
    )
    resultat = await agent_docs.ainvoke({"messages": [HumanMessage(content=message)]})
    reponse = resultat["messages"][-1].content
    if not reponse:
        raise RuntimeError("L'agent dépanneur a retourné une réponse vide.")
    return {
        "reponse_finale": reponse,
        "outil_utilise": "rag_multimodal (Serveur MCP)",
    }


def agent_garantie(etat: EtatSAV) -> dict:
    # L'agent spécialisé consulte le tool local; il ne modifie jamais le registre.
    message = (
        f"Demande du client : {etat.get('demande', '')}\n"
        f"Numéro de série fourni : {etat.get('numero_serie', 'non fourni')}"
    )
    resultat = agent_garantie_llm.invoke({"messages": [HumanMessage(content=message)]})
    reponse = resultat["messages"][-1].content
    if not reponse:
        raise RuntimeError("L'agent garantie a retourné une réponse vide.")
    return {
        "reponse_finale": reponse,
        "outil_utilise": "consulter_garantie (Outil local)",
    }


def aiguiller_sav(etat: EtatSAV) -> str:
    # Les agents reviennent ici; on termine dès qu'une réponse est disponible.
    if etat.get("reponse_finale"):
        return END
    if etat.get("categorie") == "documentation":
        return "agent_depanneur"
    if etat.get("categorie") == "garantie":
        return "agent_garantie"
    raise ValueError("L'orchestrateur n'a pas défini de catégorie valide.")


# Compilation du graphe LangGraph
@st.cache_resource
def construire_graphe():
    graphe_sav_builder = StateGraph(EtatSAV)
    graphe_sav_builder.add_node("orchestrateur", orchestrateur)
    graphe_sav_builder.add_node("agent_depanneur", agent_depanneur)
    graphe_sav_builder.add_node("agent_garantie", agent_garantie)
    graphe_sav_builder.add_edge(START, "orchestrateur")
    graphe_sav_builder.add_conditional_edges(
        "orchestrateur",
        aiguiller_sav,
        {
            "agent_depanneur": "agent_depanneur",
            "agent_garantie": "agent_garantie",
            END: END,
        },
    )
    graphe_sav_builder.add_edge("agent_depanneur", "orchestrateur")
    graphe_sav_builder.add_edge("agent_garantie", "orchestrateur")
    return graphe_sav_builder.compile()


graphe_sav = construire_graphe()


async def traiter_demande_sav(
    demande: str,
    image_ref: str | None = None,
    numero_serie: str | None = None,
) -> EtatSAV:
    """Lance le graphe et retourne le résultat final avec catégorie et agent sélectionné."""
    entree: EtatSAV = {"demande": demande}
    if image_ref and image_ref.strip():
        entree["image_ref"] = image_ref.strip()
    if numero_serie and numero_serie.strip():
        entree["numero_serie"] = numero_serie.strip()
    return await graphe_sav.ainvoke(entree)


# =====================================================================
# INTERFACE UTILISATEUR STREAMLIT
# =====================================================================

st.title("🖨️ Assistant Service Après-Vente (LangGraph + MCP)")
st.markdown(
    "Posez une question sur le dépannage de votre imprimante ou vérifiez sa garantie. "
    "L'orchestrateur classifie la demande et sélectionne automatiquement l'agent et l'outil adaptés."
)

# Barre latérale avec des exemples rapides à tester
with st.sidebar:
    st.header("💡 Exemples rapides")
    st.caption("Cliquez pour pré-remplir le formulaire :")
    if st.button("💧 Voyant goutte clignotante (Dépannage + Image)", use_container_width=True):
        st.session_state["input_demande"] = (
            "Mon imprimante PX-200 affiche un voyant clignotant. Que signifie le pictogramme ?"
        )
        st.session_state["input_image"] = "img_px200_01"
        st.session_state["input_serie"] = ""

    if st.button("🛡️ Vérifier garantie PX200-0042", use_container_width=True):
        st.session_state["input_demande"] = (
            "Est-ce que mon imprimante est encore sous garantie ?"
        )
        st.session_state["input_image"] = ""
        st.session_state["input_serie"] = "PX200-0042"

    st.divider()
    st.subheader("⚙️ État de l'architecture")
    st.markdown(
        "- **Modèle LLM :** `qwen2.5:7b` (Ollama)\n"
        "- **Serveur MCP :** `http://127.0.0.1:8000/mcp`\n"
        "- **Registre garantie :** `PX200-0042`"
    )

# Formulaire de saisie
with st.form("formulaire_sav"):
    demande_utilisateur = st.text_area(
        "Votre question au SAV :",
        key="input_demande",
        placeholder="Ex : Mon imprimante PX-200 affiche un voyant clignotant...",
        height=100,
    )

    col1, col2 = st.columns(2)
    with col1:
        image_ref_input = st.text_input(
            "Référence image (optionnel) :",
            key="input_image",
            placeholder="Ex : img_px200_01",
        )
    with col2:
        numero_serie_input = st.text_input(
            "Numéro de série (optionnel) :",
            key="input_serie",
            placeholder="Ex : PX200-0042",
        )

    bouton_envoyer = st.form_submit_button("Envoyer la demande", type="primary")

# Traitement et affichage des résultats
if bouton_envoyer:
    if not demande_utilisateur.strip():
        st.warning("⚠️ Veuillez saisir une question avant d'envoyer.")
    else:
        with st.spinner("Analyse par l'orchestrateur et exécution de l'agent..."):
            try:
                resultat = asyncio.run(
                    traiter_demande_sav(
                        demande=demande_utilisateur,
                        image_ref=image_ref_input,
                        numero_serie=numero_serie_input,
                    )
                )

                st.divider()
                st.subheader("🧭 Décision de l'orchestrateur")

                # Affichage des métriques de routage
                m1, m2, m3 = st.columns(3)
                m1.metric(
                    label="Catégorie détectée",
                    value=resultat.get("categorie", "N/A").upper(),
                )
                m2.metric(
                    label="Agent sélectionné",
                    value=resultat.get("agent_selectionne", "N/A"),
                )
                m3.metric(
                    label="Outil exécuté",
                    value=resultat.get("outil_utilise", "N/A"),
                )

                st.subheader("💬 Réponse de l'agent")
                st.success(resultat.get("reponse_finale", "Aucune réponse générée."))

                with st.expander("🔍 Inspecter l'état brut retourné par LangGraph"):
                    st.json(resultat)

            except Exception as e:
                st.error(f"❌ Une erreur s'est produite lors de l'exécution : {e}")
                st.info(
                    "Vérifiez que **Ollama** tourne bien (`qwen2.5:7b`) et que votre serveur MCP "
                    "(`python rag_multimodal_mcp_server.py`) est actif dans un terminal."
                )