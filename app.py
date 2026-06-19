import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go

# configuration generale de la page
st.set_page_config(
    page_title="Segmentation Client RFM",
    layout="wide",
    initial_sidebar_state="expanded"
)

# palette de couleurs du design
# encre fond crème accent corail succes terracotta
COULEUR_ENCRE = "#1C2B39"
COULEUR_ENCRE_CLAIR = "#3A5066"
COULEUR_FOND = "#F7F6F3"
COULEUR_SURFACE = "#FFFFFF"
COULEUR_ACCENT = "#D9714B"
COULEUR_BORDURE = "#E6E3DC"
COULEUR_TEXTE_DOUX = "#6B7280"

# style personnalise moderne et professionnel
st.markdown(f"""
<style>
.stApp {{
    background-color: {COULEUR_FOND};
}}

h1, h2, h3 {{
    color: {COULEUR_ENCRE};
    font-weight: 700;
    letter-spacing: -0.3px;
}}

.entete-page {{
    background-color: {COULEUR_ENCRE};
    background-image: linear-gradient(135deg, {COULEUR_ENCRE} 0%, {COULEUR_ENCRE_CLAIR} 100%);
    padding: 36px 40px;
    border-radius: 14px;
    color: white;
    margin-bottom: 28px;
}}
.entete-page .eyebrow {{
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-size: 12px;
    color: {COULEUR_ACCENT};
    font-weight: 700;
    margin-bottom: 6px;
}}
.entete-page h1 {{
    color: white;
    margin: 0 0 8px 0;
    font-size: 32px;
}}
.entete-page p {{
    color: #C9D2D9;
    margin: 0;
    font-size: 15px;
}}

.carte-kpi {{
    background-color: {COULEUR_SURFACE};
    padding: 22px 20px;
    border-radius: 12px;
    border: 1px solid {COULEUR_BORDURE};
    border-top: 3px solid {COULEUR_ACCENT};
}}
.carte-kpi .valeur {{
    font-size: 28px;
    font-weight: 700;
    color: {COULEUR_ENCRE};
    line-height: 1.2;
}}
.carte-kpi .libelle {{
    font-size: 13px;
    color: {COULEUR_TEXTE_DOUX};
    margin-top: 4px;
}}

.carte-segment {{
    background-color: {COULEUR_SURFACE};
    padding: 20px 22px;
    border-radius: 12px;
    border: 1px solid {COULEUR_BORDURE};
    border-left: 4px solid {COULEUR_ENCRE};
    margin-bottom: 14px;
}}
.carte-segment h4 {{
    margin: 0 0 8px 0;
    font-size: 18px;
}}
.carte-segment p {{
    margin: 2px 0;
    color: {COULEUR_TEXTE_DOUX};
    font-size: 14px;
}}

section[data-testid="stSidebar"] {{
    background-color: {COULEUR_ENCRE};
}}
section[data-testid="stSidebar"] * {{
    color: #E8EBED !important;
}}
section[data-testid="stSidebar"] .stRadio label {{
    color: #E8EBED !important;
}}

div[data-testid="stMetric"] {{
    background-color: {COULEUR_SURFACE};
    border: 1px solid {COULEUR_BORDURE};
    border-top: 3px solid {COULEUR_ACCENT};
    border-radius: 12px;
    padding: 14px 16px;
}}

.stButton button {{
    background-color: {COULEUR_ACCENT};
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 10px 22px;
}}
.stButton button:hover {{
    background-color: #C25F3C;
    color: white;
}}
</style>
""", unsafe_allow_html=True)

# chargement des donnees et du modele en cache
@st.cache_data
def charger_donnees():
    rfm = pd.read_csv("rfm_clients.csv")
    return rfm

@st.cache_resource
def charger_modele():
    modele = joblib.load("modele_kmeans.pkl")
    scaler = joblib.load("scaler_rfm.pkl")
    with open("mapping_segment.json") as f:
        mapping = json.load(f)
    return modele, scaler, mapping

rfm = charger_donnees()
modele, scaler, mapping_segment = charger_modele()

# couleur fixe par segment pour garder la coherence visuelle partout
couleurs_segment = {
    "Client Premium": "#D9714B",
    "Client Fidele": "#3A5066",
    "Client a Risque": "#B6442F",
    "Nouveau Client": "#B8923E"
}

def couleur_de(segment):
    return couleurs_segment.get(segment, "#616161")

# menu de navigation dans la barre laterale
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio(
    "Choisir une page",
    ["Accueil", "Vue d ensemble", "Exploration des segments", "Prediction client", "Assistant", "A propos"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.caption("Projet Machine Learning")
st.sidebar.caption("Segmentation client par RFM et KMeans")

# PAGE ACCUEIL

if page == "Accueil":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Tableau de bord</div>
    <h1>Segmentation Client RFM</h1>
    <p>Comprendre le comportement d achat pour mieux cibler chaque client</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="carte-kpi">
        <div class="valeur">{rfm.shape[0]}</div>
        <div class="libelle">Clients analyses</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="carte-kpi">
        <div class="valeur">{rfm["Segment"].nunique()}</div>
        <div class="libelle">Segments identifies</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="carte-kpi">
        <div class="valeur">{rfm["Monetary"].sum():,.0f} EUR</div>
        <div class="libelle">Chiffre d affaires total</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="carte-kpi">
        <div class="valeur">{rfm["Monetary"].mean():,.0f} EUR</div>
        <div class="libelle">Depense moyenne client</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Repartition des clients par segment")

    repartition = rfm["Segment"].value_counts().reset_index()
    repartition.columns = ["Segment", "Nombre"]

    fig = px.pie(
        repartition,
        names="Segment",
        values="Nombre",
        color="Segment",
        color_discrete_map=couleurs_segment,
        hole=0.45
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Comment utiliser cette application")
    st.write("Aller dans la page Vue d ensemble pour voir les statistiques globales")
    st.write("Aller dans la page Exploration des segments pour comprendre chaque groupe de client")
    st.write("Aller dans la page Prediction client pour entrer les valeurs RFM d un client et voir son segment")
    st.write("Aller dans la page Assistant pour poser des questions sur les segments")

# PAGE VUE D ENSEMBLE

elif page == "Vue d ensemble":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Analyse</div>
    <h1>Vue d ensemble des donnees</h1>
    <p>Distribution des variables et relations entre clients</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribution des variables RFM")
        variable_choisie = st.selectbox("Choisir une variable", ["Recency", "Frequency", "Monetary"])
        fig = px.histogram(rfm, x=variable_choisie, nbins=30, color_discrete_sequence=["#2E4057"])
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Relation entre deux variables")
        axe_x = st.selectbox("Variable axe horizontal", ["Recency", "Frequency", "Monetary"], index=1)
        axe_y = st.selectbox("Variable axe vertical", ["Recency", "Frequency", "Monetary"], index=2)
        fig2 = px.scatter(
            rfm, x=axe_x, y=axe_y, color="Segment",
            color_discrete_map=couleurs_segment, opacity=0.75
        )
        fig2.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Tableau complet des clients")
    segments_filtre = st.multiselect(
        "Filtrer par segment",
        options=rfm["Segment"].unique().tolist(),
        default=rfm["Segment"].unique().tolist()
    )
    tableau_filtre = rfm[rfm["Segment"].isin(segments_filtre)]
    st.dataframe(tableau_filtre, use_container_width=True)

    st.download_button(
        "Telecharger ce tableau en CSV",
        data=tableau_filtre.to_csv(index=False).encode("utf-8"),
        file_name="clients_filtres.csv",
        mime="text/csv"
    )

# PAGE EXPLORATION DES SEGMENTS

elif page == "Exploration des segments":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Segments</div>
    <h1>Exploration des segments</h1>
    <p>Profil detaille de chaque groupe de clients</p>
    </div>
    """, unsafe_allow_html=True)

    profil = rfm.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().round(1).reset_index()
    taille = rfm["Segment"].value_counts().reset_index()
    taille.columns = ["Segment", "Nombre de clients"]
    profil = profil.merge(taille, on="Segment")

    for _, ligne in profil.iterrows():
        couleur = couleur_de(ligne["Segment"])
        st.markdown(f"""
        <div class="carte-segment" style="border-left-color:{couleur}">
        <h4 style="color:{couleur}">{ligne['Segment']}</h4>
        <p>Nombre de clients : {int(ligne['Nombre de clients'])}</p>
        <p>Recency moyenne : {ligne['Recency']} jours | Frequency moyenne : {ligne['Frequency']} achats | Monetary moyen : {ligne['Monetary']} EUR</p>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Comparaison visuelle des segments")

    onglet1, onglet2, onglet3 = st.tabs(["Graphique radar", "Graphique 3D", "Boites a moustaches"])

    with onglet1:
        categories = ["Recency", "Frequency", "Monetary"]
        profil_norm = profil.copy()
        for c in categories:
            profil_norm[c] = (profil_norm[c] - profil_norm[c].min()) / (profil_norm[c].max() - profil_norm[c].min() + 0.001)

        fig = go.Figure()
        for _, ligne in profil_norm.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=[ligne["Recency"], ligne["Frequency"], ligne["Monetary"]],
                theta=categories,
                fill="toself",
                name=ligne["Segment"],
                line_color=couleur_de(ligne["Segment"])
            ))
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

    with onglet2:
        fig3d = px.scatter_3d(
            rfm, x="Recency", y="Frequency", z="Monetary",
            color="Segment", color_discrete_map=couleurs_segment, opacity=0.7
        )
        fig3d.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig3d, use_container_width=True)

    with onglet3:
        variable_box = st.selectbox("Choisir une variable a comparer", ["Recency", "Frequency", "Monetary"], key="box")
        figbox = px.box(rfm, x="Segment", y=variable_box, color="Segment", color_discrete_map=couleurs_segment)
        figbox.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(figbox, use_container_width=True)

# PAGE PREDICTION CLIENT

elif page == "Prediction client":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Outil</div>
    <h1>Prediction du segment d un client</h1>
    <p>Entrer les valeurs RFM d un client pour decouvrir son segment</p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        recency_input = st.number_input("Recency en jours depuis le dernier achat", min_value=0, max_value=1000, value=30)

    with col2:
        frequency_input = st.number_input("Frequency nombre d achats", min_value=0, max_value=500, value=5)

    with col3:
        monetary_input = st.number_input("Monetary montant total depense en EUR", min_value=0.0, max_value=100000.0, value=300.0)

    bouton_predire = st.button("Predire le segment", type="primary")

    if bouton_predire:
        donnee_client = np.array([[recency_input, frequency_input, monetary_input]])
        donnee_scaled = scaler.transform(donnee_client)
        cluster_predit = modele.predict(donnee_scaled)[0]
        segment_predit = mapping_segment[str(cluster_predit)]
        couleur = couleur_de(segment_predit)

        st.markdown(f"""
        <div class="carte-segment" style="border-left-color:{couleur}">
        <h3 style="color:{couleur}">{segment_predit}</h3>
        <p>Ce client appartient au cluster numero {cluster_predit}</p>
        </div>
        """, unsafe_allow_html=True)

        st.subheader("Position du client par rapport aux autres")
        fig = px.scatter(
            rfm, x="Frequency", y="Monetary", color="Segment",
            color_discrete_map=couleurs_segment, opacity=0.5
        )
        fig.add_trace(go.Scatter(
            x=[frequency_input], y=[monetary_input],
            mode="markers", marker=dict(size=18, color="black", symbol="star"),
            name="Client saisi"
        ))
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Recommandation marketing")
        recommandations = {
            "Client Premium": "Offrir un programme de fidelite VIP et des avantages exclusifs pour le garder engage",
            "Client Fidele": "Proposer des offres personnalisees pour augmenter encore sa frequence d achat",
            "Client a Risque": "Envoyer une offre de relance ou une promotion ciblee pour le faire revenir",
            "Nouveau Client": "Accompagner avec un message de bienvenue et une offre de decouverte"
        }
        st.info(recommandations.get(segment_predit, "Analyser ce client plus en detail"))

# PAGE ASSISTANT type chatbot simple base sur des regles

elif page == "Assistant":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Assistant</div>
    <h1>Assistant Segmentation</h1>
    <p>Poser une question sur les segments clients ou sur le projet</p>
    </div>
    """, unsafe_allow_html=True)

    if "historique_chat" not in st.session_state:
        st.session_state.historique_chat = [
            {"role": "assistant", "contenu": "Bonjour, je peux repondre a vos questions sur les segments clients, le RFM ou les statistiques du dataset. Que voulez vous savoir"}
        ]

    def repondre(question):
        q = question.lower()

        if "premium" in q:
            sous = rfm[rfm["Segment"] == "Client Premium"]
            return f"Le segment Client Premium contient {sous.shape[0]} clients avec une depense moyenne de {sous['Monetary'].mean():.0f} EUR"

        if "risque" in q:
            sous = rfm[rfm["Segment"] == "Client a Risque"]
            return f"Le segment Client a Risque contient {sous.shape[0]} clients qui n ont pas achete depuis {sous['Recency'].mean():.0f} jours en moyenne"

        if "fidele" in q:
            sous = rfm[rfm["Segment"] == "Client Fidele"]
            return f"Le segment Client Fidele contient {sous.shape[0]} clients avec en moyenne {sous['Frequency'].mean():.0f} achats"

        if "nouveau" in q:
            sous = rfm[rfm["Segment"] == "Nouveau Client"]
            return f"Le segment Nouveau Client contient {sous.shape[0]} clients avec un historique encore limite"

        if "rfm" in q or "recency" in q or "frequency" in q or "monetary" in q:
            return "RFM veut dire Recency Frequency Monetary. Recency est le temps depuis le dernier achat, Frequency est le nombre d achats et Monetary est le montant total depense"

        if "combien" in q and "client" in q:
            return f"Le dataset contient {rfm.shape[0]} clients au total repartis en {rfm['Segment'].nunique()} segments"

        if "meilleur" in q or "top" in q:
            top_client = rfm.sort_values("Monetary", ascending=False).iloc[0]
            return f"Le client le plus depensier est le client numero {int(top_client['CustomerID'])} avec {top_client['Monetary']:.0f} EUR depenses"

        if "cluster" in q:
            return "Le clustering utilise l algorithme KMeans applique sur les variables RFM normalisees pour regrouper les clients qui se comportent de facon similaire"

        if "bonjour" in q or "salut" in q:
            return "Bonjour, comment puis je vous aider sur l analyse des segments clients"

        return "Je n ai pas bien compris la question. Vous pouvez demander des informations sur un segment precis, sur le RFM, ou sur les meilleurs clients"

    for message in st.session_state.historique_chat:
        with st.chat_message(message["role"]):
            st.write(message["contenu"])

    question_utilisateur = st.chat_input("Ecrire votre question ici")

    if question_utilisateur:
        st.session_state.historique_chat.append({"role": "user", "contenu": question_utilisateur})
        with st.chat_message("user"):
            st.write(question_utilisateur)

        reponse = repondre(question_utilisateur)
        st.session_state.historique_chat.append({"role": "assistant", "contenu": reponse})
        with st.chat_message("assistant"):
            st.write(reponse)

    st.markdown("---")
    st.caption("Exemples de questions a essayer")
    st.caption("Combien de clients premium  Qui est le meilleur client  Que veut dire RFM")

# PAGE A PROPOS

elif page == "A propos":
    st.markdown("""
    <div class="entete-page">
    <div class="eyebrow">Information</div>
    <h1>A propos de ce projet</h1>
    <p>Contexte methode et technologies utilisees</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("Ce projet a ete realise dans le cadre du cours Framework Machine Learning Apprentissage non supervise")

    st.subheader("Objectif du projet")
    st.write("Analyser le comportement d achat des clients d une entreprise de vente en ligne et les regrouper en segments grace a la methode RFM et a l algorithme KMeans")

    st.subheader("Etapes realisees")
    st.write("Nettoyage des donnees suppression des valeurs nulles et des doublons")
    st.write("Construction des variables Recency Frequency et Monetary")
    st.write("Normalisation des donnees avec StandardScaler")
    st.write("Clustering avec l algorithme KMeans")
    st.write("Interpretation metier des segments obtenus")
    st.write("Deploiement dans une application Streamlit interactive")

    st.subheader("Technologies utilisees")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("Python")
        st.write("Pandas et Numpy")
    with col2:
        st.write("Scikit Learn")
        st.write("Matplotlib et Seaborn")
    with col3:
        st.write("Streamlit")
        st.write("Plotly")
