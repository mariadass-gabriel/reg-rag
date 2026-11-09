import numpy as np
import pytest

from regrag.retrieval.embedders import HashEmbedder
from regrag.retrieval.index import ChunkIndex
from regrag.retrieval.rerank import OverlapReranker
from regrag.retrieval.retriever import Retriever

TEXTS = [
    ("dora:art_19", "DORA art. 19", "Les entites financieres declarent les incidents majeurs "
     "lies aux TIC a l'autorite competente dans un delai fixe."),
    ("dora:art_28", "DORA art. 28", "Principes de gestion du risque lie aux prestataires tiers "
     "de services TIC et registre d'informations contractuelles."),
    ("nis2:art_21", "NIS2 art. 21", "Mesures de gestion des risques en matiere de cybersecurite "
     "pour les entites essentielles et importantes."),
    ("nis2:art_23", "NIS2 art. 23", "Obligations de notification des incidents importants au "
     "CSIRT avec alerte precoce sous vingt-quatre heures."),
    ("anssi:p_10", "ANSSI p. 10", "La commission d'homologation prepare la decision "
     "d'homologation de securite du systeme d'information.")]


@pytest.fixture()
def chunks() -> list[dict]:
    return [
        {"chunk_id": f"{uid}#0", "doc": uid.split(":")[0], "unit_id": uid, "ref": ref,
         "title": "", "section": "", "part": 0, "text": f"[{ref}] {text}"}
        for uid, ref, text in TEXTS]


@pytest.fixture()
def retriever(chunks) -> Retriever:
    embedder = HashEmbedder()
    vectors = embedder.encode_passages([c["text"] for c in chunks])
    return Retriever(ChunkIndex(chunks, np.asarray(vectors)), embedder, OverlapReranker())
