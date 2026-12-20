"""Contrat JSON d'échange CoachAI (étape 1.8) — modèles pydantic v2.

Ce module fige le format entre le calcul (indicateurs, modèles), l'agent explicatif (P6)
et l'application Streamlit (P7). Les règles d'arrondi et de validation sont détaillées
dans `docs/contrat_json.md`.

Principes :
- les valeurs sont stockées en pleine précision (aucun arrondi dans le JSON) ;
- l'arrondi d'affichage est porté par ``decimales_affichage`` de chaque élément ;
- ``None`` (JSON ``null``) représente une valeur non calculable (ex. 0 tir hors penalty) ;
  NaN et l'infini sont interdits car ils ne sont pas du JSON valide.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CONTRAT_VERSION = "1.0"
ENTRAINEMENT_JUSQUA = date(2016, 3, 7)  # coupure anti-fuite (fin J28 Liga), cf. DECISIONS.md

Reel = Annotated[float, Field(allow_inf_nan=False)]

# --------------------------------------------------------------------------------------
# Indicateurs : identifiants, blocs, arrondis d'affichage
# --------------------------------------------------------------------------------------

BLOCS = ("pressing", "territoire", "construction", "zones", "finition", "transition")

# Nombre de décimales d'affichage imposé par indicateur :
# 2 pour TOUS les xG, 1 pour les ratios et hauteurs, 0 pour les pourcentages.
DECIMALES_PAR_INDICATEUR: dict[str, int] = {
    "ppda": 1,
    "counterpress_pct": 0,
    "pressures_per_min": 1,
    "recovery_height": 1,
    "field_tilt_pct": 0,
    "loss_height": 1,
    "long_passes_pct": 0,
    "short_gk_passes_pct": 0,
    "vertical_speed": 1,
    "half_space_receptions_pct": 0,
    "half_space_progression_pct": 0,
    "xg_sb_generated": 2,
    "xg_sb_per_shot": 2,
    "xg_sb_conceded": 2,
    "counter_attack_shots_pct": 0,
}

BLOC_PAR_INDICATEUR: dict[str, str] = {
    "ppda": "pressing",
    "counterpress_pct": "pressing",
    "pressures_per_min": "pressing",
    "recovery_height": "territoire",
    "field_tilt_pct": "territoire",
    "loss_height": "territoire",
    "long_passes_pct": "construction",
    "short_gk_passes_pct": "construction",
    "vertical_speed": "construction",
    "half_space_receptions_pct": "zones",
    "half_space_progression_pct": "zones",
    "xg_sb_generated": "finition",
    "xg_sb_per_shot": "finition",
    "xg_sb_conceded": "transition",
    "counter_attack_shots_pct": "transition",
}

# Les trois indicateurs xG existent sous deux noms selon la source du xG :
# `xg_sb_*` (StatsBomb, provisoire) et `xg_*` (modèle maison, Partie 2).
_XG_MAISON_VERS_SB = {
    "xg_generated": "xg_sb_generated",
    "xg_per_shot": "xg_sb_per_shot",
    "xg_conceded": "xg_sb_conceded",
}
XG_SB_IDS = frozenset(_XG_MAISON_VERS_SB.values())
XG_MAISON_IDS = frozenset(_XG_MAISON_VERS_SB)


def indicateur_canonique(identifiant: str) -> str | None:
    """Retourne l'identifiant `xg_sb_*`/standard d'un indicateur, ou None s'il est inconnu."""
    if identifiant in DECIMALES_PAR_INDICATEUR:
        return identifiant
    return _XG_MAISON_VERS_SB.get(identifiant)


INDICATEURS_IDS = frozenset(DECIMALES_PAR_INDICATEUR) | XG_MAISON_IDS


def _verifier_indicateur(identifiant: str, decimales: int, contexte: str) -> str:
    canon = indicateur_canonique(identifiant)
    if canon is None:
        raise ValueError(f"{contexte} : indicateur inconnu « {identifiant} ».")
    attendu = DECIMALES_PAR_INDICATEUR[canon]
    if decimales != attendu:
        raise ValueError(
            f"{contexte} : « {identifiant} » doit s'afficher avec {attendu} décimale(s), "
            f"pas {decimales}."
        )
    return canon


# --------------------------------------------------------------------------------------
# Affichage et motifs de nombres autorisés (contrôle futur de l'agent)
# --------------------------------------------------------------------------------------

def formater_nombre(valeur: float | None, decimales: int) -> str:
    """Affiche `valeur` en virgule décimale française avec `decimales` décimales.

    Arrondi « moitié vers le haut » appliqué sur la représentation décimale la plus courte
    du flottant (2,5 -> 3 ; 0,125 -> 0,13). `None` donne « n.d. ».
    """
    if valeur is None:
        return "n.d."
    if decimales < 0:
        raise ValueError("decimales doit être >= 0.")
    quantum = Decimal(1).scaleb(-decimales)
    arrondi = Decimal(repr(float(valeur))).quantize(quantum, rounding=ROUND_HALF_UP)
    if arrondi == 0:  # évite « -0,0 »
        arrondi = abs(arrondi)
    return f"{arrondi:f}".replace(".", ",")


_MOIS = (
    "janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    "septembre|octobre|novembre|décembre|decembre"
)

# Nombres acceptés « par motif » dans un texte rédigé par l'agent, sans figurer dans le JSON.
MOTIFS_NOMBRES_AUTORISES: dict[str, str] = {
    "date_iso": r"\b\d{4}-\d{2}-\d{2}\b",
    "date_francaise": rf"\b\d{{1,2}}(?:er)?\s+(?:{_MOIS})\s+\d{{4}}\b",
    "saison_ou_annee": r"\b(?:19|20)\d{2}(?:\s*/\s*(?:\d{2}|\d{4}))?\b",
    "journee": r"\bJ\s?\+?\s?\d{1,2}\b",
    "mi_temps": r"\b(?:1re|1ère|1ere|2e|2de|2ème|2eme|première|premiere|seconde|deuxième|deuxieme)"
    r"\s+mi-temps\b",
}

_MOTIFS_COMPILES = {nom: re.compile(motif, re.IGNORECASE) for nom, motif in MOTIFS_NOMBRES_AUTORISES.items()}


def retirer_nombres_par_motif(texte: str) -> str:
    """Remplace par des espaces les segments dont les nombres sont autorisés par motif.

    Le contrôle de l'agent applique ensuite l'extraction des nombres restants et les compare
    au JSON (valeurs formatées) et à `nombres_non_statistiques_autorises`.
    """
    resultat = texte
    for motif in _MOTIFS_COMPILES.values():
        resultat = motif.sub(" ", resultat)
    return resultat


# --------------------------------------------------------------------------------------
# Modèles
# --------------------------------------------------------------------------------------

class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Meta(_Base):
    est_fixture: bool
    match_id: int
    date_match: date
    entrainement_jusqua: date = ENTRAINEMENT_JUSQUA
    donnees_utilisees_jusqua: date
    equipe_utilisatrice: str = Field(min_length=1)
    adversaire: str = Field(min_length=1)
    competition: str = Field(min_length=1)
    saison: str = Field(pattern=r"^\d{4}/\d{4}$")
    nb_matchs_historique: int = Field(ge=0)
    source_xg: Literal["statsbomb_ref", "modele_maison"]

    @model_validator(mode="after")
    def _anti_fuite(self) -> "Meta":
        if self.donnees_utilisees_jusqua >= self.date_match:
            raise ValueError(
                "donnees_utilisees_jusqua doit être strictement antérieure à date_match (anti-fuite)."
            )
        if self.equipe_utilisatrice == self.adversaire:
            raise ValueError("equipe_utilisatrice et adversaire doivent être différentes.")
        return self


class ProfilIndicateur(_Base):
    id: str
    bloc: Literal["pressing", "territoire", "construction", "zones", "finition", "transition"]
    libelle: str = Field(min_length=1)
    valeur: Reel | None
    unite: str = Field(min_length=1)
    decimales_affichage: int = Field(ge=0, le=4)
    sens_de_lecture: str = Field(min_length=1)
    moyenne_ligue: Reel
    ecart_type_ligue: Reel = Field(ge=0)
    rang_ligue: int | None = Field(ge=1)
    valeur_equipe_utilisatrice: Reel | None

    @model_validator(mode="after")
    def _coherence(self) -> "ProfilIndicateur":
        canon = _verifier_indicateur(self.id, self.decimales_affichage, "profil")
        if BLOC_PAR_INDICATEUR[canon] != self.bloc:
            raise ValueError(
                f"profil : « {self.id} » appartient au bloc « {BLOC_PAR_INDICATEUR[canon]} », "
                f"pas « {self.bloc} »."
            )
        if self.valeur is None and self.rang_ligue is not None:
            raise ValueError(f"profil : « {self.id} » sans valeur ne peut pas avoir de rang.")
        return self


class FamilleStyle(_Base):
    id: int
    nom: str = Field(min_length=1)
    distance: Reel = Field(ge=0)


class Prevision(_Base):
    cible: str
    valeur_attendue: Reel
    intervalle_bas: Reel
    intervalle_haut: Reel
    niveau: float = Field(gt=0, lt=1)
    reference_saison: Reel
    methode: str = Field(min_length=1)
    decimales_affichage: int = Field(ge=0, le=4)

    @model_validator(mode="after")
    def _coherence(self) -> "Prevision":
        _verifier_indicateur(self.cible, self.decimales_affichage, "prevision")
        if not self.intervalle_bas <= self.valeur_attendue <= self.intervalle_haut:
            raise ValueError(
                f"prevision : « {self.cible} » doit vérifier intervalle_bas <= valeur_attendue "
                "<= intervalle_haut."
            )
        return self


class ChangementIndicateur(_Base):
    id: str
    z: Reel
    fenetre_matchs: int = Field(ge=1)

    @model_validator(mode="after")
    def _id_connu(self) -> "ChangementIndicateur":
        if indicateur_canonique(self.id) is None:
            raise ValueError(f"changement_de_style : indicateur inconnu « {self.id} ».")
        return self


class ChangementDeStyle(_Base):
    alerte: bool
    seuil: Reel = Field(gt=0)
    indicateurs: list[ChangementIndicateur]


class Dependance(_Base):
    joueur: str = Field(min_length=1)
    part_progression: Reel = Field(ge=0, le=100)  # en %, comme les autres pourcentages
    cas: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    ecart: Reel  # écart en écarts-types (z) sous la condition


class Rapport(_Base):
    version: str = Field(pattern=r"^\d+\.\d+$")
    meta: Meta
    profil: list[ProfilIndicateur] = Field(min_length=1)
    famille_style: FamilleStyle
    prevision: list[Prevision]
    changement_de_style: ChangementDeStyle
    dependances: list[Dependance]
    limites: list[str] = Field(min_length=1)
    nombres_non_statistiques_autorises: list[str]

    @model_validator(mode="after")
    def _coherence_globale(self) -> "Rapport":
        ids_profil = [p.id for p in self.profil]
        if len(set(ids_profil)) != len(ids_profil):
            raise ValueError("profil : identifiants d'indicateurs en double.")
        cibles = [p.cible for p in self.prevision]
        if len(set(cibles)) != len(cibles):
            raise ValueError("prevision : cibles en double.")

        # Cohérence nom de l'indicateur xG <-> source déclarée dans meta.
        utilises = set(ids_profil) | set(cibles) | {c.id for c in self.changement_de_style.indicateurs}
        if self.meta.source_xg == "statsbomb_ref" and utilises & XG_MAISON_IDS:
            raise ValueError(
                "source_xg = « statsbomb_ref » : utiliser les identifiants xg_sb_*, pas xg_*."
            )
        if self.meta.source_xg == "modele_maison" and utilises & XG_SB_IDS:
            raise ValueError(
                "source_xg = « modele_maison » : utiliser les identifiants xg_*, pas xg_sb_*."
            )
        return self


def nombres_dynamiques_autorises(rapport: Rapport) -> set[str]:
    """Nombres du rapport lui-même acceptés dans un texte (comptes et seuils décrits).

    Retourne leur écriture française : nombre de matchs d'historique, nombre d'indicateurs,
    nombre de prévisions, seuil d'alerte (forme entière uniquement si le seuil est entier),
    niveaux d'intervalle en pourcentage et tailles de fenêtres.
    """
    seuil = rapport.changement_de_style.seuil
    nombres = {
        formater_nombre(rapport.meta.nb_matchs_historique, 0),
        formater_nombre(len(rapport.profil), 0),
        formater_nombre(len(rapport.prevision), 0),
        formater_nombre(seuil, 1),
    }
    if float(seuil).is_integer():
        nombres.add(formater_nombre(seuil, 0))
    nombres |= {formater_nombre(p.niveau * 100, 0) for p in rapport.prevision}
    nombres |= {formater_nombre(c.fenetre_matchs, 0) for c in rapport.changement_de_style.indicateurs}
    return nombres


def charger_rapport(chemin: str) -> Rapport:
    """Charge et valide un rapport JSON depuis `chemin`."""
    with open(chemin, encoding="utf-8") as fichier:
        return Rapport.model_validate_json(fichier.read())
