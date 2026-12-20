"""Tests du contrat JSON (étape 1.8) : fixture, validations, arrondis et motifs."""

import copy
import json
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.schema import (  # noqa: E402
    CONTRAT_VERSION,
    DECIMALES_PAR_INDICATEUR,
    ENTRAINEMENT_JUSQUA,
    Rapport,
    formater_nombre,
    nombres_dynamiques_autorises,
    retirer_nombres_par_motif,
)

FIXTURE_PATH = PROJECT_ROOT / "tests" / "fixtures" / "rapport_exemple.json"


@pytest.fixture()
def brut() -> dict:
    """Contenu JSON brut de la fixture (copie modifiable)."""
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_valide_et_marquee_fixture() -> None:
    rapport = Rapport.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert rapport.version == CONTRAT_VERSION
    assert rapport.meta.est_fixture is True
    assert rapport.meta.entrainement_jusqua == ENTRAINEMENT_JUSQUA
    assert rapport.meta.donnees_utilisees_jusqua < rapport.meta.date_match
    assert rapport.meta.source_xg == "statsbomb_ref"
    assert "FIXTURE" in rapport.limites[0]
    assert "FIXTURE" in rapport.famille_style.nom


def test_fixture_couvre_les_15_indicateurs_avec_les_bons_arrondis() -> None:
    rapport = Rapport.model_validate_json(FIXTURE_PATH.read_text(encoding="utf-8"))
    assert {p.id for p in rapport.profil} == set(DECIMALES_PAR_INDICATEUR)
    for p in rapport.profil:
        assert p.decimales_affichage == DECIMALES_PAR_INDICATEUR[p.id]
        if "xg" in p.id:
            assert p.decimales_affichage == 2
    assert 6 <= len(rapport.prevision) <= 8


def test_roundtrip_json_sans_perte_de_precision(brut: dict) -> None:
    rapport = Rapport.model_validate(brut)
    relu = json.loads(rapport.model_dump_json())
    assert relu["profil"][0]["valeur"] == brut["profil"][0]["valeur"]  # pleine précision
    assert relu["meta"]["date_match"] == "2016-04-02"
    assert Rapport.model_validate(relu) == rapport


def test_valeur_none_acceptee_pour_zero_tir(brut: dict) -> None:
    for p in brut["profil"]:
        if p["id"] == "xg_sb_per_shot":
            p["valeur"] = None
            p["rang_ligue"] = None
            p["valeur_equipe_utilisatrice"] = None
    rapport = Rapport.model_validate(brut)
    cible = next(p for p in rapport.profil if p.id == "xg_sb_per_shot")
    assert cible.valeur is None


def test_valeur_none_interdit_un_rang(brut: dict) -> None:
    brut["profil"][0]["valeur"] = None  # rang_ligue reste renseigné
    with pytest.raises(ValidationError):
        Rapport.model_validate(brut)


def test_decimales_incorrectes_refusees(brut: dict) -> None:
    for p in brut["profil"]:
        if p["id"] == "xg_sb_generated":
            p["decimales_affichage"] = 1  # tous les xG doivent avoir 2 décimales
    with pytest.raises(ValidationError, match="2 décimale"):
        Rapport.model_validate(brut)


def test_nan_refuse_dans_le_json() -> None:
    texte = FIXTURE_PATH.read_text(encoding="utf-8").replace("10.823417", "NaN", 1)
    with pytest.raises(ValidationError):
        Rapport.model_validate_json(texte)


def test_fuite_temporelle_refusee(brut: dict) -> None:
    brut["meta"]["donnees_utilisees_jusqua"] = brut["meta"]["date_match"]
    with pytest.raises(ValidationError, match="anti-fuite"):
        Rapport.model_validate(brut)


def test_intervalle_incoherent_refuse(brut: dict) -> None:
    brut["prevision"][0]["intervalle_haut"] = brut["prevision"][0]["intervalle_bas"] - 1
    with pytest.raises(ValidationError):
        Rapport.model_validate(brut)


def test_bloc_incorrect_refuse(brut: dict) -> None:
    brut["profil"][0]["bloc"] = "finition"
    with pytest.raises(ValidationError, match="bloc"):
        Rapport.model_validate(brut)


def test_champ_inconnu_refuse(brut: dict) -> None:
    brut["meta"]["champ_en_trop"] = 1
    with pytest.raises(ValidationError):
        Rapport.model_validate(brut)


def test_doublon_indicateur_refuse(brut: dict) -> None:
    brut["profil"].append(copy.deepcopy(brut["profil"][0]))
    with pytest.raises(ValidationError, match="double"):
        Rapport.model_validate(brut)


def test_source_xg_coherente_avec_les_identifiants(brut: dict) -> None:
    brut["meta"]["source_xg"] = "modele_maison"  # mais les ids sont encore xg_sb_*
    with pytest.raises(ValidationError, match="modele_maison"):
        Rapport.model_validate(brut)


@pytest.mark.parametrize(
    ("valeur", "decimales", "attendu"),
    [
        (1.9218, 2, "1,92"),
        (0.125, 2, "0,13"),  # moitié vers le haut
        (2.5, 0, "3"),
        (61.2231, 0, "61"),
        (10.823417, 1, "10,8"),
        (-0.001, 1, "0,0"),  # pas de « -0,0 »
        (0.0, 2, "0,00"),
        (None, 1, "n.d."),
    ],
)
def test_formater_nombre_virgule_francaise(valeur: float | None, decimales: int, attendu: str) -> None:
    assert formater_nombre(valeur, decimales) == attendu


def test_motifs_retirent_dates_annees_journees_mi_temps() -> None:
    texte = (
        "Le 2 avril 2016 (2016-04-02), saison 2015/2016, à la J31, en 2e mi-temps "
        "et à J + 1 ; PPDA de 10,8."
    )
    reste = retirer_nombres_par_motif(texte)
    assert "10,8" in reste  # un vrai chiffre statistique reste à contrôler
    for fragment in ("2016", "31", "2015", "J + 1"):
        assert fragment not in reste


def test_nombres_dynamiques_du_rapport(brut: dict) -> None:
    rapport = Rapport.model_validate(brut)
    nombres = nombres_dynamiques_autorises(rapport)
    assert {"30", "15", "6", "2", "2,0", "5"} <= nombres


def test_valeur_attendue_hors_intervalle_refusee(brut: dict) -> None:
    prev = brut["prevision"][0]
    assert prev["intervalle_bas"] <= prev["intervalle_haut"]
    prev["valeur_attendue"] = prev["intervalle_haut"] + 1
    with pytest.raises(ValidationError, match="intervalle_bas"):
        Rapport.model_validate(brut)


def test_equipe_utilisatrice_egale_adversaire_refusee(brut: dict) -> None:
    brut["meta"]["adversaire"] = brut["meta"]["equipe_utilisatrice"]
    with pytest.raises(ValidationError, match="différentes"):
        Rapport.model_validate(brut)


def test_statsbomb_ref_refuse_xg_maison(brut: dict) -> None:
    assert brut["meta"]["source_xg"] == "statsbomb_ref"
    for p in brut["profil"]:
        if p["id"] == "xg_sb_generated":
            p["id"] = "xg_generated"
    with pytest.raises(ValidationError, match="statsbomb_ref"):
        Rapport.model_validate(brut)


def test_modele_maison_valide(brut: dict) -> None:
    correspondance = {
        "xg_sb_generated": "xg_generated",
        "xg_sb_per_shot": "xg_per_shot",
        "xg_sb_conceded": "xg_conceded",
    }
    brut["meta"]["source_xg"] = "modele_maison"
    for p in brut["profil"]:
        p["id"] = correspondance.get(p["id"], p["id"])
    for prev in brut["prevision"]:
        prev["cible"] = correspondance.get(prev["cible"], prev["cible"])
    for ind in brut["changement_de_style"]["indicateurs"]:
        ind["id"] = correspondance.get(ind["id"], ind["id"])
    rapport = Rapport.model_validate(brut)
    ids = {p.id for p in rapport.profil}
    assert {"xg_generated", "xg_per_shot", "xg_conceded"} <= ids
    assert not (ids & set(correspondance))


def test_nombres_dynamiques_seuil_non_entier_et_niveau(brut: dict) -> None:
    brut["changement_de_style"]["seuil"] = 1.5
    brut["prevision"][0]["niveau"] = 0.9
    rapport = Rapport.model_validate(brut)
    nombres = nombres_dynamiques_autorises(rapport)
    assert "1,5" in nombres
    assert "2" not in nombres  # 1,5 ne doit pas être ajouté sous forme arrondie entière
    assert "90" in nombres
