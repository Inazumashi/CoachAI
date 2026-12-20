# Contrat JSON d'échange — CoachAI

**Version du contrat : 1.0** (étape 1.8). Implémentation de référence : `src/common/schema.py` (pydantic v2).
Exemple complet : `tests/fixtures/rapport_exemple.json` (**fixture**, valeurs fictives, `est_fixture = true`).

Ce contrat est la **frontière** entre trois chantiers qui avancent en parallèle :

| Producteur | Consommateur |
| :--- | :--- |
| Indicateurs, modèles (P2 à P5) | Agent explicatif LLM (P6), application Streamlit (P7) |

Tout rapport produit par le pipeline doit passer `Rapport.model_validate(...)` sans erreur. L'agent ne lit **que** ce JSON ; l'interface n'affiche **que** ce JSON.

---

## 1. Structure

```text
Rapport
├── version                       "1.0"
├── meta
├── profil[]                      un élément par indicateur
├── famille_style
├── prevision[]                   6 à 8 cibles (choix figé après l'étape 1.7)
├── changement_de_style
├── dependances[]
├── limites[]                     textes fixes
└── nombres_non_statistiques_autorises[]
```

### 1.1 `meta`

| Champ | Type | Règle |
| :--- | :--- | :--- |
| `est_fixture` | bool | `true` pour tout exemple fictif. Jamais `true` sur un vrai rapport. |
| `match_id` | int | Identifiant StatsBomb du match préparé. |
| `date_match` | date (`AAAA-MM-JJ`) | Date du match préparé. |
| `entrainement_jusqua` | date | Coupure d'entraînement des modèles : **2016-03-07** (fin J28 Liga). Valeur par défaut. |
| `donnees_utilisees_jusqua` | date | Date du dernier match utilisé pour les indicateurs. **Distincte** de `entrainement_jusqua`. Doit être **strictement antérieure** à `date_match` (anti-fuite). |
| `equipe_utilisatrice` | str | Notre équipe (ex. `Barcelona`). Différente de `adversaire`. |
| `adversaire` | str | L'équipe étudiée (ex. `Real Madrid`). |
| `competition` | str | Ex. `La Liga`. |
| `saison` | str | Format `AAAA/AAAA`. |
| `nb_matchs_historique` | int ≥ 0 | Nombre de matchs de l'adversaire utilisés. |
| `source_xg` | `"statsbomb_ref"` ou `"modele_maison"` | Origine du xG. Impose le nom des indicateurs xG (voir 3.3). |

### 1.2 `profil[]` (un élément par indicateur)

| Champ | Type | Règle |
| :--- | :--- | :--- |
| `id` | str | Identifiant d'indicateur (liste en 3.1). |
| `bloc` | str | `pressing`, `territoire`, `construction`, `zones`, `finition` ou `transition`. Doit correspondre à l'indicateur. |
| `libelle` | str | Nom affichable. |
| `valeur` | float ou `null` | `null` si non calculable (cas rare : 0 tir hors penalty). |
| `unite` | str | `%`, `ratio`, `xG`, etc. |
| `decimales_affichage` | int | Imposé par indicateur (voir 2.2). |
| `sens_de_lecture` | str | Phrase d'aide à la lecture (alimente l'infobulle). |
| `moyenne_ligue`, `ecart_type_ligue` | float | Référence de la ligue (écart-type ≥ 0). |
| `rang_ligue` | int ≥ 1 ou `null` | **1 = valeur la plus élevée de la ligue.** `null` si `valeur` est `null`. |
| `valeur_equipe_utilisatrice` | float ou `null` | Même indicateur pour notre équipe (comparaison F2). |

### 1.3 `famille_style`

`id` (int, étiquette de cluster), `nom` (str, nom donné après coup par le staff), `distance` (float ≥ 0, distance au centre de la famille).

### 1.4 `prevision[]`

| Champ | Type | Règle |
| :--- | :--- | :--- |
| `cible` | str | Identifiant d'indicateur. Pas de doublon. |
| `valeur_attendue` | float | Doit vérifier `intervalle_bas <= valeur_attendue <= intervalle_haut`. |
| `intervalle_bas`, `intervalle_haut` | float | Bornes de l'intervalle d'incertitude. |
| `niveau` | float dans ]0 ; 1[ | Niveau de l'intervalle (ex. `0.8`). |
| `reference_saison` | float | Moyenne de la saison jusque-là (baseline à battre). |
| `methode` | str | Ex. `ridge_equipe_adversaire_lieu` ou `moyenne_saison`. |
| `decimales_affichage` | int | Même règle qu'en 2.2. |

### 1.5 `changement_de_style`

`alerte` (bool), `seuil` (float > 0, en écarts-types), `indicateurs[]` : chaque élément porte `id`, `z` (float, signé) et `fenetre_matchs` (int ≥ 1).
Le contrat ne dicte pas comment `alerte` est déduite des `z` : c'est un résultat de la Partie 4 (« à tester », pas « l'outil détecte »).

### 1.6 `dependances[]`

`joueur` (str), `part_progression` (**en %**, entre 0 et 100, comme les autres pourcentages), `cas` (str, ex. `neutralisation_probable`), `condition` (str, ex. `pressing adverse élevé`), `ecart` (float, en écarts-types).
Formulation autorisée : « neutralisation probable », jamais « marqué par X » (pas de positions hors ballon).

### 1.7 `limites[]` et `nombres_non_statistiques_autorises[]`

`limites` : textes fixes affichés dans la page « Méthode et limites » (au moins un). `nombres_non_statistiques_autorises` : courte liste fixe, écrite comme les nombres apparaissent dans le texte (voir 2.3).

---

## 2. Règles d'arrondi et de validation

### 2.1 Stockage en pleine précision

Le JSON contient les valeurs **sans arrondi** (ex. `10.823417`). Aucun module ne doit arrondir avant d'écrire. `NaN` et l'infini sont **interdits** (JSON invalide) : une valeur non calculable s'écrit `null`.

### 2.2 Affichage : virgule décimale française

L'affichage arrondit au moment de l'écriture du texte, selon le `decimales_affichage` **de l'élément**, avec la fonction unique `formater_nombre(valeur, decimales)` de `src/common/schema.py` (l'interface et l'agent doivent l'utiliser : un seul arrondi dans tout le projet). Elle écrit la virgule française et arrondit « moitié vers le haut » (`0,125` donne `0,13`, `2,5` donne `3`). `null` s'affiche `n.d.`.

| Catégorie | Décimales | Indicateurs |
| :--- | :---: | :--- |
| **Tous les xG** | **2** | `xg_sb_generated`, `xg_sb_per_shot`, `xg_sb_conceded` (et `xg_*` du modèle maison) |
| Ratios et hauteurs | 1 | `ppda`, `pressures_per_min`, `recovery_height`, `loss_height`, `vertical_speed` |
| Pourcentages | 0 | `counterpress_pct`, `field_tilt_pct`, `long_passes_pct`, `short_gk_passes_pct`, `half_space_receptions_pct`, `half_space_progression_pct`, `counter_attack_shots_pct` |

Le validateur **refuse** un `decimales_affichage` qui ne respecte pas ce tableau (dans `profil` comme dans `prevision`).

Décimales d'affichage par défaut pour les champs dérivés hors `profil` / `prevision` :

| Champ | Décimales | Unité |
| :--- | :---: | :--- |
| `changement_de_style.indicateurs[].z` | 1 | écarts-types |
| `dependances[].ecart` | 1 | écarts-types |
| `famille_style.distance` | 2 | distance au centroïde |
| `dependances[].part_progression` | 0 | % |

### 2.3 Contrôle futur de l'agent : règle par motif

L'agent (P6) rédige un résumé ; un contrôle automatique extrait les nombres du texte et vérifie que **100 %** existent dans le JSON. Pour éviter les fausses alertes, certains nombres sont acceptés **par motif** (ils ne sont pas à lister). Les motifs sont dans `MOTIFS_NOMBRES_AUTORISES` ; `retirer_nombres_par_motif(texte)` les retire avant le contrôle :

| Motif | Exemples acceptés |
| :--- | :--- |
| Dates | `2016-04-02`, `2 avril 2016`, `1er avril 2016` |
| Années et saisons | `2016`, `2015/2016`, `2015/16` |
| « J + nombre » | `J31`, `J 28`, `J + 1` |
| Mi-temps | `1re mi-temps`, `2e mi-temps`, `seconde mi-temps` |

Sont aussi acceptés les **nombres décrits dans le rapport lui-même** : `nb_matchs_historique`, le nombre d'indicateurs du `profil`, le nombre de `prevision`, `changement_de_style.seuil` (avec la forme entière uniquement si le seuil est entier), chaque niveau d'intervalle exprimé en pourcentage (`niveau * 100`) et chaque `fenetre_matchs` (fonction `nombres_dynamiques_autorises(rapport)`).

`nombres_non_statistiques_autorises` ne garde donc que les **cas restants** : constantes de méthode qui peuvent apparaître dans une phrase et ne sont pas dans le JSON (par exemple la fenêtre de contre-pressing de `5` secondes, ou les dimensions `120` et `80` du terrain).

> Interprétation validée pour « les nombres d'indicateurs ou de seuils décrits dans meta » : les comptes et seuils présents dans le rapport (liste ci-dessus). `meta` ne porte que `nb_matchs_historique` ; `seuil` et `fenetre_matchs` sont dans `changement_de_style`.

### 2.4 Validations croisées

- `donnees_utilisees_jusqua < date_match` (anti-fuite) ; `equipe_utilisatrice != adversaire`.
- Identifiants d'indicateurs connus, sans doublon dans `profil` ni dans `prevision`.
- Le `bloc` d'un indicateur doit être le bon (`ppda` appartient à `pressing`, etc.).
- Un `profil` sans `valeur` ne peut pas avoir de `rang_ligue`.
- `source_xg = "statsbomb_ref"` impose `xg_sb_*` ; `source_xg = "modele_maison"` impose `xg_*` (évite de présenter le xG StatsBomb comme celui du modèle maison).
- Aucun champ inconnu n'est toléré (`extra = "forbid"`) : une faute de frappe est détectée immédiatement.

---

## 3. Identifiants

### 3.1 Les 15 indicateurs (bloc)

`ppda`, `counterpress_pct`, `pressures_per_min` (pressing) ; `recovery_height`, `field_tilt_pct`, `loss_height` (territoire) ; `long_passes_pct`, `short_gk_passes_pct`, `vertical_speed` (construction) ; `half_space_receptions_pct`, `half_space_progression_pct` (zones) ; `xg_sb_generated`, `xg_sb_per_shot` (finition) ; `xg_sb_conceded`, `counter_attack_shots_pct` (transition).

### 3.2 Versionnement

`version` suit `MAJEUR.MINEUR`. Un champ ajouté ou un identifiant renommé passe par `DECISIONS.md` avant de changer `CONTRAT_VERSION`.

### 3.3 Passage au xG maison

Quand le modèle xG maison (Partie 2) remplacera le xG StatsBomb : `source_xg` passe à `"modele_maison"` et les identifiants deviennent `xg_generated`, `xg_per_shot`, `xg_conceded` (mêmes blocs, mêmes 2 décimales). Le schéma accepte déjà les deux jeux de noms.

---

## 4. Vérifier un rapport

```powershell
.\.venv\Scripts\pytest.exe tests/test_schema.py -v
```

```python
from src.common.schema import charger_rapport
rapport = charger_rapport("tests/fixtures/rapport_exemple.json")
print(rapport.meta.adversaire, len(rapport.profil))
```
