# Spécification de référence des 15 indicateurs MVP — CoachAI

**Version : 1.2**

Ce document constitue la **référence absolue** pour le calcul des 15 indicateurs tactiques de CoachAI (Phase 1 du projet). Toutes les formules, seuils et constantes mathématiques s'appuient sur les résultats de l'EDA (`notebooks/eda_01_qualite.ipynb`) et sur les conventions officielles StatsBomb.

---

## Journal des modifications

### Version 1.2
* **Hauteur de récupération (`#4`) :** exclusion des `Interception` perdues (`interception_outcome` commençant par « Lost »), en plus des `Ball Recovery` échouées. *Pourquoi :* une interception perdue ne redonne pas le ballon.
* **Passes progressives (`#11`) :** la condition « départ hors surface » ne s'applique plus qu'à la règle « entrée dans la surface ». Les règles de distance (30 / 15 / 10) restent valables pour un départ depuis la surface. *Pourquoi :* la v1.1 supprimait à tort les passes de plus de 10 unités parties de la surface.
* **PPDA (`#1`) :** ajout d'une variante de diagnostic `include_pressures=True` (hors indicateur officiel).

### Version 1.1
* **Pertes de balle (`#2 Contre-pressing`, `#6 Hauteur des pertes`) :** Ajout des passes ratées (`type == 'Pass'` avec `pass_outcome` non nul) et des dribbles ratés (`type == 'Dribble'` avec `dribble_outcome == 'Incomplete'`) en plus de `Dispossessed` et `Miscontrol`. *Pourquoi :* la définition v1.0 ignorait la majorité des pertes réelles dans le jeu (passes interceptées/manquées et dribbles stoppés), ce qui sous-estimait fortement le volume de pertes et biaisait leur hauteur moyenne.
* **Hauteur de récupération (`#4`) :** Exclusion des `Ball Recovery` marquées comme échouées (`ball_recovery_recovery_failure == True`). *Pourquoi :* une tentative de récupération ratée ne redonne pas la possession du ballon à l'équipe.
* **Vitesse verticale (`#9`) :** Alignement du code sur la spécification v1.0 : cumul uniquement des gains positifs $\max(0, x_{\text{end}} - x_{\text{start}})$ et division par le temps de possession en **secondes** (au lieu de minutes). *Pourquoi :* les passes en retrait ne doivent pas annuler la progression vers l'avant, et l'unité de référence est la seconde.
* **Passes progressives (`#11 % progression par demi-espaces`) :** Ajout de la condition de départ à l'extérieur de la surface de réparation adverse (`location[0] < 102.0`). *Pourquoi :* une passe courte déjà amorcée à l'intérieur de la surface ne constitue pas une passe de progression vers la surface.
* **Tirs sur contre-attaque (`#15`) :** Exclusion explicite des penaltys (`shot_type != 'Penalty'`) au numérateur et au dénominateur, par alignement avec le code et les indicateurs `#12`–`#14`. *Pourquoi :* les penaltys sont des phases arrêtées distinctes et ne doivent pas diluer la part des tirs issus de transitions rapides.

### Version 1.0
* Spécification initiale des 15 indicateurs tactiques et des constantes terrain StatsBomb.

---

## 1. Constantes et repères du terrain

Toutes les coordonnées proviennent du repère StatsBomb : terrain de **120 unités de longueur** par **80 unités de largeur**.

| Constante | Valeur fixée | Unité | Rôle & justification |
| :--- | :--- | :--- | :--- |
| `PITCH_LENGTH` | `120.0` | unités | Longueur du terrain ($X=0$ propre but, $X=120$ but adverse pour l'équipe active). |
| `PITCH_WIDTH` | `80.0` | unités | Largeur du terrain ($Y=0$ touche gauche/haut, $Y=80$ touche droite/bas). |
| `PPDA_HIGH_ZONE_MIN_X` | `48.0` | unités | Zone haute du pressing : 60 % du terrain côté adverse ($X \ge 48$ dans le repère de l'équipe qui défend, soit $X_{adv} \le 72$ dans le repère de relance adverse). |
| `COUNTERPRESS_WINDOW_SEC` | `5.0` | secondes | Fenêtre temporelle consécutive à une perte de balle pour comptabiliser une réaction de contre-pressing. |
| `FINAL_THIRD_MIN_X` | `80.0` | unités | Début du dernier tiers offensif ($X > 80$) utilisé notamment pour le *field tilt*. |
| `LONG_PASS_MIN_LENGTH` | `35.0` | unités | Seuil de passe longue (Q84 global, ~32 mètres, transition nette observée sur les distributions de passes). |
| `GK_SHORT_PASS_MAX_LENGTH` | `40.0` | unités | Seuil d'une sortie courte du gardien (creux bimodal exact à $40.0$ unités séparant relances courtes et dégagements longs). |
| `MIN_POSSESSION_SECONDS` | `2.0` | secondes | Durée minimale d'une possession d'équipe pour calculer la vitesse verticale (élimine les séquences instantanées / durée nulle). |
| `HALF_SPACES_Y_RANGES` | `(18.0, 30.0)` et `(50.0, 62.0)` | unités | Couloirs des demi-espaces gauche et droit entre l'axe central ($Y \in [30, 50]$) et les couloirs latéraux ($Y < 18$ ou $Y > 62$). |
| `PROGRESSIVE_PASS_THRESHOLDS` | `30.0 / 15.0 / 10.0` | unités | Gain minimal en $X$ pour qualifier une passe de progressive : $\ge 30$ si départ $X < 60$ ; $\ge 15$ si départ $60 \le X < 96$ ; $\ge 10$ si départ $X \ge 96$. |
| `PENALTY_AREA_BOX` | $X \ge 102.0$, $18.0 \le Y \le 62.0$ | unités | Boîte de la surface de réparation adverse (toute passe réussie qui pénètre dans cette boîte est automatiquement progressive). |
| `EXCLUDE_PENALTIES_FROM_XG` | `True` | booléen | Exclusion stricte des penaltys (`shot_type == 'Penalty'`) des totaux de création/concession et du xG moyen par tir. |

---

## 2. Règle fondamentale d'inversion des coordonnées transversales ($X$)

Dans StatsBomb, **chaque événement est enregistré dans le sens d'attaque de l'équipe qui réalise l'action** :
- Pour l'équipe $A$, son but est à $X=0$ et le but adverse à $X=120$.
- Pour son adversaire $B$, son propre but est également à $X=0$ et le but de $A$ à $X=120$.

Par conséquent, **pour situer une action de $B$ dans le camp défendu par $A$** :
$$X_{dans\_repere\_de\_A} = 120.0 - X_{evenement\_de\_B}$$

---

## 3. Catalogue des 15 indicateurs par bloc

### Bloc 1 : Pressing et contre-pressing

#### 1. PPDA (Passes Allowed Per Defensive Action)
* **Description :** Mesure l'intensité du pressing exercé dans le camp adverse. Plus la valeur est basse, plus le pressing est intense.
* **Zone considérée :** Les 60 % du terrain les plus proches du but défendu par l'adversaire ($X \ge 48$ pour notre équipe).
  * Pour les passes adverses : $120.0 - \text{location}[0] \ge 48.0 \iff \text{location}[0] \le 72.0$.
  * Pour nos actions défensives : $\text{location}[0] \ge 48.0$.
* **Formule :**
  $$\text{PPDA} = \frac{N(\text{Passes adverses réussies ou incomplètes avec } X_{adv} \le 72.0)}{N(\text{Actions défensives de l'équipe avec } X \ge 48.0)}$$
  * Numérateur : événements adverses où `type == 'Pass'` (hors remises en jeu arrêtées de type dégagement de but `pass_type == 'Goal Kick'`).
  * Dénominateur (actions défensives de notre équipe) : événements où `type` est dans `(Duel, Interception, Foul Committed)` (définition classique, sans les pressions).
* **Unité :** ratio (nombre de passes adverses accordées par action défensive).

#### 2. Contre-pressing (Taux de réaction immédiate après perte)
* **Description :** Part des pertes de balle immédiatement suivies d'une tentative de récupération agressive.
* **Formule :**
  $$\text{Taux contre-pressing} = \frac{N(\text{Pertes suivies sous 5 s d'une Pressure ou Ball Recovery de la même équipe})}{N(\text{Pertes totales de l'équipe})}$$
  * Pertes de balle : événements de l'équipe où `type` est dans `{'Dispossessed', 'Miscontrol'}`, ou `type == 'Pass'` avec `pass_outcome` non nul, ou `type == 'Dribble'` avec `dribble_outcome == 'Incomplete'`.
  * Réaction : événement suivant de la **même équipe** avec `type` dans `{'Pressure', 'Ball Recovery'}` vérifiant $(t_{\text{action}} - t_{\text{perte}}) \le 5.0\text{ s}$ dans la même période de match.
* **Unité :** pourcentage ($\%$).

#### 3. Pressions par minute
* **Description :** Volume brut de pressing rapporté au temps où l'équipe est privée de ballon.
* **Formule :**
  $$\text{Pressions par minute} = \frac{N(\text{Événements de l'équipe avec } type == \text{'Pressure'})}{\text{Minutes de possession adverse}}$$
  * Le temps de possession adverse est la somme des durées de toutes les possessions (`possession`) de l'adversaire divisée par 60.
* **Unité :** pressions / minute sans ballon.

---

### Bloc 2 : Hauteur du bloc et territoire

#### 4. Hauteur de récupération
* **Description :** Position moyenne sur le terrain où l'équipe reprend possession du cuir.
* **Formule :**
  $$\text{Hauteur récupération} = \frac{1}{N} \sum_{\text{actions}} \text{location}[0]$$
  * Actions considérées : événements de l'équipe où `type` est dans `{'Ball Recovery', 'Interception'}` avec `location` non nulle, en excluant les `Ball Recovery` échouées (`ball_recovery_recovery_failure == True`).
* **Unité :** coordonnées terrain $X$ ($0$ = propre ligne de but, $120$ = ligne de but adverse).

#### 5. Field tilt (Domination territoriale)
* **Description :** Part des passes échangées dans les 40 derniers mètres réalisée par notre équipe par rapport au volume total des deux équipes dans cette zone clé.
* **Formule :**
  $$\text{Field tilt} = \frac{N(\text{Passes équipe avec } X > 80.0)}{N(\text{Passes équipe avec } X > 80.0) + N(\text{Passes adverse avec } X > 80.0)}$$
  * Pour chaque équipe, $X > 80.0$ désigne son propre dernier tiers d'attaque (`location[0] > 80.0`).
* **Unité :** pourcentage ($\%$).

#### 6. Hauteur des pertes
* **Description :** Hauteur moyenne sur le terrain où l'équipe concède la possession.
* **Formule :**
  $$\text{Hauteur des pertes} = \frac{1}{N} \sum_{\text{pertes}} \text{location}[0]$$
  * Pertes de balle : événements de l'équipe où `type` est dans `{'Dispossessed', 'Miscontrol'}`, ou `type == 'Pass'` avec `pass_outcome` non nul, ou `type == 'Dribble'` avec `dribble_outcome == 'Incomplete'`, avec `location` non nulle.
* **Unité :** coordonnées terrain $X$ ($0$ = propre ligne de but, $120$ = ligne de but adverse).

---

### Bloc 3 : Construction et sortie de balle

#### 7. % passes longues
* **Description :** Part des transmissions longues dans le jeu collectif de l'équipe.
* **Formule :**
  $$\% \text{ passes longues} = \frac{N(\text{Passes de l'équipe avec } pass\_length > 35.0)}{N(\text{Passes totales de l'équipe avec } pass\_length \text{ non nul})}$$
  * Événements de l'équipe où `type == 'Pass'` et `pass_length` est renseigné.
* **Unité :** pourcentage ($\%$).

#### 8. % sorties courtes du gardien
* **Description :** Tendance du gardien à relancer court pour une construction au sol plutôt qu'au pied loin devant.
* **Formule :**
  $$\% \text{ sorties courtes gardien} = \frac{N(\text{Passes gardien avec } pass\_length < 40.0)}{N(\text{Passes totales du gardien})}$$
  * Événements de l'équipe où `type == 'Pass'`, `position == 'Goalkeeper'` et `pass_length` est renseigné.
* **Unité :** pourcentage ($\%$).

#### 9. Vitesse verticale
* **Description :** Rapidité avec laquelle l'équipe fait progresser le ballon vers l'avant par unité de temps de contrôle.
* **Formule :**
  $$\text{Vitesse verticale} = \frac{\sum_{\text{passes réussies}} \max(0,\, pass\_end\_location[0] - location[0])}{\text{Temps de possession total de l'équipe (secondes)}}$$
  * Passes réussies de l'équipe : `type == 'Pass'` et `pass_outcome.isna()`.
  * Temps de possession : somme des durées $(\max(\text{temps}) - \min(\text{temps}))$ de chaque séquence où `possession_team == team` d'une durée $\ge 2.0\text{ s}$.
* **Unité :** mètres/unités $X$ gagnés par seconde de possession.

---

### Bloc 4 : Occupation des zones

#### 10. % réceptions demi-espaces
* **Description :** Propension de l'équipe à trouver des partenaires démarqués entre les lignes axiales et les ailes.
* **Formule :**
  $$\% \text{ réceptions demi-espaces} = \frac{N(\text{Ball Receipt avec } Y \in [18, 30] \cup [50, 62])}{N(\text{Ball Receipt totaux de l'équipe})}$$
  * Événements de l'équipe où `type == 'Ball Receipt*'` (ou `Ball Receipt`) avec `location` non nulle.
* **Unité :** pourcentage ($\%$).

#### 11. % progression par demi-espaces
* **Description :** Part des passes progressives qui aboutissent directement dans les demi-espaces adverses.
* **Formule :**
  $$\% \text{ progression demi-espaces} = \frac{N(\text{Passes progressives réussies arrivant dans } Y \in [18, 30] \cup [50, 62])}{N(\text{Passes progressives réussies totales de l'équipe})}$$
  * Une passe réussie est dite **progressive** si elle part de l'extérieur de la surface adverse ($\text{location}[0] < 102.0$) **et** vérifie l'une des conditions suivantes :
    - soit $\text{pass\_end\_location}[0] \ge 102.0$ et $18.0 \le \text{pass\_end\_location}[1] \le 62.0$ (entrée dans la surface adverse) ;
    - soit $\text{location}[0] < 60.0$ et $(\text{pass\_end\_location}[0] - \text{location}[0]) \ge 30.0$ ;
    - soit $60.0 \le \text{location}[0] < 96.0$ et $(\text{pass\_end\_location}[0] - \text{location}[0]) \ge 15.0$ ;
    - soit $\text{location}[0] \ge 96.0$ et $(\text{pass\_end\_location}[0] - \text{location}[0]) \ge 10.0$.
* **Unité :** pourcentage ($\%$).

---

### Bloc 5 : Création et finition

> **Branchement du xG maison (Partie 2, étape 2.7) :** dans `data/processed/team_match_indicators_4ligues.parquet` (`3 034 × 28`), les colonnes **`xg_generated`**, **`xg_per_shot`** (`NaN` si 0 tir hors pénalty) et **`xg_conceded`** portent désormais le **xG maison** (`logreg`, issu de `shots_scored.parquet` : `oof_logreg` pour `train`, `model_logreg` pour `test` et `demo`). Les colonnes de référence externe StatsBomb **`xg_sb_generated`**, **`xg_sb_per_shot`** et **`xg_sb_conceded`** sont intégralement conservées côte à côte pour comparaison. Tous ces indicateurs restent **strictement hors pénaltys** (`400` pénaltys isolés dans `penalties.parquet`).

#### 12. xG généré (hors penaltys)
* **Description :** Volume total d'occasions de but créées dans le jeu ouvert et sur coups de pied arrêtés normaux (hors penaltys).
* **Formule :**
  $$\text{xG généré (hors penaltys)} = \sum_{tirs \text{ équipe},\, shot\_type \neq \text{'Penalty'}} shot\_statsbomb\_xg$$
  * Événements de l'équipe où `type == 'Shot'` et `shot_type != 'Penalty'`.
* **Unité :** buts attendus ($xG$).

#### 13. xG par tir
* **Description :** Qualité moyenne d'une tentative de tir ; distingue les tirs lointains désespérés des frappes franches en position favorable.
* **Formule :**
  $$\text{xG par tir} = \frac{\text{xG généré (hors penaltys)}}{N(tirs \text{ équipe avec } shot\_type \neq \text{'Penalty'})}$$
* **Unité :** ratio $xG$ / tir.

---

### Bloc 6 : Transition et vulnérabilité

#### 14. xG concédé
* **Description :** Qualité globale des situations concédées à l'adversaire (danger subi).
* **Formule :**
  $$\text{xG concédé} = \sum_{tirs \text{ adversaire},\, shot\_type \neq \text{'Penalty'}} shot\_statsbomb\_xg$$
  * Événements de l'équipe adverse où `type == 'Shot'` et `shot_type != 'Penalty'`.
* **Unité :** buts attendus ($xG$).

#### 15. % tirs sur contre-attaque
* **Description :** Dépendance de l'équipe aux transitions rapides pour créer du danger.
* **Formule :**
  $$\% \text{ tirs sur contre-attaque} = \frac{N(tirs \text{ équipe hors penaltys avec } play\_pattern == \text{'From Counter'})}{N(tirs \text{ totaux de l'équipe hors penaltys})}$$
  * Événements de l'équipe où `type == 'Shot'`, `shot_type != 'Penalty'` et `play_pattern == 'From Counter'`.
* **Unité :** pourcentage ($\%$).
