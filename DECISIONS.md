# Décisions figées

## Environnement
- **Python** : 3.12.2 (local), versions pinnées dans `requirements.txt`
- **Reproductibilité finale** : Docker (phase 3, à faire)

## Données — identifiants StatsBomb (vérifiés le 6 décembre 2026)
| Compétition | Saison | competition_id | season_id |
|---|---|---|---|
| La Liga | 2015/2016 | 11 | 27 |
| Premier League | 2015/2016 | 2 | 27 |
| Serie A | 2015/2016 | 12 | 27 |
| Ligue 1 | 2015/2016 | 7 | 27 |

## Indicateurs
- **PPDA** : définition classique, **sans** les événements « pression ». Formule à écrire dans `docs/indicateurs.md` (à créer).

## Coordonnées StatsBomb
- **Référentiel** : coordonnées normalisées par équipe. Pour chaque événement, `x = 0` est le but de l'équipe qui fait l'action, `x = 120` est le but adverse. **Pas d'inversion à faire entre 1re et 2e mi-temps.**
- **Vérifié le 6 décembre 2026** sur le Clásico J31 (`match_id=267533`) : les `x` moyens des joueurs (Messi, Busquets, Modrić, Kroos) et du gardien sont stables entre les deux mi-temps.
- **Conséquence pour les indicateurs croisés** (PPDA, field tilt, etc.) : quand on utilise les événements de l'adversaire dans notre repère, il faut **inverser** les `x` : `x_nous = 120 - x_adversaire`.
- **Conséquence pour les indicateurs d'une seule équipe** : aucun ajustement, on utilise `x` tel quel.