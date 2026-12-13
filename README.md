# nanoGPT au niveau caractère et interprétabilité

Petit transformer entraîné caractère par caractère sur du code Python, puis analyse de ses têtes d'attention.

**Équipe :** Asmae Aalikane, Rabiaa Agchar, Charaf Eddine Bathahui, Abderrahim Ait Smain

## Données
Code de la bibliothèque standard de Python (licence PSF), 96 caractères distincts, 90 % entraînement et 10 % validation.

## Modèle
4 blocs, 4 têtes par bloc, `n_embd=256`, `block_size=256`, dropout 0,2, soit 3 274 240 paramètres. Entraînement : 5 000 itérations, batch de 64.

## Résultats
| Mesure | Valeur |
|---|---|
| Loss de validation | 0,895 |
| Perplexité | 2,447 |

- **Têtes « caractère précédent » :** B0-T0 (1,00), B0-T1 (0,84), B1-T2 (0,78).
- **Têtes d'induction :** B3-T0 (0,61) et B3-T2 (0,54). Sans ces deux têtes, la loss de recopie augmente de 5,18.
- **Tête la plus utile à l'ablation :** B0-T2 (+0,109), surtout pour les débuts de mot et les guillemets.

Détails dans `results/`.

## Organisation
| Dossier ou fichier | Contenu |
|---|---|
| `notebooks/` | 01 prétraitement, 02 entraînement, 03 évaluation et interprétabilité |
| `src/model.py` | Modèle CharGPT |
| `data/` | Corpus et fichiers binaires |
| `checkpoints/ckpt_best.pt` | Meilleur modèle |
| `app.py` | Démonstration Streamlit |

Les notebooks sont prévus pour Google Colab, avec le projet dans `MyDrive/nanoGPT_Project1`.

## Lancer la démonstration
```bash
pip install -r requirements.txt
streamlit run app.py
```
