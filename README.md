# Scan arabe vers texte

Site statique qui convertit un PDF arabe scanné (des images) en fichier `.txt`.
La lecture se fait dans le navigateur : pas de serveur, pas de compte, le PDF ne quitte pas l'appareil.

## Utilisation

1. Déposer le PDF et choisir les pages.
2. Cocher « Livre entièrement vocalisé » si toutes les lettres portent leurs voyelles.
3. Lancer la lecture, corriger à côté du scan, télécharger le `.txt`.

Les pages lues sont gardées dans le navigateur : on peut fermer et reprendre plus tard.

## Précision

Mesures sur des pages générées puis dégradées (bruit, flou, légère rotation), en erreurs par caractère :

| Texte | Erreurs |
| --- | --- |
| Sans voyelles | 1 à 4 % |
| Entièrement vocalisé | 13 à 43 % selon la police |

Toujours vérifier sur le scan avant de citer un verset, un hadith ou un chiffre.

## Lancer en local

```sh
python3 -m http.server 8000
```

Puis ouvrir <http://localhost:8000>. Ouvrir `index.html` directement par double-clic ne marche pas.

## Composants

- [Tesseract.js](https://github.com/naptha/tesseract.js) 6.0.1 et son modèle `ara` (Apache 2.0)
- [PDF.js](https://github.com/mozilla/pdf.js) 3.11.174 (Apache 2.0)
- Polices Amiri et Readex Pro (SIL OFL 1.1)
- Modèle [`ara-Scheherazade`](https://github.com/Shreeshrii/tessdata_arabic), téléchargé depuis son dépôt d'origine à la première utilisation (9 Mo). S'il est injoignable, le modèle `ara` inclus ici prend le relais.
