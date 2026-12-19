# Scan arabe vers texte

Site statique qui convertit un PDF arabe scanné (des images) en fichier `.txt`.
La lecture se fait dans le navigateur : pas de serveur, pas de compte, le PDF ne quitte pas l'appareil.

## Utilisation

1. Déposer le PDF et choisir les pages. Cocher « Texte sur deux colonnes » si besoin.
2. Lancer la lecture. Les pages lues sont gardées dans le navigateur : on peut fermer et reprendre plus tard.
3. Vérifier les mots surlignés : un clic les montre sur le scan. Corriger directement dans le texte.
4. Télécharger le `.txt`, avec ou sans les voyelles.

## Précision

Mesurée avec le code du site sur 47 pages de 10 vrais livres scannés (transcriptions OpenITI, pages jamais vues pendant l'entraînement) :

| | Version précédente (Tesseract) | Cette version |
|---|---|---|
| Signes différents de la transcription | 11,7 % | 2,9 % |
| Mots différents de la transcription | 33,6 % | 8,8 % |

Contrôle à l'œil sur 44 écarts de lettres : environ la moitié vient de la transcription de référence, pas du lecteur.
Petits numéros, sur des pages jamais vues pendant l'entraînement : 94 % des numéros de page isolés et 96 % des appels de note sont justes, et la plupart des faux sont surlignés.
Les impressions nettes passent mieux que les vieilles impressions vocalisées. Les voyelles sont nettement moins fiables que les lettres (environ 9 sur 10 sur un texte entièrement vocalisé), donc le `.txt` les retire sauf demande.

Le surlignage n'attrape pas toutes les fautes : toujours vérifier sur le scan avant de citer un verset, un hadith ou un chiffre.

## Fonctionnement

`index.html` affiche le PDF et l'interface. `lecteur-worker.js` tourne en tâche de fond, une par cœur (4 au maximum) :

1. aplatit le fond (papier jauni, ombres) et redresse la page ;
2. suit les lignes de base de l'écriture pour découper les lignes (`lecteur.js`) ;
3. fait lire chaque ligne par un réseau de neurones (convolutions + LSTM, 5 millions de paramètres, ONNX Runtime Web) ;
4. relit chaque numéro en gros plan avec un second réseau, plus petit, qui ne connaît que les chiffres ; si les deux lectures diffèrent, le numéro est surligné ;
5. signale les mots peu sûrs et toute zone d'encre non lue.

Aucun dictionnaire ne corrige le texte : ce qui est imprimé est recopié tel quel, orthographe comprise. Le dictionnaire sert seulement à signaler.

## Lancer en local

```sh
python3 -m http.server 8000
```

Puis ouvrir <http://localhost:8000>. Ouvrir `index.html` directement par double-clic ne marche pas.

## Licences et sources

- `modele/livres.onnx` : **CC BY-NC-SA 4.0, usage non commercial**. Adapté du modèle de B. Kiessling et du projet [OpenITI](https://github.com/OpenITI/OCR_GS_Data), ré-entraîné pour ce site sur les transcriptions OpenITI ([OCR_GS_Data](https://github.com/OpenITI/OCR_GS_Data), [arabic_print_data](https://github.com/OpenITI/arabic_print_data)) et sur des pages fabriquées à partir de [textes de fiqh vocalisés](https://github.com/AliOsm/arabic-text-diacritization).
- `modele/chiffres.onnx` : lecteur de numéros entraîné pour ce site sur des numéros de synthèse et des numéros découpés dans les mêmes transcriptions OpenITI. Mêmes conditions.
- `modele/mots.bin` : empreintes de mots tirées du [corpus OpenITI](https://github.com/OpenITI), mêmes conditions. `arabic_print_data`, du même projet, n'affiche pas de licence propre.
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 (MIT), [PDF.js](https://github.com/mozilla/pdf.js) 3.11.174 (Apache 2.0)
- Polices Amiri et Readex Pro (SIL OFL 1.1)
