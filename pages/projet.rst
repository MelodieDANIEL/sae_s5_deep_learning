.. slide::

🎮 Projet — Une IA qui joue à Attrape-fruits
================

Un fruit tombe du ciel, rebondit sur les murs, et un panier doit se trouver dessous quand il arrive en bas. Votre mission : créer une IA qui gagne à ce jeu **en regardant seulement l'écran**, comme vous.

.. image:: projet/niveau1.gif
    :alt: Niveau 1 : un fruit tombe et le panier se place dessous
    :align: center
    :width: 260

.. image:: projet/niveau2.gif
    :alt: Niveau 2 : le décor change et une bombe tombe en même temps que le fruit
    :align: center
    :width: 260

Au **niveau 1**, un seul fruit tombe. Au **niveau 2**, une bombe tombe en même temps, et le décor et le fruit changent à chaque partie.

.. slide::

🎯 Le principe
----------------------

Le projet avance avec le cours : à la fin de chaque chapitre, vous savez faire une étape de plus. Les modèles des premières étapes resservent à la fin, donc gardez tout votre code.

- **Étape 1** (chapitre 1) : prédire où le fruit arrive avec une droite.
- **Étape 2** (chapitre 2) : faire mieux avec un MLP.
- **Étape 3** (chapitre 3) : garder le meilleur MLP, puis choisir la bonne action avec un modèle de classification.
- **Étape 4** (chapitre 4) : lire les images du jeu et les préparer.
- **Étape 5** (chapitre 5) : jouer avec un CNN qui regarde l'écran.
- **Étape 6** (chapitre 6) : détecter le fruit au niveau 2, avec votre propre CNN puis avec YOLO.
- **Étape 7** (tous les chapitres) : adapter votre IA quand le vent change de sens.

Le jeu fabrique lui-même les données et les bonnes réponses : vous n'avez rien à photographier, ni à annoter.

.. slide::

📦 Le jeu de départ
----------------------

Téléchargez `jeu.py <projet/jeu.py>`_ et placez-le dans le même dossier que vos notebooks.

.. step::
    1) Ouvrez ``jeu.py`` et remplacez la valeur de ``NUMERO`` par le numéro donné par votre enseignant. Chaque numéro crée un jeu différent : la gravité, le vent et les rebonds changent. Ne modifiez rien d'autre. Si un notebook utilise déjà le jeu, redémarrez son noyau (*kernel*) : sinon, il garde l'ancienne version de ``jeu.py``.

.. step::
    2) Dans le terminal, avec votre environnement activé, lancez le jeu :

    .. code-block:: bash

        python jeu.py

.. step::
    3) Ouvrez ``partie.gif`` pour voir quelques parties, puis lisez le code de ``jeu.py`` : vous allez l'utiliser tout au long du projet.

.. slide::

**L'écran du jeu**

.. image:: projet/ecran.png
    :alt: Capture du jeu annotée : repère x vers la droite et y vers le bas, position du fruit, hauteur d'arrivée, panier et actions
    :align: center
    :width: 380

- **L'image** fait 320 × 320 pixels. L'origine (0, 0) est en haut à gauche : ``x`` augmente vers la droite et ``y`` vers le **bas**, comme pour les images du chapitre 4.
- **Le fruit** est un disque de 12 pixels de rayon, et ``jeu.fruit()`` donne la position ``(x, y)`` de son centre. Au départ, il est en haut (``y = 20``), à un ``x`` tiré au hasard entre 100 et 220. Au niveau 2, la bombe tombe de la même façon.

  - **Sur l'axe y**, le fruit tombe sous l'effet de la gravité : il part sans vitesse, puis tombe de plus en plus vite. Rappel : la gravité est une accélération, de 9,81 m/s² sur Terre. Dans le jeu, elle est en pixels et en images : à chaque image, la vitesse du fruit sur l'axe ``y`` augmente de ``GRAVITE`` pixels par image, une valeur entre 0,5 et 0,7 qui dépend de votre numéro.
  - **Sur l'axe x**, il part avec une vitesse tirée au hasard, vers la gauche ou vers la droite. Le vent modifie un peu cette vitesse à chaque image, et le fruit rebondit sur les murs de gauche et de droite. Vous n'avez pas à calculer l'effet du vent : vos modèles l'apprennent à partir des données.

- **Une partie** est une seule chute, d'environ 30 images : ``jeu.t`` va de 0 à ``jeu.duree``. Elle se termine quand le fruit atteint ``y = 300``, la hauteur du panier.
- **Le panier** se déplace seulement sur l'axe ``x`` (de gauche à droite), en bas de l'écran. Il fait 44 pixels de large, et ``jeu.panier`` donne le ``x`` de son centre (160 au départ).
- **Les actions** : à chaque image, vous choisissez une action, avec ``jeu.avancer(action)`` : ``0`` déplace le panier de 6 pixels vers la gauche, ``1`` le laisse sur place, ``2`` le déplace de 6 pixels vers la droite. Vous ne commandez donc ni ``y``, ni une position à atteindre : seulement le sens du déplacement, image par image. En 30 images, le panier parcourt au plus 180 pixels.

  Dans le projet, vos modèles choisissent l'action de deux façons :

  - **Étapes 1, 2, 3 (partie A), 4, 6 et 7** : le modèle prédit le ``x`` d'arrivée du fruit, puis ``aller_vers(x, jeu)`` (fourni par le jeu) le transforme en action 0, 1 ou 2.
  - **Étapes 3 (partie B) et 5** : le modèle prédit directement l'action 0, 1 ou 2.
- **La partie est gagnée** si, à l'arrivée, le centre du fruit est à 22 pixels au plus du centre du panier. Au niveau 2, il faut aussi que la bombe ne tombe pas dans le panier.

.. slide::

**Ce que le jeu vous fournit**

.. code-block:: python

    from jeu import *

    positions = lancer(160, 5)   # une chute : liste des positions (x, y)
    print(positions[-1][0])      # x du fruit quand il arrive en bas

    jeu = Jeu(niveau=1, graine=0)   # même graine = mêmes parties
    jeu.t                        # numéro de l'image actuelle (0 au départ)
    jeu.duree                    # numéro de la dernière image
    jeu.panier                   # position x du panier
    jeu.vx0                      # vitesse du fruit sur l'axe x au départ
    jeu.fruit()                  # position (x, y) du fruit
    jeu.fruit(0)                 # position du fruit dans l'image 0
    jeu.image()                  # capture d'écran (image PIL de 320 x 320)
    jeu.boites()                 # boîtes du fruit et de la bombe, format YOLO
    jeu.avancer(2)               # 0 = gauche, 1 = rester, 2 = droite
    jeu.nouvelle_partie()

.. slide::

**Faire jouer un programme**

Un joueur est une fonction qui reçoit le jeu et renvoie une action. ``evaluer`` lui fait jouer 200 parties, toujours les mêmes, et renvoie le pourcentage de parties gagnées : c'est votre **score**.

.. code-block:: python

    def immobile(jeu):
        return 1                 # le panier ne bouge jamais

    print(evaluer(immobile))             # score au niveau 1
    print(evaluer(suivre_le_fruit))      # un joueur sans IA, fourni
    print(evaluer(action_professeur))    # 100 : il connaît déjà l'arrivée
    filmer(immobile, "immobile.gif")     # enregistre quelques parties

La fonction ``aller_vers(x, jeu)`` renvoie l'action qui rapproche le panier de la position ``x``. Dès que vous savez prédire où le fruit arrive, elle suffit pour jouer.

Le joueur ``suivre_le_fruit`` reste toujours sous le fruit, sans prévoir les rebonds. Il gagne environ une partie sur deux : **votre IA doit faire mieux**.

.. slide::

📏 Les règles
----------------------

- **Le projet est individuel.** Faites un notebook par étape (``etape1.ipynb``, ``etape2.ipynb``…).
- **Pendant une partie**, votre IA ne doit utiliser que le présent et le passé : les positions déjà affichées (``jeu.fruit(t)`` avec ``t`` au plus égal à ``jeu.t``), la vitesse de départ ``jeu.vx0``, la position du panier et ``jeu.t``. À partir de l'étape 4, elle trouve le fruit seulement dans les images (``jeu.image()``). Le jeu, lui, a déjà calculé toute la chute au départ. ``jeu.duree`` (le numéro de la dernière image), ``action_professeur`` (la bonne action) et ``jeu.fruit(t)`` ou ``jeu.image(t)`` avec ``t`` plus grand que ``jeu.t`` donnent donc la réponse. Utilisez-les seulement pour créer vos données d'entraînement.
- Pour retrouver vos résultats d'une exécution à l'autre, fixez toutes les graines au début du notebook : ``torch.manual_seed(0)`` pour les poids des modèles, ``random.seed(0)`` si vous utilisez ``random``, et ``Jeu(niveau=1, graine=0)`` pour les parties.
- Notez vos résultats et vos réponses aux questions dans les notebooks.

.. note::

   💻 **Quelle machine utiliser ?**

   Une carte graphique de 4 Go suffit pour tout le projet, et les étapes 1 à 4 n'ont pas besoin de GPU. Si vous voyez l'erreur ``CUDA out of memory``, arrêtez les noyaux (*kernels*) de vos autres notebooks : chacun garde sa mémoire tant qu'il est ouvert.

.. slide::

🍀 Étape 1 (chapitre 1) : une droite pour prédire l'arrivée
----------------------

Pour attraper le fruit, il suffit de savoir **où il va arriver** : ``aller_vers(x, jeu)`` déplace ensuite le panier vers cet endroit. Dans cette étape, vous prédisez le point d'arrivée avec le modèle le plus simple du chapitre 1 : une droite. On commence **sans les murs** : le fruit ne rebondit pas, et sa chute est plus facile à comprendre. Sans les murs, il peut sortir de l'écran : ce n'est pas grave, seul le calcul compte.

**Partie A : observer une chute, sans modèle**

Avant de coder un modèle, regardez ce que fait le jeu.

.. step::
    1) Lancez un fruit sans les murs, depuis ``x0 = 160`` avec une vitesse de 5 : ``positions = lancer(160, 5, murs=False)``. Affichez le nombre de positions, la première et la dernière. Calculez le **déplacement** du fruit sur l'axe x pendant sa chute : ``positions[-1][0] - positions[0][0]``.

.. step::
    2) Recommencez avec les vitesses -10, -5, 0, 5 et 10, puis avec un autre ``x0``. De combien le déplacement change-t-il quand la vitesse augmente de 5 ? Et quand ``x0`` change ?

Si le déplacement augmente toujours de la même quantité quand la vitesse augmente de 5, alors les points (vitesse, déplacement) sont alignés : ils suivent une **droite**, $$deplacement = a \times vx + b$$.

**Partie B : apprendre la droite**

**Objectif :** Apprendre les paramètres $$a$$ et $$b$$ de la droite $$deplacement = a \times vx + b$$, où $$vx$$ est la vitesse du fruit sur l'axe x au départ et $$deplacement$$ est le déplacement du fruit sur l'axe x pendant sa chute : la différence entre le x d'arrivée et le x de départ.

**Consigne :** Écrire un programme qui :

.. step::
    3) Crée les données : 200 chutes **sans les murs**. Pour chaque chute, tirez ``x0`` au hasard entre 100 et 220 et ``vx`` au hasard entre ``-VX_MAX`` et ``VX_MAX``, appelez ``lancer(x0, vx, murs=False)``, puis gardez ``vx`` et le déplacement.

.. step::
    4) Affiche le déplacement en fonction de la vitesse dans un nuage de points. Les points sont-ils alignés ?

.. step::
    5) Apprend $$a$$ et $$b$$ par descente de gradient avec la MSE. Tracez la droite obtenue sur le nuage de points.

.. step::
    6) Calcule l'erreur moyenne en pixels : la moyenne des valeurs absolues des écarts entre le déplacement prédit et le vrai déplacement.

.. step::
    7) Recommence les consignes 3 à 6 avec les murs (``murs=True``). Les points sont-ils encore alignés ?

.. step::
    8) Fait jouer la droite apprise avec les murs. Au début de la partie, le joueur prédit le x d'arrivée : ``jeu.fruit(0)[0] + a * jeu.vx0 + b`` (le x de départ, plus le déplacement prédit). Il utilise ensuite ``aller_vers`` à chaque image. Affichez son score avec ``evaluer``.

**Questions :**

.. step::
    9) Sans les murs, à quoi correspondent $$a$$ et $$b$$ dans votre jeu ?

.. step::
    10) Pourquoi aucune droite ne peut-elle convenir avec les murs ?

.. step::
    11) Le but de cette question est de comprendre ce que fait PyTorch à chaque epoch, quand il calcule les gradients et que vous mettez à jour $$a$$ et $$b$$. Refaites ce calcul à la main, une seule fois et avec seulement deux chutes :

    - Choisissez deux chutes **sans les murs** et notez leur vitesse et leur déplacement.
    - Avec $$a = 0$$ et $$b = 0$$, calculez le déplacement prédit par la droite pour chaque chute, puis l'écart entre cette prédiction et le vrai déplacement.
    - Calculez la dérivée de la MSE par rapport à $$a$$, puis par rapport à $$b$$.
    - Avec votre learning rate, calculez les nouvelles valeurs de $$a$$ et de $$b$$.
    - Vérifiez avec PyTorch : lancez une seule epoch sur ces deux chutes, en partant de $$a = 0$$ et $$b = 0$$. Vous devez trouver les mêmes valeurs.

.. step::
    12) Multipliez votre learning rate par 10. Que se passe-t-il, et pourquoi ?

**Astuce :**

.. spoiler::
    .. discoverList::
        1. La boucle d'entraînement est celle de l'exercice 2 du chapitre 1
        2. Les vitesses vont de -16 à 16 : si la loss devient ``nan``, votre learning rate est trop grand. Essayez 0.005
        3. Pour la question 9, comptez les images d'une chute, et reprenez le déplacement du fruit lancé avec une vitesse nulle (consigne 2)

**Résultat attendu :** avec ``NUMERO = 0`` (vos valeurs seront différentes), 2000 epochs et un learning rate de 0.005

- Sans les murs : $$a = 30.0$$, $$b = -32.1$$ et une erreur presque nulle
- Avec les murs : une erreur moyenne d'environ 71 pixels, et un score de 18.5 %, moins bon que ``suivre_le_fruit`` (55 %)

.. slide::

⚖️ Étape 2 (chapitre 2) : un MLP qui comprend les rebonds
----------------------

La droite échoue dès qu'il y a des murs. De plus, elle utilise la vitesse du fruit, alors qu'un joueur ne voit que des positions à l'écran. Vous allez donc prédire l'arrivée à partir de deux positions : celle du départ, et celle de l'image 5. Une seule position ne dit pas si le fruit va à gauche ou à droite. Avec deux positions, le modèle peut retrouver sa vitesse.

**Partie A : prédire l'arrivée avec un MLP**

**Objectif :** Entraîner un MLP qui prédit le x d'arrivée à partir du x du fruit dans l'image 0 et dans l'image 5.

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée 2000 chutes avec les murs pour l'entraînement et 400 autres pour la validation (section 7.3) : le modèle ne s'entraîne jamais sur ces 400 chutes. Pour chaque chute, tirez ``x0`` et ``vx`` au hasard comme à l'étape 1, puis appelez ``positions = lancer(x0, vx)``. Entrées : ``positions[0][0]`` et ``positions[5][0]``. Sortie à prédire : ``positions[-1][0]``. Rangez les entrées dans un tenseur ``X`` de taille (2000, 2) et les sorties dans un tenseur ``y`` de taille (2000, 1) : une ligne par chute.

.. step::
    2) Standardise les entrées et la sortie, avec la moyenne et l'écart-type des données d'entraînement. Utilisez la même moyenne et le même écart-type pour la validation. Le modèle prédit alors une valeur standardisée : il faudra la reconvertir en pixels aux consignes 4, 5 et 6.

.. step::
    3) Entraîne un MLP avec deux couches cachées de 64 neurones sur les 2000 chutes, et trace la loss.

.. step::
    4) Une fois l'entraînement terminé, calcule l'erreur moyenne en pixels sur les 2000 chutes d'entraînement, puis sur les 400 chutes de validation.

.. step::
    5) Trace les données et la prédiction du MLP, comme pour la droite à l'étape 1. L'arrivée dépend aussi de ``x0`` : pour obtenir une courbe, lancez 200 chutes qui partent toutes de ``x0 = 160``, avec des vitesses régulièrement espacées entre ``-VX_MAX`` et ``VX_MAX``. Affichez le vrai x d'arrivée en fonction de la vitesse dans un nuage de points, puis tracez par-dessus le x d'arrivée prédit par le MLP.

.. step::
    6) Fait jouer le MLP : le panier attend l'image 5, puis va vers l'arrivée prédite. Écrivez une fonction qui reçoit ``jeu`` et renvoie une action : ``1`` (rester sur place) tant que ``jeu.t`` est plus petit que 5, puis l'action donnée par ``aller_vers`` avec l'arrivée prédite. Affichez son score avec ``evaluer`` et enregistrez un GIF avec ``filmer``.

**Questions :**

.. step::
    7) Pourquoi le MLP réussit-il là où la droite échoue ?

.. step::
    8) Comparez les deux erreurs de la consigne 4. Le modèle généralise-t-il ?

.. step::
    9) Combien de paramètres votre MLP a-t-il ? Détaillez le calcul, puis vérifiez-le avec ``torchsummary``.

.. step::
    10) Que se passe-t-il si vous ne standardisez pas la sortie ?

**Astuce :**

.. spoiler::
    .. discoverList::
        1. La standardisation et l'entraînement d'un MLP sont dans la section 6.6 du chapitre 2, le suivi de la loss dans la section 7.1
        2. Le modèle prédit une valeur standardisée : multipliez par l'écart-type et ajoutez la moyenne pour revenir en pixels
        3. Rangez la prédiction dans une fonction ``predire_arrivee(x_0, x_5)`` qui renvoie des pixels : vous en aurez besoin aux étapes 3, 4 et 6
        4. Pour la question 9, installez ``torchsummary`` avec ``uv add torch-summary``. Ensuite, ``from torchsummary import summary`` puis ``summary(mlp, (2,), device="cpu")`` : le 2 est le nombre d'entrées

**Résultat attendu :** avec ``NUMERO = 0``, 2000 epochs, l'optimiseur Adam et un learning rate de 0.005

- Erreur moyenne d'environ 1 pixel sur l'entraînement et sur la validation, score de 100 %
- Pour les chutes qui partent de ``x0 = 160``, la courbe du MLP suit les points, même après les rebonds :

.. image:: projet/mlp_courbe.png
    :alt: Nuage de points du x d'arrivée en fonction de la vitesse de départ, avec la courbe prédite par le MLP
    :align: center
    :width: 600

.. slide::

**Partie B : à quel moment partir ?**

Votre IA attend l'image 5 pour prédire l'arrivée. En partant plus tôt, le panier aurait plus de temps pour se déplacer. En partant plus tard, la prédiction serait-elle meilleure ?

**Consigne :** Écrire un programme qui :

.. step::
    1) Range l'entraînement de la partie A dans une fonction ``entrainer_mlp(k)``, où la deuxième entrée est le x du fruit dans l'image ``k`` au lieu de l'image 5.

.. step::
    2) Entraîne un MLP pour chaque valeur de ``k`` parmi 1, 2, 3, 5, 8, 10, 12, 15 et 20, et garde pour chacun l'erreur moyenne sur 400 chutes de validation.

.. step::
    3) Fait jouer chaque MLP : le panier attend l'image ``k``, puis part.

.. step::
    4) Trace l'erreur moyenne et le score en fonction de ``k``, sur deux graphiques.

**Questions Partie B :**

.. step::
    5) Attendre plus longtemps rend-il la prédiction meilleure ? Expliquez ce que vous observez quand ``k`` est grand.

.. step::
    6) Calculez à la main la dernière image à laquelle le panier peut partir pour gagner, dans le pire des cas. Comparez avec votre graphique.

.. step::
    7) Quelle valeur de ``k`` choisissez-vous ? Le choix serait-il le même si les positions étaient lues dans les images, avec une petite erreur ?

**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. Pour la question 5, cherchez deux lancers qui partent du même endroit avec des vitesses différentes, et qui passent au même endroit à l'image 15
        2. Pour la question 6, il faut trois valeurs de ``jeu.py`` : ``TAILLE``, ``DEMI_PANIER`` et ``VITESSE_PANIER``. Le panier part du milieu de l'écran
        3. Pour gagner, le centre du fruit doit seulement être au-dessus du panier : le panier n'a pas besoin d'être exactement centré

**Résultat attendu de la partie B :** avec ``NUMERO = 0``

- Jusqu'à l'image 5 : erreur moyenne de 1 à 4 pixels, score de 100 %
- Image 8 : erreur moyenne d'environ 9 pixels, score d'environ 95 %
- Image 15 : erreur moyenne d'environ 50 pixels, score d'environ 29 %

.. slide::

⚖️ Étape 3 (chapitre 3) : choisir la bonne action
----------------------

**Partie A : garder le meilleur MLP**

À l'étape 2, vous avez gardé les poids de la dernière epoch. Or la loss ne descend pas toujours régulièrement : elle peut remonter d'un coup, et la dernière epoch n'est pas forcément la meilleure.

**Objectif :** Améliorer l'entraînement du MLP de l'étape 2, puis le sauvegarder pour la suite du projet.

Cette partie utilise deux idées du chapitre 3 :

- **La validation à chaque epoch** (section 3.2) : à la fin de chaque epoch, on calcule la loss sur les données de validation, sans mettre à jour les poids.
- **Les meilleurs poids** (section 3.3) : on garde une copie des poids chaque fois que la validation loss atteint un nouveau minimum.

.. slide::

**Garder les meilleurs poids**

.. code-block:: python

    import copy

    best_val_loss = float('inf')
    for epoch in range(n_epochs):
        ...                                  # une epoch d'entraînement

        with torch.no_grad():                # pas de gradient en validation
            val_loss = criterion(mlp(X_val), y_val).item()   # valeurs standardisées
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(mlp.state_dict())

    mlp.load_state_dict(best_weights)        # on recharge les meilleurs poids

``mlp.state_dict()`` contient tous les poids du modèle. ⚠️ N'oubliez pas ``copy.deepcopy`` : sans cette copie, ``best_weights`` continuerait de changer pendant l'entraînement, et vous garderiez les poids de la dernière epoch.

.. slide::

**Consigne :** Écrire un programme qui :

.. step::
    1) Reprend les données, la standardisation et le MLP de l'étape 2 (partie A), calcule la validation loss à chaque epoch et garde les poids de l'epoch qui a la plus petite validation loss.

.. step::
    2) Trace la train loss et la validation loss, puis calcule l'erreur moyenne en pixels sur la validation.

.. step::
    3) Recommence avec seulement 50 chutes pour l'entraînement, et les mêmes 400 chutes de validation. Créez 50 nouvelles chutes et recalculez les moyennes et les écarts-types sur ces 50 chutes. Tracez ensuite la courbe de chaque MLP sur les chutes qui partent de ``x0 = 160``, comme à la consigne 5 de l'étape 2 (partie A).

.. step::
    4) Fait jouer les deux MLP, comme à l'étape 2, et affiche leurs scores.

.. step::
    5) Sauvegarde le MLP entraîné avec 2000 chutes, ainsi que les moyennes et les écarts-types : sans eux, le modèle est inutilisable. Vous utiliserez ce MLP aux étapes 4, 6 et 7.

    .. code-block:: python

        # Sauvegarder
        torch.save(mlp.state_dict(), "mlp_arrivee.pth")
        torch.save({"X_mean": X_mean, "X_std": X_std,
                    "y_mean": y_mean, "y_std": y_std}, "normalisation.pth")

        # Dans un autre notebook : recréer un MLP avec les mêmes couches, puis charger
        mlp.load_state_dict(torch.load("mlp_arrivee.pth"))
        normalisation = torch.load("normalisation.pth")
        X_mean = normalisation["X_mean"]     # de même pour les trois autres valeurs

**Question :**

.. step::
    6) Comparez les courbes de loss obtenues avec 50 et 2000 chutes. Dans quel cas y a-t-il de l'overfitting, et comment le voyez-vous ? À quels endroits la courbe du MLP entraîné avec 50 chutes s'éloigne-t-elle des points ?

**Résultat attendu de la partie A :** avec ``NUMERO = 0`` et les mêmes réglages qu'à l'étape 2

- 2000 chutes : erreur moyenne d'environ 1 pixel, score de 100 %
- 50 chutes : erreur moyenne d'environ 7 pixels, score de 94 %

.. slide::

**Partie B : imiter le professeur**

Jusqu'ici, votre programme prédit une position, puis une règle écrite à la main déplace le panier. Un modèle peut-il apprendre directement quoi faire, en imitant un bon joueur ?

**Objectif :** Entraîner un modèle de classification à choisir entre gauche, rester et droite, en imitant le professeur.

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée 8000 situations de jeu au hasard. Pour chacune, les 4 entrées sont le déplacement du fruit sur l'axe x depuis l'image précédente, son x, son y et la position du panier. Le label est ``action_professeur(jeu)``. La fonction ci-dessous prépare une situation : elle commence une nouvelle partie, puis place le jeu à une image au hasard et le panier à un endroit au hasard.

    .. code-block:: python

        import random

        def situation_au_hasard(jeu):
            jeu.nouvelle_partie()
            jeu.t = random.randint(1, jeu.duree - 1)
            jeu.panier = random.uniform(DEMI_PANIER, TAILLE - DEMI_PANIER)

        jeu = Jeu(niveau=1, graine=1)
        situation_au_hasard(jeu)
        x, y = jeu.fruit()
        deplacement = x - jeu.fruit(jeu.t - 1)[0]   # depuis l'image précédente

.. step::
    2) Range ces données dans une classe ``SituationsDataset`` qui hérite de ``Dataset``, les sépare en train (70 %), validation (15 %) et test (15 %), et crée les trois ``DataLoader``.

.. step::
    3) Standardise les 4 entrées, avec la moyenne et l'écart-type des données d'entraînement. Sans cela, le déplacement du fruit (16 pixels au maximum) est trop petit à côté des positions, et le modèle l'utilise mal.

.. step::
    4) Entraîne un MLP avec deux couches cachées de 64 neurones, comme à l'étape 2, mais avec 4 entrées et 3 sorties (une par action). Utilisez ``nn.CrossEntropyLoss`` et gardez les poids de l'epoch qui a la plus petite validation loss, comme dans la partie A. Tracez la train loss et la validation loss.

.. step::
    5) Affiche l'accuracy, la précision et le rappel de chaque classe sur le test set, puis la matrice de confusion sous forme d'image (section 6.3).

.. step::
    6) Fait jouer le modèle et affiche son score. Écrivez une fonction qui reçoit ``jeu``, calcule les 4 entrées, les standardise comme à la consigne 3 et renvoie l'action qui a le plus grand score (``argmax``). À l'image 0, elle renvoie ``1`` (rester sur place), car il n'y a pas d'image précédente.

**Questions Partie B :**

.. step::
    7) Pourquoi est-ce un problème de classification, alors que l'étape 2 était une régression ?

.. step::
    8) Combien y a-t-il de situations dans chaque classe ? Quel est le rappel de la classe « rester » ? Expliquez le lien entre les deux.

.. step::
    9) Votre modèle se trompe dans une partie des situations, et pourtant il gagne presque toujours. Comment est-ce possible ?

.. step::
    10) Affichez quelques situations où le modèle se trompe, puis tracez le pourcentage d'erreurs en fonction de la distance entre le panier et le point d'arrivée. Qu'ont ces erreurs en commun ?

**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. Pour la consigne 3, ``random_split`` garde les indices de chaque sous-ensemble : si votre ``Dataset`` range ses entrées dans ``self.X``, les données d'entraînement sont ``dataset.X[train_dataset.indices]``
        2. Pendant une partie, il faut ajouter la dimension du batch avec ``unsqueeze(0)``, et utiliser ``model.eval()`` et ``torch.no_grad()``
        3. Pour les questions 9 et 10, regardez la hauteur du fruit et l'écart entre le panier et le point d'arrivée. Filmez aussi une partie
        4. Pour le graphique de la question 10, créez 3000 nouvelles situations et regroupez-les par distance : de 0 à 10 pixels, de 10 à 20 pixels, etc. Le point d'arrivée est ``jeu.fruit(jeu.duree)[0]``
        5. Pour la matrice de confusion, utilisez ``confusion_matrix`` de ``sklearn.metrics``, puis ``plt.imshow``

**Résultat attendu de la partie B :** avec ``NUMERO = 0``, 40 epochs, un batch size de 64, l'optimiseur Adam et un learning rate de 0.001

- Accuracy de 96 à 97 % sur le test set, et un score de 99 % ou plus

.. slide::

⚖️ Étape 4 (chapitre 4) : lire l'écran
----------------------

À partir de maintenant, votre IA ne reçoit plus les positions : elle doit tout lire dans les images. Au niveau 1, le fruit a toujours la même couleur et le fond ne change jamais. Peut-on s'en sortir sans apprentissage ?

**Objectif :** Trouver le fruit avec sa couleur, puis préparer les images pour le modèle de l'étape 5.

**Partie A : trouver le fruit avec un masque**

**Consigne :** Écrire un programme qui :

.. step::
    1) Affiche une capture d'écran de chaque niveau, puis la forme et les valeurs minimale et maximale de l'image en tableau NumPy et en tenseur PyTorch.

.. step::
    2) Définit une fonction ``trouver_par_couleur(image)`` qui renvoie la position (x, y) du fruit : un masque booléen garde les pixels proches de ``COULEUR_FRUIT``, et la moyenne de leurs coordonnées donne le centre. Pour chaque pixel, additionnez les écarts (en valeur absolue) sur les 3 canaux, et gardez les pixels dont le total est inférieur à 30 (section 4.3).

.. step::
    3) Mesure l'erreur moyenne en pixels sur 200 situations au hasard du niveau 1, puis du niveau 2. Utilisez ``situation_au_hasard`` de l'étape 3 (partie B). L'erreur est la distance entre la position trouvée et ``jeu.fruit()``.

.. step::
    4) Fait jouer cette fonction avec le MLP sauvegardé à l'étape 3 (partie A), aux niveaux 1 et 2. Rechargez d'abord le MLP et la normalisation (étape 3, consigne 5), puis réécrivez ``predire_arrivee(x_0, x_5)`` : elle standardise les deux positions, appelle le MLP et renvoie des pixels.

    .. code-block:: python

        memoire = {}

        def joueur_masque(jeu):
            if jeu.t == 0:
                memoire["x_0"] = trouver_par_couleur(jeu.image())[0]
            if jeu.t < 5:
                return 1
            if jeu.t == 5:
                x_5 = trouver_par_couleur(jeu.image())[0]
                memoire["arrivee"] = predire_arrivee(memoire["x_0"], x_5)
            return aller_vers(memoire["arrivee"], jeu)

        print(evaluer(joueur_masque, niveau=1), evaluer(joueur_masque, niveau=2))

.. slide::

**Partie B : préparer les images pour un modèle**

**Consigne :** Écrire un programme qui :

.. step::
    5) Définit avec ``transforms.Compose`` une transformation qui passe l'image en niveaux de gris, la redimensionne en 64 × 64 et la convertit en tenseur. Calculez ensuite la moyenne et l'écart-type des pixels sur 200 situations du niveau 1, puis ajoutez ``transforms.Normalize`` à la fin de la transformation (section 5.3). Sans cela, certains fruits se confondent presque avec le ciel en niveaux de gris, et le modèle de l'étape 5 les voit mal.

.. step::
    6) Définit une fonction ``deux_images(jeu)`` qui assemble l'image précédente ``jeu.image(jeu.t - 1)`` et l'image actuelle ``jeu.image()`` en un seul tenseur de forme ``[2, 64, 64]``.

.. step::
    7) Crée un batch de 32 situations, affiche sa forme, puis affiche les deux images de quelques situations côte à côte.

**Questions :**

.. step::
    8) Pourquoi le masque marche-t-il au niveau 1 et pas au niveau 2 ? Montrez-le en affichant un masque qui se trompe.

.. step::
    9) Pourquoi faut-il donner deux images au modèle, et pas une seule ?

.. step::
    10) Vous voulez augmenter vos données avec un miroir horizontal. Que devient le label « gauche » ? L'image miroir respecte-t-elle encore la physique de votre jeu ?

**Astuce :**

.. spoiler::
    .. discoverList::
        1. Convertissez le tableau NumPy en ``int`` avant de soustraire deux couleurs : le type ``uint8`` ne connaît pas les nombres négatifs
        2. ``np.where(masque)`` renvoie les lignes puis les colonnes des pixels sélectionnés : attention à ne pas confondre x et y (chapitre 4, section 3.1)
        3. Prévoyez le cas où le masque est vide, par exemple en renvoyant le centre de l'image
        4. ``torch.cat`` assemble deux tenseurs selon la dimension des canaux
        5. Pour la question 10, regardez la valeur de ``VENT`` dans votre jeu

**Résultat attendu :** avec ``NUMERO = 0``

- Niveau 1 : erreur moyenne de moins d'un pixel, score de 100 %
- Niveau 2 : erreur moyenne de 100 à 120 pixels, score d'environ 20 à 25 %

.. slide::

🌶️ Étape 5 (chapitre 5) : un CNN qui joue en regardant l'écran
----------------------

À l'étape 3, le modèle recevait des positions déjà calculées. Cette fois, il reçoit seulement deux captures d'écran et doit choisir l'action tout seul.

**Objectif :** Entraîner un CNN qui choisit entre gauche, rester et droite à partir de deux images.

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée un ``Dataset`` de 8000 situations du niveau 1 : l'entrée est ``deux_images(jeu)`` et le label est ``action_professeur(jeu)``. Séparez-le en train, validation et test comme à l'étape 3. Reprenez ``situation_au_hasard`` (étape 3) et ``deux_images`` (étape 4), avec la même moyenne et le même écart-type. N'ajoutez pas de miroir horizontal : il change la bonne action (étape 4, question 10).

.. step::
    2) Définit un CNN avec trois blocs convolution + ReLU + MaxPool, suivis d'un bloc de classification à 3 sorties. Utilisez 16, 32 et 32 filtres de taille 3 × 3 avec ``padding=1``, puis une couche cachée de 64 neurones.

.. step::
    3) Entraîne le CNN, garde les poids de l'epoch qui a la plus petite validation loss et les sauvegarde dans un fichier. Utilisez ``nn.CrossEntropyLoss`` et tracez la train loss et la validation loss, comme à l'étape 3.

.. step::
    4) Affiche l'accuracy et la matrice de confusion sur le test set.

.. step::
    5) Fait jouer le CNN au niveau 1, puis au niveau 2. Écrivez une fonction qui reçoit ``jeu`` et renvoie ``1`` à l'image 0. Ensuite, elle donne ``deux_images(jeu)`` au CNN et renvoie l'action qui a le plus grand score (``argmax``). Affichez les deux scores et enregistrez un GIF de chaque niveau.

**Questions :**

.. step::
    6) Donnez la forme du tenseur après chaque couche de votre CNN, et le nombre de paramètres de la première convolution. Détaillez les calculs.

.. step::
    7) Combien de paramètres aurait la première couche d'un MLP de 64 neurones qui recevrait ces deux images aplaties ? Comparez avec votre CNN.

.. step::
    8) Comparez l'accuracy du CNN avec celle de l'étape 3. Pourquoi la tâche du CNN est-elle plus difficile ?

.. step::
    9) Que devient le score au niveau 2 ? Expliquez pourquoi, et proposez une solution.

.. step::
    10) Testez d'autres architectures, avec les mêmes données et les mêmes réglages. Changez d'abord le nombre de filtres (par exemple 8, 16 et 16, puis 32, 64 et 64), puis le nombre de blocs de convolution (2, puis 4). Ne changez qu'une seule chose à la fois. Pour chaque CNN, notez le nombre de paramètres, l'accuracy sur le test set et le score au niveau 1. Un CNN qui a plus de paramètres est-il toujours meilleur ?

**Astuce :**

.. spoiler::
    .. discoverList::
        1. Créez toutes les images une seule fois dans ``__init__`` et gardez-les en mémoire : l'entraînement sera beaucoup plus rapide
        2. L'entrée a 2 canaux, donc la première couche est ``nn.Conv2d(2, ...)``
        3. Pendant une partie, il faut ajouter la dimension du batch avec ``unsqueeze(0)``, et utiliser ``model.eval()`` et ``torch.no_grad()``
        4. Dans l'image 0, il n'y a pas d'image précédente : le joueur reste sur place, comme à l'étape 3. Attention, ``jeu.image(-1)`` ne provoque pas d'erreur, mais montre la dernière image de la partie, donc l'arrivée du fruit : ce serait tricher
        5. Pour la question 9, comparez les images vues pendant l'entraînement avec celles du niveau 2
        6. Pour la question 10, la taille d'entrée de la première ``nn.Linear`` dépend du nombre de blocs : chaque ``MaxPool2d(2)`` divise la hauteur et la largeur par 2 (chapitre 5, section 3.4)

**Résultat attendu :** avec ``NUMERO = 0``, 15 epochs, un batch size de 64, l'optimiseur Adam et un learning rate de 0.001

- Accuracy d'environ 93 % sur le test set
- Score de plus de 90 % au niveau 1, et entre 10 et 15 % au niveau 2. Ces scores changent de quelques points à chaque entraînement

.. slide::

**Partie B : un CNN pour les deux niveaux**

Votre CNN échoue au niveau 2, car il n'a jamais vu ces images. Que se passe-t-il si on lui en montre pendant l'entraînement ?

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée un nouveau ``Dataset`` de 8000 situations, la moitié au niveau 1 et l'autre moitié au niveau 2. Cette fois, gardez les images en couleur : l'entrée a donc la forme ``[6, 64, 64]``. Reprenez la transformation de l'étape 4 sans le passage en niveaux de gris. Dans ``Normalize``, donnez une moyenne et un écart-type par canal (R, G, B), calculés sur les images d'entraînement.

.. step::
    2) Entraîne le même CNN qu'à la partie A, en adaptant seulement la première couche.

.. step::
    3) Affiche l'accuracy sur le test set, séparément pour les situations du niveau 1 et celles du niveau 2.

.. step::
    4) Fait jouer ce CNN aux deux niveaux, et compare ses scores avec ceux de la partie A.

**Questions Partie B :**

.. step::
    5) Pourquoi la couleur est-elle plus utile au niveau 2 qu'au niveau 1 ?

.. step::
    6) Le score a-t-il baissé au niveau 1 ? Pourquoi ce niveau reste-t-il plus facile ?

.. step::
    7) Que pourriez-vous changer pour améliorer le score au niveau 2 ? Testez une de vos idées et notez le résultat, même s'il est moins bon.

**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. Créez deux objets ``Jeu``, un par niveau, et prenez une situation dans l'un puis dans l'autre
        2. Pour la consigne 3, gardez aussi le niveau de chaque situation dans votre ``Dataset``
        3. Pour la question 7, vous pouvez changer le nombre de données, le nombre d'epochs, la taille des images ou le nombre de filtres. Ne changez qu'une seule chose à la fois

**Résultat attendu de la partie B :** avec ``NUMERO = 0`` et les mêmes réglages que dans la partie A

- Accuracy d'environ 90 % sur les situations du niveau 1, et entre 70 et 82 % sur celles du niveau 2
- Score entre 80 et 95 % au niveau 1, et entre 25 et 45 % au niveau 2. Ces résultats changent beaucoup d'un entraînement à l'autre

.. slide::

🌶️ Étape 6 (chapitre 6) : gagner au niveau 2
----------------------

Le masque et le CNN de l'étape 5 échouent au niveau 2 : le décor change, les fruits aussi, et il ne faut pas confondre le fruit avec la bombe. La solution : un détecteur qui trouve le fruit dans l'image, puis votre MLP de l'étape 3 (partie A) qui prédit son arrivée.

**Objectif :** Créer un détecteur avec votre propre CNN, le comparer à YOLO et gagner au niveau 2.

**Partie A : votre CNN de détection**

**Consigne :** Écrire un programme qui :

.. step::
    1) Crée un ``Dataset`` de 4000 images du niveau 2, prises dans des situations au hasard (``situation_au_hasard``), en couleur et redimensionnées en 128 × 128. La cible est la boîte du fruit : les 4 dernières valeurs de ``jeu.boites()[0]``. Séparez-le en train, validation et test comme à l'étape 3. Ajoutez ``Normalize``, avec une moyenne et un écart-type par canal calculés sur les images d'entraînement, comme à l'étape 5 (partie B).

.. step::
    2) Définit un CNN qui prédit cette boîte, en adaptant le modèle de la section 6.1 du chapitre 6 à vos images. Vos cibles sont déjà des boîtes normalisées.

.. step::
    3) Entraîne le CNN pendant 60 epochs avec ``nn.MSELoss`` et garde les poids de l'epoch qui a la plus petite validation loss. Tracez la train loss et la validation loss.

.. step::
    4) Calcule sur le test set l'IoU moyen et l'erreur moyenne en pixels sur le centre du fruit. Affichez quelques images avec la vraie boîte et la boîte prédite.

.. step::
    5) Définit ``trouver_cnn(image)``, qui renvoie la position (x, y) du fruit en pixels, et fait jouer votre IA au niveau 2. Rechargez le MLP et ``predire_arrivee`` comme à l'étape 4, puis remplacez ``trouver_par_couleur`` par ``trouver_cnn`` dans ``joueur_masque``.

**Questions Partie A :**

.. step::
    6) Comment votre CNN sait-il qu'il doit ignorer la bombe, alors que personne ne lui a dit ce que c'est ?

.. step::
    7) Que prédirait votre CNN si deux fruits tombaient en même temps ? Testez-le ou expliquez-le.

.. step::
    8) L'IoU moyen est loin de 1, et pourtant l'IA gagne la plupart de ses parties. Pourquoi ?

**Astuce Partie A :**

.. spoiler::
    .. discoverList::
        1. Avec une image de 128 × 128 et 4 MaxPool, calculez la taille de l'entrée de la première couche ``nn.Linear``
        2. La boîte est normalisée entre 0 et 1 : multipliez par ``TAILLE`` pour revenir en pixels
        3. La fonction ``calculate_iou`` est dans la section 6.4 du chapitre 6. Elle attend les coins de la boîte, ``[x1, y1, x2, y2]``, alors que ``jeu.boites()`` et votre CNN donnent le centre et la taille. Convertissez d'abord les deux boîtes : ``x1 = x_center - width / 2``, ``x2 = x_center + width / 2``, et de même pour y
        4. Pour la question 8, comparez l'erreur en pixels avec la taille du fruit, puis avec la largeur du panier

.. slide::

**Partie B : YOLO**

**Consigne :** Écrire un programme qui :

.. step::
    1) Enregistre 300 images du niveau 2 (200 train, 40 validation, 60 test) et leurs labels au format YOLO, avec ``jeu.boites()``. Deux classes : 0 pour le fruit, 1 pour la bombe. Prenez des situations au hasard, comme dans la partie A, et rangez les fichiers ainsi :

    .. code-block:: text

        dataset_jeu/
        ├── dataset.yaml
        ├── images/
        │   ├── train/      # 0.png, 1.png, ...
        │   ├── val/
        │   └── test/
        └── labels/
            ├── train/      # 0.txt, 1.txt, ... : mêmes noms que les images
            ├── val/
            └── test/

.. step::
    2) Crée le fichier de configuration ``dataset.yaml``, puis entraîne YOLO11n pendant 30 epochs avec ``imgsz=320`` et ``batch=16``. Ici, ``train``, ``val`` et ``test`` sont des dossiers, et non des fichiers ``.txt`` comme dans la section 8.2 :

    .. code-block:: yaml

        path: /chemin/absolu/vers/dataset_jeu
        train: images/train
        val: images/val
        test: images/test
        names:
        - fruit
        - bombe

.. step::
    3) Évalue YOLO sur le test set (mAP@0.5 et mAP@0.5:0.95) et affiche quelques détections.

.. step::
    4) Définit ``trouver_yolo(image)``, qui renvoie la position du fruit, et fait jouer votre IA au niveau 2.

.. step::
    5) Compare votre CNN et YOLO dans un tableau : erreur moyenne sur le centre, nombre de paramètres, temps par image, nombre d'images d'entraînement et score.

.. step::
    6) Enregistre ``demo_finale.gif`` avec votre meilleure IA au niveau 2.

**Questions Partie B :**

.. step::
    7) YOLO apprend avec beaucoup moins d'images que votre CNN. Pourquoi y arrive-t-il quand même ?

.. step::
    8) Que sait faire YOLO que votre CNN ne sait pas faire ?

.. step::
    9) Lequel choisiriez-vous pour un jeu qui doit tourner à 60 images par seconde ? Justifiez avec vos mesures.

**Astuce Partie B :**

.. spoiler::
    .. discoverList::
        1. Un fichier ``.txt`` par image, une ligne par objet : ``classe x_center y_center width height`` (chapitre 6, sections 8.1 et 8.2)
        2. ``yolo.predict(image, imgsz=320, verbose=False)`` accepte directement une image PIL
        3. ``resultat = yolo.predict(...)[0]`` contient les détections : ``resultat.boxes.cls`` donne les classes, ``resultat.boxes.conf`` les confiances, et ``resultat.boxes.xywh`` le centre et la taille en pixels. Gardez la détection de classe 0 qui a la plus grande confiance, et prévoyez le cas où YOLO ne trouve aucun fruit
        4. Pour mesurer le temps par image, faites la moyenne sur 200 images. Ne comptez pas le premier appel à chaque modèle : il est plus lent

**Résultat attendu de l'étape 6 :** avec ``NUMERO = 0``, un batch size de 64, l'optimiseur Adam et un learning rate de 0.001 pour votre CNN

- Votre CNN (60 epochs) : IoU moyen entre 0.6 et 0.7, erreur moyenne de 4 à 5 pixels, score entre 85 et 97 % au niveau 2. Ces résultats changent d'un entraînement à l'autre
- YOLO : mAP@0.5 d'environ 0.99, erreur moyenne de moins d'un pixel, score de 100 % au niveau 2

.. slide::

🌶️ Étape 7 (tous les chapitres) : le vent tourne
----------------------

Votre IA a appris à jouer avec le vent de votre jeu. Que se passe-t-il s'il se met à souffler dans l'autre sens ? La gravité et les rebonds ne changent pas. Votre IA gagne-t-elle encore ? Et combien de données faut-il pour l'adapter ?

**Objectif :** Adapter un modèle déjà entraîné à un nouveau jeu, avec peu de données. C'est le principe du *fine-tuning*.

**Consigne :** Écrire un programme qui :

.. step::
    1) Copie votre fichier ``jeu.py`` sous le nom ``jeu_vent.py``, puis inverse le vent dans cette copie. Un fruit lâché sans vitesse sur l'axe x n'arrive plus au même endroit :

    .. code-block:: python

        import shutil
        from jeu import *

        shutil.copy("jeu.py", "jeu_vent.py")
        import jeu_vent
        jeu_vent.VENT = -VENT                # le vent souffle dans l'autre sens

        print(lancer(160, 0)[-1][0])             # x d'arrivée dans votre jeu
        print(jeu_vent.lancer(160, 0)[-1][0])    # x d'arrivée dans le nouveau jeu

.. step::
    2) Fait jouer votre MLP de l'étape 3 (partie A) dans le nouveau jeu, sans le réentraîner. Rechargez-le comme à l'étape 4, et reprenez le joueur de l'étape 2 (partie A, consigne 6). Affichez son erreur moyenne en pixels sur 400 chutes créées avec ``jeu_vent.lancer``, puis son score avec ``jeu_vent.evaluer``. Ces 400 chutes serviront de validation pour toute l'étape.

.. step::
    3) Crée 20 chutes du nouveau jeu et entraîne un **nouveau** MLP avec ces 20 chutes seulement, comme à l'étape 3 (partie A) : 2000 epochs, un learning rate de 0.005, et des moyennes et écarts-types calculés sur ces 20 chutes.

.. step::
    4) Reprend une copie de **votre** MLP et continue son entraînement avec les mêmes 20 chutes : 2000 epochs et un learning rate plus petit (0.001). Gardez les moyennes et les écarts-types de l'étape 3 : les poids de votre MLP ont été appris avec eux.

.. step::
    5) Recommence les consignes 3 et 4 avec 50, puis 200 chutes, et range les erreurs et les scores dans un tableau.

.. step::
    6) Fait jouer au niveau 2 du nouveau jeu votre IA complète de l'étape 6 : votre meilleur détecteur, puis le MLP réentraîné avec 200 chutes. Affichez son score avec ``jeu_vent.evaluer`` et enregistrez un GIF avec ``jeu_vent.filmer``.

**Questions :**

.. step::
    7) Votre MLP perd-il beaucoup de parties sans réentraînement ? Le vent change la vitesse du fruit de moins de 0,2 pixel par image : pourquoi le point d'arrivée change-t-il autant ?

.. step::
    8) Avec 20 chutes, lequel est le meilleur : le nouveau MLP ou le MLP réentraîné ? Pourquoi ?

.. step::
    9) Que devient cet avantage avec 200 chutes ?

.. step::
    10) Faut-il aussi réentraîner le détecteur de l'étape 6 ? Pourquoi ?

**Astuce :**

.. spoiler::
    .. discoverList::
        1. Copiez le modèle avec ``copy.deepcopy(mlp)``, pour ne pas modifier l'original
        2. Comme à l'étape 3, gardez les poids de l'epoch qui a la plus petite validation loss
        3. Dans votre joueur, ``aller_vers`` fonctionne avec les deux jeux
        4. Pour la question 7, la vitesse du fruit change de ``VENT`` à chaque image, et ces changements s'additionnent. Calculez de combien le vent déplace le fruit en 30 images, sans rebond

**Résultat attendu :** avec ``NUMERO = 0`` et le vent inversé

- Sans réentraînement : erreur moyenne d'environ 28 pixels, score d'environ 50 %
- Avec 20 chutes : score entre 40 et 50 % pour le nouveau MLP, et entre 80 et 90 % pour le MLP réentraîné
- Avec 50 chutes : score entre 85 et 97 % pour les deux
- Avec 200 chutes : environ 100 % pour les deux
- IA complète au niveau 2, avec YOLO et le MLP réentraîné : score d'environ 100 %

.. slide::

🏆 Pour aller plus loin
----------------------

Choisissez **une seule** de ces idées et traitez-la dans un notebook à part :

- **Un vent différent à chaque chute :** avant chaque chute, tirez au hasard un vent entre -0.15 et 0.15 (``jeu_vent.VENT = ...``). Un MLP qui reçoit le x du fruit dans les images 0 et 5 prédit-il encore bien l'arrivée ? Que pouvez-vous lui donner en plus pour réduire son erreur ?
- **Moins d'images :** entraînez le CNN de l'étape 6 avec 500 images, avec et sans augmentation de données (chapitre 4), et comparez les scores.
- **Moins de paramètres :** quel est le plus petit CNN qui garde un score de 90 % au niveau 2 ?

.. slide::

📬 À rendre
----------------------

📅 **Date de rendu : vendredi 15 janvier 2027 à 12 h**

📝 **Évaluation** (note finale sur 20) :

- le projet : 4 points, dont 3 points pour les étapes 1 à 7 (obligatoires) et 1 point pour la partie « Pour aller plus loin » ;
- le DS : 16 points.

À déposer sur Moodle, un dépôt par étudiant :

- vos notebooks exécutés, un par étape et un pour la partie « Pour aller plus loin », avec vos résultats et vos réponses aux questions ;
- votre fichier ``jeu.py`` ;
- ``demo_finale.gif``.

.. slide::

🎁 Bonus : jusqu'où irez-vous ?
----------------------

Cette partie est **facultative et n'est pas notée**. Votre IA gagne au niveau 2 ? Voici la suite.

**Les niveaux 3, 4 et 5** sont déjà dans ``jeu.py``. Chacun garde les difficultés du précédent :

- **Niveau 3 :** le vent change à chaque partie.
- **Niveau 4 :** un nuage cache une partie du ciel.
- **Niveau 5 :** le vent change aussi pendant la chute.

.. code-block:: python

    print(evaluer(mon_joueur, niveau=3))
    filmer(mon_joueur, "niveau3.gif", niveau=3)

**À partir du niveau 6, c'est vous qui créez le jeu.** Travaillez dans une copie, ``jeu_bonus.py``, pour garder votre ``jeu.py`` intact. Quelques idées :

- plusieurs fruits à rattraper dans la même partie ;
- des bombes qui tombent seulement de temps en temps ;
- des pièces d'argent qui agrandissent le panier ;
- des objets qui le rétrécissent ;
- des fruits qui ne rapportent pas tous le même nombre de points ;
- des chutes de plus en plus rapides ;
- vos propres idées !

Créez un niveau, puis entraînez une IA qui y gagne.
