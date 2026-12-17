🏋️ Travaux Pratiques 3
=========================
.. slide::
Sur cette page se trouvent des exercices de TP sur le Chapitre 3. Ils sont classés par niveau de difficulté suivant :
.. discoverList::
    * Facile : 🍀
    * Moyen : ⚖️
    * Difficile : 🌶️

.. note::

   Ce TP utilise trois jeux de données fournis par la bibliothèque ``scikit-learn``. Dans un terminal, depuis le dossier du projet ``cours_dl/``, installez les bibliothèques nécessaires :

   .. code-block:: bash

      uv add scikit-learn pandas matplotlib

   ⚠️ ``scikit-learn`` s'installe sous ce nom, mais s'importe sous le nom ``sklearn``.

.. slide::
🍀 Exercice 1 : Reconnaître l'espèce d'une fleur
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez entraîner un premier modèle de classification sur le jeu de données Iris. Chaque donnée est une fleur, décrite par les mesures de ses sépales et de ses pétales.

**Objectif :** Prédire l'espèce d'une fleur à partir de ses mesures.

On charge les données et on les affiche dans un tableau avec ``pandas`` :

.. code-block:: python

    import pandas as pd
    from sklearn.datasets import load_iris

    iris = load_iris()
    # iris.data : les mesures ; iris.target : le numéro de l'espèce
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['espece'] = [iris.target_names[i] for i in iris.target]
    print(df.head())

**Consigne :** Écrire un programme qui :

.. step::
    1) Convertit les mesures et les numéros d'espèce en tenseurs PyTorch, puis crée un ``DataLoader`` avec des batchs de 8 données mélangées.

.. step::
    2) Crée un MLP avec une couche cachée de 16 neurones et l'activation ``ReLU``. C'est à vous de trouver la taille de l'entrée et celle de la sortie. Juste avant de créer le modèle, fixez la graine avec ``torch.manual_seed(42)``.

.. step::
    3) Entraîne le modèle pendant 50 epochs, avec l'optimiseur Adam et un learning rate de 0.01, et affiche la loss moyenne toutes les 10 epochs.

.. step::
    4) Calcule l'exactitude (*accuracy*) du modèle sur toutes les données. Écrivez le calcul vous-même, puis comparez votre résultat avec la fonction ``accuracy_score`` de sklearn.

.. step::
    5) Affiche la matrice de confusion.

**Questions :**

.. step::
    6) Combien y a-t-il de données ? Par combien de valeurs chaque donnée est-elle décrite ?

.. step::
    7) Combien y a-t-il de classes ? Le jeu de données est-il équilibré ?

.. step::
    8) Quelle fonction de perte avez-vous utilisée, et pourquoi ?

.. step::
    9) Quelles espèces le modèle confond-il ?

.. step::
    10) Cette exactitude permet-elle de savoir si le modèle généralise bien ? Pourquoi ?

**Astuce :**
.. spoiler::
    .. discoverList::
        1. Pour convertir un tableau en tenseur : ``torch.tensor(iris.data, dtype=torch.float32)``. Les numéros de classe, eux, doivent rester des entiers : ``torch.tensor(iris.target)``
        2. ``TensorDataset`` et ``DataLoader`` sont présentés aux sections 2.1 et 2.4 du cours
        3. ``df.shape`` et ``df['espece'].value_counts()`` aident à décrire les données
        4. La classe prédite s'obtient avec ``torch.max`` (section 5.4 du cours)
        5. Pour la matrice de confusion : ``from sklearn.metrics import accuracy_score, confusion_matrix``, puis affichez le résultat avec ``plt.imshow``

**Résultat attendu :**

Le début du tableau affiché par ``df.head()`` contient les mesures des 5 premières fleurs, toutes de l'espèce *setosa*. Pendant l'entraînement, vous devez obtenir des valeurs proches de :

.. code-block:: text

    Epoch 1/50 - Loss: 1.0890
    Epoch 10/50 - Loss: 0.1808
    Epoch 20/50 - Loss: 0.1121
    Epoch 30/50 - Loss: 0.0903
    Epoch 40/50 - Loss: 0.0695
    Epoch 50/50 - Loss: 0.0705
    Exactitude : 97.33 %

et une matrice de confusion similaire à celle-ci :

.. image:: images/tp3/tp3_exo1_confusion.png
    :alt: Matrice de confusion du modèle sur le jeu de données Iris
    :align: center


.. slide::
⚖️ Exercice 2 : Détecter une tumeur maligne
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez entraîner un modèle de classification binaire sur le jeu de données Breast Cancer. Chaque donnée est une tumeur du sein, décrite par des mesures faites sur une image au microscope. Une tumeur est soit maligne (la personne est malade), soit bénigne (la personne est saine).

**Objectif :**

    - Séparer les données en deux ensembles, pour l'entraînement et pour la validation. Avec seulement 569 tumeurs, on se passe ici de jeu de test : les métriques mesurées sur la validation, qui sert aussi à choisir le meilleur modèle, sont donc un peu optimistes (chapitre 2, section 7.3). En pratique, on les mesurerait sur un jeu de test.
    - Garder le meilleur modèle
    - Calculer et interpréter les métriques de classification

On charge les données et on les découpe en deux ensembles :

.. code-block:: python

    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    cancer = load_breast_cancer()
    # Dans ce jeu de données, 0 = maligne et 1 = bénigne.
    # On inverse, pour que la classe positive (1) soit « malade »
    y = 1 - cancer.target

    # 70 % pour l'entraînement, 30 % pour la validation
    X_train, X_val, y_train, y_val = train_test_split(
        cancer.data, y, test_size=0.3, random_state=42)

**Consigne :** Écrire un programme qui :

.. step::
    1) Convertit les quatre tableaux en tenseurs, puis standardise les données avec la moyenne et l'écart-type du jeu d'entraînement.

.. step::
    2) Crée un ``DataLoader`` pour l'entraînement et un autre pour la validation, avec des batchs de 8 données.

.. step::
    3) Crée un MLP avec une couche cachée de 16 neurones et l'activation ``ReLU``, après avoir fixé la graine avec ``torch.manual_seed(42)``.

.. step::
    4) Entraîne le modèle pendant 30 epochs, avec l'optimiseur Adam et un learning rate de 0.001. À chaque epoch, affichez la train loss, la validation loss et la validation accuracy.

.. step::
    5) Sauvegarde le modèle chaque fois que sa validation loss est la plus petite obtenue jusque-là.

.. step::
    6) Trace la train loss et la validation loss sur un même graphique.

.. step::
    7) Recharge le meilleur modèle et calcule, sur le jeu de validation, l'exactitude, la précision, le rappel et le F1-score. Écrivez les calculs vous-même à partir de VP, FP, VN et FN, puis comparez vos résultats avec les fonctions de sklearn.

.. step::
    8) Affiche la matrice de confusion.

.. step::
    9) Recommence l'entraînement avec une fonction de perte qui donne un poids 5 fois plus grand à la classe « malade », puis affiche la nouvelle matrice de confusion.

**Questions :**

.. step::
    10) Combien y a-t-il de données ? Par combien de valeurs chaque donnée est-elle décrite ? Les deux classes sont-elles équilibrées ?

.. step::
    11) Pourquoi calcule-t-on la moyenne et l'écart-type sur le jeu d'entraînement uniquement ?

.. step::
    12) Pourquoi choisit-on le meilleur modèle avec la validation loss, et non avec la train loss ?

.. step::
    13) Imaginez que ce modèle remplace un médecin. Combien de personnes saines seraient traitées inutilement ? Combien de personnes malades ne seraient pas traitées ? Quelle erreur est la plus grave ?

.. step::
    14) Quelle métrique faut-il surveiller en priorité pour ce problème ?

.. step::
    15) Que change la fonction de perte pondérée ? Est-elle utile ici ?

**Astuce :**
.. spoiler::
    .. discoverList::
        1. La standardisation est présentée au chapitre 2 (section 5) : ``X_train.mean(dim=0)`` donne la moyenne de chaque colonne
        2. La boucle d'entraînement avec validation est celle de la section 3.2 du cours, et le calcul de l'exactitude se trouve à la section 6.2
        3. Pour sauvegarder les poids du modèle : ``torch.save(model.state_dict(), 'best_model.pth')``. Pour les recharger : ``model.load_state_dict(torch.load('best_model.pth'))``
        4. Pour compter les vrais positifs : ``((predicted == 1) & (y_val == 1)).sum().item()``. Le principe est le même pour les trois autres cas
        5. Les fonctions de sklearn : ``from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score``
        6. Pour pondérer les classes : ``nn.CrossEntropyLoss(weight=torch.tensor([1.0, 5.0]))``, avec un poids par classe
        7. Pour la question 14, relisez la définition de chaque métrique (section 6.2 du cours) en pensant à l'erreur la plus grave

.. slide::
**Résultat attendu :**

Pendant l'entraînement, vous devez obtenir des valeurs proches de :

.. code-block:: text

    Epoch 1/30 - Train Loss: 0.5535 - Val Loss: 0.3822 - Val Acc: 91.23 %
    Epoch 10/30 - Train Loss: 0.0720 - Val Loss: 0.0539 - Val Acc: 98.25 %
    Epoch 20/30 - Train Loss: 0.0474 - Val Loss: 0.0459 - Val Acc: 98.83 %
    Epoch 30/30 - Train Loss: 0.0334 - Val Loss: 0.0459 - Val Acc: 98.83 %
    Meilleur modèle : epoch 19, val loss = 0.0452

.. image:: images/tp3/tp3_exo2_loss.png
    :alt: Évolution de la train loss et de la validation loss
    :align: center

Avec le meilleur modèle, les métriques sur le jeu de validation sont proches de :

- exactitude : 0.9883
- précision : 0.9841
- rappel : 0.9841
- F1-score : 0.9841

.. slide::
Les matrices de confusion sont similaires à celles-ci, d'abord avec la fonction de perte de départ, puis avec la fonction de perte pondérée :

.. image:: images/tp3/tp3_exo2_confusion.png
    :alt: Matrice de confusion du modèle sur le jeu de validation
    :align: center

.. image:: images/tp3/tp3_exo2_confusion_poids.png
    :alt: Matrice de confusion avec la fonction de perte pondérée
    :align: center


.. slide::
🌶️ Exercice 3 : Reconnaître des chiffres manuscrits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Dans cet exercice, vous allez entraîner un modèle plus profond sur le jeu de données Digits. Chaque donnée est une petite image d'un chiffre écrit à la main. Vous chercherez ensuite à voir comment le réseau sépare les classes.

**Objectif :**

    - Classer des images avec un MLP
    - Visualiser en 2D ce que le réseau a appris
    - Étudier l'influence du learning rate

On charge les données et on les découpe en deux ensembles :

.. code-block:: python

    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    # digits.images : les images ; digits.data : les mêmes images, aplaties
    # Les pixels vont de 0 à 16 : on divise par 16 pour avoir des valeurs entre 0 et 1
    X_train, X_val, y_train, y_val = train_test_split(
        digits.data / 16, digits.target, test_size=0.3, random_state=42)

**Consigne :** Écrire un programme qui :

.. step::
    1) Affiche les 10 premières images, avec leur classe en titre.

.. step::
    2) Crée un ``DataLoader`` pour l'entraînement et un autre pour la validation, avec des batchs de 32 données.

.. step::
    3) Crée un MLP avec trois couches cachées de 128, 64 et 32 neurones, chacune suivie de ``ReLU``, puis une couche de sortie. Sa méthode ``forward`` doit renvoyer deux choses : les logits, et les 32 valeurs calculées juste avant la couche de sortie. Fixez la graine avec ``torch.manual_seed(42)`` avant de créer le modèle.

.. step::
    4) Entraîne le modèle pendant 30 epochs, avec l'optimiseur Adam et un learning rate de 0.001, et garde le meilleur modèle comme dans l'exercice 2.

.. step::
    5) Trace la train loss et la validation loss sur un même graphique.

.. step::
    6) Recharge le meilleur modèle, puis affiche son exactitude et sa matrice de confusion sur le jeu de validation.

.. step::
    7) Réduit à 2 dimensions les 32 valeurs de chaque image de validation avec t-SNE, puis les affiche dans un nuage de points, avec une couleur par classe.

.. step::
    8) Recommence l'entraînement avec un learning rate de 0.0001, puis de 0.1, et compare les résultats.

**Questions :**

.. step::
    9) Combien y a-t-il de données et de classes ? Quelle est la taille d'une image, et combien de valeurs le modèle reçoit-il en entrée ?

.. step::
    10) Quels chiffres le modèle confond-il le plus souvent ? Est-ce étonnant quand on regarde les images ?

.. step::
    11) Le nuage de points est-il cohérent avec la matrice de confusion ?

.. step::
    12) Que se passe-t-il quand le learning rate est trop petit ? Et quand il est trop grand ?

.. step::
    13) Faites varier la taille des batchs, le nombre de couches et le nombre de neurones. Quel réglage a le plus d'effet sur l'exactitude ?

**Astuce :**
.. spoiler::
    .. discoverList::
        1. Pour afficher une image : ``plt.imshow(digits.images[0], cmap='gray')``
        2. Construisez le modèle en deux parties : un ``nn.Sequential`` pour les couches cachées, et un ``nn.Linear`` pour la sortie. Dans ``forward``, terminez par ``return logits, valeurs``
        3. La fonction de perte utilise seulement les logits : ``logits, valeurs = model(x_batch)``, puis ``criterion(logits, y_batch)``
        4. Pour t-SNE : ``from sklearn.manifold import TSNE``, puis ``TSNE(n_components=2, random_state=42).fit_transform(valeurs.numpy())``. Calculez ``valeurs`` avec ``torch.no_grad()``
        5. Pour le nuage de points : ``plt.scatter(points[:, 0], points[:, 1], c=y_val, cmap='tab10')``

.. slide::
**Résultat attendu :**

Les 10 premières images :

.. image:: images/tp3/tp3_exo3_images.png
    :alt: Les 10 premières images du jeu de données Digits
    :align: center

Pendant l'entraînement, vous devez obtenir des valeurs proches de :

.. code-block:: text

    Epoch 1/30 - Train Loss: 2.2333 - Val Loss: 2.0574 - Val Acc: 43.52 %
    Epoch 10/30 - Train Loss: 0.1612 - Val Loss: 0.1809 - Val Acc: 94.81 %
    Epoch 20/30 - Train Loss: 0.0602 - Val Loss: 0.1551 - Val Acc: 96.11 %
    Epoch 30/30 - Train Loss: 0.0349 - Val Loss: 0.1298 - Val Acc: 96.48 %
    Meilleur modèle : epoch 26, val loss = 0.1268

.. image:: images/tp3/tp3_exo3_loss.png
    :alt: Évolution de la train loss et de la validation loss
    :align: center

.. slide::
L'exactitude du meilleur modèle sur le jeu de validation est proche de :

- 97.41 % avec un learning rate de 0.001
- 91.85 % avec un learning rate de 0.0001
- 68.89 % avec un learning rate de 0.1

Avec un learning rate de 0.001, la matrice de confusion est similaire à celle-ci :

.. image:: images/tp3/tp3_exo3_confusion.png
    :alt: Matrice de confusion du modèle sur le jeu de données Digits
    :align: center

.. slide::
et le nuage de points obtenu avec t-SNE à celui-ci (la position des groupes peut changer d'un ordinateur à l'autre) :

.. image:: images/tp3/tp3_exo3_tsne.png
    :alt: Projection 2D avec t-SNE des valeurs calculées par le réseau
    :align: center


.. slide::
**Pour aller plus loin : suivre l'entraînement avec wandb**

La bibliothèque ``wandb`` enregistre vos entraînements et les affiche dans une page web, ce qui est pratique pour comparer plusieurs réglages. Installez-la avec ``uv add wandb`` et créez un compte sur https://wandb.ai/, puis suivez la train loss, la validation loss et la validation accuracy de l'exercice 3 pour chaque learning rate.
