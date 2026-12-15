
.. slide::

Chapitre 3 — Boucle d'apprentissage complète et classification
================

🎯 Objectifs du Chapitre
----------------------


.. important::

   À la fin de ce chapitre, vous saurez :

   - Entraîner un modèle par mini-batchs.
   - Organiser vos données avec ``Dataset`` et ``DataLoader``.
   - Séparer les données en ensembles d'entraînement, de validation et de test.
   - Écrire une boucle d'apprentissage complète avec PyTorch.
   - Définir un problème de classification et adapter la sortie du modèle.
   - Évaluer les performances d'un modèle de classification.

.. slide::

📖 1. Entraîner par mini-batchs
----------------------

Dans les chapitres 1 et 2, chaque itération de la boucle d'entraînement utilisait **toutes** les données d'entraînement : le modèle faisait ses prédictions sur toutes les données, on calculait la loss sur toutes les données, puis on mettait à jour les paramètres une seule fois. Les mots itération, batch et epoch ont été définis au chapitre 2 (section 3.1), mais les données n'ont encore jamais été découpées.

Avec un grand jeu de données (des milliers d'images, par exemple), ce n'est plus possible : les données ne tiennent pas en mémoire. Dans ce chapitre, on apprend donc à découper les données en **mini-batchs** et à mettre à jour les paramètres après chaque mini-batch.

.. slide::

1.1. Combien de données pour une mise à jour ?
~~~~~~~~~~~~~~~~~~~

Avant chaque mise à jour des paramètres, on calcule la loss et son gradient sur une partie plus ou moins grande des données. Prenons 1000 exemples d'entraînement :

- **Toutes les données** : la loss et le gradient sont calculés sur les 1000 exemples, donc il y a 1 mise à jour par epoch. C'est ce qu'on a fait dans les chapitres 1 et 2. Le gradient est précis, mais chaque mise à jour est lente et demande beaucoup de mémoire.
- **Un seul exemple** : la loss et le gradient sont calculés sur un exemple tiré au hasard, donc il y a 1000 mises à jour par epoch. C'est la **descente de gradient stochastique** (*SGD*, de l'anglais *Stochastic Gradient Descent*, stochastique voulant dire aléatoire). Chaque mise à jour est rapide, mais le gradient d'un seul exemple est bruité : la loss évolue de façon irrégulière.
- **Un mini-batch** : la loss et le gradient sont calculés sur un petit groupe d'exemples (typiquement 32, 64 ou 128). Avec des mini-batchs de 100 exemples, il y a 10 mises à jour par epoch. C'est le compromis utilisé en pratique, et ce qu'on fera à partir de maintenant : les mises à jour sont rapides et le gradient est assez stable.

💡 L'optimiseur ``torch.optim.SGD`` (chapitre 1, section 18) porte le nom de la descente de gradient stochastique, mais il ne choisit pas les données : il met à jour les paramètres à partir du gradient qu'on lui donne. Dans les chapitres 1 et 2, c'était le gradient calculé sur toutes les données ; dans ce chapitre, ce sera celui d'un mini-batch.

.. slide::

1.2. Pourquoi les mini-batchs ?
~~~~~~~~~~~~~~~~~~~

**Avantages** :

- **Efficacité** : les GPU calculent sur plusieurs données en parallèle.
- **Bonne estimation du gradient** : le gradient calculé sur un mini-batch est proche de celui calculé sur tout le dataset.
- **Régularisation** : le léger bruit du gradient peut aider à sortir des minima locaux.
- **Mémoire** : seule une partie des données est chargée en mémoire à la fois.

**Choix de la taille** :

- petits batchs (16-32) : gradient plus bruité, convergence plus exploratrice ;
- grands batchs (128-256) : gradient plus stable, convergence plus directe ;
- compromis courant : 32 ou 64.

.. slide::

1.3. La dimension du batch dans PyTorch
~~~~~~~~~~~~~~~~~~~

Dans PyTorch, la **première dimension** d'un tenseur d'entrée est toujours celle du batch. Une couche traite toutes les données du batch en même temps :

.. code-block:: python

   import torch
   import torch.nn as nn

   x = torch.randn(32, 4)  # un batch de 32 données, chacune décrite par 4 valeurs
   fc = nn.Linear(4, 1)    # couche linéaire : 4 entrées, 1 sortie
   y = fc(x)
   print(y.shape)          # torch.Size([32, 1]) : une sortie par donnée du batch

Découper les données en batchs à la main est fastidieux : il faut mélanger les données à chaque epoch et gérer le dernier batch, souvent incomplet. PyTorch le fait pour nous avec ``Dataset`` et ``DataLoader``.

.. slide::

📖 2. Datasets et DataLoaders
----------------------

Dans les sections 2 et 3, on reste sur des problèmes de **régression**, comme aux chapitres 1 et 2 : pour chaque donnée $$x$$, le modèle doit prédire une **valeur attendue** $$y$$ (*target*), qui est un nombre réel. La classification commence à la section 4.

PyTorch sépare deux rôles :

- un ``Dataset`` renvoie **une** donnée et sa valeur attendue à la fois ;
- un ``DataLoader`` regroupe ces données en **batchs**, en les mélangeant si on le demande.

2.1. Des tenseurs déjà prêts : ``TensorDataset``
~~~~~~~~~~~~~~~~~~~

Si vos données sont déjà dans des tenseurs, ``TensorDataset`` crée le ``Dataset`` en une ligne :

.. code-block:: python

   import torch
   from torch.utils.data import TensorDataset

   X = torch.randn(1000, 4)         # 1000 données décrites par 4 valeurs
   # valeur attendue : ici, la somme des 4 valeurs de chaque donnée
   y = X.sum(dim=1, keepdim=True)   # torch.Size([1000, 1])

   dataset = TensorDataset(X, y)
   print(len(dataset))              # 1000

   x0, y0 = dataset[0]              # la donnée n°0 et sa valeur attendue
   print(x0.shape)                  # torch.Size([4])
   print(y0.shape)                  # torch.Size([1]) : un seul nombre à prédire

.. slide::

2.2. Créer sa propre classe ``Dataset``
~~~~~~~~~~~~~~~~~~~

Quand les données sont dans des fichiers, on écrit une classe qui hérite de ``Dataset``. Elle doit définir deux méthodes : ``__len__``, qui renvoie le nombre de données, et ``__getitem__``, qui renvoie la donnée n°``idx`` et sa valeur attendue. L'option ``preload`` permet de charger toutes les données en mémoire (RAM) dès la création, au lieu de lire chaque fichier au moment où on en a besoin :

.. code-block:: python

   import torch
   from torch.utils.data import Dataset

   class MonDataset(Dataset):  # hérite de Dataset
       def __init__(self, data_paths, targets, transform=None, preload=False):
           self.data_paths = data_paths  # liste des chemins vers les fichiers
           self.targets = targets        # valeurs attendues correspondantes
           self.transform = transform    # transformation à appliquer (optionnel)
           self.preload = preload        # True : données en RAM dès la création
           if preload:
               # Avantage : accès plus rapide dans __getitem__ (données déjà en RAM)
               # Inconvénient : consommation mémoire plus importante
               self.data = [torch.load(path) for path in data_paths]

       def __len__(self):  # obligatoire
           return len(self.data_paths)

       def __getitem__(self, idx):  # obligatoire
           if self.preload:
               x = self.data[idx]                    # déjà en RAM
           else:
               x = torch.load(self.data_paths[idx])  # lu sur le disque
           if self.transform:
               x = self.transform(x)
           return x, self.targets[idx]

.. slide::

Pour tester cette classe, on crée d'abord trois petits fichiers de données avec ``torch.save`` :

.. code-block:: python

   # Trois données de 4 valeurs, sauvegardées chacune dans un fichier .pt
   for i in range(3):
       torch.save(torch.randn(4), f'donnee_{i}.pt')

   data_paths = ['donnee_0.pt', 'donnee_1.pt', 'donnee_2.pt']
   targets = torch.tensor([[0.5], [1.2], [-0.3]])  # une valeur attendue par donnée

   mon_dataset = MonDataset(data_paths, targets)
   print(len(mon_dataset))    # 3
   x1, y1 = mon_dataset[1]    # appelle __getitem__(1)
   print(x1.shape, y1)        # torch.Size([4]) tensor([1.2000])

.. slide::

2.3. Le paramètre ``transform``
~~~~~~~~~~~~~~~~~~~

``transform`` est une fonction appliquée à la donnée dans ``__getitem__``, donc **à chaque chargement**. Elle a deux rôles :

1. **Le prétraitement**, pour toutes les données : par exemple standardiser les valeurs (chapitre 2, section 4).
2. **L'augmentation de données**, uniquement pour l'entraînement : modifier chaque donnée au hasard, pour que le modèle voie des versions un peu différentes à chaque epoch. Le modèle apprend ainsi à ne pas dépendre de petites variations, et il généralise mieux.

.. code-block:: python

   def ajouter_bruit(x):
       return x + 0.01 * torch.randn_like(x)  # léger bruit aléatoire

   train_dataset = MonDataset(data_paths, targets, transform=ajouter_bruit)
   x1, y1 = train_dataset[1]  # x1 change un peu à chaque appel, pas y1

Exemples d'augmentation :

- pour des tableaux de nombres : ajouter un léger bruit (*jittering*), remplacer une valeur par celle d'une autre donnée (*swap noise*), combiner deux exemples (*mixup*), masquer des colonnes en les remplaçant par 0 ou par leur moyenne ;
- pour des images : rotation, retournement, recadrage, changement de luminosité, effacement d'une zone (*cutout*). Les transformations d'images sont détaillées au chapitre 4, section 5.

.. slide::

2.4. La classe ``DataLoader``
~~~~~~~~~~~~~~~~~~~

Le ``DataLoader`` prend un ``Dataset`` et fournit les batchs : il découpe et mélange les données, peut les charger en parallèle, et gère le dernier batch incomplet.

.. code-block:: python

   from torch.utils.data import DataLoader

   loader = DataLoader(
       dataset,          # le TensorDataset de 1000 données (section 2.1)
       batch_size=32,    # nombre de données par batch
       # mélange les données à chaque epoch :
       # True pour l'entraînement, False pour la validation et le test
       shuffle=True,
       # nombre de processus qui chargent les données en parallèle
       # (0, par défaut : dans le processus principal ; > 0 : plus rapide)
       num_workers=0,
       # True : ignore le dernier batch s'il est incomplet
       # (ici 1000 = 31 × 32 + 8 : le dernier batch ne contient que 8 données)
       drop_last=False,
   )

   print(len(loader))  # 32 batchs : 31 batchs de 32 données + 1 batch de 8
   for x_batch, y_batch in loader:
       print(x_batch.shape, y_batch.shape)  # torch.Size([32, 4]) torch.Size([32, 1])
       break  # on n'affiche que le premier batch

.. slide::

📖 3. Boucle d'entraînement complète
----------------------

3.1. Séparer les données en train, validation et test
~~~~~~~~~~~~~~~~~~~

Le but d'un modèle n'est pas de retenir par cœur les exemples qu'il a vus, mais de **généraliser** : bien prédire sur des données nouvelles. Par exemple, un modèle de voiture autonome entraîné à reconnaître des piétons en ville et en été doit aussi les reconnaître en hiver, de nuit ou dans une autre ville. On distingue les données *in distribution*, semblables aux données d'entraînement, des données *out of distribution*, différentes de tout ce que le modèle a vu.

Pour vérifier qu'un modèle généralise, on découpe les données en trois ensembles indépendants :

1. **Train** (70-80 %) : pour entraîner le modèle (calcul du gradient et mise à jour des poids).
2. **Validation** (10-15 %) : pour évaluer le modèle à la fin de chaque epoch, sans mettre à jour les poids. Elle sert à détecter le surapprentissage (*overfitting*, voir l'exercice 3 du chapitre 2), à choisir les hyperparamètres (nombre de couches, learning rate…), à décider quand arrêter l'entraînement et à garder le meilleur modèle.
3. **Test** (10-15 %) : pour mesurer une seule fois, à la fin, les performances finales sur des données jamais vues.

.. slide::

.. warning::

   ⚠️ **Ne jamais utiliser le test pendant l'entraînement**, ni pour choisir entre plusieurs modèles (ce choix se fait sur la validation) : sinon, ses résultats sont trop optimistes (fuite de données, *data leakage*).

   ⚠️ **Pas d'augmentation pour la validation et le test** : on veut évaluer le modèle sur les vraies données, pas sur des versions modifiées artificiellement.

   ⚠️ **Standardisation** : la moyenne et l'écart-type se calculent **sur le train uniquement**, puis on applique ces mêmes valeurs à la validation et au test.

``random_split`` découpe un dataset au hasard, selon des proportions :

.. code-block:: python

   import torch
   from torch.utils.data import TensorDataset, DataLoader, random_split

   X = torch.randn(1000, 4)
   y = X.sum(dim=1, keepdim=True)  # valeur attendue : la somme des 4 valeurs
   dataset = TensorDataset(X, y)

   # 70 % train, 15 % validation, 15 % test
   proportions = [0.70, 0.15, 0.15]
   # la graine (seed) donne le même découpage à chaque exécution
   train_dataset, val_dataset, test_dataset = random_split(
       dataset, proportions, generator=torch.Generator().manual_seed(42))
   print(len(train_dataset), len(val_dataset), len(test_dataset))  # 700 150 150

   train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
   val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
   test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

💡 ``random_split`` ne copie pas les données : chaque sous-ensemble garde seulement les indices de ses données.

.. slide::

**Mode entraînement et mode évaluation**

Certaines couches ne se comportent pas de la même façon pendant l'entraînement et pendant l'évaluation. C'est le cas du *dropout* : pendant l'entraînement, il « éteint » au hasard une partie des neurones pour limiter le surapprentissage ; pendant l'évaluation, il ne fait rien. On indique donc au modèle dans quel mode il est :

- ``model.train()`` avant la phase d'entraînement ;
- ``model.eval()`` avant la validation et le test, avec ``torch.no_grad()`` (chapitre 1, section 12.3) : les poids ne sont pas mis à jour, donc inutile de calculer les gradients, ce qui économise du temps et de la mémoire.

.. slide::

3.2. Assembler le tout
~~~~~~~~~~~~~~~~~~~

Nous avons maintenant tous les éléments d'une boucle d'entraînement complète (Figure 1) : des ``Dataset`` découpés en train, validation et test, des ``DataLoader`` qui fournissent les batchs, un modèle, une fonction de coût et un optimiseur.

.. figure:: images/loop.png
   :align: center
   :width: 100%
   :alt: Schéma d'une boucle d'entraînement complète.

   **Figure 1** : Schéma d'une boucle d'entraînement complète.

.. slide::

Voici un exemple complet sur un problème de régression comme au chapitre 2 : retrouver la droite $$y = 2x + 1$$ à partir de points bruités. On prépare d'abord les données, le modèle, la fonction de coût et l'optimiseur :

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.optim as optim
   from torch.utils.data import TensorDataset, DataLoader, random_split

   torch.manual_seed(0)  # pour obtenir les mêmes résultats à chaque exécution

   # Données : 1000 points autour de la droite y = 2x + 1
   X = torch.randn(1000, 1)
   y = 2 * X + 1 + 0.1 * torch.randn(1000, 1)  # bruit gaussien d'écart-type 0.1
   dataset = TensorDataset(X, y)

   # Découpage 70 / 15 / 15 et DataLoaders (section 3.1)
   proportions = [0.70, 0.15, 0.15]
   train_dataset, val_dataset, test_dataset = random_split(
       dataset, proportions, generator=torch.Generator().manual_seed(42))
   train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
   val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
   test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

   # Modèle, fonction de coût et optimiseur (chapitre 2)
   model = nn.Sequential(
       nn.Linear(1, 16),
       nn.ReLU(),
       nn.Linear(16, 1),
   )
   criterion = nn.MSELoss()
   optimizer = optim.Adam(model.parameters(), lr=0.01)

.. slide::

À chaque epoch, on enchaîne une phase d'entraînement et une phase de validation. Le test n'est fait qu'une fois, à la fin :

.. code-block:: python

   num_epochs = 20

   for epoch in range(num_epochs):
       # PHASE D'ENTRAÎNEMENT
       model.train()
       train_loss = 0.0
       for x_batch, y_batch in train_loader:
           outputs = model(x_batch)            # forward
           loss = criterion(outputs, y_batch)
           optimizer.zero_grad()               # backward et mise à jour des poids
           loss.backward()
           optimizer.step()
           train_loss += loss.item()

       # PHASE DE VALIDATION : pas de mise à jour des poids
       model.eval()
       val_loss = 0.0
       with torch.no_grad():
           for x_batch, y_batch in val_loader:
               outputs = model(x_batch)
               val_loss += criterion(outputs, y_batch).item()

       # loss moyenne par batch : somme des loss des batchs / nombre de batchs
       train_loss /= len(train_loader)
       val_loss /= len(val_loader)
       print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {train_loss:.4f}"
             f" - Val Loss: {val_loss:.4f}")

   # TEST FINAL : une seule fois, après l'entraînement
   model.eval()
   test_loss = 0.0
   with torch.no_grad():
       for x_batch, y_batch in test_loader:
           test_loss += criterion(model(x_batch), y_batch).item()
   test_loss /= len(test_loader)
   print(f"Test Loss: {test_loss:.4f}")  # environ 0.01 = 0.1², le carré du bruit

💡 Le meilleur modèle est celui de l'epoch qui a la plus petite loss de **validation** (sauvegarde des poids : chapitre 5, section 5). On peut aussi arrêter l'entraînement quand la loss de validation ne baisse plus (early stopping, chapitre 2, section 7.3).

.. slide::

3.3. La validation croisée
~~~~~~~~~~~~~~~~~~~

Le découpage unique en train, validation et test de la section 3.1 s'appelle la validation **Hold-Out**. En Machine Learning, avec de petits modèles et peu de données, on utilise aussi la **validation croisée** (*cross-validation*) : on entraîne et on évalue le modèle plusieurs fois, sur des découpages différents.

- **K-Fold** : les données sont divisées en K parties (*folds*). À chaque tour, une partie sert à l'évaluation et les K − 1 autres à l'entraînement. On fait K tours, pour que chaque partie serve une fois à l'évaluation.
- **Leave-K-Out (LKO)** : à chaque tour, K exemples sont mis de côté pour l'évaluation et le reste sert à l'entraînement. On change les K exemples à chaque tour.
- **Leave-One-Out (LOO)** : cas particulier de LKO avec K = 1. Il y a autant de tours que d'exemples.

En Deep Learning, ces méthodes sont rarement utilisées : elles demandent d'entraîner le modèle plusieurs fois, ce qui coûte très cher en temps de calcul avec de gros modèles et beaucoup de données. On préfère le Hold-Out.

.. slide::

📖 4. Qu'est-ce que la classification ?
----------------------

En **régression** (chapitre 1, section 15), le modèle prédit une valeur continue : on cherche une courbe qui passe au plus près des points. En **classification**, il prédit une **classe**, c'est-à-dire une catégorie : on cherche la ou les frontières qui séparent les classes.

En réalité, un modèle de classification ne prédit pas directement une classe, mais une **probabilité pour chaque classe**. Par exemple, pour une classification binaire (deux classes), il peut prédire 0.8 pour la classe 1 et 0.2 pour la classe 0. On applique ensuite un **seuil** (souvent 0.5) : si la probabilité de la classe 1 dépasse 0.5, la donnée est classée dans la classe 1, sinon dans la classe 0.

On distingue :

- la classification **binaire** : une seule classe vraie parmi deux ;
- la classification **multi-classes** : une seule classe vraie parmi plusieurs ;
- des cas plus avancés, avec plusieurs classes vraies à la fois ou des classes organisées en arbre (section 7).

.. slide::

📖 5. Représenter les classes et adapter la sortie du modèle
----------------------

5.1. Pourquoi ne pas numéroter les classes ?
~~~~~~~~~~~~~~~~~~~

Pour un problème à 3 classes, on pourrait numéroter les classes (A : 0, B : 1, C : 2) et demander au modèle de prédire ce numéro par régression. Cela pose deux problèmes :

- cela crée un ordre entre les classes (0 < 1 < 2), qui n'a pas de sens : ce sont des catégories, sans hiérarchie ;
- on ne saurait pas interpréter une prédiction intermédiaire comme 1.5.

5.2. Le One-Hot Encoding
~~~~~~~~~~~~~~~~~~~

Le **One-Hot Encoding** représente chaque classe par un vecteur qui a une case par classe : 1 dans la case de la classe, 0 partout ailleurs. Par exemple, avec les classes « Chien », « Oiseau » et « Chat », un chien devient [1, 0, 0], un oiseau [0, 1, 0] et un chat [0, 0, 1] (Figure 2).

.. figure:: images/one_hot.png
   :align: center
   :width: 400px
   :alt: Illustration du One-Hot Encoding

   **Figure 2** : Illustration du One-Hot Encoding.

.. slide::

5.3. Prédire une probabilité par classe : le softmax
~~~~~~~~~~~~~~~~~~~

Le modèle prédit alors une probabilité pour chaque classe, que l'on compare au vecteur One-Hot de la vraie classe, appelé **vérité terrain** (Figure 3) :

.. figure:: images/classif.png
   :align: center
   :width: 400px
   :alt: Illustration d'une classification

   **Figure 3** : Exemple de prédiction d'un modèle de classification.

Ici, le modèle prédit 0.3 pour Chien, 0.6 pour Oiseau et 0.1 pour Chat. La classe prédite est celle qui a la plus grande probabilité : Oiseau.

.. slide::

Pour obtenir des probabilités (positives et de somme 1), on applique la fonction **softmax** aux scores bruts du modèle, appelés **logits** :

.. math::

   softmax(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{K} e^{z_j}}

où $$z$$ est le tenseur de sortie du modèle, $$z_i$$ le score de la classe $$i$$ et $$K$$ le nombre de classes.

.. code-block:: python

   import torch

   logits = torch.tensor([1.0, 2.0, 0.1])  # scores bruts pour 3 classes
   probas = torch.softmax(logits, dim=0)
   print(probas)  # tensor([0.2424, 0.6590, 0.0986]) : positives, de somme 1

.. slide::

5.4. Adapter la couche de sortie du modèle
~~~~~~~~~~~~~~~~~~~

Avec PyTorch, on n'ajoute **pas** de softmax à la fin du modèle : la fonction de coût de classification ``nn.CrossEntropyLoss`` l'applique elle-même (section 6.1). Il suffit que la dernière couche ait **une sortie par classe** :

.. code-block:: python

   import torch
   import torch.nn as nn

   class SimpleClassifMLP(nn.Module):
       def __init__(self, input_dim, num_classes):
           super().__init__()
           self.net = nn.Sequential(
               nn.Linear(input_dim, 16),
               nn.ReLU(),
               nn.Linear(16, num_classes),  # une sortie (un score) par classe
           )

       def forward(self, x):
           return self.net(x)  # logits : [batch, num_classes]

   model = SimpleClassifMLP(input_dim=4, num_classes=3)
   logits = model(torch.randn(5, 4))  # un batch de 5 données de 4 valeurs
   print(logits.shape)                # torch.Size([5, 3])

.. slide::

**Vocabulaire** : les valeurs qui décrivent une donnée sont ses **caractéristiques**, et la classe à prédire est son **étiquette** (*label*). L'étiquette est la valeur attendue d'un problème de classification : le ``Dataset`` renvoie alors un numéro de classe, au lieu d'un nombre réel comme à la section 2. Par exemple, une fleur d'iris (TP de ce chapitre) est décrite par 4 caractéristiques : la longueur et la largeur de ses sépales et de ses pétales.

Pour une image couleur de taille 3×100×100, on a 3 × 100 × 100 = 30 000 valeurs d'entrée. Parler de « caractéristiques » est ici un abus de langage : la donnée est brute, et la valeur d'un pixel seul n'apporte presque rien pour résoudre la tâche.

Chaque couche du réseau transforme les caractéristiques qu'elle reçoit en de nouvelles caractéristiques. Par exemple, ``nn.Linear(N, 128)`` reçoit $$N$$ valeurs par donnée et en produit 128. Les couches cachées construisent ainsi des caractéristiques apprises par le réseau, qui contiennent les informations utiles pour résoudre la tâche.

.. slide::

📖 6. Optimiser et évaluer un modèle de classification
----------------------

En classification, on distingue deux types de mesures :

- la **fonction de coût** (loss), utilisée pour l'entraînement : elle doit être dérivable, pour calculer les gradients par rétropropagation (chapitre 1, section 11) ;
- les **métriques d'évaluation** (exactitude, précision…), utilisées pour juger le modèle : elles reposent souvent sur des seuils (par exemple « probabilité > 0.5 »), qui ne sont pas dérivables, mais elles sont plus faciles à interpréter.

6.1. La fonction de coût : l'entropie croisée
~~~~~~~~~~~~~~~~~~~

En classification, la fonction de coût la plus utilisée est l'**entropie croisée** (*Cross-Entropy Loss*). Elle mesure l'écart entre les probabilités prédites et la vérité terrain :

.. math::

   CrossEntropy(y, \hat{y}) = - \sum_{i=1}^{C} y_i \log(\hat{y}_i)

où $$C$$ est le nombre de classes, $$y_i$$ vaut 1 si $$i$$ est la vraie classe et 0 sinon (One-Hot, section 5.2), et $$\hat{y}_i$$ est la probabilité prédite pour la classe $$i$$. Comme un seul $$y_i$$ vaut 1, la loss vaut $$-\log$$ de la probabilité prédite pour la vraie classe : elle est proche de 0 quand cette probabilité est proche de 1, et grande quand elle est proche de 0.

.. slide::

En PyTorch, ``nn.CrossEntropyLoss`` applique le softmax aux logits puis calcule l'entropie croisée, en une seule étape (c'est plus stable numériquement) :

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.optim as optim

   model = SimpleClassifMLP(input_dim=4, num_classes=3)  # section 5.4
   inputs = torch.randn(5, 4)              # un batch de 5 données
   labels = torch.tensor([0, 2, 1, 0, 2])  # la classe de chaque donnée

   criterion = nn.CrossEntropyLoss()
   optimizer = optim.Adam(model.parameters(), lr=0.001)

   # Une étape d'entraînement, comme dans la boucle de la section 3.2
   model.train()
   outputs = model(inputs)                 # logits : [5, 3]
   loss = criterion(outputs, labels)
   optimizer.zero_grad()
   loss.backward()
   optimizer.step()
   # environ 1.1 au départ : -log(1/3) ≈ 1.1 quand les 3 classes sont équiprobables
   print(loss.item())

⚠️ Les labels sont donnés sous forme de **numéros de classe** (entiers), et non de vecteurs One-Hot : ``nn.CrossEntropyLoss`` fait la conversion elle-même.

.. slide::

6.2. Évaluer les performances d'un modèle de classification
~~~~~~~~~~~~~~~~~~~

On évalue le modèle sur des données qu'il n'a jamais vues (validation ou test). Pour une classification binaire, avec une classe « positive » et une classe « négative », chaque prédiction tombe dans l'un de ces 4 cas (Figure 4) :

- **Vrai Positif (VP)** : le modèle prédit la classe positive, et c'est correct ;
- **Faux Positif (FP)** : le modèle prédit la classe positive, mais c'est faux ;
- **Vrai Négatif (VN)** : le modèle prédit la classe négative, et c'est correct ;
- **Faux Négatif (FN)** : le modèle prédit la classe négative, mais c'est faux.

.. figure:: images/vpfn.png
   :align: center
   :width: 400px
   :alt: Illustration des possibilités d'erreur en classification

   **Figure 4** : Les 4 cas possibles d'une prédiction : Vrai Positif (VP), Faux Positif (FP), Vrai Négatif (VN) et Faux Négatif (FN).

.. slide::

Les principales métriques se calculent à partir de ces 4 cas (Figure 5) :

.. figure:: images/classif_metrics.png
   :align: center
   :width: 800px
   :alt: Mesures de performance en classification

   **Figure 5** : Métriques de classification calculées à partir des Vrais Positifs (VP), Faux Positifs (FP), Vrais Négatifs (VN) et Faux Négatifs (FN).

.. slide::

📈 **Exactitude** (*accuracy*) : proportion de prédictions correctes parmi toutes les prédictions.

- **Intérêt** : simple à comprendre et à calculer.
- **Limite** : trompeuse si les classes sont déséquilibrées (section 6.5). Si 95 % des données sont négatives, un modèle qui prédit toujours « négatif » a une exactitude de 95 %, mais il est inutile.

📈 **Précision** (*precision*) : proportion de vrais positifs parmi les données prédites positives.

- **Objectif** : limiter les faux positifs, utile quand une fausse alerte coûte cher.
- **Limite** : ne tient pas compte des faux négatifs. Pour le dépistage d'une maladie rare, une haute précision limite les fausses alertes, mais le modèle peut manquer de nombreux malades.

📈 **Rappel** (*recall*) : proportion de vrais positifs parmi les données réellement positives.

- **Objectif** : limiter les faux négatifs, utile quand rater un positif coûte cher.
- **Limite** : ne tient pas compte des faux positifs. Pour le dépistage d'une maladie grave, un haut rappel limite les malades manqués, mais le modèle peut donner beaucoup de fausses alertes.

.. slide::

📈 **Taux de faux positifs** (*False Positive Rate*, FPR) : proportion de données négatives prédites positives à tort.

- **Objectif** : limiter les fausses alertes sur la classe négative.
- **Limite** : ne tient pas compte des vrais positifs. Pour détecter des fraudes bancaires, un FPR faible évite de bloquer à tort des clients honnêtes, mais ne dit pas combien de fraudes sont détectées.

📈 **F1-score** : moyenne harmonique de la précision et du rappel.

- **Objectif** : trouver un équilibre entre précision et rappel, en particulier quand les classes sont déséquilibrées.
- **Limite** : ne distingue pas les faux positifs des faux négatifs. Pour un système de recommandation, un F1-score élevé indique que le modèle recommande des éléments pertinents tout en limitant les recommandations inutiles.

.. slide::

**Calculer l'exactitude pendant la validation**

La classe prédite est celle qui a le plus grand score. On l'obtient avec ``torch.max`` sur la dimension des classes, puis on compte les bonnes prédictions. Dans la boucle de la section 3.2, la phase de validation devient :

.. code-block:: python

   model.eval()
   val_loss = 0.0
   correct = 0  # nombre de bonnes prédictions
   total = 0    # nombre de données vues
   with torch.no_grad():
       for x_batch, y_batch in val_loader:
           outputs = model(x_batch)  # [batch, num_classes]
           val_loss += criterion(outputs, y_batch).item()
           # torch.max renvoie le score maximal et sa position sur la dimension 1
           # (les classes) : la position est la classe prédite (score inutile : _)
           _, predicted = torch.max(outputs, 1)
           total += y_batch.size(0)  # taille du batch
           correct += (predicted == y_batch).sum().item()
   val_loss /= len(val_loader)
   val_acc = 100 * correct / total  # exactitude en %

.. slide::

6.3. La matrice de confusion
~~~~~~~~~~~~~~~~~~~

Les cas VP, FP, VN et FN sont définis pour deux classes. Avec plus de deux classes, on utilise l'approche **un contre tous** (*one-vs-all*) : pour chaque classe, on considère cette classe comme positive et toutes les autres comme négatives, puis on calcule les métriques de cette classe.

Pour voir d'un coup d'œil les performances sur toutes les classes, on utilise la **matrice de confusion** : un tableau qui compte, pour chaque classe réelle, combien de données ont été prédites dans chaque classe (Figure 6).

.. slide::

.. figure:: images/cm.png
   :align: center
   :width: 600px
   :alt: Matrice de confusion

   **Figure 6** : Matrice de confusion d'un modèle de classification d'images à 10 classes (CIFAR-10), sur un jeu de test équilibré de 1000 images par classe.

Chaque ligne correspond à une classe réelle (vérité terrain) et chaque colonne à une classe prédite. La diagonale, du coin en haut à gauche au coin en bas à droite, compte les données bien classées ; les autres cases comptent les erreurs. Par exemple, 337 images de chats (*cat*) ont été classées comme des chiens (*dog*), alors que seulement 27 chiens ont été classés comme des chats. La matrice montre ainsi les classes que le modèle confond, et donc ce qu'il faut améliorer.

⚠️ Avec des classes déséquilibrées, les couleurs sont dominées par les classes majoritaires : les erreurs sur une classe rare, qui n'a que quelques données, sont alors peu visibles.

.. slide::

6.4. Projeter les données en 2D
~~~~~~~~~~~~~~~~~~~

Un réseau de classification se découpe souvent en deux parties : des couches qui **extraient des caractéristiques** de la donnée, puis des couches finales qui **résolvent la tâche** en réduisant le nombre de valeurs jusqu'au nombre de classes. C'est à la sortie de la première partie, juste avant les couches finales, que les classes sont le mieux séparées.

Pour visualiser ces caractéristiques, on les projette en 2D avec un algorithme de réduction de dimension comme **t-SNE** (*t-Distributed Stochastic Neighbor Embedding*), **UMAP** (*Uniform Manifold Approximation and Projection*) ou **PCA** (*Principal Component Analysis*). Ces algorithmes conservent les distances, jusqu'à une certaine limite : deux données proches en 2D sont aussi proches dans l'espace des caractéristiques. On voit ainsi quelles données le modèle considère comme semblables. Idéalement, les données d'une même classe forment un groupe.

.. slide::

.. figure:: images/tsne.png
   :align: center
   :width: 600px
   :alt: Projection 2D des données

   **Figure 7** : Projection 2D (t-SNE) des caractéristiques extraites par un modèle de classification d'images à 10 classes (CIFAR-10).

Chaque point est une image, colorée selon sa vraie classe. La plupart des classes forment des groupes bien séparés, mais certains groupes se touchent et se mélangent sur leurs bords, comme les chats (*cat*) et les chiens (*dog*), que le modèle confond aussi dans la matrice de confusion (Figure 6).

.. slide::

6.5. Classes déséquilibrées
~~~~~~~~~~~~~~~~~~~

Dans certains jeux de données, une classe est beaucoup plus représentée que les autres : par exemple, dans un jeu de données médical, il y a souvent beaucoup plus de patients en bonne santé que de patients atteints d'une maladie rare. Le modèle risque alors de favoriser la classe majoritaire, qu'il voit plus souvent, et l'exactitude devient trompeuse (section 6.2).

Solutions courantes :

- **Rééchantillonner** : ajouter des exemples des classes minoritaires, en les dupliquant ou en générant des exemples synthétiques (par exemple avec la méthode SMOTE), ou retirer des exemples des classes majoritaires.
- **Pondérer les classes** : donner plus de poids aux classes minoritaires dans la fonction de coût (paramètre ``weight`` de ``nn.CrossEntropyLoss``), pour que leurs erreurs comptent davantage.
- **Choisir des métriques adaptées**, comme le F1-score.

.. slide::

📖 7. Classification avancée
----------------------

7.1. Classification multi-label
~~~~~~~~~~~~~~~~~~~

En classification **multi-label**, une donnée peut appartenir à plusieurs classes à la fois : par exemple, une image peut contenir un chat **et** un chien. Pour $$K$$ classes, deux approches sont possibles :

- **Une sortie binaire par classe** : pour chaque classe, le modèle prédit deux valeurs (appartient / n'appartient pas), soit une sortie de taille $$(K, 2)$$, et on applique le softmax sur chaque paire. C'est simple, mais chaque classe est prédite séparément, sans tenir compte des liens entre les classes.
- **Une seule sortie de taille** $$K$$, une valeur par classe : on applique une **sigmoïde** (chapitre 2, section 2.1), et non un softmax, à chaque valeur, pour obtenir des probabilités indépendantes. Chaque classe dont la probabilité dépasse un seuil (par exemple 0.5) est prédite. Le modèle peut ainsi apprendre des combinaisons de classes.

.. math::

   sigmoid(z)_i = \frac{1}{1 + e^{-z_i}}

où $$z_i$$ est le score brut (*logit*) de la classe $$i$$.

.. slide::

7.2. Classification hiérarchique
~~~~~~~~~~~~~~~~~~~

En classification **hiérarchique**, les classes sont organisées en arbre : une image est d'abord un « animal », puis un « mammifère », puis un « chien ». Trois approches sont possibles :

- **Une sortie multi-niveau** : une seule couche de sortie de taille $$K_1 + K_2 + ... + K_n$$, où $$K_i$$ est le nombre de classes du niveau $$i$$. On applique un softmax séparément sur la partie de chaque niveau, puis on choisit la classe la plus probable à chaque niveau.
- **Plusieurs sorties**, une par niveau : c'est plus simple à mettre en œuvre, mais les liens entre les niveaux ne sont pas pris en compte.
- **Un modèle par niveau** : un modèle « animal / non-animal », puis, pour les animaux, un modèle « mammifère / non-mammifère », et ainsi de suite. Cette approche respecte les liens entre les classes, mais elle est plus complexe à mettre en œuvre.

.. slide::

🏋️ Travaux Pratiques
--------------------

.. toctree::

    TP_chap3
