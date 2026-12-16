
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
   - Sauvegarder et recharger les poids d'un modèle.
   - Définir un problème de classification et adapter la sortie du modèle.
   - Évaluer les performances d'un modèle de classification.

.. slide::

📖 1. Entraîner par mini-batchs
----------------------

Au chapitre 2, vous avez entraîné un MLP sur 6 points. Avec si peu de données, on peut tout donner au modèle d'un seul coup, à chaque itération. Mais comment faire avec un million d'images ? Elles ne tiendraient pas toutes en mémoire.

L'idée est de découper les données en petits paquets, les **mini-batchs**, et de mettre à jour les paramètres du modèle après chaque paquet.

🧠 **Rappel** (chapitre 2, section 3.1) : une **epoch** est un passage complet sur toutes les données. Dans ce chapitre, on appelle **itération** une mise à jour des paramètres : avec des mini-batchs, il y a plusieurs itérations par epoch.

.. slide::

1.1. Combien de données pour une mise à jour ?
~~~~~~~~~~~~~~~~~~~

Sur combien de données faut-il calculer la loss avant de mettre à jour les paramètres ? Imaginons un jeu de données de 1000 exemples. Il y a trois possibilités :

- **Toutes les données** : on calcule la loss sur les 1000 exemples, puis on met à jour les paramètres. Cela fait une seule mise à jour par epoch. C'est la méthode des chapitres 1 et 2 : le gradient est précis, mais chaque mise à jour est lente et demande beaucoup de mémoire.
- **Un seul exemple** : on tire un exemple au hasard, on calcule la loss, puis on met à jour les paramètres. Cela fait 1000 mises à jour par epoch. C'est la **descente de gradient stochastique** (SGD de l'anglais *Stochastic Gradient Descent*), « stochastique » signifiant « aléatoire ». Chaque mise à jour est très rapide, mais un seul exemple donne un gradient peu fiable (bruité) : la loss monte et descend au lieu de diminuer régulièrement.
- **Un mini-batch** : on calcule la loss sur un petit groupe d'exemples. Avec des mini-batchs de 100 exemples, cela fait 10 mises à jour par epoch. C'est un bon compromis entre les deux premières méthodes, et c'est la plus utilisée en pratique, avec en général des mini-batchs de 32, 64 ou 128 exemples.

💡 Malgré son nom, l'optimiseur ``torch.optim.SGD`` (chapitre 1, section 18) fonctionne dans les trois cas : il utilise le gradient qui vient d'être calculé, que ce soit sur un exemple, sur un mini-batch ou sur toutes les données.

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

Dans PyTorch, la **première dimension** d'un tenseur d'entrée est, par convention, celle du batch (une couche ``nn.Linear`` accepte aussi une donnée seule, sans dimension de batch, mais la plupart des autres couches l'exigent). Une couche traite toutes les données du batch en même temps :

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

Un jeu de données est une liste d'exemples. Chaque exemple contient une donnée $$x$$ et la **valeur attendue** $$y$$ (*target* en anglais), c'est-à-dire ce que le modèle doit apprendre à prédire. En **régression**, comme dans les exemples ci-dessous, $$y$$ est un nombre réel : un prix, une température, etc. En **classification** (section 4), ce sera le numéro d'une classe.

Dans les deux cas, PyTorch organise les données avec les mêmes outils :

- ``Dataset`` renvoie **un** exemple à la fois : une donnée et sa valeur attendue ;
- ``DataLoader`` regroupe ces exemples en **batchs**, en les mélangeant si on le demande.

2.1. Des tenseurs déjà prêts : ``TensorDataset``
~~~~~~~~~~~~~~~~~~~

Si vos données sont déjà dans des tenseurs, ``TensorDataset`` crée le ``Dataset`` en une ligne :

.. code-block:: python

   import torch
   from torch.utils.data import TensorDataset

   X = torch.randn(1000, 4)         # 1000 données décrites par 4 valeurs
   # valeur attendue : par exemple ici, la somme des 4 valeurs de chaque donnée
   y = X.sum(dim=1)                 # torch.Size([1000])
   y = y.unsqueeze(1)               # torch.Size([1000, 1]) : une valeur par donnée

   dataset = TensorDataset(X, y)
   print(len(dataset))              # 1000

   x0, y0 = dataset[0]              # la donnée n°0 et sa valeur attendue
   print(x0.shape)                  # torch.Size([4])
   print(y0.shape)                  # torch.Size([1]) : un seul nombre à prédire

.. slide::

2.2. Créer sa propre classe ``Dataset``
~~~~~~~~~~~~~~~~~~~

Le plus souvent, les données sont enregistrées dans des fichiers. Dans ce cas, on écrit sa propre classe, qui hérite de ``Dataset`` et qui définit deux méthodes :

- ``__len__`` renvoie le nombre de données ;
- ``__getitem__`` renvoie la donnée n°``idx`` et sa valeur attendue.

Avec l'option ``preload``, toutes les données sont chargées en mémoire (RAM) dès la création, au lieu d'être lues une par une dans les fichiers :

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

1. **Le prétraitement**, pour toutes les données : par exemple standardiser les valeurs (chapitre 2, section 5).
2. **L'augmentation de données**, uniquement pour l'entraînement : modifier chaque donnée au hasard, pour que le modèle voie des versions un peu différentes à chaque epoch. Le modèle apprend ainsi à ne pas dépendre de petites variations, et il généralise mieux.

📌 Voici seulement un premier aperçu, avec un exemple très simple. Les transformations seront étudiées en détail au chapitre 4 (section 5), où vous les appliquerez à des images.

.. code-block:: python

   def ajouter_bruit(x):
       return x + 0.01 * torch.randn_like(x)  # léger bruit aléatoire

   train_dataset = MonDataset(data_paths, targets, transform=ajouter_bruit)
   x1, y1 = train_dataset[1]  # x1 change un peu à chaque appel, pas y1

Exemples d'augmentation :

- pour des tableaux de nombres : ajouter un léger bruit (*jittering*), remplacer une valeur par celle d'une autre donnée (*swap noise*), combiner deux exemples (*mixup*), masquer des colonnes en les remplaçant par 0 ou par leur moyenne ;
- pour des images : rotation, retournement, recadrage, changement de luminosité, effacement d'une zone (*cutout*).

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

💡 **Que se passe-t-il quand le dernier batch est incomplet ?**

- Avec ``drop_last=False`` (valeur par défaut), il est utilisé comme les autres, mais il est plus petit : ici, le dernier batch est de taille [8, 4] au lieu de [32, 4]. Le modèle accepte n'importe quelle taille de batch, donc il n'y a rien à changer dans le code. Toutes les données sont utilisées à chaque epoch, mais la dernière mise à jour repose sur 8 exemples seulement : son gradient est plus bruité.
- Avec ``drop_last=True``, il est ignoré : il reste 31 batchs de 32 données, et 8 données ne sont pas utilisées pendant cette epoch. Avec ``shuffle=True``, ce ne sont pas les mêmes à chaque epoch.

.. slide::

📖 3. Boucle d'entraînement complète
----------------------

3.1. Séparer les données en train, validation et test
~~~~~~~~~~~~~~~~~~~

Le chapitre 2 (section 7.3) explique pourquoi on découpe les données en trois ensembles indépendants : **train** pour entraîner, **validation** pour évaluer à chaque epoch et choisir le modèle, **test** pour mesurer une seule fois les performances finales.

.. warning::

   ⚠️ **Pas d'augmentation pour la validation et le test** : on veut évaluer le modèle sur les vraies données, pas sur des versions modifiées artificiellement.

``random_split`` découpe un dataset au hasard, selon des proportions :

.. code-block:: python

   import torch
   from torch.utils.data import TensorDataset, DataLoader, random_split

   X = torch.randn(1000, 4)
   y = X.sum(dim=1).unsqueeze(1)  # valeur attendue : la somme des 4 valeurs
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
- ``model.eval()`` avant la validation et le test, avec ``torch.no_grad()`` (chapitre 1, section 8.2) : comme les poids ne sont pas mis à jour, il est inutile de calculer les gradients, et on économise du temps et de la mémoire.

.. slide::

3.2. Assembler le tout
~~~~~~~~~~~~~~~~~~~

Nous avons maintenant tous les éléments d'une boucle d'entraînement complète (Figure 1) : des ``Dataset`` découpés en train, validation et test, des ``DataLoader`` qui fournissent les batchs, un modèle, une fonction de perte et un optimiseur.

.. figure:: images/loop.png
   :align: center
   :width: 100%
   :alt: Schéma d'une boucle d'entraînement complète.

   **Figure 1** : Schéma d'une boucle d'entraînement complète. Dans le code ci-dessous, ``torch.Dataset`` est ``torch.utils.data.Dataset`` (ici ``TensorDataset``), ``train_size, val_size`` correspondent à ``proportions``, ``train, val`` à ``train_dataset, val_dataset``, ``batch_train, batch_val`` aux batchs ``x_batch, y_batch``, ``max_epochs`` à ``num_epochs``, et l'objet ``loss`` de la figure à ``criterion``.

.. slide::

Prenons un problème de régression proche de celui du chapitre 2 : retrouver la droite $$y = 2x + 1$$ à partir de points bruités. La première étape consiste à préparer les données, le modèle, la fonction de perte et l'optimiseur :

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

   # Modèle, fonction de perte et optimiseur (chapitre 2)
   model = nn.Sequential(
       nn.Linear(1, 16),
       nn.ReLU(),
       nn.Linear(16, 1),
   )
   criterion = nn.MSELoss()
   optimizer = optim.Adam(model.parameters(), lr=0.01)

.. slide::

Vient ensuite la boucle d'entraînement. À chaque epoch, on enchaîne une phase d'entraînement et une phase de validation. Le test, lui, n'est fait qu'une seule fois, à la fin :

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
               loss = criterion(outputs, y_batch)
               val_loss += loss.item()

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
           outputs = model(x_batch)
           loss = criterion(outputs, y_batch)
           test_loss += loss.item()
   test_loss /= len(test_loader)
   print(f"Test Loss: {test_loss:.4f}")  # environ 0.01 = 0.1², le carré du bruit

💡 Quel modèle garder à la fin ? Celui de l'epoch qui a la plus petite loss de **validation** : la section 3.3 montre comment sauvegarder ses poids. On peut aussi arrêter l'entraînement dès que la loss de validation ne baisse plus : c'est l'early stopping, vu au chapitre 2 (section 7.4).

.. slide::

3.3. Sauvegarder et charger les poids d'un modèle
~~~~~~~~~~~~~~~~~~~

Après l'entraînement, on sauvegarde les poids du modèle dans un fichier, pour pouvoir le réutiliser plus tard sans tout ré-entraîner. Pour garder le meilleur modèle, on sauvegarde ses poids à chaque fois que la loss de validation atteint un nouveau minimum.

.. code-block:: python

   # Dans la boucle de la section 3.2, après la validation : garder le meilleur modèle
   # if val_loss < best_val_loss:
   #     best_val_loss = val_loss
   #     torch.save(model.state_dict(), 'meilleur_modele.pth')

   # Sauvegarder les poids après l'entraînement
   torch.save(model.state_dict(), 'poids.pth')

   # Plus tard : recréer le modèle, puis charger les poids
   model = nn.Sequential(nn.Linear(1, 16), nn.ReLU(), nn.Linear(16, 1))  # même architecture qu'en 3.2
   model.load_state_dict(torch.load('poids.pth'))
   model.eval()    # mode évaluation

``model.state_dict()`` contient tous les poids du modèle. Pour les recharger, il faut recréer un modèle avec exactement les mêmes couches.

.. slide::
3.4. Reprendre un entraînement
~~~~~~~~~~~~~~~~~~~

Pour pouvoir reprendre un entraînement interrompu, on sauvegarde aussi l'état de l'optimiseur et le numéro de l'epoch, dans un dictionnaire :

.. code-block:: python

   # Sauvegarder (par exemple à la fin de chaque epoch)
   torch.save({
       'epoch': epoch,
       'model_state_dict': model.state_dict(),
       'optimizer_state_dict': optimizer.state_dict(),
   }, 'checkpoint.pth')

   # Reprendre l'entraînement
   checkpoint = torch.load('checkpoint.pth')
   model.load_state_dict(checkpoint['model_state_dict'])
   optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
   start_epoch = checkpoint['epoch'] + 1    # reprendre à l'epoch suivante

.. slide::

3.5. La validation croisée
~~~~~~~~~~~~~~~~~~~

Le découpage unique en train, validation et test de la section 3.1 s'appelle la validation **Hold-Out**. En Machine Learning, avec de petits modèles et peu de données, on utilise aussi la **validation croisée** (*cross-validation*) : on entraîne et on évalue le modèle plusieurs fois, sur des découpages différents.

- **K-Fold** : les données sont divisées en K parties (*folds*). À chaque tour, une partie sert à l'évaluation et les K − 1 autres à l'entraînement. On fait K tours, pour que chaque partie serve une fois à l'évaluation.
- **Leave-K-Out (LKO)** : à chaque tour, K exemples sont mis de côté pour l'évaluation et le reste sert à l'entraînement. On change les K exemples à chaque tour.
- **Leave-One-Out (LOO)** : cas particulier de LKO avec K = 1. Il y a autant de tours que d'exemples.

En Deep Learning, ces méthodes sont rarement utilisées : elles demandent d'entraîner le modèle plusieurs fois, ce qui coûte très cher en temps de calcul avec de gros modèles et beaucoup de données. On préfère le Hold-Out.

.. slide::

📖 4. Qu'est-ce que la classification ?
----------------------

Jusqu'à présent, nos modèles prédisaient un nombre : c'est la **régression** (chapitre 1, section 15), où l'on cherche une courbe qui passe au plus près des points. Mais comment reconnaître un chien, un oiseau ou un chat sur une photo ? La réponse n'est plus un nombre, mais une catégorie, que l'on appelle une **classe**. C'est un problème de **classification** : on cherche la ou les frontières qui séparent les classes.

Le modèle ne donne pas directement une classe, mais un **score pour chaque classe**, que l'on transforme en **probabilité** (section 5.3). Par exemple, avec deux classes, il peut prédire 0.8 pour la classe 1 et 0.2 pour la classe 0. On applique ensuite un **seuil** (souvent 0.5) : si la probabilité de la classe 1 dépasse 0.5, la donnée est classée dans la classe 1, sinon dans la classe 0.

On distingue :

- la classification **binaire** : une seule classe vraie parmi deux ;
- la classification **multi-classes** : une seule classe vraie parmi plusieurs ;
- des cas plus avancés, avec plusieurs classes vraies à la fois ou des classes organisées en arbre (section 7).

.. slide::

📖 5. Représenter les classes et adapter la sortie du modèle
----------------------

5.1. Pourquoi ne pas numéroter les classes ?
~~~~~~~~~~~~~~~~~~~

Une première idée serait de numéroter les classes (A : 0, B : 1, C : 2) et de demander au modèle de prédire ce numéro, comme en régression. Cela pose deux problèmes :

- les numéros créent un ordre entre les classes (0 < 1 < 2), alors qu'une classe n'est pas « plus grande » qu'une autre ;
- une prédiction intermédiaire, comme 1.5, n'aurait aucun sens.

5.2. Le One-Hot Encoding
~~~~~~~~~~~~~~~~~~~

Pour calculer la loss, on compare la prédiction à un vecteur **One-Hot** ; mais les étiquettes que l'on donne à PyTorch restent des numéros de classe (section 6.1), la conversion est faite pour nous. Le **One-Hot Encoding** représente chaque classe par un vecteur qui a une case par classe : 1 dans la case de la classe, 0 partout ailleurs. Par exemple, avec les classes « Chien », « Oiseau » et « Chat », un chien devient [1, 0, 0], un oiseau [0, 1, 0] et un chat [0, 0, 1] (Figure 2).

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

Pour un problème de classification, la dernière couche du modèle doit avoir **une sortie par classe** :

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

   # Exemple : reconnaître l'espèce d'une fleur (3 espèces possibles) à partir de
   # 4 mesures (longueur et largeur de ses sépales et de ses pétales)
   model = SimpleClassifMLP(input_dim=4, num_classes=3)
   logits = model(torch.randn(5, 4))  # un batch de 5 fleurs (valeurs au hasard)
   print(logits.shape)                # torch.Size([5, 3])

⚠️ **On n'ajoute pas de softmax à la fin du modèle** : la fonction de perte ``nn.CrossEntropyLoss`` l'applique elle-même (section 6.1). Avec un softmax dans le modèle, il serait appliqué deux fois. Le code s'exécuterait sans erreur, mais le modèle apprendrait moins bien : avec 3 classes, même une prédiction parfaite [0, 1, 0] donnerait une loss de 0.55 au lieu de 0.

.. slide::

**Faire une prédiction**

Une fois le modèle entraîné, tout dépend de ce que l'on cherche :

- **la classe prédite** : c'est celle qui a le plus grand score. Le softmax est inutile, car il ne change pas l'ordre des scores ;
- **les probabilités** : on applique ``torch.softmax`` sur la sortie du modèle.

.. code-block:: python

   # scores donnés par un modèle pour un batch de 5 fleurs : [5, 3]
   logits = torch.tensor([[1.0, 2.0, 0.1],   # fleur 0 : un score par classe
                          [3.0, 0.5, 0.2],   # fleur 1
                          [0.1, 0.4, 2.5],   # fleur 2
                          [0.3, 1.9, 1.0],   # fleur 3
                          [2.2, 1.0, 0.0]])  # fleur 4

   probas = torch.softmax(logits, dim=1)  # softmax sur les 3 classes
   print(probas)
   # tensor([[0.2424, 0.6590, 0.0986],
   #         [0.8750, 0.0718, 0.0532],
   #         [0.0748, 0.1009, 0.8243],
   #         [0.1255, 0.6217, 0.2528],
   #         [0.7082, 0.2133, 0.0785]])
   # la somme des probabilités vaut 1 pour chaque fleur
   print(probas.sum(dim=1))  # tensor([1.0000, 1.0000, 1.0000, 1.0000, 1.0000])

   # torch.max renvoie deux choses pour chaque fleur :
   # le plus grand score, et sa position sur la ligne (0, 1 ou 2)
   scores, predicted = torch.max(logits, dim=1)
   print(scores)     # tensor([2.0000, 3.0000, 2.5000, 1.9000, 2.2000])
   print(predicted)  # tensor([1, 0, 2, 1, 0]) : la position est la classe prédite

Par exemple, pour la fleur 0, le plus grand score est 2.0. Il est en position 1, donc le modèle prédit la classe 1.

⚠️ **Pourquoi** ``dim=1`` **et plus** ``dim=0`` **?** Dans l'exemple de la section 5.3, il n'y avait qu'une seule donnée : ``logits`` était de taille [3], et les 3 classes étaient sur la dimension 0. Avec un batch, ``logits`` est de taille [5, 3] : la dimension 0 correspond aux 5 fleurs, et la dimension 1 aux 3 classes. Comme on compare les classes entre elles, et non les fleurs, on travaille sur la dimension 1.

.. slide::

**Les entrées et la sortie d'un modèle de classification**

La taille d'entrée du modèle est le nombre de valeurs qui décrivent une donnée :

- dans le TP de ce chapitre, une fleur d'iris est décrite par 4 mesures (la longueur et la largeur de ses sépales et de ses pétales), donc ``input_dim=4`` ;
- une image couleur de taille 3×100×100 contient 3 × 100 × 100 = 30 000 valeurs de pixels, donc ``input_dim=30000``.

La valeur attendue, elle, est le numéro de la classe. En classification, on l'appelle l'**étiquette** (*label* en anglais), et c'est elle que renvoie le ``Dataset``. Pour une fleur d'iris, c'est le numéro de son espèce.

Entre les deux, chaque couche transforme les valeurs qu'elle reçoit. Par exemple, ``nn.Linear(4, 16)`` reçoit 4 valeurs par donnée et en calcule 16 nouvelles. Pendant l'entraînement, le réseau apprend à calculer des valeurs de plus en plus utiles pour séparer les classes.

.. slide::

📖 6. Optimiser et évaluer un modèle de classification
----------------------

En classification, on distingue deux types de mesures :

- la **fonction de perte** (loss), utilisée pour l'entraînement : elle doit être dérivable, pour calculer les gradients par rétropropagation (chapitre 1, section 7) ;
- les **métriques d'évaluation** (exactitude, précision…), utilisées pour juger le modèle : elles reposent souvent sur des seuils (par exemple « probabilité > 0.5 »), qui ne sont pas dérivables, mais elles sont plus faciles à interpréter.

6.1. La fonction de perte : l'entropie croisée
~~~~~~~~~~~~~~~~~~~

En classification, la fonction de perte la plus utilisée est l'**entropie croisée** (*Cross-Entropy Loss*). Elle mesure l'écart entre les probabilités prédites et la vérité terrain :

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

⚠️ Les labels sont donnés sous forme de **numéros de classe**, des entiers de type ``int64`` (``torch.long``) : ``nn.CrossEntropyLoss`` fait la conversion en One-Hot elle-même. Avec des entiers ``int32``, elle lève une erreur. (Elle accepte aussi des probabilités en ``float``, mais les numéros de classe sont la forme recommandée.)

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

La classe prédite est celle qui a le plus grand score. On l'obtient avec ``torch.max`` sur la dimension des classes, puis on compte les bonnes prédictions. Voici une boucle complète de classification à 3 classes. Par rapport à la régression de la section 3.2, seuls changent la sortie du modèle (un score par classe), la fonction de perte, la forme des cibles (des numéros de classe, sans ``unsqueeze``) et le calcul de l'exactitude :

.. code-block:: python

   import torch
   import torch.nn as nn
   import torch.optim as optim
   from torch.utils.data import TensorDataset, DataLoader, random_split

   torch.manual_seed(0)

   # Données : 3 classes, 600 points en 2D répartis en trois nuages
   centres = torch.tensor([[0., 0.], [3., 0.], [0., 3.]])
   y = torch.randint(0, 3, (600,))      # numéros de classe (int64), forme [600] : pas de unsqueeze
   X = centres[y] + 0.8 * torch.randn(600, 2)
   dataset = TensorDataset(X, y)
   train_dataset, val_dataset = random_split(
       dataset, [0.8, 0.2], generator=torch.Generator().manual_seed(42))
   train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
   val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

   # Modèle : une sortie (un score) par classe
   model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))
   criterion = nn.CrossEntropyLoss()
   optimizer = optim.Adam(model.parameters(), lr=0.01)

   num_epochs = 10
   for epoch in range(num_epochs):
       # PHASE D'ENTRAÎNEMENT
       model.train()
       for x_batch, y_batch in train_loader:
           outputs = model(x_batch)             # [batch, 3]
           loss = criterion(outputs, y_batch)
           optimizer.zero_grad()
           loss.backward()
           optimizer.step()

       # PHASE DE VALIDATION : loss et exactitude
       model.eval()
       val_loss = 0.0
       correct = 0  # nombre de bonnes prédictions
       total = 0    # nombre de données vues
       with torch.no_grad():
           for x_batch, y_batch in val_loader:
               outputs = model(x_batch)
               loss = criterion(outputs, y_batch)
               val_loss += loss.item()
               # torch.max renvoie le score maximal et sa position sur la dimension 1
               # (les classes) : la position est la classe prédite (score inutile : _)
               _, predicted = torch.max(outputs, 1)
               total += y_batch.size(0)  # taille du batch
               correct += (predicted == y_batch).sum().item()
       val_loss /= len(val_loader)
       val_acc = 100 * correct / total  # exactitude en %
       print(f"Epoch {epoch+1}/{num_epochs} - Val Loss: {val_loss:.4f}"
             f" - Val Acc: {val_acc:.1f} %")

L'exactitude de validation passe d'environ 78 % à la première epoch à environ 98 % à la dixième.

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

Un réseau de classification se découpe souvent en deux parties : des couches qui **transforment la donnée** pour en garder les informations utiles, puis des couches finales qui **calculent un score par classe**. À la sortie de la première partie, juste avant les couches finales, chaque donnée est représentée par une liste de valeurs calculées par le réseau, et les classes sont en général bien séparées.

Pour visualiser ces valeurs, souvent très nombreuses, on les projette en 2D avec un algorithme de réduction de dimension comme **t-SNE** (*t-Distributed Stochastic Neighbor Embedding*), **UMAP** (*Uniform Manifold Approximation and Projection*) ou **PCA** (*Principal Component Analysis*). t-SNE et UMAP conservent surtout les **voisinages** : deux données proches en 2D ont en général des valeurs proches à la sortie de ces couches. Seules ces proximités locales s'interprètent : les distances entre groupes et la taille des groupes n'ont pas de sens. La PCA, elle, garde les directions où les valeurs varient le plus, et peut superposer en 2D des points éloignés. On voit ainsi quelles données le modèle considère comme semblables. Idéalement, les données d'une même classe forment un groupe.

.. slide::

.. figure:: images/tsne.png
   :align: center
   :width: 600px
   :alt: Projection 2D des données

   **Figure 7** : Projection 2D (t-SNE) des valeurs calculées, juste avant les couches finales, par un modèle de classification d'images à 10 classes (CIFAR-10).

Chaque point est une image, colorée selon sa vraie classe. La plupart des classes forment des groupes bien séparés, mais certains groupes se touchent et se mélangent sur leurs bords, comme les chats (*cat*) et les chiens (*dog*), que le modèle confond aussi dans la matrice de confusion (Figure 6).

.. slide::

6.5. Classes déséquilibrées
~~~~~~~~~~~~~~~~~~~

Dans certains jeux de données, une classe est beaucoup plus représentée que les autres : par exemple, dans un jeu de données médical, il y a souvent beaucoup plus de patients en bonne santé que de patients atteints d'une maladie rare. Le modèle risque alors de favoriser la classe majoritaire, qu'il voit plus souvent, et l'exactitude devient trompeuse (section 6.2).

Solutions courantes :

- **Rééchantillonner** : ajouter des exemples des classes minoritaires, en les dupliquant ou en générant des exemples synthétiques (par exemple avec la méthode SMOTE), ou retirer des exemples des classes majoritaires.
- **Pondérer les classes** : donner plus de poids aux classes minoritaires dans la fonction de perte (paramètre ``weight`` de ``nn.CrossEntropyLoss``), pour que leurs erreurs comptent davantage.
- **Choisir des métriques adaptées**, comme le F1-score.

.. slide::

🏋️ Travaux Pratiques 3
--------------------

.. toctree::

    TP_chap3

.. slide::

📚 Pour aller plus loin
----------------------

.. slide::

📖 7. Classification avancée
----------------------

7.1. Classification multi-label
~~~~~~~~~~~~~~~~~~~

En classification **multi-label**, une donnée peut appartenir à plusieurs classes à la fois : par exemple, une image peut contenir un chat **et** un chien. Pour $$K$$ classes, deux approches sont possibles :

- **Une sortie binaire par classe** : pour chaque classe, le modèle prédit deux valeurs (appartient / n'appartient pas), soit une sortie de taille $$(K, 2)$$, et on applique le softmax sur chaque paire.
- **Une seule sortie de taille** $$K$$, une valeur par classe : on applique une **sigmoïde** (chapitre 2, section 2.1), et non un softmax, à chaque valeur, pour obtenir une probabilité par classe. Chaque classe dont la probabilité dépasse un seuil (par exemple 0.5) est prédite. La fonction de perte est alors ``nn.BCEWithLogitsLoss``, qui applique elle-même la sigmoïde.

Les deux approches font le même calcul (le softmax de deux scores est la sigmoïde de leur différence) ; la seconde est plus courante car plus simple. Dans les deux cas, les couches cachées sont partagées par toutes les classes, ce qui permet au modèle d'apprendre des liens entre elles.

.. math::

   sigmoid(z)_i = \frac{1}{1 + e^{-z_i}}

où $$z_i$$ est le score brut (*logit*) de la classe $$i$$.

.. slide::

7.2. Classification hiérarchique
~~~~~~~~~~~~~~~~~~~

En classification **hiérarchique**, les classes sont organisées en arbre : une image est d'abord un « animal », puis un « mammifère », puis un « chien ». Trois approches sont possibles :

- **Une sortie multi-niveau** : une seule couche de sortie de taille $$K_1 + K_2 + ... + K_n$$, où $$K_i$$ est le nombre de classes du niveau $$i$$. On applique un softmax séparément sur la partie de chaque niveau, puis on choisit la classe la plus probable à chaque niveau.
- **Plusieurs sorties**, une par niveau : c'est le même calcul que la sortie multi-niveau, écrit autrement.
- **Un modèle par niveau** : un modèle « animal / non-animal », puis, pour les animaux, un modèle « mammifère / non-mammifère », et ainsi de suite. Cette approche impose la hiérarchie (on ne cherche la race que pour un chien), mais elle demande plusieurs modèles.
