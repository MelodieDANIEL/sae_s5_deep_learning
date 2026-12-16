
.. slide::

Chapitre 0 — Installation des paquets et bibliothèques nécessaires pour le cours
================

🎯 Objectifs du Chapitre
----------------------


.. important::

   À la fin de ce chapitre, vous saurez : 
   
   - Créer un environnement virtuel Python avec ``uv``.
   - Installer PyTorch et les bibliothèques associées.
   - Vérifier l'installation de PyTorch.
   - Installer Jupyter Notebook (requis dès le chapitre 1).   

.. slide::

📖 1. Créer un environnement virtuel
----------------------
Pour installer proprement PyTorch et les bibliothèques nécessaires, nous allons d’abord créer un environnement virtuel. 


1.1. Qu'est-ce qu'un environnement virtuel ?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Un environnement virtuel (ou Virtual Environment en anglais) est un dossier isolé dans lequel on peut installer des bibliothèques Python sans interférer avec le reste du système.

En pratique, cela permet :

- d’avoir une version précise des bibliothèques pour un projet donné,
- d’éviter les conflits entre différentes versions de packages,
- de tester des versions spécifiques de bibliothèques sans risque,
- de partager facilement le projet avec d'autres personnes,
- de garantir que le code fonctionne de la même manière sur différentes machines,
- de ne pas polluer l’installation Python globale de votre ordinateur.

C’est une pratique essentielle pour tous les projets en Machine Learning.

.. slide::

1.2. Installer ``uv``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour créer l'environnement virtuel et y installer les bibliothèques, nous utilisons ``uv``, un outil rapide qui s'occupe à la fois de l'environnement et des bibliothèques. Vérifiez d'abord s'il est installé en tapant la commande suivante dans votre terminal :

.. code-block:: bash

   uv --version

- Si un numéro de version s'affiche, ``uv`` est disponible.
- Sinon, installez-le avec la commande suivante (pas besoin de droits administrateur), puis fermez et rouvrez votre terminal :

.. code-block:: bash

   curl -LsSf https://astral.sh/uv/install.sh | sh

.. note::

   💡 **Installer uv avec pip**

   Si la commande précédente ne fonctionne pas, installez ``uv`` avec ``pip``, puis fermez et rouvrez votre terminal :

   .. code-block:: bash

      pip install --user uv

   Si ``pip`` affiche l'erreur ``externally-managed-environment``, ajoutez l'option ``--break-system-packages`` à cette commande. Avec ``--user``, ``uv`` est installé uniquement dans votre dossier personnel, sans modifier le système.

.. warning::

   ⚠️ **Impossible d'installer uv ?**

   Suivez alors la version du chapitre 0 sans ``uv``, qui utilise ``venv`` et ``pip`` :

.. toctree::
    :depth: 1

    chap0_venv

.. slide::

1.3. Créer le projet et son environnement
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Créez le dossier de travail du cours (par exemple ``cours_dl/``), placez-vous dedans, puis créez le projet et son environnement virtuel :

.. code-block:: bash

   mkdir cours_dl
   cd cours_dl
   uv init --bare
   uv venv

- ``uv init --bare`` crée le fichier ``pyproject.toml``, qui garde la liste des bibliothèques du projet.
- ``uv venv`` crée le sous-dossier ``.venv``, qui contient l'environnement virtuel : une version isolée de Python.

.. slide::

1.4. Activer l’environnement virtuel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vous devez ensuite activer l’environnement pour l’utiliser en tapant dans votre terminal, depuis le dossier ``cours_dl/`` :

.. code-block:: bash
    
    source .venv/bin/activate 

Vous saurez que l'environnement est activé lorsque ``(cours_dl)`` apparaîtra au début de votre invite de commande dans le terminal.

.. slide::

1.5. Désactiver l’environnement virtuel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour désactiver l'environnement virtuel, vous pouvez utiliser la commande :

.. code-block:: bash

   deactivate


.. slide::

📖 2. Installation de PyTorch
----------------------
Une fois l’environnement virtuel activé, vous pouvez installer PyTorch et les bibliothèques associées.  Mais avant d’installer PyTorch, faisons un petit point sur ce que la bibliothèque apporte. PyTorch est une bibliothèque Python très utilisée en **deep learning**.  Elle permet de :  

- créer et entraîner facilement des réseaux de neurones,  
- utiliser le GPU (quand il est disponible) pour accélérer les calculs.  

👉 Dans ce cours, PyTorch sera notre outil principal pour manipuler des données et entraîner des modèles.

.. note::

   💡 **CPU, GPU et CUDA en deux mots**

   - Un **CPU** (processeur classique) exécute bien des calculs généraux, mais il est limité pour des calculs massifs.  
   - Un **GPU** (Graphics Processing Unit), initialement conçu pour l’affichage graphique, est capable de réaliser **des milliers de calculs en parallèle** → idéal pour l’entraînement des réseaux de neurones.  
   - **CUDA** est la plateforme de calcul GPU de NVIDIA (pilote et bibliothèques) qui permet à PyTorch de communiquer avec le GPU pour accélérer les calculs.  

   👉 Pas d’inquiétude si vous n’avez pas de GPU : PyTorch fonctionne aussi très bien sur CPU, simplement plus lentement.


.. slide::

2.1. Choisir la version de PyTorch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PyTorch propose différentes versions adaptées à divers systèmes d'exploitation et configurations matérielles (CPU, GPU). Dans ce cours, nous utiliserons la version de PyTorch compatible par défaut avec GPU. Sous Linux, cette version fonctionne sur toutes les machines (avec ou sans GPU). Sous Windows, la version installée par défaut est la version CPU seule : pour utiliser le GPU, passez par l'index ``cuXXX`` de pytorch.org (voir « Supprimer et réinstaller PyTorch avec la bonne version CUDA »).

Dans le terminal, depuis le dossier du projet ``cours_dl/``, tapez :

.. code-block:: bash

   uv add torch torchvision torchaudio

Cela installera :

- **torch** : la bibliothèque principale de PyTorch,
- **torchvision** : des outils pour manipuler des images, modèles pré-entraînés, etc.,
- **torchaudio** : pour les données audios (utile pour d'autres projets).

``uv add`` installe les bibliothèques dans ``.venv`` et les ajoute à la liste du fichier ``pyproject.toml``.

.. warning::

   ⚠️ **Installer d'autres bibliothèques**

   Tout au long du cours, vous installerez de nouvelles bibliothèques avec la commande ``uv add nom_de_la_bibliotheque``, depuis le dossier ``cours_dl/`` ou l'un de ses sous-dossiers. N'utilisez pas ``pip install`` : l'environnement créé par ``uv`` ne contient pas ``pip``, et la bibliothèque serait installée ailleurs.

.. slide::
2.2. Lister les paquets installés
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vous pouvez afficher la liste des bibliothèques installées dans le projet, avec leurs dépendances, grâce à :

.. code-block:: bash

   uv tree

Cela vous permettra de voir les versions exactes de ``torch``, ``torchvision``, etc.

.. slide::
2.3. Vérifier l’installation de PyTorch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Vous pouvez maintenant tester l’installation de PyTorch avec ce petit script Python :

.. code-block:: python

   import torch

   print("Version de PyTorch :", torch.__version__)
   print("CUDA disponible ?  :", torch.cuda.is_available())

- Si l'import fonctionne sans erreur, PyTorch est installé correctement.
- Si ``torch.cuda.is_available()`` renvoie ``False``, il y a trois causes possibles : la machine n'a pas de GPU NVIDIA, le pilote NVIDIA n'est pas installé, ou la version de PyTorch installée est la version CPU seule (dans ce cas, ``torch.version.cuda`` vaut ``None``).

Vous pouvez toujours utiliser PyTorch sur CPU, mais le temps d'entraînement sera plus long notamment pour les modèles complexes.

.. slide::
2.4. Installer les pilotes NVIDIA et CUDA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour utiliser PyTorch avec un GPU, il ne suffit pas d’installer la bibliothèque ``torch``. Votre système doit aussi disposer du pilote NVIDIA, qui permet à PyTorch de dialoguer avec la carte graphique. Les bibliothèques CUDA et cuDNN sont fournies avec PyTorch.

.. note::

   ⚠️ **Remarque importante pour les PC de l’IUT**  

   - Sur les ordinateurs de l’IUT, **cette étape n’est pas à faire** : les pilotes NVIDIA et CUDA sont déjà installés.  
   - Cette partie est uniquement utile si vous voulez installer PyTorch avec GPU **sur votre propre ordinateur personnel** équipé d’une carte graphique NVIDIA compatible.  

.. slide::
2.4.1. Vérifier si les pilotes sont installés
~~~~~~~~~~~~~~~~~~~~~~~
Avant d'installer quoi que ce soit, vérifiez si les pilotes NVIDIA sont déjà installés sur votre système. Vous pouvez utiliser la commande suivante dans un terminal :

.. code-block:: bash

   nvidia-smi

- Si vous voyez un tableau avec des informations sur votre GPU (nom, mémoire, utilisation, version du pilote, version CUDA), cela signifie que les pilotes sont installés et fonctionnent.
- Si la commande est inconnue ou échoue, vous devez installer les pilotes.

.. slide::
2.4.2. Installer les pilotes NVIDIA 
~~~~~~~~~~~~~~~~~~~~~~~

Mettez d’abord à jour la liste des paquets, puis installez les pilotes recommandés :

.. code-block:: bash

   sudo apt update
   sudo apt install nvidia-driver-Numero_de_version

(Le numéro de version peut varier selon votre GPU. Vous pouvez vérifier la version conseillée en tapant ``ubuntu-drivers devices`` dans un terminal. Il sera marqué "recommended" devant le pilote recommandé.)

**Redémarrez votre ordinateur après l’installation des pilotes.**

.. slide::
2.4.3. Installer CUDA et cuDNN
~~~~~~~~~~~~~~~~~~~~~~~

Sous Linux, PyTorch télécharge automatiquement les bons binaires CUDA/cuDNN avec la commande ``uv add torch ...`` (sous Windows, passez par l'index ``cuXXX`` de pytorch.org).  
Il n’est donc **pas obligatoire** d’installer CUDA séparément.

Cependant, si vous souhaitez installer CUDA manuellement (option avancée qu'il vaut mieux éviter), vous pouvez télécharger l’installateur depuis : `https://developer.nvidia.com/cuda-downloads <https://developer.nvidia.com/cuda-downloads>`_

.. slide::
2.4.4. Vérifier l’installation après redémarrage
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Relancez la commande :

.. code-block:: bash

   nvidia-smi

Vous devez voir apparaître les informations sur votre GPU et la version du pilote installée.  
À ce stade, PyTorch pourra utiliser le GPU si installé avec la bonne version CUDA. Pour vous en assurer, vous pouvez relancer le script Python de vérification :

.. code-block:: python

   import torch

   print("Version de PyTorch :", torch.__version__)
   print("CUDA disponible ?  :", torch.cuda.is_available())
Si ``torch.cuda.is_available()`` renvoie ``True``, PyTorch est prêt à utiliser le GPU.

Sinon, supprimez PyTorch et réinstallez-le en vous assurant de choisir la bonne version CUDA. 


.. slide::
2.4.5. Supprimer et réinstaller PyTorch avec la bonne version CUDA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour cela, vous pouvez taper dans un terminal :
.. code-block:: bash

   uv remove torch torchvision torchaudio

Avant de le réinstaller, il est important de vérifier la version de CUDA supportée par votre GPU.  
Pour cela, utilisez la commande suivante :

.. code-block:: bash

   nvidia-smi

- En haut du tableau affiché, **CUDA Version** indique la version **maximale** de CUDA que votre pilote accepte : ce n'est pas une valeur à recopier.  
- Choisissez sur le sélecteur de `pytorch.org <https://pytorch.org/get-started/locally/>`_ la variante ``cuXXX`` la plus récente qui reste inférieure ou égale à cette valeur. Par exemple, si l'en-tête indique ``12.8``, vous pouvez installer PyTorch avec ``cu128`` :

.. code-block:: bash

   uv add torch torchvision torchaudio \
      --index https://download.pytorch.org/whl/cu128

Une fois l’installation terminée, relancez Python et vérifiez :

.. code-block:: python

   import torch

   print("Version de PyTorch :", torch.__version__)
   print("CUDA disponible ?  :", torch.cuda.is_available())
Si ``torch.cuda.is_available()`` renvoie ``True``, PyTorch est prêt à utiliser le GPU.

.. slide::
2.4.6. Erreur CUDA après une mise en veille
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Si vous obtenez l'erreur suivante ``"CUDA initialization: CUDA unknown error - this may be due to an incorrectly set up environment, e.g. changing env variable CUDA_VISIBLE_DEVICES after program start. Setting the available devices to be zero., etc."`` après une mise en veille, il faut taper dans un terminal les commandes suivantes pour résoudre le problème : 

.. code-block:: bash
   sudo rmmod nvidia_uvm
   sudo modprobe nvidia_uvm

.. slide::
2.5. Surveiller l’utilisation du GPU avec ``nvtop``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lorsque l’on entraîne un modèle de deep learning sur GPU, il est souvent utile de **visualiser en temps réel** l’utilisation de la carte graphique (mémoire, charge de calcul, processus en cours).

Pour cela, vous pouvez installer l’outil ``nvtop`` :

.. code-block:: bash

   sudo apt install nvtop

Ensuite, lancez la commande :

.. code-block:: bash

   nvtop

Vous verrez une interface en temps réel indiquant :  

- l’occupation de la mémoire GPU,  
- l’utilisation du GPU par processus,  
- la charge globale.  

👉 C’est l’équivalent de la commande ``top`` mais pour le GPU. Cette commande est très utile pour vérifier que **PyTorch utilise bien votre carte graphique** lors des entraînements.


.. slide::
📖 3. Installer Jupyter Notebook (requis dès le chapitre 1)
----------------------

Pour coder les TPs, vous pouvez utiliser VSCode ou Jupyter Notebook.  Jupyter Notebook est un environnement interactif très utilisé en Python, idéal pour le deep learning. Il permet d’exécuter du code par blocs, de visualiser les résultats immédiatement et de documenter le travail dans le même fichier.

Pour installer Jupyter, placez-vous dans le dossier du projet ``cours_dl/``, puis exécutez la commande suivante :

.. code-block:: bash

   uv add notebook

L’installation inclut ``notebook`` ainsi que tous les outils nécessaires pour exécuter des blocs Python.

.. slide::
3.1. Lancer Jupyter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Créer un dossier pour les notebooks, par exemple ``cours_dl/notebooks/``.
Ensuite, placez-vous dans ce dossier avec la commande ``cd`` :
.. code-block:: bash

   cd cours_dl/notebooks/  

Pour démarrer Jupyter Notebook dans le dossier courant, assurez-vous d'avoir activé l'environnement virtuel, puis tapez :

.. code-block:: bash

   jupyter notebook

- Un navigateur web s’ouvrira automatiquement avec l’interface de Jupyter illustrée par la figure ci-dessous.  
- Si le navigateur ne s’ouvre pas, copiez-collez l’URL affichée dans le terminal dans votre navigateur préféré.


.. center::
    .. image:: images/jupyter_workspace.png
        :alt: Espace de travail Jupyter

.. slide::
3.2. Créer un notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Cliquez sur **New → Python 3** pour créer un nouveau notebook comme illustré par la figure ci-dessous.  

.. center::
    .. image:: images/jupyter_new_file.png
        :alt: Créer un nouveau notebook Jupyter

- Chaque cellule de la figure ci-dessous peut contenir du code Python que vous pouvez exécuter avec ``Shift + Enter``.  

.. center::
    .. image:: images/jupyter_home_page.png
        :alt: Un Jupyter Notebook vide

- Vous pouvez aussi ajouter des cellules Markdown pour documenter vos explications.

.. slide::
3.3. Vérification
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pour vérifier que Jupyter utilise bien votre environnement virtuel avec PyTorch installé, créez une cellule et tapez :

.. code-block:: python

   import torch
   print("Version de PyTorch :", torch.__version__)
   print("CUDA disponible ? :", torch.cuda.is_available())

Si tout est correct, vous devriez voir la version de PyTorch et l'état de CUDA s'afficher sans erreur.

.. center::
    .. image:: images/jupyter_test_ve.png
        :alt: Vérification de l'installation de PyTorch dans Jupyter 


.. slide::
3.4. Renommer le notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Pour renommer le notebook, cliquez sur le nom par défaut (généralement ``Untitled``) en haut à gauche, puis entrez un nouveau nom, par exemple ``test_installation.ipynb``.
Cela vous permettra de garder une trace de vos notebooks et de les organiser facilement.
.. center::
    .. image:: images/jupyter_rename.png
        :alt: Renommer le notebook Jupyter

.. center::
    .. image:: images/jupyter_after_rename.png
        :alt: Après renommage du notebook Jupyter

.. slide::
📖 4. Documentation utile
----------------------

Pour approfondir vos connaissances et trouver des réponses rapides, voici quelques ressources fiables et pertinentes pour ce cours :

4.1. PyTorch
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Documentation officielle : `https://pytorch.org/docs/stable/index.html <https://pytorch.org/docs/stable/index.html>`_
- Tutoriels PyTorch : `https://pytorch.org/tutorials/ <https://pytorch.org/tutorials/>`_
- Guide “Get Started” avec CUDA : `https://pytorch.org/get-started/locally/ <https://pytorch.org/get-started/locally/>`_ 

4.2. Python
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- AOP Python : `https://cgaspard3333.github.io/intro-python/ <https://cgaspard3333.github.io/intro-python/>`_
- Documentation Python : `https://docs.python.org/3/ <https://docs.python.org/3/>`_


4.3. Jupyter Notebook
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Documentation Jupyter : `https://jupyter.org/documentation <https://jupyter.org/documentation>`_
- Tutoriel Jupyter Notebook : 

`https://jupyter-notebook.readthedocs.io/en/stable/examples/Notebook/Notebook%20Basics.html <https://jupyter-notebook.readthedocs.io/en/stable/examples/Notebook/Notebook%20Basics.html>`_

- Commandes utiles et raccourcis : 

`https://jupyter-notebook.readthedocs.io/en/stable/examples/Notebook/Notebook%20Basics.html#keyboard-shortcuts <https://jupyter-notebook.readthedocs.io/en/stable/examples/Notebook/Notebook%20Basics.html#keyboard-shortcuts>`_

4.4. CUDA / NVIDIA
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Vérification des pilotes et CUDA : `https://developer.nvidia.com/cuda-toolkit <https://developer.nvidia.com/cuda-toolkit>`_
- Informations sur les GPU NVIDIA : `https://developer.nvidia.com/cuda-gpus <https://developer.nvidia.com/cuda-gpus>`_
- Guide d'installation de CUDA : `https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html <https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html>`_

4.5. Communauté et forums
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- Stack Overflow (tag ``python``) : `https://stackoverflow.com/questions/tagged/python <https://stackoverflow.com/questions/tagged/python>`_
- PyTorch Forums : `https://discuss.pytorch.org/ <https://discuss.pytorch.org/>`_

Ces liens vous permettront de consulter des exemples, de comprendre les erreurs et de rester à jour sur les dernières fonctionnalités.
