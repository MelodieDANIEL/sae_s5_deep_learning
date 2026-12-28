"""
Attrape-fruits : le jeu du projet.

Un fruit tombe en rebondissant sur les murs. Le panier doit être dessous à l'arrivée.
Au niveau 2, une bombe tombe en même temps et le décor change à chaque partie.
Niveaux bonus (chacun garde les difficultés du précédent) :
3 : le vent change à chaque partie ; 4 : un nuage cache une partie du ciel ;
5 : le vent change aussi pendant la chute.

Seule ligne à modifier : NUMERO (le numéro donné par votre enseignant).
Après l'avoir modifiée, redémarrez le noyau (kernel) des notebooks déjà ouverts.
"""
import numpy as np
from PIL import Image, ImageDraw

NUMERO = 0  # <-- votre numéro : il change la physique et le fruit de votre jeu

# ----- Physique de votre jeu (en pixels et en images) -----
_hasard = np.random.default_rng(NUMERO)
GRAVITE = _hasard.uniform(0.5, 0.7)    # ajoutée à la vitesse verticale à chaque image
VENT = _hasard.uniform(-0.15, 0.15)    # ajouté à la vitesse horizontale à chaque image
VENT = float(np.copysign(max(abs(VENT), 0.05), VENT))   # jamais de vent presque nul
REBOND = _hasard.uniform(0.85, 1.0)    # part de la vitesse gardée après un rebond

# ----- Dimensions -----
TAILLE = 320          # l'image fait 320 x 320 pixels
RAYON = 12            # rayon du fruit et de la bombe
Y_DEPART = 20         # hauteur de départ
Y_PANIER = 300        # hauteur du panier
DEMI_PANIER = 22      # moitié de la largeur du panier
VITESSE_PANIER = 6    # déplacement du panier à chaque image
VX_MAX = 16           # vitesse horizontale maximale au départ

# 8 couleurs RGB possibles pour le fruit :
# rouge, orange, jaune, violet, rose, blanc, bleu, turquoise
FRUITS = [(210, 40, 40), (240, 140, 20), (235, 215, 40), (150, 60, 170),
          (240, 110, 180), (245, 245, 245), (40, 70, 200), (20, 170, 170)]
COULEUR_FRUIT = FRUITS[NUMERO % len(FRUITS)]
COULEUR_BOMBE = (30, 30, 30)


def lancer(x0, vx, murs=True, vents=None):
    """Renvoie la liste des positions (x, y) du centre de l'objet, une par image.
    vents : le vent de chaque image (par défaut, toujours VENT)."""
    x, y, vy = x0, Y_DEPART, 0
    positions = [(x, y)]
    while y < Y_PANIER:
        vx += VENT if vents is None else vents[len(positions) - 1]
        vy += GRAVITE
        x += vx
        y = min(y + vy, Y_PANIER)
        if murs and x < RAYON:                    # mur de gauche
            x, vx = 2 * RAYON - x, -REBOND * vx
        if murs and x > TAILLE - RAYON:           # mur de droite
            x, vx = 2 * (TAILLE - RAYON) - x, -REBOND * vx
        positions.append((x, y))
    return positions


class Jeu:
    """
    Une partie = une chute. Attributs utiles :
    - t : numéro de l'image actuelle (0 au départ)
    - duree : numéro de la dernière image
    - panier : position x du centre du panier
    - vx0 : vitesse horizontale du fruit au départ
    """

    def __init__(self, niveau=1, graine=None):
        self.niveau = niveau
        self.hasard = np.random.default_rng(graine)
        self.nouvelle_partie()

    def nouvelle_partie(self):
        self.t = 0
        self.panier = TAILLE / 2
        self._vents = self._tirer_vents() if self.niveau >= 3 else None
        self.vx0, self._fruit = self._lancer_au_hasard()
        self.duree = len(self._fruit) - 1
        self._bombe = None
        self._couleur = COULEUR_FRUIT
        if self.niveau >= 2:
            self._couleur = FRUITS[self.hasard.integers(len(FRUITS))]
            # La bombe arrive toujours assez loin du fruit pour pouvoir l'éviter
            while (self._bombe is None
                   or abs(self._bombe[-1][0] - self._fruit[-1][0]) < 4 * DEMI_PANIER):
                self._bombe = self._lancer_au_hasard()[1]
        self._nuage = None
        if self.niveau >= 4:   # haut et bas du nuage
            haut = self.hasard.uniform(5, 60)
            self._nuage = (haut, haut + 50)
        self._fond = self._dessiner_fond()

    def _lancer_au_hasard(self):
        x0 = self.hasard.uniform(100, TAILLE - 100)
        vx = self.hasard.uniform(-VX_MAX, VX_MAX)
        return vx, lancer(x0, vx, vents=self._vents)

    def _tirer_vents(self):
        """Le vent de chaque image : constant au niveau 3, avec une rafale au niveau 5."""
        vents = np.full(100, self.hasard.uniform(-0.15, 0.15))
        if self.niveau >= 5:
            vents[self.hasard.integers(8, 13):] = self.hasard.uniform(-0.15, 0.15)
        return vents

    def fruit(self, t=None):
        """Position (x, y) du fruit dans l'image t (par défaut : l'image actuelle)."""
        return self._fruit[self.t if t is None else t]

    def avancer(self, action):
        """Passe à l'image suivante. action : 0 = gauche, 1 = rester, 2 = droite."""
        x = self.panier + (action - 1) * VITESSE_PANIER
        self.panier = min(max(x, DEMI_PANIER), TAILLE - DEMI_PANIER)
        self.t += 1

    def finie(self):
        return self.t >= self.duree

    def gagnee(self):
        """True si le fruit est arrivé dans le panier, sans la bombe."""
        def dans_le_panier(positions):
            return abs(positions[-1][0] - self.panier) <= DEMI_PANIER
        return (self.finie() and dans_le_panier(self._fruit)
                and not (self._bombe and dans_le_panier(self._bombe)))

    def boites(self):
        """Boîtes au format YOLO : [(classe, x_center, y_center, width, height), ...],
        normalisées entre 0 et 1. Classe 0 = fruit, classe 1 = bombe.
        Un objet entièrement caché par le nuage n'a pas de boîte."""
        objets = [(0, self.fruit())]
        if self._bombe:
            objets.append((1, self._bombe[self.t]))
        if self._nuage:
            haut, bas = self._nuage
            objets = [(c, (x, y)) for c, (x, y) in objets
                      if not haut <= y - RAYON <= y + RAYON <= bas]
        cote = 2 * RAYON / TAILLE
        return [(classe, x / TAILLE, y / TAILLE, cote, cote) for classe, (x, y) in objets]

    def image(self, t=None):
        """Image PIL du jeu (RGB, 320 x 320) à l'image t (par défaut : l'image actuelle)."""
        t = self.t if t is None else t
        image = self._fond.copy()
        d = ImageDraw.Draw(image)
        p, r = self.panier, RAYON
        d.rectangle([p - DEMI_PANIER, 294, p + DEMI_PANIER, 308], fill=(140, 90, 40))
        if self._bombe:
            x, y = self._bombe[t]
            d.ellipse([x - r, y - r, x + r, y + r], fill=COULEUR_BOMBE)
            d.line([x, y - r, x + 5, y - r - 6], fill=(255, 200, 0), width=3)
        x, y = self._fruit[t]
        d.ellipse([x - r, y - r, x + r, y + r], fill=self._couleur)
        d.line([x, y - r, x + 4, y - r - 6], fill=(40, 110, 40), width=3)
        if self._nuage:
            haut, bas = self._nuage
            d.rectangle([0, haut, TAILLE, bas], fill=(175, 180, 190))
        return image

    def _dessiner_fond(self):
        ciel = (135, 200, 235)
        if self.niveau >= 2:   # ciel de jour, du soir ou de nuit
            ciel = [ciel, (240, 170, 120), (50, 60, 110)][self.hasard.integers(3)]
        image = Image.new("RGB", (TAILLE, TAILLE), ciel)
        d = ImageDraw.Draw(image)
        if self.niveau >= 2:   # des maisons de couleurs et de tailles variées
            for x in range(0, TAILLE, 64):
                haut = int(self.hasard.integers(120, 280))
                couleur = tuple(int(c) for c in self.hasard.integers(30, 250, 3))
                d.rectangle([x + 4, haut, x + 60, 308], fill=couleur)
        d.rectangle([0, 308, TAILLE, TAILLE], fill=(90, 160, 70))
        return image


def aller_vers(x, jeu):
    """Action qui rapproche le panier de la position x (0 = gauche, 1 = rester, 2 = droite)."""
    ecart = x - jeu.panier
    if abs(ecart) <= VITESSE_PANIER / 2:
        return 1
    return 2 if ecart > 0 else 0


def action_professeur(jeu):
    """La bonne action : le professeur triche, il connaît déjà le point d'arrivée."""
    return aller_vers(jeu.fruit(jeu.duree)[0], jeu)


def suivre_le_fruit(jeu):
    """Joueur sans IA : il se place sous le fruit, sans anticiper les rebonds."""
    return aller_vers(jeu.fruit()[0], jeu)


def evaluer(politique, niveau=1, parties=200):
    """Joue toujours les mêmes parties et renvoie le pourcentage de parties gagnées.
    politique : fonction qui reçoit le jeu et renvoie une action (0, 1 ou 2)."""
    jeu = Jeu(niveau, graine=12345)
    gagnees = 0
    for _ in range(parties):
        while not jeu.finie():
            jeu.avancer(politique(jeu))
        gagnees += jeu.gagnee()
        jeu.nouvelle_partie()
    return 100 * gagnees / parties


def filmer(politique, fichier="partie.gif", niveau=1, parties=5, graine=None):
    """Enregistre quelques parties dans un GIF animé."""
    jeu = Jeu(niveau, graine)
    images = []
    for _ in range(parties):
        images.append(jeu.image())
        while not jeu.finie():
            jeu.avancer(politique(jeu))
            images.append(jeu.image())
        jeu.nouvelle_partie()
    images[0].save(fichier, save_all=True, append_images=images[1:], duration=50, loop=0)


if __name__ == "__main__":
    assert evaluer(action_professeur) == 100, "le professeur doit gagner toutes ses parties"
    print("Professeur      :", evaluer(action_professeur), "% de parties gagnées")
    print("Suivre le fruit :", evaluer(suivre_le_fruit), "% de parties gagnées")
    filmer(action_professeur, "partie.gif")
    print("Une démonstration est enregistrée dans partie.gif")
