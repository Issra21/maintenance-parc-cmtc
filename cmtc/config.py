"""Lecture du fichier de configuration `config.toml` (racine du dépôt)."""
from pathlib import Path
import tomllib

CHEMIN = Path(__file__).resolve().parent.parent / "config.toml"


def charger(chemin: Path = CHEMIN) -> dict:
    with open(chemin, "rb") as f:
        return tomllib.load(f)
