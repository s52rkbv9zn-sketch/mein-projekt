"""Effekt-Bibliothek von StarEdit. Neue Effekte: Datei anlegen, mit @register anmelden und hier importieren."""
from .base import (REGISTRY, CATEGORIES, CATEGORY_LABELS, P, register, get, defaults, new_effect, eval_params,  # noqa: F401
                   apply_stack, transform_deltas, catalog, check_params, to_straight, to_premult, luma)
from . import color, blur, glow, distort, stylize, motion, layout, reference  # noqa: F401  (registrieren beim Import)
