"""Solver for Riot's hCaptcha "size comparison" 3x3 grid.

Riot serves a 400x600 challenge iframe with a reference-object image in the
header and nine 120x120 tiles in a 3x3 grid.  The prompt asks the player to
click every tile whose real-world object is bigger (or smaller) than the
reference object::

    Click all items bigger than the reference object
    Click all items smaller than the reference object

The sticker pool is reused across boards, so a small bank of appearance
prototypes is the most reliable tile classifier.  The reference is a realistic
photograph rather than a sticker, so it is classified with zero-shot CLIP text
against a curated table of everyday objects and their typical longest
dimension.  Unknown references fail closed (no tiles selected), and tiles whose
class is unknown are never selected.

Public API
----------
``parse_size_prompt(prompt) -> (direction, label)``
    ``direction`` is ``"bigger"``, ``"smaller"`` or ``""`` (unparseable).

``analyze_size_grid(reference_bgr, tiles_bgr, prompt, debug_path=None) -> dict``
    Full per-tile analysis.  ``tiles_bgr`` is a list of nine BGR arrays in
    row-major grid order.

``solve_size_grid(reference_bgr, tiles_bgr, prompt) -> list[int]``
    Sorted zero-based tile indices to click.

Design notes
------------
* ``_select_indices`` is pure Python so selection can be unit tested without
  CLIP, torch or the prototype bank.
* Sizes are approximate real-world **longest dimensions in centimetres**.  A
  relative margin (:data:`SIZE_MARGIN`) skips objects that are only marginally
  bigger/smaller instead of guessing.
* Tile prototypes live in ``artifacts/riot_grid_prototypes`` with a
  ``manifest.json`` produced by
  ``scripts/research/riot_build_grid_prototypes.py``.  They are loaded lazily.
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any, Iterable, Sequence

import cv2
import numpy as np

from steamgen.paths import ROOT

# ---------------------------------------------------------------------------
# Layout / model assets
# ---------------------------------------------------------------------------

PROTOTYPE_DIR = ROOT / "artifacts" / "riot_grid_prototypes"
PROTOTYPE_MANIFEST = PROTOTYPE_DIR / "manifest.json"

# Standard hCaptcha grid layout in CSS pixels (400x600 iframe).  Only used to
# fill the optional ``points`` field; callers should prefer ``selected`` with
# their own DOM rects.
GRID_X = (10, 140, 270)
GRID_Y = (130, 260, 390)
TILE_SIZE = 120

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

# Selection margin: a tile must be at least 15% bigger (or smaller) than the
# reference before it is selected.  Near-threshold objects are skipped.
SIZE_MARGIN = 1.15

# Reference (realistic photo) zero-shot text confidence.
MIN_REF_SIM = 0.20
MIN_REF_MARGIN = 0.015
MIN_REF_PROB = 0.30

# Tile prototype nearest-neighbour confidence.
PROTO_CONFIDENT = 0.75
PROTO_MARGIN = 0.04

# Tile CLIP-text fallback confidence (used when no prototype matches).
TEXT_CONFIDENT = 0.45
TEXT_MARGIN = 0.02

TEXT_TEMPLATES = (
    "a photo of {}",
    "a picture of {}",
    "a close-up photo of {}",
    "a cropped photo of {}",
    "a sticker of {}",
    "a cartoon {}",
    "{}",
)

# ---------------------------------------------------------------------------
# Real-world object size table (typical longest dimension, centimetres)
# ---------------------------------------------------------------------------
# The table is intentionally broad: Riot reuses a large sticker pool and unseen
# boards should still resolve through the CLIP-text fallback.  Keys are
# canonical labels; :data:`LABEL_ALIASES` maps common synonyms onto them.

OBJECT_SIZES_CM: dict[str, float] = {
    # --- sports / outdoor ---------------------------------------------------
    "basketball": 24.0,
    "soccer ball": 22.0,
    "football": 28.0,
    "rugby ball": 28.0,
    "volleyball": 21.0,
    "tennis ball": 6.7,
    "baseball": 7.5,
    "softball": 9.7,
    "bowling ball": 22.0,
    "golf ball": 4.3,
    "pool ball": 5.7,
    "beach ball": 50.0,
    "ping pong ball": 4.0,
    "cricket ball": 7.2,
    "surfboard": 200.0,
    "paddleboard": 300.0,
    "bodyboard": 100.0,
    "skateboard": 80.0,
    "snowboard": 150.0,
    "wakeboard": 140.0,
    "longboard": 100.0,
    "tennis racket": 68.0,
    "badminton racket": 67.0,
    "squash racket": 68.0,
    "table tennis paddle": 26.0,
    "baseball bat": 85.0,
    "cricket bat": 90.0,
    "hockey stick": 150.0,
    "lacrosse stick": 100.0,
    "golf club": 110.0,
    "pool cue": 145.0,
    "boxing glove": 30.0,
    "punching bag": 150.0,
    "helmet": 30.0,
    "bicycle helmet": 28.0,
    "life jacket": 60.0,
    "backpack": 45.0,
    "tent": 200.0,
    "sleeping bag": 200.0,
    "fishing rod": 200.0,
    "canoe": 400.0,
    "kayak": 300.0,
    "paddle": 150.0,
    "oar": 200.0,
    "anchor": 100.0,
    "dumbbell": 40.0,
    "barbell": 200.0,
    "kettlebell": 30.0,
    "jump rope": 250.0,
    "hula hoop": 90.0,
    "yoga mat": 180.0,
    "treadmill": 180.0,
    "exercise bike": 120.0,
    "trampoline": 300.0,
    "scooter": 100.0,
    "roller skates": 30.0,
    "ice skates": 30.0,
    "sled": 100.0,
    "snowshoe": 70.0,
    "golf bag": 90.0,
    "whistle": 6.0,
    "trophy": 40.0,
    "medal": 7.0,
    "dart": 15.0,
    "dartboard": 45.0,
    "billiard table": 250.0,
    "table tennis table": 274.0,
    "foosball table": 140.0,
    "chessboard": 50.0,
    "chess piece": 8.0,
    "dice": 1.5,
    "playing card": 8.9,
    "poker chip": 4.0,
    "domino": 5.0,
    "jigsaw puzzle": 50.0,
    "board game": 40.0,
    "video game console": 30.0,
    "game controller": 16.0,
    # --- electronics / appliances ------------------------------------------
    "smartphone": 15.0,
    "tablet": 25.0,
    "laptop": 35.0,
    "desktop computer": 50.0,
    "computer monitor": 55.0,
    "television": 110.0,
    "remote control": 18.0,
    "keyboard": 45.0,
    "computer mouse": 11.0,
    "mousepad": 25.0,
    "printer": 45.0,
    "scanner": 45.0,
    "projector": 30.0,
    "camera": 14.0,
    "dslr camera": 15.0,
    "action camera": 7.0,
    "webcam": 8.0,
    "headphones": 20.0,
    "earbuds": 3.0,
    "speaker": 30.0,
    "soundbar": 100.0,
    "microphone": 20.0,
    "smartwatch": 4.5,
    "fitness tracker": 4.0,
    "power bank": 15.0,
    "charger": 6.0,
    "usb cable": 100.0,
    "usb drive": 6.0,
    "external hard drive": 12.0,
    "router": 25.0,
    "modem": 20.0,
    "drone": 35.0,
    "radio": 30.0,
    "walkie talkie": 20.0,
    "calculator": 18.0,
    "digital clock": 15.0,
    "alarm clock": 15.0,
    "wall clock": 30.0,
    "desk lamp": 50.0,
    "table lamp": 50.0,
    "floor lamp": 160.0,
    "ceiling fan": 120.0,
    "light bulb": 12.0,
    "flashlight": 25.0,
    "battery": 5.0,
    "power strip": 30.0,
    "extension cord": 300.0,
    "smoke detector": 12.0,
    "thermostat": 10.0,
    "doorbell": 12.0,
    "security camera": 15.0,
    "satellite dish": 80.0,
    "solar panel": 170.0,
    "generator": 60.0,
    "air conditioner": 90.0,
    "heater": 60.0,
    "fan": 45.0,
    "humidifier": 30.0,
    "dehumidifier": 40.0,
    "air purifier": 40.0,
    "vacuum cleaner": 110.0,
    "robot vacuum": 35.0,
    "iron": 28.0,
    "hair dryer": 25.0,
    "hair straightener": 30.0,
    "electric toothbrush": 19.0,
    "electric shaver": 18.0,
    "sewing machine": 40.0,
    "microwave": 50.0,
    "refrigerator": 180.0,
    "freezer": 180.0,
    "washing machine": 85.0,
    "dryer": 85.0,
    "dishwasher": 90.0,
    "oven": 75.0,
    "stove": 75.0,
    "range hood": 90.0,
    "toaster": 30.0,
    "toaster oven": 40.0,
    "blender": 40.0,
    "food processor": 40.0,
    "coffee maker": 35.0,
    "espresso machine": 40.0,
    "electric kettle": 25.0,
    "teapot": 25.0,
    "rice cooker": 35.0,
    "slow cooker": 35.0,
    "pressure cooker": 35.0,
    "air fryer": 40.0,
    "mixer": 35.0,
    "juicer": 35.0,
    "water dispenser": 110.0,
    "water heater": 150.0,
    "furnace": 150.0,
    "boiler": 150.0,
    "fireplace": 120.0,
    "radiator": 100.0,
    # --- animals ------------------------------------------------------------
    "bird": 15.0,
    "robin": 14.0,
    "sparrow": 15.0,
    "finch": 13.0,
    "hummingbird": 9.0,
    "pigeon": 32.0,
    "dove": 30.0,
    "crow": 45.0,
    "raven": 60.0,
    "seagull": 55.0,
    "owl": 40.0,
    "parrot": 35.0,
    "cockatoo": 50.0,
    "parakeet": 20.0,
    "eagle": 90.0,
    "hawk": 55.0,
    "falcon": 50.0,
    "vulture": 100.0,
    "penguin": 70.0,
    "duck": 55.0,
    "goose": 90.0,
    "swan": 150.0,
    "chicken": 40.0,
    "rooster": 50.0,
    "turkey": 100.0,
    "peacock": 100.0,
    "ostrich": 200.0,
    "flamingo": 120.0,
    "pelican": 150.0,
    "stork": 110.0,
    "heron": 100.0,
    "cat": 46.0,
    "kitten": 25.0,
    "dog": 60.0,
    "puppy": 30.0,
    "rabbit": 40.0,
    "bunny": 30.0,
    "hamster": 13.0,
    "guinea pig": 25.0,
    "mouse": 8.0,
    "rat": 25.0,
    "squirrel": 25.0,
    "chipmunk": 20.0,
    "fox": 70.0,
    "wolf": 120.0,
    "coyote": 100.0,
    "deer": 150.0,
    "elk": 250.0,
    "moose": 300.0,
    "bear": 180.0,
    "polar bear": 250.0,
    "lion": 190.0,
    "tiger": 200.0,
    "leopard": 150.0,
    "cheetah": 150.0,
    "jaguar": 160.0,
    "elephant": 600.0,
    "giraffe": 500.0,
    "zebra": 250.0,
    "horse": 240.0,
    "pony": 150.0,
    "donkey": 130.0,
    "cow": 250.0,
    "bull": 250.0,
    "ox": 250.0,
    "pig": 150.0,
    "boar": 150.0,
    "sheep": 130.0,
    "goat": 120.0,
    "llama": 180.0,
    "alpaca": 160.0,
    "camel": 300.0,
    "monkey": 60.0,
    "ape": 100.0,
    "gorilla": 170.0,
    "chimpanzee": 120.0,
    "panda": 160.0,
    "koala": 75.0,
    "kangaroo": 160.0,
    "wallaby": 90.0,
    "hippo": 400.0,
    "rhino": 380.0,
    "crocodile": 400.0,
    "alligator": 400.0,
    "snake": 100.0,
    "python": 300.0,
    "cobra": 150.0,
    "lizard": 30.0,
    "iguana": 150.0,
    "gecko": 20.0,
    "chameleon": 30.0,
    "turtle": 30.0,
    "tortoise": 40.0,
    "sea turtle": 100.0,
    "frog": 8.0,
    "toad": 10.0,
    "fish": 20.0,
    "goldfish": 10.0,
    "salmon": 70.0,
    "tuna": 150.0,
    "shark": 300.0,
    "whale": 2000.0,
    "dolphin": 250.0,
    "seal": 180.0,
    "sea lion": 220.0,
    "walrus": 300.0,
    "octopus": 90.0,
    "squid": 60.0,
    "jellyfish": 40.0,
    "crab": 15.0,
    "lobster": 40.0,
    "shrimp": 6.0,
    "starfish": 20.0,
    "sea urchin": 10.0,
    "butterfly": 10.0,
    "moth": 5.0,
    "bee": 1.5,
    "wasp": 2.0,
    "ladybug": 0.7,
    "beetle": 2.0,
    "ant": 0.5,
    "spider": 5.0,
    "scorpion": 10.0,
    "snail": 5.0,
    "slug": 10.0,
    "worm": 20.0,
    "caterpillar": 5.0,
    "dragonfly": 8.0,
    "grasshopper": 5.0,
    "cricket": 3.0,
    "praying mantis": 8.0,
    "cockroach": 4.0,
    "fly": 0.7,
    "mosquito": 0.6,
    # --- vehicles -----------------------------------------------------------
    "car": 450.0,
    "sedan": 450.0,
    "suv": 480.0,
    "truck": 600.0,
    "pickup truck": 550.0,
    "van": 500.0,
    "bus": 1200.0,
    "school bus": 1100.0,
    "motorcycle": 220.0,
    "moped": 170.0,
    "bicycle": 170.0,
    "tricycle": 100.0,
    "train": 2000.0,
    "tram": 1500.0,
    "airplane": 3500.0,
    "helicopter": 1200.0,
    "hot air balloon": 2000.0,
    "boat": 800.0,
    "sailboat": 1000.0,
    "yacht": 1500.0,
    "raft": 300.0,
    "ferry": 5000.0,
    "ship": 20000.0,
    "cruise ship": 30000.0,
    "submarine": 7000.0,
    "rocket": 5000.0,
    "space shuttle": 3700.0,
    "tractor": 400.0,
    "bulldozer": 400.0,
    "excavator": 800.0,
    "crane": 3000.0,
    "ambulance": 600.0,
    "fire truck": 900.0,
    "police car": 450.0,
    "taxi": 450.0,
    "race car": 450.0,
    "go kart": 200.0,
    "forklift": 300.0,
    "tank": 700.0,
    "wagon": 300.0,
    "carriage": 300.0,
    "snowmobile": 300.0,
    "jet ski": 300.0,
    "hoverboard": 20.0,
    "segway": 60.0,
    "wheelchair": 100.0,
    "stroller": 100.0,
    "shopping cart": 100.0,
    # --- furniture / household ---------------------------------------------
    "chair": 90.0,
    "armchair": 100.0,
    "recliner": 110.0,
    "sofa": 200.0,
    "loveseat": 150.0,
    "bench": 150.0,
    "stool": 45.0,
    "table": 150.0,
    "dining table": 180.0,
    "coffee table": 120.0,
    "desk": 140.0,
    "nightstand": 60.0,
    "dresser": 150.0,
    "wardrobe": 200.0,
    "bookshelf": 180.0,
    "shelf": 100.0,
    "cabinet": 120.0,
    "cupboard": 120.0,
    "sideboard": 150.0,
    "bed": 200.0,
    "bunk bed": 200.0,
    "crib": 130.0,
    "mattress": 200.0,
    "pillow": 60.0,
    "cushion": 45.0,
    "blanket": 200.0,
    "duvet": 200.0,
    "towel": 130.0,
    "rug": 200.0,
    "carpet": 300.0,
    "curtain": 200.0,
    "blinds": 150.0,
    "mirror": 100.0,
    "picture frame": 30.0,
    "painting": 80.0,
    "poster": 60.0,
    "vase": 30.0,
    "flower pot": 30.0,
    "candle": 20.0,
    "lantern": 30.0,
    "clock": 30.0,
    "trash can": 70.0,
    "wastebasket": 35.0,
    "bucket": 30.0,
    "basket": 40.0,
    "box": 40.0,
    "storage bin": 50.0,
    "laundry basket": 60.0,
    "broom": 140.0,
    "mop": 140.0,
    "dustpan": 35.0,
    "ironing board": 140.0,
    "clothes hanger": 40.0,
    "drying rack": 100.0,
    "step ladder": 150.0,
    "ladder": 300.0,
    "tool box": 50.0,
    "fire extinguisher": 50.0,
    "door": 200.0,
    "window": 120.0,
    "bathtub": 170.0,
    "shower": 200.0,
    "toilet": 70.0,
    "sink": 60.0,
    "faucet": 20.0,
    "soap dispenser": 20.0,
    "toilet paper": 12.0,
    "tissue box": 25.0,
    "toothbrush": 19.0,
    "toothpaste": 18.0,
    "soap": 10.0,
    "shampoo bottle": 20.0,
    "comb": 20.0,
    "hairbrush": 25.0,
    "razor": 15.0,
    "makeup brush": 18.0,
    "perfume bottle": 12.0,
    "jewelry box": 20.0,
    "wallet": 12.0,
    "purse": 35.0,
    "handbag": 35.0,
    "suitcase": 70.0,
    "umbrella": 100.0,
    "keychain": 8.0,
    "keys": 7.0,
    "coin": 2.5,
    "credit card": 8.5,
    "passport": 12.5,
    "book": 25.0,
    "notebook": 25.0,
    "magazine": 28.0,
    "newspaper": 55.0,
    "envelope": 24.0,
    "stamp": 2.5,
    "pencil": 18.0,
    "pen": 15.0,
    "marker": 15.0,
    "crayon": 9.0,
    "eraser": 5.0,
    "ruler": 30.0,
    "scissors": 20.0,
    "glue stick": 10.0,
    "tape dispenser": 12.0,
    "stapler": 18.0,
    "paper clip": 3.0,
    "binder clip": 3.0,
    "folder": 30.0,
    "clipboard": 35.0,
    "globe": 30.0,
    "map": 100.0,
    "telescope": 100.0,
    "microscope": 40.0,
    "binoculars": 15.0,
    "magnifying glass": 20.0,
    "compass": 10.0,
    "hourglass": 20.0,
    "metronome": 25.0,
    "thermometer": 20.0,
    "scale": 35.0,
    "measuring tape": 8.0,
    # --- food ---------------------------------------------------------------
    "apple": 8.0,
    "banana": 20.0,
    "orange": 8.0,
    "lemon": 8.0,
    "lime": 6.0,
    "grape": 2.0,
    "strawberry": 4.0,
    "blueberry": 1.0,
    "raspberry": 2.0,
    "cherry": 2.0,
    "peach": 8.0,
    "pear": 8.0,
    "plum": 6.0,
    "apricot": 5.0,
    "mango": 15.0,
    "pineapple": 30.0,
    "watermelon": 30.0,
    "cantaloupe": 20.0,
    "honeydew": 20.0,
    "coconut": 25.0,
    "papaya": 25.0,
    "avocado": 12.0,
    "kiwi": 7.0,
    "pomegranate": 10.0,
    "fig": 6.0,
    "date": 4.0,
    "pumpkin": 40.0,
    "squash": 30.0,
    "zucchini": 25.0,
    "cucumber": 30.0,
    "carrot": 20.0,
    "potato": 10.0,
    "sweet potato": 15.0,
    "onion": 10.0,
    "garlic": 6.0,
    "tomato": 8.0,
    "bell pepper": 10.0,
    "chili pepper": 8.0,
    "eggplant": 20.0,
    "corn": 25.0,
    "broccoli": 15.0,
    "cauliflower": 20.0,
    "cabbage": 25.0,
    "lettuce": 25.0,
    "spinach": 20.0,
    "mushroom": 10.0,
    "asparagus": 20.0,
    "celery": 30.0,
    "radish": 5.0,
    "beet": 8.0,
    "turnip": 10.0,
    "ginger": 10.0,
    "bread": 30.0,
    "baguette": 65.0,
    "bagel": 10.0,
    "croissant": 12.0,
    "donut": 10.0,
    "cookie": 8.0,
    "cake": 25.0,
    "cupcake": 8.0,
    "pie": 25.0,
    "pizza": 35.0,
    "hamburger": 12.0,
    "cheeseburger": 12.0,
    "hot dog": 15.0,
    "sandwich": 12.0,
    "taco": 15.0,
    "burrito": 20.0,
    "sushi": 5.0,
    "pasta": 25.0,
    "noodles": 25.0,
    "soup": 20.0,
    "salad": 20.0,
    "cheese": 30.0,
    "butter": 12.0,
    "egg": 6.0,
    "bacon": 25.0,
    "sausage": 15.0,
    "steak": 25.0,
    "chicken leg": 15.0,
    "ice cream cone": 15.0,
    "popsicle": 12.0,
    "chocolate bar": 15.0,
    "candy": 3.0,
    "lollipop": 10.0,
    "marshmallow": 4.0,
    "honey": 10.0,
    "jam": 10.0,
    "peanut butter": 10.0,
    "cereal box": 30.0,
    "milk carton": 25.0,
    "juice box": 15.0,
    "soda can": 12.0,
    "soda bottle": 30.0,
    "water bottle": 25.0,
    "wine bottle": 30.0,
    "beer bottle": 25.0,
    "coffee mug": 10.0,
    "teacup": 9.0,
    "cup": 10.0,
    "glass": 12.0,
    "plate": 27.0,
    "bowl": 20.0,
    "spoon": 20.0,
    "fork": 20.0,
    "knife": 25.0,
    "chopsticks": 25.0,
    "frying pan": 30.0,
    "pot": 30.0,
    "kettle": 25.0,
    "cutting board": 40.0,
    "colander": 30.0,
    "grater": 25.0,
    "whisk": 30.0,
    "spatula": 30.0,
    "ladle": 30.0,
    "rolling pin": 45.0,
    "oven mitt": 30.0,
    "apron": 80.0,
    "picnic basket": 40.0,
    "cooler": 50.0,
    "thermos": 30.0,
    # --- tools / garden -----------------------------------------------------
    "hammer": 35.0,
    "mallet": 35.0,
    "screwdriver": 25.0,
    "wrench": 30.0,
    "pliers": 20.0,
    "wire cutters": 20.0,
    "saw": 60.0,
    "hacksaw": 50.0,
    "drill": 30.0,
    "sander": 30.0,
    "grinder": 30.0,
    "chisel": 25.0,
    "file": 30.0,
    "level": 60.0,
    "utility knife": 18.0,
    "paintbrush": 25.0,
    "paint roller": 30.0,
    "paint can": 20.0,
    "shovel": 120.0,
    "spade": 120.0,
    "rake": 150.0,
    "hoe": 140.0,
    "pitchfork": 150.0,
    "axe": 80.0,
    "hatchet": 45.0,
    "pickaxe": 90.0,
    "wheelbarrow": 150.0,
    "lawn mower": 150.0,
    "hedge trimmer": 100.0,
    "leaf blower": 90.0,
    "chainsaw": 80.0,
    "pruner": 25.0,
    "watering can": 40.0,
    "garden hose": 1500.0,
    "sprinkler": 30.0,
    "garden gnome": 40.0,
    "birdhouse": 30.0,
    "fence": 200.0,
    "mailbox": 50.0,
    "grill": 120.0,
    "barbecue": 120.0,
    "fire pit": 100.0,
    "patio umbrella": 250.0,
    "lawn chair": 90.0,
    "hammock": 300.0,
    "swing": 200.0,
    "slide": 300.0,
    "seesaw": 300.0,
    "sandbox": 150.0,
    "pool": 800.0,
    "hot tub": 220.0,
    "fountain": 150.0,
    "statue": 150.0,
    "flag": 150.0,
    "flagpole": 600.0,
    "wind chime": 60.0,
    "plant": 50.0,
    "tree": 1000.0,
    "flower": 15.0,
    "rose": 10.0,
    "sunflower": 200.0,
    "tulip": 20.0,
    "daisy": 8.0,
    "cactus": 50.0,
    "bonsai": 30.0,
    "fern": 50.0,
    "acorn": 3.0,
    "pinecone": 10.0,
    "leaf": 10.0,
    "seed": 1.0,
    "nut": 3.0,
    # --- music --------------------------------------------------------------
    "guitar": 100.0,
    "acoustic guitar": 100.0,
    "electric guitar": 100.0,
    "bass guitar": 115.0,
    "violin": 60.0,
    "viola": 70.0,
    "cello": 120.0,
    "double bass": 200.0,
    "harp": 180.0,
    "piano": 150.0,
    "grand piano": 270.0,
    "upright piano": 150.0,
    "synthesizer": 100.0,
    "drum": 50.0,
    "drum set": 200.0,
    "snare drum": 35.0,
    "cymbal": 50.0,
    "trumpet": 50.0,
    "trombone": 120.0,
    "tuba": 100.0,
    "french horn": 70.0,
    "saxophone": 80.0,
    "clarinet": 67.0,
    "flute": 67.0,
    "oboe": 65.0,
    "bassoon": 130.0,
    "recorder": 32.0,
    "harmonica": 10.0,
    "accordion": 40.0,
    "banjo": 100.0,
    "mandolin": 70.0,
    "ukulele": 60.0,
    "xylophone": 100.0,
    "maracas": 25.0,
    "tambourine": 25.0,
    "triangle": 15.0,
    "music stand": 120.0,
    "microphone stand": 160.0,
    "amplifier": 60.0,
    # --- clothing / accessories --------------------------------------------
    "t-shirt": 70.0,
    "shirt": 70.0,
    "blouse": 70.0,
    "sweater": 70.0,
    "hoodie": 75.0,
    "jacket": 80.0,
    "coat": 100.0,
    "vest": 65.0,
    "dress": 120.0,
    "skirt": 70.0,
    "pants": 100.0,
    "jeans": 100.0,
    "shorts": 50.0,
    "socks": 25.0,
    "shoe": 30.0,
    "sneaker": 30.0,
    "boot": 35.0,
    "sandal": 28.0,
    "slipper": 28.0,
    "high heel": 25.0,
    "hat": 30.0,
    "cap": 28.0,
    "beanie": 25.0,
    "scarf": 180.0,
    "gloves": 25.0,
    "mittens": 25.0,
    "belt": 110.0,
    "tie": 145.0,
    "bow tie": 12.0,
    "watch": 4.0,
    "bracelet": 20.0,
    "necklace": 50.0,
    "ring": 2.0,
    "earring": 3.0,
    "sunglasses": 15.0,
    "eyeglasses": 14.0,
    "goggles": 18.0,
    "mask": 20.0,
    "uniform": 100.0,
    "swimsuit": 50.0,
    "bikini": 40.0,
    "raincoat": 100.0,
    "poncho": 120.0,
    "cape": 120.0,
    "diaper": 40.0,
    # --- toys ---------------------------------------------------------------
    "teddy bear": 40.0,
    "doll": 30.0,
    "action figure": 15.0,
    "toy car": 15.0,
    "toy train": 30.0,
    "toy block": 5.0,
    "lego brick": 1.0,
    "building block": 5.0,
    "rubik's cube": 6.0,
    "yo-yo": 6.0,
    "spinning top": 8.0,
    "kite": 100.0,
    "frisbee": 25.0,
    "balloon": 30.0,
    "bubble wand": 20.0,
    "toy robot": 30.0,
    "stuffed animal": 40.0,
    "plush toy": 40.0,
    "toy soldier": 8.0,
    "rocking horse": 100.0,
    "toy piano": 40.0,
    "toy truck": 20.0,
    "toy airplane": 20.0,
    "toy boat": 20.0,
    # --- everyday misc ------------------------------------------------------
    "robot": 100.0,
    "bridge": 10000.0,
    "house": 1000.0,
    "building": 3000.0,
    "skyscraper": 15000.0,
    "lighthouse": 3000.0,
    "windmill": 3000.0,
    "water tower": 3000.0,
    "radio tower": 10000.0,
    "power pole": 1000.0,
    "street lamp": 800.0,
    "traffic light": 300.0,
    "stop sign": 75.0,
    "fire hydrant": 75.0,
    "bus stop": 250.0,
    "phone booth": 230.0,
    "vending machine": 180.0,
    "atm": 180.0,
    "cash register": 45.0,
    "shopping bag": 40.0,
    "gift box": 30.0,
    "piñata": 50.0,
    "fireworks": 30.0,
    "sparkler": 20.0,
    "jack-o-lantern": 40.0,
    "christmas tree": 200.0,
    "ornament": 8.0,
    "wreath": 50.0,
    "stocking": 50.0,
    "easter egg": 6.0,
    "picnic table": 180.0,
    "campfire": 100.0,
    "log": 100.0,
    "rock": 50.0,
    "boulder": 200.0,
}

# Common synonyms that CLIP emits instead of the canonical table key.
LABEL_ALIASES: dict[str, str] = {
    "basket ball": "basketball",
    "soccerball": "soccer ball",
    "american football": "football",
    "cell phone": "smartphone",
    "mobile phone": "smartphone",
    "phone": "smartphone",
    "iphone": "smartphone",
    "android phone": "smartphone",
    "smart phone": "smartphone",
    "video game controller": "game controller",
    "controller": "game controller",
    "gamepad": "game controller",
    "joypad": "game controller",
    "joystick": "game controller",
    "surf board": "surfboard",
    "surfing board": "surfboard",
    "tv": "television",
    "flat screen tv": "television",
    "fridge": "refrigerator",
    "couch": "sofa",
    "motorbike": "motorcycle",
    "bike": "bicycle",
    "plane": "airplane",
    "jet": "airplane",
    "auto": "car",
    "automobile": "car",
    "lorry": "truck",
    "telephone": "landline phone",
    "landline": "landline phone",
    "bunny rabbit": "rabbit",
    "kitty": "cat",
    "doggie": "dog",
    "puppy dog": "puppy",
    "sneakers": "sneaker",
    "spectacles": "eyeglasses",
    "glasses": "eyeglasses",
    "cellphone": "smartphone",
    "computer": "desktop computer",
    "pc": "desktop computer",
    "monitor": "computer monitor",
    "mouse": "computer mouse",
    "telly": "television",
    "arm chair": "armchair",
    "night stand": "nightstand",
    "book shelf": "bookshelf",
    "bookcase": "bookshelf",
    "trash bin": "trash can",
    "garbage can": "trash can",
    "rubbish bin": "trash can",
    "dust pan": "dustpan",
    "iron board": "ironing board",
    "toolbox": "tool box",
    "fire place": "fireplace",
    "air con": "air conditioner",
    "ac": "air conditioner",
    "vacuum": "vacuum cleaner",
    "hoover": "vacuum cleaner",
    "hair drier": "hair dryer",
    "blow dryer": "hair dryer",
    "frying-pan": "frying pan",
    "saucepan": "pot",
    "soda": "soda can",
    "soft drink": "soda can",
    "beer": "beer bottle",
    "wine": "wine bottle",
    "mug": "coffee mug",
    "tea cup": "teacup",
    "dish": "plate",
    "chocolate": "chocolate bar",
    "ice cream": "ice cream cone",
    "lolly": "lollipop",
    "candy bar": "chocolate bar",
    "sport ball": "soccer ball",
    "soccer": "soccer ball",
    "footy": "football",
    "skate board": "skateboard",
    "snow board": "snowboard",
    "tennis-racket": "tennis racket",
    "badminton-racket": "badminton racket",
    "baseball-bat": "baseball bat",
    "golf-club": "golf club",
    "traffic-light": "traffic light",
    "stop-sign": "stop sign",
    "street-lamp": "street lamp",
    "street light": "street lamp",
    "atm machine": "atm",
    "cash machine": "atm",
    "gift": "gift box",
    "present": "gift box",
    "christmas ornament": "ornament",
    "xmas tree": "christmas tree",
    "jack o lantern": "jack-o-lantern",
    "rocking-horse": "rocking horse",
    "teddy": "teddy bear",
    "stuffed toy": "stuffed animal",
    "cuddly toy": "stuffed animal",
    "dollhouse": "house",
}

# Add a couple of aliases that reference a canonical label not in the table.
OBJECT_SIZES_CM.setdefault("landline phone", 25.0)


# ---------------------------------------------------------------------------
# Prompt parsing
# ---------------------------------------------------------------------------

_BIGGER_RE = re.compile(
    r"\b(?:bigger|larger|greater|big|huge|giant|taller|longer)\b", re.IGNORECASE
)
_SMALLER_RE = re.compile(
    r"\b(?:smaller|tinier|tiny|little|less|shorter|mini|miniature)\b", re.IGNORECASE
)
_REFERENCE_RE = re.compile(
    r"\b(?:reference|object|item|image|picture|shown|above)\b", re.IGNORECASE
)
_THAN_RE = re.compile(r"\bthan\b", re.IGNORECASE)


def parse_size_prompt(prompt: str) -> tuple[str, str]:
    """Resolve a size-comparison prompt to a direction.

    Returns ``(direction, label)`` where ``direction`` is ``"bigger"``,
    ``"smaller"`` or ``""``.  Ambiguous or unrelated prompts fail closed with
    ``("", "")``.
    """
    text = (prompt or "").strip().lower()
    if not text:
        return "", ""
    has_big = bool(_BIGGER_RE.search(text))
    has_small = bool(_SMALLER_RE.search(text))
    if has_big == has_small:  # neither, or contradictory
        return "", ""
    # Require comparison context so "click the big item" is not mistaken for a
    # size-comparison board.
    if not (_THAN_RE.search(text) or _REFERENCE_RE.search(text)):
        return "", ""
    if has_big:
        return "bigger", "bigger"
    return "smaller", "smaller"


# ---------------------------------------------------------------------------
# Model-free selection logic
# ---------------------------------------------------------------------------


def _relation(size_cm: float | None, ref_cm: float, direction: str, margin: float = SIZE_MARGIN) -> str:
    """Classify one tile's size relative to the reference (with a dead band)."""
    if size_cm is None or ref_cm is None:
        return "unknown"
    if size_cm >= ref_cm * margin:
        return "bigger"
    if size_cm <= ref_cm / margin:
        return "smaller"
    return "similar"


def _select_indices(
    ref_size: float | None,
    tile_sizes: Sequence[float | None],
    direction: str,
    margin: float = SIZE_MARGIN,
) -> list[int]:
    """Return sorted zero-based indices whose size satisfies ``direction``.

    Unknown sizes (``None``) are never selected.  A relative dead band
    (``margin``) skips near-threshold objects.
    """
    if ref_size is None or direction not in ("bigger", "smaller"):
        return []
    chosen: list[int] = []
    for i, size in enumerate(tile_sizes):
        rel = _relation(size, float(ref_size), direction, margin)
        if rel == direction:
            chosen.append(i)
    return chosen


# ---------------------------------------------------------------------------
# CLIP / prototype state
# ---------------------------------------------------------------------------

_LOCK = threading.RLock()
_TEXT_STATE: dict[str, Any] = {
    "labels": None,        # tuple[str, ...] text label names (canonical + aliases)
    "canonical": None,     # tuple[str, ...] canonical label per text label
    "emb": None,           # torch tensor (N, 512), normalised
    "canonical_names": None,  # tuple[str, ...] unique canonical labels
    "canonical_index": None,  # dict canonical -> row in canonical_names
}

_PROTO_STATE: dict[str, Any] = {
    "loaded": False,
    "error": None,
    "emb": None,
    "labels": (),
    "files": (),
    "sources": (),
    "sizes": (),
}


def _canonical_size(label: str) -> float | None:
    """Size for a canonical or alias label, or ``None`` when unknown."""
    key = (label or "").strip().lower()
    if key in OBJECT_SIZES_CM:
        return float(OBJECT_SIZES_CM[key])
    canonical = LABEL_ALIASES.get(key)
    if canonical is not None:
        return float(OBJECT_SIZES_CM.get(canonical, 0.0)) or None
    return None


def _canonical_label(label: str) -> str:
    key = (label or "").strip().lower()
    return LABEL_ALIASES.get(key, key)


def _get_text_embeddings():
    """Build (and cache) CLIP text embeddings for the size table.

    Returns ``(emb, labels, canonical, canonical_names)`` where ``emb`` is a
    normalised ``torch.Tensor`` with one row per text label.
    """
    import torch

    from steamgen.solvers import icons

    with _LOCK:
        if _TEXT_STATE["emb"] is not None:
            return (
                _TEXT_STATE["emb"],
                _TEXT_STATE["labels"],
                _TEXT_STATE["canonical"],
                _TEXT_STATE["canonical_names"],
            )

        text_labels: list[str] = []
        canonical: list[str] = []
        seen: set[str] = set()
        # Canonical labels first, then aliases (aliases only add CLIP surface
        # forms; they never introduce new sizes).
        for label in OBJECT_SIZES_CM:
            if label not in seen:
                seen.add(label)
                text_labels.append(label)
                canonical.append(label)
        for alias, target in LABEL_ALIASES.items():
            if alias in seen:
                continue
            seen.add(alias)
            text_labels.append(alias)
            canonical.append(target)

        texts: list[str] = []
        owner: list[int] = []
        for i, label in enumerate(text_labels):
            for template in TEXT_TEMPLATES:
                texts.append(template.format(label))
                owner.append(i)

        # Encode in modest chunks: a single batch of several thousand prompts
        # can exhaust GPU memory on 8 GB cards.
        chunks = []
        batch = 256
        for start in range(0, len(texts), batch):
            chunks.append(icons._encode_texts(tuple(texts[start : start + batch])))
        emb = torch.cat(chunks, dim=0)
        emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        # Mean-pool the templates for each label, then renormalise.
        pooled = emb.view(len(text_labels), len(TEXT_TEMPLATES), -1).mean(dim=1)
        pooled = torch.nn.functional.normalize(pooled, dim=-1)

        canonical_names = tuple(dict.fromkeys(canonical))
        _TEXT_STATE.update(
            labels=tuple(text_labels),
            canonical=tuple(canonical),
            emb=pooled,
            canonical_names=canonical_names,
            canonical_index={name: i for i, name in enumerate(canonical_names)},
        )
        return pooled, _TEXT_STATE["labels"], _TEXT_STATE["canonical"], canonical_names


def _load_prototypes():
    """Load the tile prototype bank lazily.

    Returns a dict with ``emb``, ``labels``, ``files``, ``sources`` and
    ``sizes``; ``emb`` is ``None`` when the bank is unavailable.
    """
    import torch

    from steamgen.solvers import icons

    with _LOCK:
        if _PROTO_STATE["loaded"]:
            return _PROTO_STATE
        _PROTO_STATE["loaded"] = True
        if not PROTOTYPE_MANIFEST.is_file():
            _PROTO_STATE["error"] = f"prototype manifest missing: {PROTOTYPE_MANIFEST}"
            return _PROTO_STATE
        try:
            manifest = json.loads(PROTOTYPE_MANIFEST.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - corrupt manifest
            _PROTO_STATE["error"] = f"prototype manifest unreadable: {exc}"
            return _PROTO_STATE

        patches: list[np.ndarray] = []
        labels: list[str] = []
        files: list[str] = []
        sources: list[str] = []
        sizes: list[float] = []
        for item in manifest.get("items", []):
            label = str(item.get("label", "")).strip().lower()
            filename = str(item.get("file", "")).strip()
            if not label or not filename:
                continue
            path = PROTOTYPE_DIR / filename
            if not path.is_file():
                continue
            img = cv2.imread(str(path))
            if img is None or img.size == 0:
                continue
            patches.append(img)
            labels.append(label)
            files.append(filename)
            sources.append(str(item.get("source", "")))
            size = _canonical_size(label)
            sizes.append(float(size) if size is not None else float("nan"))
        if not patches:
            _PROTO_STATE["error"] = "no usable prototype images"
            return _PROTO_STATE
        try:
            emb = icons._encode_patches(patches)
            emb = torch.nn.functional.normalize(emb.float(), dim=-1)
        except Exception as exc:  # pragma: no cover - model/environment
            _PROTO_STATE["error"] = f"prototype encoding failed: {exc}"
            return _PROTO_STATE
        _PROTO_STATE.update(
            error=None,
            emb=emb,
            labels=tuple(labels),
            files=tuple(files),
            sources=tuple(sources),
            sizes=tuple(sizes),
        )
        return _PROTO_STATE


def _softmax(x: np.ndarray) -> np.ndarray:
    z = np.asarray(x, dtype=np.float64)
    z = z - float(np.max(z))
    e = np.exp(z)
    return e / float(e.sum())


def _reference_scores(ref_emb) -> tuple[str, float, dict[str, float]]:
    """Zero-shot canonical label scores for one reference embedding."""
    emb, labels, canonical, canonical_names = _get_text_embeddings()
    sims = (ref_emb @ emb.T).float().cpu().numpy().reshape(-1)
    # Aggregate aliases onto their canonical object with max similarity.
    by_canonical: dict[str, float] = {}
    for sim, name in zip(sims, canonical):
        if sim > by_canonical.get(name, -1.0):
            by_canonical[name] = float(sim)
    canon_sims = np.array([by_canonical[n] for n in canonical_names], dtype=np.float64)
    probs = _softmax(canon_sims * 100.0)
    order = np.argsort(-canon_sims)
    best = canonical_names[int(order[0])]
    confidence = float(probs[int(order[0])])
    ranked = {
        canonical_names[int(j)]: float(canon_sims[int(j)])
        for j in order[:5]
    }
    return best, confidence, ranked


def _classify_reference(reference_bgr: np.ndarray) -> dict[str, Any]:
    """Classify the reference photograph with zero-shot CLIP text."""
    from steamgen.solvers import icons

    ref = np.ascontiguousarray(reference_bgr)
    emb = icons._encode_patches([ref])[0]
    best, confidence, ranked = _reference_scores(emb)
    ordered = list(ranked.items())
    best_sim = ordered[0][1] if ordered else -1.0
    second_sim = ordered[1][1] if len(ordered) > 1 else -1.0
    margin = best_sim - second_sim
    size = _canonical_size(best)
    known = (
        size is not None
        and best_sim >= MIN_REF_SIM
        and margin >= MIN_REF_MARGIN
        and confidence >= MIN_REF_PROB
    )
    return {
        "object": best if known else "",
        "size_cm": float(size) if known else None,
        "source": "text" if known else "unknown",
        "confidence": round(float(confidence), 4),
        "similarity": round(float(best_sim), 4),
        "margin": round(float(margin), 4),
        "top": {k: round(v, 4) for k, v in ordered},
    }


def _tile_prototype_scores(tile_emb, proto: dict[str, Any] | None = None):
    """Best prototype label/similarity for one tile embedding."""
    if proto is None:
        proto = _load_prototypes()
    emb = proto.get("emb") if proto else None
    if emb is None:
        return None
    sims = (tile_emb @ emb.T).float().cpu().numpy().reshape(-1)
    labels = proto["labels"]
    best_by_label: dict[str, float] = {}
    for sim, label in zip(sims, labels):
        if sim > best_by_label.get(label, -1.0):
            best_by_label[label] = float(sim)
    ranked = sorted(best_by_label.items(), key=lambda kv: -kv[1])
    return ranked


def _classify_tile(tile_bgr: np.ndarray, proto: dict[str, Any] | None = None) -> dict[str, Any]:
    """Classify one tile with prototype nearest-neighbour, then CLIP text."""
    from steamgen.solvers import icons

    tile = np.ascontiguousarray(tile_bgr)
    emb = icons._encode_patches([tile])[0]
    ranked = _tile_prototype_scores(emb, proto)
    if ranked:
        best_label, best_sim = ranked[0]
        second_sim = ranked[1][1] if len(ranked) > 1 else -1.0
        if best_sim >= PROTO_CONFIDENT and (best_sim - second_sim) >= PROTO_MARGIN:
            size = _canonical_size(best_label)
            if size is not None:
                return {
                    "object": best_label,
                    "size_cm": float(size),
                    "source": "prototype",
                    "confidence": round(float(best_sim), 4),
                    "similarity": round(float(best_sim), 4),
                    "proto_top": [(k, round(float(v), 4)) for k, v in ranked[:3]],
                }

    # Text fallback for a sticker that is not in the prototype bank.
    best, confidence, sim_ranked = _reference_scores(emb)
    ordered = list(sim_ranked.items())
    best_sim = ordered[0][1] if ordered else -1.0
    second_sim = ordered[1][1] if len(ordered) > 1 else -1.0
    margin = best_sim - second_sim
    size = _canonical_size(best)
    known = (
        size is not None
        and best_sim >= MIN_REF_SIM
        and margin >= TEXT_MARGIN
        and confidence >= TEXT_CONFIDENT
    )
    return {
        "object": best if known else "",
        "size_cm": float(size) if known else None,
        "source": "text" if known else "unknown",
        "confidence": round(float(confidence), 4),
        "similarity": round(float(best_sim), 4),
        "proto_top": [(k, round(float(v), 4)) for k, v in (ranked[:3] if ranked else [])],
        "text_top": {k: round(v, 4) for k, v in ordered},
    }


# ---------------------------------------------------------------------------
# Analysis / debug rendering
# ---------------------------------------------------------------------------


def _tile_point(index: int) -> list[float]:
    row, col = divmod(int(index), 3)
    return [float(GRID_X[col] + TILE_SIZE / 2.0), float(GRID_Y[row] + TILE_SIZE / 2.0)]


def _write_debug(
    path: str | Path,
    reference_bgr: np.ndarray,
    tiles_bgr: Sequence[np.ndarray],
    analysis: dict[str, Any],
) -> None:
    cell = 128
    gap = 8
    label_h = 20
    width = 3 * cell + 4 * gap
    top_h = cell + label_h + gap
    height = top_h + 3 * (cell + label_h) + 2 * gap + gap
    canvas = np.full((height, width, 3), 245, np.uint8)

    def put(img: np.ndarray, x: int, y: int, text: str, color=(30, 30, 30)) -> None:
        cv2.putText(
            img, text, (x + 2, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA
        )

    ref = analysis.get("reference") or {}
    try:
        ref_img = cv2.resize(np.asarray(reference_bgr), (cell, cell))
        canvas[0:cell, 0:cell] = ref_img
    except Exception:
        pass
    ref_text = f"REF {ref.get('object') or '?'} {ref.get('size_cm') or '?'}cm ({ref.get('source','?')})"
    put(canvas, 0, cell + 2, ref_text, (0, 0, 200))

    for i in range(9):
        row, col = divmod(i, 3)
        x = gap + col * (cell + gap)
        y = top_h + row * (cell + label_h + gap)
        tile = tiles_bgr[i] if i < len(tiles_bgr) else None
        if tile is not None:
            try:
                canvas[y : y + cell, x : x + cell] = cv2.resize(np.asarray(tile), (cell, cell))
            except Exception:
                pass
        item = analysis["tiles"][i]
        selected = bool(item.get("selected"))
        color = (0, 170, 0) if selected else (60, 60, 220)
        cv2.rectangle(canvas, (x, y), (x + cell, y + cell), color, 2)
        obj = item.get("object") or "?"
        size = item.get("size_cm")
        size_txt = f"{size:g}cm" if isinstance(size, (int, float)) else "?"
        put(canvas, x, y + cell + 2, f"{i}: {obj} {size_txt}", color)
        if selected:
            cv2.putText(
                canvas, "SELECT", (x + 6, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 150, 0), 2, cv2.LINE_AA,
            )
    try:
        cv2.imwrite(str(path), canvas)
    except Exception:
        pass


def analyze_size_grid(
    reference_bgr: np.ndarray,
    tiles_bgr: Sequence[np.ndarray],
    prompt: str = "",
    debug_path: str | Path | None = None,
) -> dict[str, Any]:
    """Analyse a 3x3 size-comparison board.

    ``tiles_bgr`` must contain nine BGR arrays in row-major grid order.  The
    returned dict has the keys ``prompt``, ``direction``, ``label``,
    ``reference``, ``tiles``, ``selected`` and ``points``.
    """
    tiles = list(tiles_bgr or [])
    direction, label = parse_size_prompt(prompt)
    result: dict[str, Any] = {
        "prompt": prompt,
        "direction": direction,
        "label": label,
        "reference": {
            "object": "",
            "size_cm": None,
            "source": "unknown",
            "confidence": 0.0,
        },
        "tiles": [],
        "selected": [],
        "points": [],
    }

    # A reference is always classified so callers can inspect why a board was
    # rejected; selection is still gated on a parsed direction.
    ref: dict[str, Any] = result["reference"]
    try:
        ref = _classify_reference(reference_bgr)
    except Exception as exc:  # pragma: no cover - model/environment
        ref = {**ref, "source": "error", "error": str(exc)}
    result["reference"] = ref

    proto = _load_prototypes() if tiles else None
    tile_items: list[dict[str, Any]] = []
    for i in range(9):
        item: dict[str, Any] = {
            "index": i,
            "object": "",
            "size_cm": None,
            "source": "unknown",
            "confidence": 0.0,
            "selected": False,
            "relation": "unknown",
        }
        if i < len(tiles) and tiles[i] is not None:
            try:
                info = _classify_tile(tiles[i], proto)
            except Exception as exc:  # pragma: no cover - model/environment
                info = {"object": "", "size_cm": None, "source": "error", "confidence": 0.0, "error": str(exc)}
            item.update({k: info[k] for k in ("object", "size_cm", "source", "confidence") if k in info})
            for extra in ("similarity", "proto_top", "text_top"):
                if extra in info:
                    item[extra] = info[extra]
        tile_items.append(item)
    result["tiles"] = tile_items

    ref_size = ref.get("size_cm")
    if ref_size is not None:
        for item in tile_items:
            item["relation"] = _relation(item.get("size_cm"), float(ref_size), direction)
    if direction and ref_size is not None:
        sizes = [t.get("size_cm") for t in tile_items]
        selected = _select_indices(ref_size, sizes, direction)
        for i in selected:
            tile_items[i]["selected"] = True
        result["selected"] = selected
        result["points"] = [_tile_point(i) for i in selected]

    if debug_path:
        _write_debug(debug_path, reference_bgr, tiles, result)
        result["debug_path"] = str(debug_path)
    return result


def solve_size_grid(
    reference_bgr: np.ndarray,
    tiles_bgr: Sequence[np.ndarray],
    prompt: str = "",
) -> list[int]:
    """Return sorted zero-based tile indices to click."""
    return list(analyze_size_grid(reference_bgr, tiles_bgr, prompt)["selected"])
