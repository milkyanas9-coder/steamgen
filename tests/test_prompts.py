from steamgen.prompts import canonical_label, match_known_label, parse_target, text_for_label


def test_canonical_label():
    assert canonical_label("Motorbus") == "bus"
    assert canonical_label("motorbike") == "motorcycle"
    assert canonical_label("an airplane") == "airplane"
    assert canonical_label("animal_statue") == "animal statue"


def test_parse_target():
    assert parse_target("Please click each image containing a truck.") == "truck"
    assert parse_target("Please click each image containing an airplane") == "airplane"
    assert parse_target("Select all images with a boat") == "boat"
    assert parse_target("Click on the animal statue in the image") == "animal statue"
    assert parse_target("Select the item related to sports and games") == "item related to sports and games"


def test_match_known_label():
    known = ("airplane", "bus", "boat", "truck", "animal statue")
    assert match_known_label("Please click each image containing trucks.", known) == "truck"
    assert match_known_label("Please click each image containing a motorbus.", known) == "bus"
    assert match_known_label("Click the animal statue", known) == "animal statue"
    assert match_known_label("Please click each image containing a piano.", known) is None


def test_text_for_label():
    assert "an airplane" in text_for_label("airplane")
    assert text_for_label("bus").startswith("an image containing a bus")
