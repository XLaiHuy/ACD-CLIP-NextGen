"""Locked evaluation inventory for the pinned reference manifests."""
from src.config import MEDICAL_3_IMAGE_TEST, MEDICAL_6_LOCKED_TEST

EXPECTED = {
    "MVTec": 1725, "Brain": 3715, "Liver": 1493, "Retina": 1805,
    "Colon_clinicDB": 612, "Colon_colonDB": 380, "Colon_Kvasir": 1000,
}
MEDICAL = MEDICAL_6_LOCKED_TEST
IMAGE_TARGETS = MEDICAL_3_IMAGE_TEST
RETINA = "Retina"
PROMPT_ALIASES = {"Colon_Kvasir": "Kvasir"}
