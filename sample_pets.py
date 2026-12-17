"""Synthetic/starter-schema demo profiles and PetFinder attribute lookups.

All sample profiles are synthetic/mock listings following the public Kaggle
PetFinder.my schema—zero live data is scraped or copied from PetFinder.my.
"""

SPECIES_MAP = {1: "Dog", 2: "Cat"}

DOG_BREEDS = {
    307: "Mixed Breed (307)",
    109: "Golden Retriever (109)",
    141: "Labrador Retriever (141)",
    205: "Poodle (205)",
    218: "Shih Tzu (218)",
    103: "German Shepherd (103)",
}

CAT_BREEDS = {
    266: "Domestic Short Hair (266)",
    265: "Domestic Medium Hair (265)",
    264: "Domestic Long Hair (264)",
    292: "Siamese (292)",
    285: "Persian (285)",
    307: "Mixed Breed (307)",
}

STATES_MAP = {
    41326: "Selangor",
    41401: "Kuala Lumpur",
    41327: "Penang",
    41336: "Johor",
    41330: "Perak",
    41324: "Melaka",
}

COLORS_MAP = {
    1: "Black",
    2: "Brown",
    3: "Golden",
    4: "Yellow",
    5: "Cream",
    6: "Gray",
    7: "White",
}

GENDER_MAP = {1: "Male", 2: "Female", 3: "Mixed (Group)"}
MATURITY_MAP = {1: "Small", 2: "Medium", 3: "Large", 4: "Extra Large"}
FUR_MAP = {1: "Short", 2: "Medium", 3: "Long"}
YES_NO_MAP = {1: "Yes", 2: "No", 3: "Not Sure"}
HEALTH_MAP = {1: "Healthy", 2: "Minor Injury", 3: "Serious Injury"}

ADOPTION_SPEED_LABELS = {
    0: "Same Day (Class 0 — Very Low Risk)",
    1: "1–7 Days (Class 1 — Low Risk)",
    2: "8–30 Days (Class 2 — Moderate Stay)",
    3: "31–90 Days (Class 3 — Long Stay Risk)",
    4: ">100 Days / Unadopted (Class 4 — Critical Stay Risk)",
}

# Synthetic demo shelter profiles (modeled on starter schema)
SAMPLE_PETS = [
    {
        "PetID": "demo_senior_01",
        "Name": "Ah Boy",
        "Shelter": "Hope Paws Selangor (Synthetic Demo)",
        "Type": 1,
        "Age": 84,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 2,
        "Color2": 1,
        "Color3": 0,
        "MaturitySize": 3,
        "FurLength": 1,
        "Vaccinated": 2,
        "Dewormed": 2,
        "Sterilized": 2,
        "Health": 2,
        "Quantity": 1,
        "Fee": 0,
        "State": 41326,
        "VideoAmt": 0,
        "PhotoAmt": 1,
        "Description": (
            "Ah Boy is a gentle 7-year-old stray rescued near a wet market with a mild limp. "
            "Very calm with volunteers, needs soft food and a booster checkup."
        ),
        "Emoji": "🐕",
        "Goal_USD": 45.0,
        "Raised_USD": 12.0,
    },
    {
        "PetID": "demo_cat_02",
        "Name": "",
        "Shelter": "KL Alley Rescue (Synthetic Demo)",
        "Type": 2,
        "Age": 42,
        "Breed1": 266,
        "Breed2": 0,
        "Gender": 2,
        "Color1": 1,
        "Color2": 7,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 2,
        "Dewormed": 2,
        "Sterilized": 2,
        "Health": 2,
        "Quantity": 1,
        "Fee": 0,
        "State": 41401,
        "VideoAmt": 0,
        "PhotoAmt": 0,
        "Description": "Quiet adult cat found near shoplot, shy and recovering from skin irritation.",
        "Emoji": "🐈",
        "Goal_USD": 38.0,
        "Raised_USD": 6.0,
    },
    {
        "PetID": "demo_dog_03",
        "Name": "Kopi",
        "Shelter": "Penang Street Tails (Synthetic Demo)",
        "Type": 1,
        "Age": 48,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 2,
        "Color1": 2,
        "Color2": 0,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 1,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 2,
        "Health": 1,
        "Quantity": 1,
        "Fee": 50,
        "State": 41327,
        "VideoAmt": 0,
        "PhotoAmt": 2,
        "Description": (
            "Kopi is a loyal 4-year-old mixed breed who has waited in boarding for 4 months. "
            "She walks nicely on leash and loves belly rubs."
        ),
        "Emoji": "🐶",
        "Goal_USD": 36.0,
        "Raised_USD": 15.0,
    },
    {
        "PetID": "demo_cat_04",
        "Name": "Milo",
        "Shelter": "Johor Whiskers Haven (Synthetic Demo)",
        "Type": 2,
        "Age": 18,
        "Breed1": 265,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 4,
        "Color2": 7,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 2,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 1,
        "Health": 1,
        "Quantity": 1,
        "Fee": 0,
        "State": 41336,
        "VideoAmt": 0,
        "PhotoAmt": 3,
        "Description": (
            "Milo is an affectionate ginger tabby who is litter-trained, vaccinated, and neutered. "
            "He gets along with other calm indoor cats and loves sunny windowsills."
        ),
        "Emoji": "🐱",
        "Goal_USD": 25.0,
        "Raised_USD": 10.0,
    },
    {
        "PetID": "demo_dog_05",
        "Name": "Lucky",
        "Shelter": "Ipoh Rescue Network (Synthetic Demo)",
        "Type": 1,
        "Age": 30,
        "Breed1": 307,
        "Breed2": 0,
        "Gender": 1,
        "Color1": 1,
        "Color2": 2,
        "Color3": 0,
        "MaturitySize": 3,
        "FurLength": 1,
        "Vaccinated": 2,
        "Dewormed": 1,
        "Sterilized": 2,
        "Health": 3,
        "Quantity": 1,
        "Fee": 0,
        "State": 41330,
        "VideoAmt": 0,
        "PhotoAmt": 2,
        "Description": (
            "Urgent rescue case: Lucky was hit by a motorbike and needs wound dressing and antibiotics. "
            "Brave boy who still wags his tail when volunteers visit."
        ),
        "Emoji": "🦴",
        "Goal_USD": 60.0,
        "Raised_USD": 18.0,
    },
    {
        "PetID": "demo_puppy_06",
        "Name": "Biscuit",
        "Shelter": "Melaka Foster Group (Synthetic Demo)",
        "Type": 1,
        "Age": 2,
        "Breed1": 109,
        "Breed2": 307,
        "Gender": 2,
        "Color1": 3,
        "Color2": 5,
        "Color3": 0,
        "MaturitySize": 2,
        "FurLength": 2,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 2,
        "Health": 1,
        "Quantity": 1,
        "Fee": 100,
        "State": 41324,
        "VideoAmt": 1,
        "PhotoAmt": 5,
        "Description": (
            "Playful 2-month-old golden-mix puppy! Already dewormed and had first puppy shot. "
            "Friendly with kids, loves squeaky toys, and sleeps through the night."
        ),
        "Emoji": "🐾",
        "Goal_USD": 20.0,
        "Raised_USD": 14.0,
    },
]
