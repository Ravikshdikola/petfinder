"""PawMatch & Micro-Sponsor — Streamlit App for PetFinder.my AI Fur Good."""

from __future__ import annotations

import datetime as dt
import io
import uuid
from typing import Any

import pandas as pd
import streamlit as st

from predictor import find_bundle_path, load_bundle, predict_pet, register_pickle_compat
from sample_pets import (
    ADOPTION_SPEED_LABELS,
    CAT_BREEDS,
    COLORS_MAP,
    DOG_BREEDS,
    FUR_MAP,
    GENDER_MAP,
    HEALTH_MAP,
    MATURITY_MAP,
    SAMPLE_PETS,
    SPECIES_MAP,
    STATES_MAP,
    YES_NO_MAP,
)

st.set_page_config(
    page_title="PawMatch & Micro-Sponsor | AI Fur Good",
    page_icon="🐾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle styling for urgency badges and clean cards
st.markdown(
    """
    <style>
    .badge-high {
        background-color: #fde8e8; color: #b91c1c; border: 1px solid #f8b4b4;
        padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem;
    }
    .badge-med {
        background-color: #fef3c7; color: #92400e; border: 1px solid #fcd34d;
        padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem;
    }
    .badge-std {
        background-color: #d1fae5; color: #065f46; border: 1px solid #6ee7b7;
        padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 0.78rem;
    }
    .pet-card {
        border: 1px solid #e5e7eb; border-radius: 12px; padding: 16px;
        background-color: #ffffff; margin-bottom: 14px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def get_cached_bundle(bundle_bytes: bytes | None = None):
    if bundle_bytes is not None:
        import joblib

        register_pickle_compat()
        loaded = joblib.load(io.BytesIO(bundle_bytes))
        mode = "v2_ensemble" if "xgb" in loaded and "lgb" in loaded else "v1_lgb"
        return loaded, mode
    return load_bundle()


def init_session_state() -> None:
    if "pets" not in st.session_state:
        st.session_state.pets = [dict(p) for p in SAMPLE_PETS]
    if "cart" not in st.session_state:
        st.session_state.cart = []
    if "receipts" not in st.session_state:
        st.session_state.receipts = []
    if "total_sandbox_raised" not in st.session_state:
        st.session_state.total_sandbox_raised = 0.0


def badge_html(band: str) -> str:
    if band == "HIGH URGENCY":
        return '<span class="badge-high">HIGH URGENCY</span>'
    if band == "MEDIUM":
        return '<span class="badge-med">MEDIUM URGENCY</span>'
    return '<span class="badge-std">STANDARD</span>'


def calculate_gateway_fee(gross: float, rail: str) -> float:
    if gross <= 0:
        return 0.0
    if rail.startswith("Local QR"):
        return round(gross * 0.01, 2)
    return round(gross * 0.029 + 0.30, 2)


def add_to_cart(pet: dict[str, Any], tier_title: str, amount: float) -> None:
    st.session_state.cart.append(
        {
            "pet_id": pet["PetID"],
            "pet_name": pet["Name"] or f"Unnamed {SPECIES_MAP.get(pet['Type'], 'Pet')}",
            "shelter": pet.get("Shelter", "Partner Shelter"),
            "tier": tier_title,
            "amount": float(amount),
        }
    )


def checkout_cart(rail: str, cover_fee: bool) -> None:
    if not st.session_state.cart:
        return
    subtotal = sum(item["amount"] for item in st.session_state.cart)
    fee = calculate_gateway_fee(subtotal, rail)
    donor_total = round(subtotal + fee, 2) if cover_fee else round(subtotal, 2)
    net_to_shelters = round(subtotal, 2) if cover_fee else round(max(subtotal - fee, 0.0), 2)

    # Apply funds proportionally to each pet in the cart
    pet_lookup = {p["PetID"]: p for p in st.session_state.pets}
    net_ratio = net_to_shelters / max(subtotal, 1e-9)
    for item in st.session_state.cart:
        if item["pet_id"] in pet_lookup:
            pet_lookup[item["pet_id"]]["Raised_USD"] = round(
                pet_lookup[item["pet_id"]]["Raised_USD"] + item["amount"] * net_ratio, 2
            )

    receipt = {
        "receipt_id": f"PAW-{uuid.uuid4().hex[:8].upper()}",
        "timestamp": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "rail": rail,
        "subtotal_usd": round(subtotal, 2),
        "gateway_fee_usd": fee,
        "donor_paid_usd": donor_total,
        "net_to_shelters_usd": net_to_shelters,
        "items": list(st.session_state.cart),
    }
    st.session_state.receipts.insert(0, receipt)
    st.session_state.total_sandbox_raised = round(st.session_state.total_sandbox_raised + net_to_shelters, 2)
    st.session_state.cart = []


init_session_state()

# --- Sidebar: Model Status + Sandbox Checkout Cart ---
with st.sidebar:
    st.title("🐾 PawMatch Control")
    uploaded_bundle = st.file_uploader(
        "Optional: Upload `.joblib` model bundle",
        type=["joblib"],
        help="Auto-loads artifacts_v2/pawmatch_urgency_bundle_v2.joblib if present on disk.",
    )
    bundle_bytes = uploaded_bundle.getvalue() if uploaded_bundle is not None else None
    bundle, model_mode = get_cached_bundle(bundle_bytes)

    if model_mode == "v2_ensemble":
        st.success("Model Active: **v2 Ensemble** (LGB + XGB + Ridge)")
    elif model_mode == "v1_lgb":
        st.info("Model Active: **v1 LightGBM**")
    else:
        found = find_bundle_path()
        st.warning(
            "Model Mode: **Demo Heuristic Fallback**\n\n"
            "Place `pawmatch_urgency_bundle_v2.joblib` in `artifacts_v2/` or upload it above for live ML inference."
        )

    st.divider()
    st.subheader("🛒 Sponsorship Cart (Sandbox)")
    if not st.session_state.cart:
        st.caption("No items yet. Click any micro-tier button on a pet card to sponsor.")
    else:
        for idx, item in enumerate(st.session_state.cart):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"**{item['pet_name']}** — {item['tier']} (`${item['amount']:.2f}`)")
            if c2.button("✕", key=f"rm_cart_{idx}"):
                st.session_state.cart.pop(idx)
                st.rerun()

        rail = st.radio(
            "Payment Rail",
            ["Local QR / FPX (1.0% fee)", "Credit/Debit Card (2.9% + $0.30)"],
            index=0,
        )
        cover_fee = st.checkbox("Donor covers processing fee (+100% net to shelter)", value=True)

        subtotal = sum(i["amount"] for i in st.session_state.cart)
        fee = calculate_gateway_fee(subtotal, rail)
        donor_pays = subtotal + fee if cover_fee else subtotal
        net_shelter = subtotal if cover_fee else max(subtotal - fee, 0.0)

        st.metric("Total You Pay (Simulated)", f"${donor_pays:.2f}", f"Fee: ${fee:.2f}")
        st.caption(f"Net delivered to shelters: **${net_shelter:.2f}** ({net_shelter / max(donor_pays, 1e-9) * 100:.1f}%)")

        if st.button("✅ Complete Sandbox Checkout", type="primary", use_container_width=True):
            checkout_cart(rail, cover_fee)
            st.toast("Sandbox sponsorship completed! Impact receipt generated.", icon="🎉")
            st.rerun()

    if st.session_state.receipts:
        st.divider()
        st.subheader("🧾 Latest Sandbox Receipt")
        latest = st.session_state.receipts[0]
        st.success(
            f"**{latest['receipt_id']}** ({latest['timestamp']})\n\n"
            f"Paid: `${latest['donor_paid_usd']:.2f}` | Net to Shelters: **`${latest['net_to_shelters_usd']:.2f}`**\n\n"
            f"Rail: {latest['rail']}"
        )

# --- Header & KPI Strip ---
st.title("🐾 PawMatch & Micro-Sponsor")
st.caption(
    "AI-powered micro-fundraising system for **PetFinder.my – AI Fur Good** | "
    "Demo uses synthetic starter-schema profiles & sandbox payments (zero live scraping)."
)

scored_pets = []
for pet in st.session_state.pets:
    res = predict_pet(pet, bundle, model_mode)
    scored_pets.append((pet, res))

k1, k2, k3, k4 = st.columns(4)
k1.metric("Active Demo Pets", len(scored_pets))
k2.metric("High-Urgency Alerts", sum(1 for _, r in scored_pets if r.priority_band == "HIGH URGENCY"))
avg_lat = round(sum(r.latency_ms for _, r in scored_pets) / max(len(scored_pets), 1), 2)
k3.metric("Avg CPU Inference", f"{avg_lat} ms/pet")
k4.metric("Sandbox Funds Raised", f"${sum(p['Raised_USD'] for p, _ in scored_pets):.2f}", f"+${st.session_state.total_sandbox_raised:.2f} session")

tab_donor, tab_rescuer, tab_proof = st.tabs(
    ["💛 Donor: Sponsor-a-Stay Feed", "🩺 Rescuer: Live AI Scorer & Optimizer", "📊 Model Proof & Unit Economics"]
)

# ==============================================================================
# TAB 1: DONOR FEED
# ==============================================================================
with tab_donor:
    st.subheader("Urgency-Ranked Micro-Sponsorship Feed")
    st.write(
        "Instead of letting cute puppies capture all organic clicks, PawMatch surfaces **long-stay and medically "
        "vulnerable pets** paired with concrete `$3–$18` micro-sponsorship tiers."
    )

    f1, f2, f3 = st.columns(3)
    species_filter = f1.selectbox("Species", ["All", "Dog", "Cat"])
    band_filter = f2.selectbox("Urgency Priority", ["All", "HIGH URGENCY", "MEDIUM", "STANDARD"])
    sort_by = f3.selectbox("Sort By", ["AI Urgency Score (High → Low)", "Least Funded (%)", "Age (Oldest First)"])

    filtered = [
        (p, r)
        for p, r in scored_pets
        if (species_filter == "All" or SPECIES_MAP.get(p["Type"]) == species_filter)
        and (band_filter == "All" or r.priority_band == band_filter)
    ]

    if sort_by == "AI Urgency Score (High → Low)":
        filtered.sort(key=lambda pr: pr[1].urgency_score, reverse=True)
    elif sort_by == "Least Funded (%)":
        filtered.sort(key=lambda pr: pr[0]["Raised_USD"] / max(pr[0]["Goal_USD"], 1.0))
    else:
        filtered.sort(key=lambda pr: pr[0]["Age"], reverse=True)

    if not filtered:
        st.info("No pets match the selected filters.")
    else:
        for pet, res in filtered:
            pet_name = pet["Name"] or f"Unnamed {SPECIES_MAP.get(pet['Type'], 'Pet')}"
            species_name = SPECIES_MAP.get(pet["Type"], "Pet")
            breed_name = (DOG_BREEDS if pet["Type"] == 1 else CAT_BREEDS).get(pet["Breed1"], f"Breed #{pet['Breed1']}")
            state_name = STATES_MAP.get(pet["State"], f"State {pet['State']}")
            pct_funded = min(pet["Raised_USD"] / max(pet["Goal_USD"], 1.0), 1.0)

            with st.container(border=True):
                left, right = st.columns([2.2, 1.8])
                with left:
                    st.markdown(
                        f"### {pet.get('Emoji', '🐾')} {pet_name} &nbsp; {badge_html(res.priority_band)}",
                        unsafe_allow_html=True,
                    )
                    st.caption(
                        f"**{species_name}** • {breed_name} • **{pet['Age']} months** • "
                        f"{state_name} • {pet.get('Shelter', 'Demo Shelter')}"
                    )
                    if pet.get("UploadedImageBytes"):
                        st.image(pet["UploadedImageBytes"], width=220)
                    st.write(pet["Description"] or "*No bio provided yet.*")

                    # Medical & listing badges
                    st.caption(
                        f"Vaccinated: **{YES_NO_MAP.get(pet['Vaccinated'])}** | "
                        f"Dewormed: **{YES_NO_MAP.get(pet['Dewormed'])}** | "
                        f"Sterilized: **{YES_NO_MAP.get(pet['Sterilized'])}** | "
                        f"Health: **{HEALTH_MAP.get(pet['Health'])}** | "
                        f"Photos: **{pet['PhotoAmt']}**"
                    )

                with right:
                    m1, m2 = st.columns(2)
                    m1.metric("AI Urgency Score", f"{res.urgency_score} / 100")
                    m2.metric("Pred Stay Risk", f"{res.pred_stay_score} / 4.0", f"Class {res.pred_speed_class}")

                    st.progress(pct_funded, text=f"Funded: ${pet['Raised_USD']:.2f} of ${pet['Goal_USD']:.2f} goal")

                    st.markdown("**Choose a Micro-Sponsorship Tier:**")
                    for t_idx, tier in enumerate(res.tiers):
                        btn_label = f"➕ ${tier['amount']:.0f} — {tier['title']}"
                        if st.button(btn_label, key=f"add_{pet['PetID']}_{t_idx}", use_container_width=True, help=tier["impact"]):
                            add_to_cart(pet, tier["title"], tier["amount"])
                            st.toast(f"Added ${tier['amount']:.0f} for {pet_name} to cart!", icon="🛒")
                            st.rerun()

# ==============================================================================
# TAB 2: RESCUER LIVE AI SCORER & OPTIMIZER
# ==============================================================================
with tab_rescuer:
    st.subheader("Live AI Listing Evaluator & Rescuer Optimizer")
    st.write(
        "Test the model on **any new, unseen pet listing**. Get instant stay-urgency predictions, "
        "auto-generated sponsorship tiers, and actionable tips to improve adoption speed."
    )

    with st.form("rescuer_live_form"):
        c1, c2, c3 = st.columns(3)
        in_name = c1.text_input("Pet Name (optional)", value="Mochi")
        in_type = c2.selectbox("Species", [1, 2], format_func=lambda x: SPECIES_MAP[x])
        in_age = c3.number_input("Age (months)", min_value=0, max_value=240, value=48)

        c4, c5, c6 = st.columns(3)
        breed_dict = DOG_BREEDS if in_type == 1 else CAT_BREEDS
        in_breed1 = c4.selectbox("Primary Breed", list(breed_dict.keys()), format_func=lambda x: breed_dict[x])
        in_gender = c5.selectbox("Gender", list(GENDER_MAP.keys()), format_func=lambda x: GENDER_MAP[x])
        in_state = c6.selectbox("State", list(STATES_MAP.keys()), format_func=lambda x: STATES_MAP[x])

        c7, c8, c9, c10 = st.columns(4)
        in_vacc = c7.selectbox("Vaccinated", list(YES_NO_MAP.keys()), index=1, format_func=lambda x: YES_NO_MAP[x])
        in_deworm = c8.selectbox("Dewormed", list(YES_NO_MAP.keys()), index=1, format_func=lambda x: YES_NO_MAP[x])
        in_steril = c9.selectbox("Sterilized", list(YES_NO_MAP.keys()), index=1, format_func=lambda x: YES_NO_MAP[x])
        in_health = c10.selectbox("Health Status", list(HEALTH_MAP.keys()), index=1, format_func=lambda x: HEALTH_MAP[x])

        c11, c12, c13, c14 = st.columns(4)
        in_size = c11.selectbox("Maturity Size", list(MATURITY_MAP.keys()), index=1, format_func=lambda x: MATURITY_MAP[x])
        in_fur = c12.selectbox("Fur Length", list(FUR_MAP.keys()), index=0, format_func=lambda x: FUR_MAP[x])
        in_photos = c13.number_input("Number of Photos", min_value=0, max_value=30, value=1)
        in_fee = c14.number_input("Adoption Fee (MYR)", min_value=0, max_value=2000, value=0)

        in_desc = st.text_area(
            "Pet Description / Story",
            value="Rescued senior mixed breed found near market. Gentle and calm, needs vaccine booster and loving home.",
            height=90,
        )
        uploaded_photo = st.file_uploader("Optional Pet Photo Preview (for demo card)", type=["jpg", "jpeg", "png", "webp"])

        col_btn1, col_btn2 = st.columns(2)
        run_eval = col_btn1.form_submit_button("⚡ Run Live AI Evaluation", type="primary", use_container_width=True)
        publish_feed = col_btn2.form_submit_button("📣 Evaluate & Publish to Donor Feed", use_container_width=True)

    if run_eval or publish_feed:
        effective_photos = max(int(in_photos), 1) if uploaded_photo is not None else int(in_photos)
        new_pet = {
            "PetID": f"live_{uuid.uuid4().hex[:6]}",
            "Name": in_name.strip(),
            "Shelter": "Live Rescuer Submission (Demo)",
            "Type": in_type,
            "Age": int(in_age),
            "Breed1": in_breed1,
            "Breed2": 0,
            "Gender": in_gender,
            "Color1": 2,
            "Color2": 0,
            "Color3": 0,
            "MaturitySize": in_size,
            "FurLength": in_fur,
            "Vaccinated": in_vacc,
            "Dewormed": in_deworm,
            "Sterilized": in_steril,
            "Health": in_health,
            "Quantity": 1,
            "Fee": float(in_fee),
            "State": in_state,
            "VideoAmt": 0,
            "PhotoAmt": effective_photos,
            "Description": in_desc,
            "Emoji": "🐕" if in_type == 1 else "🐈",
            "Goal_USD": 40.0,
            "Raised_USD": 0.0,
            "UploadedImageBytes": uploaded_photo.getvalue() if uploaded_photo is not None else None,
        }

        live_res = predict_pet(new_pet, bundle, model_mode)

        # What-If Optimizer Comparison (simulate adding 4 photos + expanded bio + sterilization)
        improved_pet = dict(new_pet)
        improved_pet["PhotoAmt"] = max(effective_photos, 4)
        improved_pet["Sterilized"] = 1
        improved_pet["Vaccinated"] = 1
        if len(in_desc.split()) < 35:
            improved_pet["Description"] = (
                in_desc + " Friendly with people, leash-trained, enjoys daily walks, and ready for a quiet indoor home."
            )
        improved_res = predict_pet(improved_pet, bundle, model_mode)

        if publish_feed:
            st.session_state.pets.insert(0, new_pet)
            st.success("Published to Donor Feed! Switch to the **Sponsor-a-Stay Feed** tab to sponsor this pet.")

        st.markdown("---")
        st.markdown(f"### Evaluation Results &nbsp; {badge_html(live_res.priority_band)}", unsafe_allow_html=True)

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Urgency Score", f"{live_res.urgency_score} / 100")
        r2.metric("Predicted Stay Risk", f"{live_res.pred_stay_score} / 4.0")
        r3.metric("Predicted Speed Class", f"Class {live_res.pred_speed_class}")
        r4.metric("CPU Inference Time", f"{live_res.latency_ms} ms")
        st.caption(f"Interpretation: **{ADOPTION_SPEED_LABELS.get(live_res.pred_speed_class)}** (Engine: `{live_res.mode}`)")

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### Auto-Generated Micro-Sponsorship Tiers")
            for tier in live_res.tiers:
                st.info(f"**${tier['amount']:.0f} — {tier['title']}**\n\n{tier['impact']}")
        with c_right:
            st.markdown("#### Rescuer Listing Optimization Tips")
            for tip in live_res.tips:
                st.warning(f"💡 {tip}")

            delta_stay = round(improved_res.pred_stay_score - live_res.pred_stay_score, 2)
            st.success(
                f"**What-If Impact (4+ photos + expanded bio + sterilized/vaccinated):**\n\n"
                f"Predicted Stay Risk shifts from `{live_res.pred_stay_score}` → **`{improved_res.pred_stay_score}`** "
                f"(`{delta_stay:+.2f}` classes)."
            )

# ==============================================================================
# TAB 3: MODEL PROOF & UNIT ECONOMICS
# ==============================================================================
with tab_proof:
    st.subheader("Validated ML Performance (Leak-Free GroupKFold by `RescuerID`)")
    st.write(
        "All models were validated in our Kaggle Notebook using **10-fold `GroupKFold` on `RescuerID`** "
        "(0 rescuer overlap between dev and holdout) so performance reflects brand-new rescuers in production."
    )

    bench_df = pd.DataFrame(
        [
            {"Model": "Naive Mean Baseline", "OOF RMSE": "1.1764 [1.1669, 1.1863]", "OOF MAE": "1.0391", "OOF QWK": "0.0000"},
            {"Model": "v1 Single LightGBM (baseline features)", "OOF RMSE": "—", "OOF MAE": "—", "OOF QWK": "0.3724"},
            {"Model": "v2 Ridge (rich sentiment + OHE + text SVD)", "OOF RMSE": "1.0834 [1.0721, 1.0948]", "OOF MAE": "0.9099", "OOF QWK": "0.3713"},
            {"Model": "v2 LightGBM (improved features)", "OOF RMSE": "1.0801 [1.0692, 1.0907]", "OOF MAE": "0.9124", "OOF QWK": "0.3774"},
            {"Model": "v2 XGBoost (improved features)", "OOF RMSE": "1.0782 [1.0675, 1.0886]", "OOF MAE": "0.9104", "OOF QWK": "0.3797"},
            {"Model": "v2 Ensemble (0.2 LGB + 0.5 XGB + 0.3 Ridge)", "OOF RMSE": "1.0744 [1.0635, 1.0851]", "OOF MAE": "0.9072", "OOF QWK": "0.3888"},
        ]
    )
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Holdout Test QWK", "0.3830", "+0.0072 vs v1 (0.3758)")
    b2.metric("Compressed Bundle Size", "17.32 MB", "Zero GPU needed")
    b3.metric("Single-Pet CPU Latency", "1.78 ms", "LightGBM benchmark")
    b4.metric("Est. Compute Cost", "~$0.0005", "per 1,000 predictions")

    st.divider()
    st.subheader("Interactive Unit Economics & Gateway Fee Calculator")
    st.write(
        "Micro-donations (`$3–$10`) can suffer high fee drag on credit cards (`2.9% + $0.30`). "
        "Pairing PawMatch with **local QR/FPX rails (`1.0%`)** or **donor-covered fees / cart bundling** preserves net shelter funds."
    )

    u1, u2, u3, u4 = st.columns(4)
    monthly_visits = u1.slider("Monthly Listing Views", 5_000, 100_000, 20_000, step=5_000)
    conv_pct = u2.slider("Micro-Sponsor Conversion (%)", 1.0, 6.0, 3.2, step=0.2)
    avg_gift = u3.slider("Avg Micro-Sponsorship ($)", 3.0, 20.0, 6.5, step=0.5)
    hosting_cost = u4.number_input("Monthly CPU Hosting ($)", min_value=0.0, max_value=100.0, value=5.0, step=1.0)

    n_gifts = monthly_visits * (conv_pct / 100.0)
    gross_rev = n_gifts * avg_gift
    card_fees = n_gifts * (avg_gift * 0.029 + 0.30)
    qr_fees = n_gifts * (avg_gift * 0.010)
    infer_cost = (monthly_visits / 1000.0) * 0.0005

    econ_df = pd.DataFrame(
        [
            {
                "Payment Rail": "Standard Card (2.9% + $0.30)",
                "Monthly Gifts": int(round(n_gifts)),
                "Gross ($)": round(gross_rev, 2),
                "Gateway Fees ($)": round(card_fees, 2),
                "Hosting + ML ($)": round(hosting_cost + infer_cost, 2),
                "Net to Shelters ($)": round(gross_rev - card_fees - hosting_cost - infer_cost, 2),
                "Fee + Infra Drag (%)": round((card_fees + hosting_cost + infer_cost) / max(gross_rev, 1e-9) * 100, 2),
            },
            {
                "Payment Rail": "Local QR / FPX / Bundled Cart (1.0%)",
                "Monthly Gifts": int(round(n_gifts)),
                "Gross ($)": round(gross_rev, 2),
                "Gateway Fees ($)": round(qr_fees, 2),
                "Hosting + ML ($)": round(hosting_cost + infer_cost, 2),
                "Net to Shelters ($)": round(gross_rev - qr_fees - hosting_cost - infer_cost, 2),
                "Fee + Infra Drag (%)": round((qr_fees + hosting_cost + infer_cost) / max(gross_rev, 1e-9) * 100, 2),
            },
        ]
    )
    st.dataframe(econ_df, use_container_width=True, hide_index=True)
