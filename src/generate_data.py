"""Deterministic dataset generator for Adult Income Classification using LightGBM."""

from pathlib import Path
import numpy as np
import pandas as pd


EDUCATION_MAP = {
    "HS-grad": 9,
    "Some-college": 10,
    "Assoc-voc": 11,
    "Bachelors": 13,
    "Masters": 14,
    "Prof-school": 15,
    "Doctorate": 16,
}


def generate_adult_income_dataset(n_samples: int = 5000, seed: int = 111) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(19, 72, size=n_samples)
    workclass = rng.choice(
        ["Private", "Self-emp-not-inc", "Self-emp-inc", "Local-gov", "Federal-gov", "State-gov"],
        size=n_samples,
        p=[0.68, 0.09, 0.05, 0.08, 0.05, 0.05],
    )
    educations = list(EDUCATION_MAP.keys())
    education = rng.choice(educations, size=n_samples, p=[0.30, 0.22, 0.08, 0.22, 0.11, 0.04, 0.03])
    education_num = np.array([EDUCATION_MAP[e] for e in education])
    marital_status = rng.choice(
        ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
        size=n_samples,
        p=[0.46, 0.33, 0.14, 0.04, 0.03],
    )
    occupation = rng.choice(
        ["Exec-managerial", "Prof-specialty", "Tech-support", "Sales", "Craft-repair", "Adm-clerical", "Other-service", "Handlers-cleaners"],
        size=n_samples,
        p=[0.16, 0.17, 0.09, 0.14, 0.14, 0.12, 0.11, 0.07],
    )
    relationship = np.where(
        marital_status == "Married-civ-spouse",
        rng.choice(["Husband", "Wife"], size=n_samples, p=[0.78, 0.22]),
        rng.choice(["Not-in-family", "Unmarried", "Own-child"], size=n_samples, p=[0.52, 0.26, 0.22]),
    )
    sex = np.where(relationship == "Husband", "Male", np.where(relationship == "Wife", "Female", rng.choice(["Male", "Female"], size=n_samples)))
    race = rng.choice(["White", "Asian-Pac-Islander", "Black", "Other"], size=n_samples, p=[0.78, 0.09, 0.10, 0.03])
    hours_per_week = np.clip(rng.normal(41, 10.5, n_samples).round().astype(int), 12, 85)
    capital_gain = np.where(rng.uniform(0, 1, n_samples) < 0.09, rng.integers(1500, 35000, n_samples), 0)
    capital_loss = np.where(rng.uniform(0, 1, n_samples) < 0.05, rng.integers(1200, 2600, n_samples), 0)
    native_country = rng.choice(["United-States", "India", "Mexico", "Canada", "Germany", "United-Kingdom"], size=n_samples, p=[0.82, 0.06, 0.05, 0.03, 0.02, 0.02])

    # Realistic nonlinear career-stage, degree x occupation, and hours interactions
    peak_career = ((age >= 32) & (age <= 58)).astype(float) * 1.45 - ((age < 25) | (age > 65)).astype(float) * 1.15
    degree_exec_synergy = ((education_num >= 13) & np.isin(occupation, ["Exec-managerial", "Prof-specialty", "Tech-support"])).astype(float) * 1.85
    overtime_degree_synergy = ((hours_per_week >= 45) & (education_num >= 13)).astype(float) * 1.25
    married_prime = ((marital_status == "Married-civ-spouse") & (age >= 28)).astype(float) * 1.75
    cap_gain_boost = np.where(capital_gain > 7000, 3.8, np.where(capital_gain > 0, 1.4, 0.0))

    logit = (
        -3.95
        + peak_career
        + degree_exec_synergy
        + overtime_degree_synergy
        + married_prime
        + cap_gain_boost
        + 0.30 * (education_num - 10)
        + 0.05 * (hours_per_week - 40)
        - 0.90 * np.isin(occupation, ["Other-service", "Handlers-cleaners"])
        + 0.85 * (workclass == "Self-emp-inc")
        + 1.10 * (capital_loss > 1800)
        + rng.normal(0, 0.32, n_samples)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    income = np.where(rng.uniform(0, 1, n_samples) < prob, ">50K", "<=50K")

    return pd.DataFrame(
        {
            "age": age,
            "workclass": workclass,
            "education": education,
            "education_num": education_num,
            "marital_status": marital_status,
            "occupation": occupation,
            "relationship": relationship,
            "race": race,
            "sex": sex,
            "capital_gain": capital_gain,
            "capital_loss": capital_loss,
            "hours_per_week": hours_per_week,
            "native_country": native_country,
            "income": income,
        }
    )


def main() -> None:
    out_path = Path(__file__).resolve().parent.parent / "data" / "adult_income_dataset.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_adult_income_dataset()
    df.to_csv(out_path, index=False)
    print(f"Saved dataset {df.shape} (>50K rate={(df['income'] == '>50K').mean():.2%}) to {out_path}")


if __name__ == "__main__":
    main()
