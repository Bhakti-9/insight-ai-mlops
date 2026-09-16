import numpy as np
import pandas as pd

np.random.seed(42)

n_samples = 5000

age = np.random.randint(18, 70, n_samples)
monthly_charges = np.random.normal(65, 20, n_samples)
tenure = np.random.randint(1, 73, n_samples)
support_calls = np.random.poisson(2, n_samples)

contract = np.random.choice(
    ["Monthly", "Yearly"],
    size=n_samples,
    p=[0.7, 0.3]
)

# Generate churn probability
logit = (
    -2.0
    + 0.04 * (monthly_charges - 65)
    - 0.03 * tenure
    + 0.35 * support_calls
    + 0.8 * (contract == "Monthly")
)

probability = 1 / (1 + np.exp(-logit))

churn = np.random.binomial(1, probability)

df = pd.DataFrame({
    "age": age,
    "monthly_charges": monthly_charges,
    "tenure": tenure,
    "support_calls": support_calls,
    "contract": contract,
    "churn": churn
})

df.to_csv("data/customer_churn.csv", index=False)

print("Dataset created successfully!")
print(df.head())
print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df["churn"].value_counts())