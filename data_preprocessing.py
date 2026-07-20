import pandas as pd

# Load Dataset
df = pd.read_csv("Dataset/foods.csv")

# Drop unnecessary columns
cols_to_drop = [
    "fdc_id",
    "food_name",
    "data_type",
    "food_category",
    "brand_owner",
    "brand_name",
    "ingredients",
    "serving_unit",
    "household_serving",
    "vitamin_c_mg"
]

df.drop(columns=cols_to_drop, inplace=True)

# Save processed dataset
df.to_csv("Dataset/processed_foods.csv", index=False)

print("Processed dataset saved successfully.")