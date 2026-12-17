
import pandas as pd

# Sample customer inquiry data
data = {
    "budget_tier": [
        "High", "Medium", "Low", "High", "Medium",
        "Low", "High", "Medium", "Low", "High"
    ],

    "service_category": [
        "Web Development", "App Development",
        "Digital Marketing", "Web Development",
        "App Development", "Digital Marketing",
        "Web Development", "Digital Marketing",
        "App Development", "Web Development"
    ],

    "company_size": [
        "Large", "Medium", "Small", "Medium", "Large",
        "Small", "Large", "Small", "Medium", "Large"
    ],

    "message": [
        "Need an ecommerce website for my business",
        "Want to develop a mobile application",
        "Need social media marketing",
        "Looking for a professional business website",
        "Need an app for online shopping",
        "Interested in digital marketing",
        "Need a complete ecommerce solution",
        "Want to promote my company online",
        "Need a simple mobile application",
        "Looking for website development services"
    ],

    "inquiry_source": [
        "Website", "Referral", "Social Media", "Website",
        "Referral", "Social Media", "Website", "Social Media",
        "Referral", "Website"
    ]
}

# Create DataFrame
df = pd.DataFrame(data)

# Calculate message length
df["message_length"] = df["message"].str.len()

# Save original dataset
df.to_csv("lead_data.csv", index=False)

print("Lead dataset created successfully!")
print(df)
print("\nDataset shape:", df.shape)



# Select categorical columns
categorical_columns = [
    "budget_tier",
    "service_category",
    "company_size",
    "inquiry_source"
]

# Convert categorical data into numerical columns
encoded_df = pd.get_dummies(
    df,
    columns=categorical_columns,
    dtype=int
)

print("\nEncoded Dataset:")
print(encoded_df)

# Save encoded dataset
encoded_df.to_csv("lead_encoded_data.csv", index=False)

print("\nCategorical encoding completed!")
print("Encoded dataset saved successfully!")
