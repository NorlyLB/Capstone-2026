
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Assuming 'df' DataFrame is already loaded and cleaned from previous steps
# If running this script standalone, you would need to load your data here.

# Extract features from enrollment date
# Check if 'Enrollment_Date' column exists before processing
if 'Enrollment_Date' in df.columns:
    df['Enrollment_Date'] = pd.to_datetime(df['Enrollment_Date'])
    print("Converted 'Enrollment_Date' to datetime type:")
    df.info()

    df['Enrollment_Month'] = df['Enrollment_Date'].dt.month
    df['Enrollment_DayOfWeek'] = df['Enrollment_Date'].dt.dayofweek # Monday=0, Sunday=6

    # Drop the original 'Enrollment_Date' column as its information has been extracted
    df = df.drop('Enrollment_Date', axis=1)

    print("New date-based features created and 'Enrollment_Date' dropped. Current columns:")
    print(df.columns)
else:
    print("Warning: 'Enrollment_Date' column not found in DataFrame. Skipping date feature extraction.")

# Encode categorical features

# It's crucial to re-evaluate categorical_cols_to_encode after df has potentially been modified
categorical_cols_to_encode = df.select_dtypes(include='object').columns.tolist()

# Using get_dummies for one-hot encoding
df_encoded = pd.get_dummies(df, columns=categorical_cols_to_encode, drop_first=True)

print("Categorical variables one-hot encoded. Shape after encoding:", df_encoded.shape)
print("First 5 rows of the encoded dataframe:")
display(df_encoded.head())

# Scale numerical features
# Identify numerical columns (including any newly created date features if they were processed)
numerical_cols_to_scale = df_encoded.select_dtypes(include=['int64', 'float64']).columns.tolist()

scaler = StandardScaler()
df_scaled = df_encoded.copy()
df_scaled[numerical_cols_to_scale] = scaler.fit_transform(df_encoded[numerical_cols_to_scale])

print("Numerical features scaled. First 5 rows of the scaled dataframe:")
display(df_scaled.head())
