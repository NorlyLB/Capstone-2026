
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('ggplot')

# Analyze numerical and categorical features

print("### 1. Distributions of Numerical Features ###")

numerical_cols_eda = ['Age', 'Daily_Learning_Hours', 'Quizzes_Attempted', 'Assignments_Submitted', 'Course_Completion_Rate(%)', 'Satisfaction_Score(1-5)']

plt.figure(figsize=(18, 12))
for i, col in enumerate(numerical_cols_eda):
    plt.subplot(3, 2, i + 1)
    sns.histplot(df[col], kde=True)
    plt.title(f'Distribution of {col}')
    plt.xlabel('')
    plt.ylabel('')
plt.tight_layout()
plt.show()

categorical_cols = df.select_dtypes(include='object').columns.tolist()

plt.figure(figsize=(20, 15))
for i, col in enumerate(categorical_cols):
    plt.subplot(3, 3, i + 1)
    sns.countplot(y=df[col], order=df[col].value_counts().index, palette='viridis')
    plt.title(f'Distribution of {col}')
    plt.xlabel('Count')
    plt.ylabel('')
plt.tight_layout()
plt.show()

# Investigate how features relate to target variables

print("#### 3.1. Numerical Features vs. Target Variables ####")

plt.figure(figsize=(18, 12))
for i, col in enumerate(['Age', 'Daily_Learning_Hours', 'Quizzes_Attempted', 'Assignments_Submitted']):
    plt.subplot(2, 2, i + 1)
    sns.scatterplot(x=df[col], y=df['Course_Completion_Rate(%)'], alpha=0.6)
    plt.title(f'{col} vs. Course Completion Rate')
plt.tight_layout()
plt.show()

plt.figure(figsize=(18, 12))
for i, col in enumerate(['Age', 'Daily_Learning_Hours', 'Quizzes_Attempted', 'Assignments_Submitted']):
    plt.subplot(2, 2, i + 1)
    sns.boxplot(x=df['Satisfaction_Score(1-5)'], y=df[col])
    plt.title(f'{col} vs. Satisfaction Score')
plt.tight_layout()
plt.show()


print("#### 3.2. Categorical Features vs. Target Variables ####")

for col in categorical_cols:
    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df[col], y=df['Course_Completion_Rate(%)'], palette='coolwarm')
    plt.title(f'Course Completion Rate by {col}')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(10, 6))
    sns.boxplot(x=df[col], y=df['Satisfaction_Score(1-5)'], palette='coolwarm')
    plt.title(f'Satisfaction Score by {col}')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# Check correlation of numerical features

plt.figure(figsize=(10, 8))
sns.heatmap(df[numerical_cols_eda].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Matrix of Numerical Features')
plt.show()
