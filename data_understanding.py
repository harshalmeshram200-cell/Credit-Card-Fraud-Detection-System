import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
import seaborn as sns
print("Liabraries imported successfully...")
df = pd.read_csv("creditcard.csv")
print("Dataset loaded successfully...")
print("Dataset shape : ",df.shape)
print(df.head())

# Understanding the dataset 
print("\n Dataset Information :")
print(df.info())
#Chech ststistatical summary :
print("\n Statistatical Summary :")
print(df.describe())
# Check missing values :
print("\n Check the missing values :")
print(df.isnull().sum())
# Check duplicate records 
print("\n Check duplicate records :")
print(df.duplicated().sum())        # 1081 duplicate records
#Chech the fraud and genuine transactions
print("\n Transaction Distribution : ")
print(df["Class"].value_counts())    # class = 0 --> legimated transactions
                                     # class = 1 --> Fraudlent transactions.
# now calculate percentage :
print("\n Calculate transactions percentage :")
print(df["Class"].value_counts(normalize= True)*100)       # 0    99.827251 (Geniune transactions)
1                                                          #    0.172749   ( Fraud transactions)


# Create our firsr visualization
plt.figure(figsize=(7,5))
sns.countplot(x="Class",data=df) 
plt.title("Fraud vs Genuine Transactions")
plt.xlabel("Transaction class")
plt.ylabel("Number of Transactions")
plt.show()        # This graph shows : Class 0 : very high number ofgenuine transactions.        
           # class 1 : very small number of fraudlent transactions. ( This imbalence is a major challenge we'll handle during model training)                     
           
# Investigate duplicate records 
# Count exat duplicate records
duplicate_count = df.duplicated().sum()
print("Exat duplicate Records :",duplicate_count)

#Store all duplicate rows
duplicate_rows = df[df.duplicated(keep=False)]

#Display first 10 duplicate rows
print("\n Sample duplicate Records :")
print(duplicate_rows.head(10))

#check dupliacte records by class
print("\n Duplicate records by class : ")
print(duplicate_rows["Class"].value_counts())


# Check dupliactes without the target column
feature_columns = df.drop(columns=["Class"]).columns
feature_duplicates =df.duplicated(
    subset=feature_columns
).sum()
print('duplicate Feature records :',feature_duplicates)

# FEATURE ANALYSIS :
# Analyza transaction amount 
print("\n Transaction amount statistics :")
print(df["Amount"].describe())   # This help us to understand average,minimum,maximum,median transactions amount.

# Compare genuine vs fraudlent amounts
print("\n Average amount by by transaction class :")
print(df.groupby("Class")["Amount"].mean())

# Visualize transaction amounts :
plt.figure(figsize=(8,5))
sns.boxplot(x="Class",y="Amount",data=df)

plt.title("Transaction Amount : Fraud vs Genuine")
plt.xlabel("Transaction Class")
plt.ylabel("Transaction Amount")
plt.show()


# now Create Correlation heatmap :
plt.Figure(figsize=(14,10))
correlation = df.corr()
sns.heatmap(
    correlation,
    cmap="coolwarm",
    annot = False
)
plt.title("Feature Correlation Heatmap")
plt.show()


#Correlation with fraud :
# Calculate correlation with target column
class_correlation = df.corr()["Class"]
# sort correlation
class_correlation = class_correlation.sort_values(
    ascending=False
)
print("\n Feature cprrelation with Fraud ")


# Visualize the strongest realtion :
# Remove class itself
feature_corr = class_correlation.drop("Class")

# Select top 10 positive negative correlation 
top_features = pd.concat([
    feature_corr.head(10),
    feature_corr.tail(10)
])
plt.figure(figsize=(10,7))
top_features.sort_values().plot(kind = "barh")

plt.title("Top Features Correlated with Fraud")
plt.xlabel("Correlation Value")
plt.ylabel("Features")
plt.tight_layout()
plt.show()

# Improve transacrion amount visualization :
# Let's use a logarithmic transaction for visualizarion only :
plt.figure(figsize=(8,5))
df["Log_Amount"] = np.log1p(df["Amount"])
sns.boxplot(x="Class",y="Log_Amount",data=df)
plt.title("Log Transaction Amount : Fraud vs Genuine")
plt.xlabel("Transaction Class")
plt.ylabel("Log(1+Amount)")
plt.show()


#print the exat correlation values :
print("\n Top 5 positive Correlations : ")
print(feature_corr.sort_values(ascending = False).head(5))

print("\n Top 5 Negative correlations : ")
print(feature_corr.sort_values().head(5))