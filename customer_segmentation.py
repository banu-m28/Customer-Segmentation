import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
data = {
    "CustomerID": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    "Annual_Income": [15, 16, 17, 18, 50, 55, 60, 80, 85, 90],
    "Spending_Score": [80, 75, 85, 70, 50, 55, 60, 20, 25, 15]
}
df = pd.DataFrame(data)
print("CUSTOMER DATASET")
print(df)
X = df[["Annual_Income", "Spending_Score"]]
model = KMeans(n_clusters=3, random_state=42, n_init=10)
df["Cluster"] = model.fit_predict(X)
print("\nCUSTOMER SEGMENTATION RESULT")
print(df)
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Annual_Income"],
    df["Spending_Score"],
    c=df["Cluster"]
)
plt.xlabel("Annual Income")
plt.ylabel("Spending Score")
plt.title("Customer Segmentation using K-Means")
plt.show()