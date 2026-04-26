import streamlit as st
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.title("📊 Customer Segmentation")

# Train dummy model (replace with saved model if you have)
scaler = StandardScaler()
kmeans = KMeans(n_clusters=4, random_state=42)

X = np.random.rand(100,4)
X_scaled = scaler.fit_transform(X)
kmeans.fit(X_scaled)

# Inputs
income = st.number_input("Annual Income")
purchase = st.number_input("Purchase Amount")
frequency = st.number_input("Purchase Frequency")
loyalty = st.number_input("Loyalty Score")

if st.button("Predict Cluster"):
    data = np.array([[income, purchase, frequency, loyalty]])
    data_scaled = scaler.transform(data)
    cluster = kmeans.predict(data_scaled)[0]

    st.success(f"Customer belongs to Cluster {cluster}")