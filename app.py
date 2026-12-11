import streamlit as st
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression

iris = load_iris()
model = LogisticRegression(max_iter=1000)
model.fit(iris.data, iris.target)

st.title("Классификация цветов Iris")
st.write("Определение вида цветка с помощью машинного обучения")

a = st.slider("Длина чашелистика", 4.0, 8.0, 5.1)
b = st.slider("Ширина чашелистика", 2.0, 5.0, 3.5)
c = st.slider("Длина лепестка", 1.0, 7.0, 1.4)
d = st.slider("Ширина лепестка", 0.1, 3.0, 0.2)

if st.button("Определить вид цветка"):
    prediction = model.predict([[a, b, c, d]])
    st.success(iris.target_names[prediction[0]])
