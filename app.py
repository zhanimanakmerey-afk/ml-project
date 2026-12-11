import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(
    page_title="Iris ML Service",
    page_icon="🌸",
    layout="wide"
)

st.title("🌸 Классификация цветов Iris")
st.write("Определение вида цветка с помощью машинного обучения")

st.image(
    "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg",
    width=300
)

# Загрузка данных
iris = load_iris()

df = pd.DataFrame(
    iris.data,
    columns=iris.feature_names
)

df["Вид цветка"] = [
    iris.target_names[i] for i in iris.target
]

# Информация о данных
st.header("1. Информация о данных")

col1, col2, col3 = st.columns(3)

col1.metric("Количество объектов", len(df))
col2.metric("Количество признаков", 4)
col3.metric("Количество классов", 3)

st.dataframe(df.head(10))
st.subheader("Статистические характеристики")
st.dataframe(df.describe())

# Разведочный анализ данных
st.header("2. Анализ данных (EDA)")

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for i in range(3):
    axes[i].hist(
        iris.data[:, i],
        bins=15,
        color="mediumpurple",
        edgecolor="white"
    )
    axes[i].set_title(iris.feature_names[i])
    axes[i].set_ylabel("Frequency")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Корреляционная матрица
st.subheader("Корреляционная матрица")

corr = df[iris.feature_names].corr()

fig, ax = plt.subplots()
im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)

ax.set_xticks(range(4))
ax.set_yticks(range(4))
ax.set_xticklabels(iris.feature_names, rotation=45, ha="right")
ax.set_yticklabels(iris.feature_names)

for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}",
                ha="center", va="center")

fig.colorbar(im)
plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# Обучение модели
X_train, X_test, y_train, y_test = train_test_split(
    iris.data,
    iris.target,
    test_size=0.2,
    random_state=42,
    stratify=iris.target
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

st.header("3. Оценка модели")
st.metric("Accuracy", f"{accuracy:.2%}")

st.subheader("Матрица ошибок")

cm = confusion_matrix(y_test, predictions)

st.dataframe(pd.DataFrame(
    cm,
    index=iris.target_names,
    columns=iris.target_names
))

# Прогнозирование
st.header("4. Определение вида цветка")

a = st.slider("Длина чашелистика (см)", 4.0, 8.0, 5.1)
b = st.slider("Ширина чашелистика (см)", 2.0, 5.0, 3.5)
c = st.slider("Длина лепестка (см)", 1.0, 7.0, 1.4)
d = st.slider("Ширина лепестка (см)", 0.1, 3.0, 0.2)

if st.button("Определить вид цветка", type="primary"):

    prediction = model.predict([[a, b, c, d]])[0]
    probabilities = model.predict_proba([[a, b, c, d]])[0]

    st.success(
        f"Вид цветка: {iris.target_names[prediction]}"
    )

    st.metric(
        "Вероятность прогноза",
        f"{probabilities[prediction]:.2%}"
    )

    st.subheader("Вероятности всех классов")

    st.bar_chart(pd.DataFrame(
        {"Вероятность": probabilities},
        index=iris.target_names
    ))

st.divider()
st.write("Автор проекта: Жаниманова Ақмерей")
st.caption("Разработка ML сервиса: от идеи к прототипу")
