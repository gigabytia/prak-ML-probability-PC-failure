import streamlit as st
import pandas as pd
import joblib
import json

@st.cache_resource
def load_models():
    with open("model_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    models = {}
    for model_name, info in meta["models"].items():
        models[model_name] = joblib.load(info["file"])

    return models, meta

models, meta = load_models()
features = meta["features"]
classes = meta["classes"]

st.set_page_config(page_title="Предсказание риска отказа узла", layout="centered")

st.title("Предсказание риска отказа вычислительного узла")

tab1, tab2 = st.tabs(["Ручной ввод", "Проверка на датасете"])

with st.sidebar:
    st.header("О моделях")
    for model_name, info in meta["models"].items():
        st.write(f"{model_name}: F1 = {info['f1_test']:.4f}")
    st.write("Признаки обучения:")
    for f in features:
        st.write(f"- {f}")
    st.caption(
        "Модели обучены на синтетическом датасете телеметрии вычислительных узлов."
    )

color_map = {"Low": "green", "Medium": "orange", "High": "red"}

explanations = {
    "Low": "Показатели узла в норме, риск отказа минимален.",
    "Medium": "Есть отклонения по нагрузке или температуре, рекомендуется мониторинг.",
    "High": "Высокая вероятность отказа. Рекомендуется немедленная проверка узла.",
}

with tab1:
    st.subheader("Параметры узла")

    col1, col2 = st.columns(2)

    with col1:
        cpu_usage_percent = st.slider("CPU usage (%)", 0.0, 100.0, 50.0, 0.1)
        ram_usage_percent = st.slider("RAM usage (%)", 0.0, 100.0, 50.0, 0.1)
        disk_usage_percent = st.slider("Disk usage (%)", 0.0, 100.0, 50.0, 0.1)
        network_usage_percent = st.slider("Network usage (%)", 0.0, 100.0, 50.0, 0.1)

    with col2:
        active_jobs = st.number_input("Активные задачи (active_jobs)", min_value=0, max_value=1000, value=10, step=1)
        idle_time_minutes = st.number_input("Простой (idle_time_minutes)", min_value=0, max_value=10000, value=30,
                                            step=1)
        power_consumption_watts = st.number_input("Энергопотребление (Watts)", min_value=0, max_value=2000, value=300,
                                                  step=1)
        temperature_celsius = st.slider("Температура (°C)", 0.0, 120.0, 45.0, 0.1)

    st.divider()

    current_inputs = {
        "cpu_usage_percent": cpu_usage_percent,
        "ram_usage_percent": ram_usage_percent,
        "disk_usage_percent": disk_usage_percent,
        "network_usage_percent": network_usage_percent,
        "active_jobs": active_jobs,
        "idle_time_minutes": idle_time_minutes,
        "power_consumption_watts": power_consumption_watts,
        "temperature_celsius": temperature_celsius,
    }

    if st.button("Оценить риск отказа", type="primary"):
        input_df = pd.DataFrame([current_inputs])[features]

        st.subheader("Результаты по всем моделям")

        results = []
        cols = st.columns(len(models))

        for col, (model_name, model) in zip(cols, models.items()):
            prediction = model.predict(input_df)[0]
            predicted_class = classes[prediction]
            results.append(predicted_class)

            with col:
                st.markdown(f"**{model_name}**")
                st.markdown(f":{color_map.get(predicted_class, 'blue')}[{predicted_class}]")

        if len(set(results)) == 1:
            st.success(f"Все модели согласны: {results[0]}")
            st.info(explanations.get(results[0], ""))
        else:
            st.warning("Модели дали разные предсказания. Возможно, входные данные нетипичны для обучающей выборки.")

with tab2:
    st.subheader("Проверка моделей на датасете")

    uploaded_file = st.file_uploader("Загрузите CSV файл (например, failure_prediction_test.csv)", type="csv")

    if uploaded_file is not None:
        data = pd.read_csv(uploaded_file)

        missing_cols = [f for f in features if f not in data.columns]
        if missing_cols:
            st.error(f"В файле отсутствуют необходимые столбцы: {missing_cols}")
        else:
            X = data[features]
            result_df = data.copy()

            for model_name, model in models.items():
                predictions = model.predict(X)
                predicted_labels = [classes[p] for p in predictions]
                result_df[f"predicted_{model_name}"] = predicted_labels

            st.subheader("Результаты предсказаний (таблица):")
            st.dataframe(result_df, use_container_width=True)

            csv_download = result_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Скачать результаты в CSV",
                data=csv_download,
                file_name="predictions_all_models.csv",
                mime="text/csv",
            )