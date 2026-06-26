from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import uuid

import pandas as pd
import streamlit as st
from PIL import Image
import torch

from inference import load_checkpoint_model, predict_image


APP_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = APP_DIR / "models" / "convnext_tiny_finetune_last_block_best.pth"
RECOMMENDATIONS_PATH = APP_DIR / "recommendations_ru.json"
HISTORY_PATH = APP_DIR / "history" / "prediction_history.json"


st.set_page_config(
    page_title="Классификация мусора",
    page_icon="♻️",
    layout="wide",
)


def load_json(path: Path, default):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def append_history(record: dict) -> None:
    history = load_json(HISTORY_PATH, [])
    history.append(record)
    save_json(HISTORY_PATH, history)


def history_to_dataframe() -> pd.DataFrame:
    history = load_json(HISTORY_PATH, [])
    if not history:
        return pd.DataFrame()
    return pd.DataFrame(history)


@st.cache_resource
def cached_load_model(model_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, metadata = load_checkpoint_model(model_path, device=device)
    return model, metadata, device


recommendations = load_json(RECOMMENDATIONS_PATH, {})

st.title("Классификация мусора для сортировки отходов")
st.caption(
    "Демонстрационное приложение для практики: изображение на входе, класс отхода, "
    "уверенность модели, top-3 предсказания, рекомендация по сортировке и история запусков."
)

with st.sidebar:
    st.header("Настройки")

    model_path = st.text_input(
        "Путь к checkpoint модели",
        value=str(DEFAULT_MODEL_PATH),
        help="По умолчанию ожидается файл app/models/convnext_tiny_finetune_last_block_best.pth",
    )

    save_to_history = st.checkbox("Сохранять запуск в историю", value=True)

    st.markdown("---")
    st.write("Ожидаемые классы:")
    st.write("cardboard, glass, metal, paper, plastic, trash")

    if st.button("Очистить историю"):
        save_json(HISTORY_PATH, [])
        st.success("История очищена.")

model_file = Path(model_path)

if not model_file.exists():
    st.error(
        "Файл модели не найден. Скопируйте checkpoint "
        "`convnext_tiny_finetune_last_block_best.pth` в папку `app/models/` "
        "или укажите правильный путь в боковой панели."
    )
    st.stop()

try:
    model, metadata, device = cached_load_model(str(model_file))
except Exception as exc:
    st.exception(exc)
    st.stop()

classes = metadata.get("classes", [])
class_ru = metadata.get("class_ru", {})
img_size = int(metadata.get("img_size", 224))

st.subheader("Информация о модели")
col_a, col_b, col_c, col_d = st.columns(4)
col_a.metric("Архитектура", metadata.get("model_name", "unknown"))
col_b.metric("Режим", metadata.get("training_mode", "unknown"))
col_c.metric("Размер входа", f"{img_size}×{img_size}")
col_d.metric("Устройство", device)

uploaded_file = st.file_uploader(
    "Загрузите изображение отхода",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Исходное изображение")
        st.image(image, use_container_width=True)

    result = predict_image(
        model=model,
        image=image,
        classes=classes,
        img_size=img_size,
        device=device,
        top_k=3,
    )

    pred_class = result["predicted_class"]
    confidence = result["confidence"]
    pred_ru = class_ru.get(pred_class, pred_class)
    rec = recommendations.get(pred_class, {})

    with right:
        st.subheader("Результат модели")

        st.metric("Класс", pred_ru)
        st.metric("Уверенность", f"{confidence * 100:.2f}%")

        st.write("Top-3 предсказания:")
        top_rows = []
        for item in result["top_predictions"]:
            class_name = item["class_name"]
            top_rows.append(
                {
                    "Класс": class_ru.get(class_name, class_name),
                    "Техническое имя": class_name,
                    "Вероятность": round(item["probability"] * 100, 2),
                }
            )
        st.dataframe(pd.DataFrame(top_rows), use_container_width=True)

        st.subheader("Рекомендация по сортировке")
        st.write(f"Контейнер: {rec.get('container', 'нет данных')}")
        st.write(rec.get("text", "Для этого класса рекомендация не задана."))

        note = rec.get("note")
        if note:
            st.info(note)

        st.caption(
            "Рекомендация носит справочный характер. При сомнении ориентируйтесь "
            "на маркировку контейнера и местные правила раздельного сбора."
        )

    if save_to_history:
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": uploaded_file.name,
            "predicted_class": pred_class,
            "predicted_class_ru": pred_ru,
            "confidence": confidence,
            "top_1": result["top_predictions"][0]["class_name"],
            "top_1_probability": result["top_predictions"][0]["probability"],
            "top_2": result["top_predictions"][1]["class_name"] if len(result["top_predictions"]) > 1 else None,
            "top_2_probability": result["top_predictions"][1]["probability"] if len(result["top_predictions"]) > 1 else None,
            "top_3": result["top_predictions"][2]["class_name"] if len(result["top_predictions"]) > 2 else None,
            "top_3_probability": result["top_predictions"][2]["probability"] if len(result["top_predictions"]) > 2 else None,
            "model_name": metadata.get("model_name", "unknown"),
            "training_mode": metadata.get("training_mode", "unknown"),
        }
        append_history(record)
        st.success("Запуск сохранен в историю.")

st.markdown("---")
st.subheader("История запусков и статистика")

history_df = history_to_dataframe()

if history_df.empty:
    st.write("История пока пустая.")
else:
    st.write("Последние запуски:")
    st.dataframe(history_df.tail(20).sort_values("timestamp", ascending=False), use_container_width=True)

    st.write("Статистика по предсказанным классам:")
    stats_df = (
        history_df.groupby(["predicted_class", "predicted_class_ru"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    st.dataframe(stats_df, use_container_width=True)

    csv_bytes = history_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Скачать историю CSV",
        data=csv_bytes,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    excel_path = APP_DIR / "history" / "prediction_history.xlsx"
    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        history_df.to_excel(writer, index=False, sheet_name="history")
        stats_df.to_excel(writer, index=False, sheet_name="statistics")

    st.download_button(
        "Скачать краткий отчет Excel",
        data=excel_path.read_bytes(),
        file_name="prediction_history_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
