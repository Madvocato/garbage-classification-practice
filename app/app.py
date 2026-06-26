from __future__ import annotations

from pathlib import Path
from datetime import datetime
import json
import uuid

import pandas as pd
import streamlit as st
from PIL import Image
import torch

from inference import read_checkpoint_metadata, load_checkpoint_model, predict_image


APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
HISTORY_DIR = APP_DIR / "history"
THUMBS_DIR = HISTORY_DIR / "thumbnails"
HISTORY_PATH = HISTORY_DIR / "prediction_history.json"
RECOMMENDATIONS_PATH = APP_DIR / "recommendations_ru.json"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_DIR.mkdir(parents=True, exist_ok=True)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_RU = {
    "battery": "батарейки",
    "biological": "органика",
    "cardboard": "картон",
    "clothes": "одежда",
    "glass": "стекло",
    "metal": "металл",
    "paper": "бумага",
    "plastic": "пластик",
    "shoes": "обувь",
    "trash": "прочие отходы",
}

MAP_10_TO_6_DEFAULT = {
    "battery": "trash",
    "biological": "trash",
    "cardboard": "cardboard",
    "clothes": "trash",
    "glass": "glass",
    "metal": "metal",
    "paper": "paper",
    "plastic": "plastic",
    "shoes": "trash",
    "trash": "trash",
}

DETAIL_CLASSES = {"battery", "biological", "clothes", "shoes"}
STRONG_CONF = 0.70
SMALL_MARGIN = 0.15
GOOD_MARGIN = 0.20


st.set_page_config(
    page_title="Сравнение моделей классификации мусора",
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


def image_to_thumbnail(path: Path, width: int = 140) -> str:
    with Image.open(path) as img:
        img = img.convert("RGB")
        ratio = width / img.width
        height = max(1, int(img.height * ratio))
        img = img.resize((width, height))
        thumb_path = THUMBS_DIR / f"{path.stem}_thumb.jpg"
        img.save(thumb_path, format="JPEG", quality=85)
    return str(thumb_path)


def save_uploaded_image(image: Image.Image, original_name: str) -> tuple[str, str]:
    run_id = str(uuid.uuid4())
    suffix = Path(original_name).suffix.lower() or ".jpg"
    image_path = HISTORY_DIR / f"{run_id}{suffix}"
    image.convert("RGB").save(image_path)
    thumb_path = image_to_thumbnail(image_path, width=120)
    return str(image_path), str(thumb_path)


def append_history(record: dict) -> None:
    history = load_json(HISTORY_PATH, [])
    history.append(record)
    save_json(HISTORY_PATH, history)


def history_to_dataframe() -> pd.DataFrame:
    history = load_json(HISTORY_PATH, [])
    if not history:
        return pd.DataFrame()
    return pd.DataFrame(history)


def scan_checkpoints(models_dir: Path) -> list[dict]:
    checkpoints = []
    for path in sorted(models_dir.glob("*.pth")):
        try:
            meta = read_checkpoint_metadata(path)
            checkpoints.append(meta)
        except Exception as exc:
            checkpoints.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "model_name": "read_error",
                    "training_mode": str(exc),
                    "classes": [],
                    "num_classes": 0,
                    "img_size": 224,
                }
            )
    return checkpoints


def checkpoint_label(meta: dict) -> str:
    return f"{meta['name']} | {meta.get('model_name', 'unknown')} | {meta.get('num_classes', 0)} классов"


@st.cache_resource
def cached_load_model(model_path: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, metadata = load_checkpoint_model(model_path, device=device)
    return model, metadata, device


def class_ru(class_name: str, metadata: dict | None = None) -> str:
    if metadata:
        ru = metadata.get("class_ru", {})
        if class_name in ru:
            return ru[class_name]
    return DEFAULT_RU.get(class_name, class_name)


def get_mapped6_class(class_name: str, metadata10: dict | None = None) -> str:
    if metadata10:
        mapping = metadata10.get("map_10_to_6") or {}
        if class_name in mapping:
            return mapping[class_name]
    return MAP_10_TO_6_DEFAULT.get(class_name, class_name)


def top_margin(result: dict) -> float:
    top = result.get("top_predictions", [])
    if len(top) < 2:
        return 1.0
    return top[0]["probability"] - top[1]["probability"]


def mapped_top_classes_10(result10: dict, metadata10: dict, k: int = 3) -> list[str]:
    out = []
    for item in result10["top_predictions"][:k]:
        mapped = get_mapped6_class(item["class_name"], metadata10)
        if mapped not in out:
            out.append(mapped)
    return out


def top_predictions_df(result: dict, metadata: dict) -> pd.DataFrame:
    rows = []
    for i, item in enumerate(result["top_predictions"], start=1):
        cname = item["class_name"]
        rows.append(
            {
                "№": i,
                "Класс": class_ru(cname, metadata),
                "Вероятность, %": round(item["probability"] * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def confidence_comment(result: dict, metadata: dict) -> str:
    top = result["top_predictions"]
    if not top:
        return ""

    conf = top[0]["probability"]
    margin = top_margin(result)
    alt = class_ru(top[1]["class_name"], metadata) if len(top) > 1 else ""

    if conf < 0.45:
        return "Результат спорный: модель не выделила явный класс. Лучше проверить вручную."
    if conf < 0.70:
        return "Результат не самый уверенный. Лучше проверить объект вручную."
    if margin < 0.15:
        return f"Классы близки по вероятности. Ближайшая альтернатива: «{alt}»."
    return ""


def choose_final_decision(result6: dict, result10: dict, metadata10: dict) -> dict:
    c6 = result6["predicted_class"]
    conf6 = result6["confidence"]
    margin6 = top_margin(result6)

    c10 = result10["predicted_class"]
    conf10 = result10["confidence"]
    margin10 = top_margin(result10)
    mapped10 = get_mapped6_class(c10, metadata10)

    top_mapped_10 = mapped_top_classes_10(result10, metadata10, k=3)
    c6_supported_by_10 = c6 in top_mapped_10
    models_agree = c6 == mapped10

    if models_agree:
        return {
            "final_detail_class": c10,
            "final_base_class": mapped10,
            "source": "agreement",
            "models_agree": True,
            "is_preliminary": False,
            "reason": "Модели совпали по базовой категории.",
        }

    if c10 in DETAIL_CLASSES and conf10 >= STRONG_CONF and margin10 >= SMALL_MARGIN:
        return {
            "final_detail_class": c10,
            "final_base_class": mapped10,
            "source": "extended_detail",
            "models_agree": False,
            "is_preliminary": False,
            "reason": (
                f"Расширенная модель уверенно выделила уточненный тип: «{class_ru(c10)}». "
                "Базовая модель такого класса не различает."
            ),
        }

    if conf10 >= STRONG_CONF and margin10 >= SMALL_MARGIN:
        return {
            "final_detail_class": c10,
            "final_base_class": mapped10,
            "source": "extended_confident",
            "models_agree": False,
            "is_preliminary": False,
            "reason": "Расширенная модель дала более уверенный и устойчивый результат.",
        }

    if (
        conf6 >= STRONG_CONF
        and margin6 >= GOOD_MARGIN
        and c6_supported_by_10
        and (conf10 < STRONG_CONF or margin10 < SMALL_MARGIN)
    ):
        return {
            "final_detail_class": c6,
            "final_base_class": c6,
            "source": "baseline_supported",
            "models_agree": False,
            "is_preliminary": False,
            "reason": (
                "Расширенная модель сомневается между близкими классами. "
                "Базовая модель дала более уверенный результат, и этот класс есть среди близких вариантов расширенной модели."
            ),
        }

    return {
        "final_detail_class": c10,
        "final_base_class": mapped10,
        "source": "preliminary_extended",
        "models_agree": False,
        "is_preliminary": True,
        "reason": (
            "Модели разошлись, а уверенного общего решения нет. "
            "Ниже показана предварительная рекомендация."
        ),
    }


def recommendation_for(final_detail: str, final_base: str, decision: dict) -> dict:
    recommendations = load_json(RECOMMENDATIONS_PATH, {})
    rec = recommendations.get(final_detail) or recommendations.get(final_base) or {}
    return {
        "title": rec.get("title", class_ru(final_detail)),
        "container": rec.get("container", "Нет готовой рекомендации"),
        "text": rec.get("text", "Для этого класса рекомендация пока не задана."),
        "note": rec.get("note", ""),
        "decision_note": decision.get("reason", ""),
    }


def render_model_card(title: str, result: dict, metadata: dict, mapped_class: str | None = None):
    pred = result["predicted_class"]
    conf = result["confidence"]
    st.markdown(f"### {title}")
    st.metric("Класс", class_ru(pred, metadata))
    if mapped_class is not None and mapped_class != pred:
        st.caption(f"Базовая категория: {class_ru(mapped_class)}")
    st.metric("Уверенность", f"{conf * 100:.2f}%")

    df = top_predictions_df(result, metadata)
    st.dataframe(df, hide_index=True, use_container_width=True)

    comment = confidence_comment(result, metadata)
    if comment:
        st.info(comment)


def render_history(history_df: pd.DataFrame):
    if history_df.empty:
        st.write("История пока пустая.")
        return

    st.write("Последние запуски:")
    show_df = history_df.tail(12).copy()
    show_df = show_df.sort_values("timestamp", ascending=False).reset_index(drop=True)
    show_df.insert(0, "№", range(1, len(show_df) + 1))

    for _, row in show_df.iterrows():
        with st.container(border=True):
            c0, c1, c2, c3 = st.columns([1.0, 2.1, 2.1, 2.6])
            thumb = row.get("thumbnail_path", "")
            if thumb and Path(thumb).exists():
                c0.image(thumb, width=90)
            else:
                c0.write("нет миниатюры")

            c1.write(f"№ {row['№']}")
            c1.caption(row.get("timestamp", ""))
            c1.write(row.get("filename", ""))

            c2.write("Модели")
            c2.write(f"6 кл.: {row.get('model6_class_ru', 'нет')} ({row.get('model6_confidence_pct', '')}%)")
            c2.write(f"10 кл.: {row.get('model10_class_ru', 'нет')} ({row.get('model10_confidence_pct', '')}%)")

            c3.write("Итог")
            c3.write(f"{row.get('final_detail_class_ru', 'нет')} → {row.get('final_base_class_ru', 'нет')}")
            c3.caption(row.get("decision_source", ""))
            if row.get("is_preliminary", False):
                c3.warning("предварительно")
            elif row.get("models_agree", False):
                c3.success("модели совпали")
            else:
                c3.info("выбрано правилом")

    st.write("Таблица истории:")
    table_cols = [
        "timestamp", "filename",
        "model6_class_ru", "model6_confidence_pct",
        "model10_class_ru", "model10_mapped6_ru", "model10_confidence_pct",
        "final_detail_class_ru", "final_base_class_ru",
        "decision_source", "models_agree", "is_preliminary",
    ]
    present_cols = [c for c in table_cols if c in history_df.columns]
    st.dataframe(history_df[present_cols].tail(30).sort_values("timestamp", ascending=False), use_container_width=True)

    if "final_detail_class_ru" in history_df.columns:
        st.write("Статистика по итоговым классам:")
        stats_df = (
            history_df.groupby(["final_detail_class", "final_detail_class_ru", "final_base_class_ru"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
        st.dataframe(stats_df, hide_index=True, use_container_width=True)
    else:
        stats_df = pd.DataFrame()

    if "models_agree" in history_df.columns:
        agree_stats = history_df["models_agree"].value_counts().rename_axis("models_agree").reset_index(name="count")
        st.write("Совпадение моделей по базовой категории:")
        st.dataframe(agree_stats, hide_index=True, use_container_width=True)
    else:
        agree_stats = pd.DataFrame()

    csv_bytes = history_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Скачать историю CSV",
        data=csv_bytes,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    excel_path = HISTORY_DIR / "prediction_history_report.xlsx"
    summary_export_cols = {
    "timestamp": "Время",
    "filename": "Файл",
    "model6_class_ru": "6-классовая модель",
    "model6_confidence_pct": "Уверенность 6-кл., %",
    "model10_class_ru": "10-классовая модель",
    "model10_confidence_pct": "Уверенность 10-кл., %",
    "final_detail_class_ru": "Итоговый тип",
    "final_base_class_ru": "Базовая категория",
    "decision_source": "Правило выбора",
    "is_preliminary": "Предварительно",
    "models_agree": "Модели совпали",
    "recommendation_title": "Рекомендация",
    "recommendation_container": "Контейнер",
}

    summary_export_df = history_df[
    [col for col in summary_export_cols.keys() if col in history_df.columns]
    ].rename(columns=summary_export_cols)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_export_df.to_excel(writer, index=False, sheet_name="summary")
        history_df.to_excel(writer, index=False, sheet_name="history_full")

        if "final_detail_class_ru" in history_df.columns:
            stats_df.to_excel(writer, index=False, sheet_name="final_statistics")

        if "models_agree" in history_df.columns:
            agree_stats.to_excel(writer, index=False, sheet_name="agreement")

    st.download_button(
        "Скачать краткий отчет Excel",
        data=excel_path.read_bytes(),
        file_name="prediction_history_report.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


st.title("Сравнение моделей классификации отходов")
st.caption(
    "Базовая модель решает исходную задачу на 6 классов. "
    "Расширенная модель уточняет часть класса «прочие отходы». "
    "Итоговая рекомендация выбирается по простым правилам согласования двух моделей."
)

checkpoints = scan_checkpoints(MODELS_DIR)
valid_checkpoints = [m for m in checkpoints if m.get("num_classes") in (6, 10)]

with st.sidebar:
    st.header("Модели")
    if not valid_checkpoints:
        st.error("В папке app/models нет подходящих .pth-файлов.")
        st.stop()

    checkpoints6 = [m for m in valid_checkpoints if m["num_classes"] == 6]
    checkpoints10 = [m for m in valid_checkpoints if m["num_classes"] == 10]

    if not checkpoints6:
        st.error("Не найдена 6-классовая модель.")
        st.stop()
    if not checkpoints10:
        st.error("Не найдена 10-классовая модель.")
        st.stop()

    selected6 = st.selectbox(
        "Базовая модель 6 классов",
        options=checkpoints6,
        index=0,
        format_func=checkpoint_label,
    )
    selected10 = st.selectbox(
        "Расширенная модель 10 классов",
        options=checkpoints10,
        index=0,
        format_func=checkpoint_label,
    )
    save_to_history = st.checkbox("Сохранять запуск в историю", value=True)

    st.markdown("---")
    st.caption("Пороги правила согласования:")
    st.caption(f"уверенно: ≥ {int(STRONG_CONF * 100)}%, близкие классы: разница < {int(SMALL_MARGIN * 100)}%")

    if st.button("Очистить историю"):
        save_json(HISTORY_PATH, [])
        for p in HISTORY_DIR.glob("*"):
            if p.is_file() and p.name != HISTORY_PATH.name:
                p.unlink(missing_ok=True)
        for p in THUMBS_DIR.glob("*"):
            p.unlink(missing_ok=True)
        st.success("История очищена.")

try:
    model6, metadata6, device6 = cached_load_model(selected6["path"])
    model10, metadata10, device10 = cached_load_model(selected10["path"])
except Exception as exc:
    st.exception(exc)
    st.stop()

with st.expander("Информация о моделях", expanded=False):
    c1, c2 = st.columns(2)
    c1.write("Базовая модель")
    c1.json({
        "checkpoint": metadata6.get("checkpoint_name"),
        "architecture": metadata6.get("model_name"),
        "training_mode": metadata6.get("training_mode"),
        "classes": metadata6.get("classes"),
        "device": device6,
    })
    c2.write("Расширенная модель")
    c2.json({
        "checkpoint": metadata10.get("checkpoint_name"),
        "architecture": metadata10.get("model_name"),
        "training_mode": metadata10.get("training_mode"),
        "classes": metadata10.get("classes"),
        "device": device10,
    })

uploaded_file = st.file_uploader("Загрузите изображение отхода", type=["jpg", "jpeg", "png", "webp"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    result6 = predict_image(
        model=model6,
        image=image,
        classes=metadata6["classes"],
        img_size=int(metadata6.get("img_size", 224)),
        device=device6,
        top_k=3,
    )
    result10 = predict_image(
        model=model10,
        image=image,
        classes=metadata10["classes"],
        img_size=int(metadata10.get("img_size", 224)),
        device=device10,
        top_k=3,
    )

    model6_class = result6["predicted_class"]
    model10_class = result10["predicted_class"]
    model10_mapped6 = get_mapped6_class(model10_class, metadata10)
    decision = choose_final_decision(result6, result10, metadata10)
    final_detail = decision["final_detail_class"]
    final_base = decision["final_base_class"]

    left, mid, right = st.columns([1.15, 1, 1])
    with left:
        st.subheader("Исходное изображение")
        st.image(image, width=430)
    with mid:
        render_model_card("Базовая модель, 6 классов", result6, metadata6)
    with right:
        render_model_card("Расширенная модель, 10 классов", result10, metadata10, mapped_class=model10_mapped6)

    st.subheader("Итог и рекомендация")
    rec = recommendation_for(final_detail=final_detail, final_base=final_base, decision=decision)
    c1, c2 = st.columns([1, 2])
    with c1:
        if decision["models_agree"]:
            st.success("Модели совпали по базовой категории.")
        elif decision["is_preliminary"]:
            st.warning("Спорный случай. Итог предварительный.")
        else:
            st.info("Модели разошлись. Итог выбран правилом согласования.")
        st.write(f"Итоговый тип: {class_ru(final_detail, metadata10)}")
        st.write(f"Базовая категория: {class_ru(final_base)}")
        st.caption(decision["reason"])
    with c2:
        st.markdown(f"#### {rec.get('title', 'Рекомендация')}")
        st.write(rec.get("container", ""))
        st.write(rec.get("text", ""))
        if rec.get("note"):
            st.caption(rec["note"])

    if save_to_history:
        image_path, thumb_path = save_uploaded_image(image, uploaded_file.name)
        record = {
            "id": str(uuid.uuid4()),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "filename": uploaded_file.name,
            "image_path": image_path,
            "thumbnail_path": thumb_path,
            "model6_checkpoint": metadata6.get("checkpoint_name"),
            "model6_class": model6_class,
            "model6_class_ru": class_ru(model6_class, metadata6),
            "model6_confidence": result6["confidence"],
            "model6_confidence_pct": round(result6["confidence"] * 100, 2),
            "model6_margin": round(top_margin(result6) * 100, 2),
            "model10_checkpoint": metadata10.get("checkpoint_name"),
            "model10_class": model10_class,
            "model10_class_ru": class_ru(model10_class, metadata10),
            "model10_mapped6": model10_mapped6,
            "model10_mapped6_ru": class_ru(model10_mapped6),
            "model10_confidence": result10["confidence"],
            "model10_confidence_pct": round(result10["confidence"] * 100, 2),
            "model10_margin": round(top_margin(result10) * 100, 2),
            "final_detail_class": final_detail,
            "final_detail_class_ru": class_ru(final_detail, metadata10),
            "final_base_class": final_base,
            "final_base_class_ru": class_ru(final_base),
            "decision_source": decision["source"],
            "decision_reason": decision["reason"],
            "models_agree": bool(decision["models_agree"]),
            "is_preliminary": bool(decision["is_preliminary"]),
            "recommendation_title": rec.get("title", ""),
            "recommendation_container": rec.get("container", ""),
        }
        append_history(record)
        st.success("Запуск сохранен в историю.")

st.markdown("---")
st.subheader("История запусков")
history_df = history_to_dataframe()
render_history(history_df)
