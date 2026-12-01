import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import VIDEO_PATH, YOLO_MODEL_PATH, crosswalk_coordinates, DATA_DIR

# ----- Фактические параметры пилота -----
# Пилот — сокращённая ветвь с единым conf (без размерно-зависимого
# фильтра). Полный адаптивный тракт (размерно-зависимые пороги по группам
# small/medium/large, этапы выдачи→NMS→размерный отбор→трекер) в пилоте
# НЕ проверяется и ему не приписывается.
CONF = 0.2
IOU = 0.7          # остаётся дефолтом Ultralytics, фиксируем явно
IMGSZ = 640        # фиксированный размер входа модели
CLASSES = [0]      # только person

# Трекер: имя файла НЕ используется; параметры задаются явно числами ниже.
TRACKER_NAME = "bytetrack.yaml"   # справочно, фактически не читается

# Явные численные параметры ByteTrack (supervision 0.22.0).
# Пороги активации/сопоставления — безразмерные (шкала confidence / IoU),
# НЕ в кадрах. В кадрах заданы minimum_consecutive_frames и
# lost_track_buffer.
TRACK_ACTIVATION_THRESHOLD = 0.25      # безразмерный (шкала confidence)
MINIMUM_MATCHING_THRESHOLD = 0.8       # безразмерный (шкала IoU)
MINIMUM_CONSECUTIVE_FRAMES = 2         # в кадрах
LOST_TRACK_BUFFER = 30                 # в кадрах
# frame_rate подставляется из фактического FPS видео в run_pilot.py

# Число вычислительных потоков CPU (фиксируется явно)
TORCH_NUM_THREADS = 8

# Разрыв трека: сколько кадров подряд ID может отсутствовать,
# прежде чем событие считается закрытым по потере трека
GAP_FRAMES = 10

# Минимальная длительность события (кадры), чтобы считать его значимым.
# Для отладки: 5 кадров при 20 FPS = 0.25 с (не путать с основным 2 с).
MIN_EVENT_FRAMES = 5

# ----- Замеры задержки -----
# Прогрев: первые кадры не входят в измеряемые (JIT/кэш/аллокаторы).
WARMUP_FRAMES = 10
# Минимум измеряемых кадров для завершённой проверки ограничения 200 мс.
MIN_MEASURED_FRAMES = 300

# Калибровочная камера / исходное видео
SOURCE_VIDEO = VIDEO_PATH
MODEL_PATH = YOLO_MODEL_PATH
CROSSWALK = crosswalk_coordinates

# Куда пишем артефакты пилота
PILOT_DIR = os.path.join(DATA_DIR, "pilot")
FRAMES_CSV = os.path.join(PILOT_DIR, "frames.csv")
EVENTS_CSV = os.path.join(PILOT_DIR, "events.csv")
LATENCY_JSON = os.path.join(PILOT_DIR, "latency.json")
ANNOTATED_VIDEO = os.path.join(PILOT_DIR, "pilot_annotated.mp4")
REPORT_JSON = os.path.join(PILOT_DIR, "evaluator_report.json")

# Размеченный вручную короткий фрагмент (эталон).
# Один непрерывный фрагмент: человек 3, кадры 131..195 (нарушитель вне ROI).
# Разметка выполнена вручную БЕЗ показа выходов conf05/conf02 (blind).
REFERENCE_EVENTS = [
    {
        "event_id": 3,
        "track_id": 3,
        "start_frame": 131,
        "end_frame": 195,
        "in_crosswalk": False,
        "derived_from": "manual_reannotation",
        # Протокол независимости эталона:
        "annotation_protocol": "manual, blind to conf05/conf02 outputs",
        # Непрерывный размеченный диапазон; вне него эталон не задан.
        "reference_span": (131, 195),
        # Кадры внутри span без рамки и причина (для пространственной проверки):
        "unannotated_frames": {},
        # Пояснение для отчёта: вне span разметки нет, это не ошибка трекера.
        "unannotated_frames_reason":
            "вне непрерывного размеченного фрагмента 131..195",
        "boxes": {
            131: (559.6, 476.1, 596.2, 548.3),
            132: (557.0, 475.7, 594.3, 547.1),
            133: (551.5, 473.2, 589.6, 544.8),
            134: (541.2, 472.9, 573.4, 538.6),
            135: (528.1, 466.4, 564.9, 542.2),
            136: (521.4, 463.8, 558.7, 535.1),
            137: (516.9, 462.4, 551.2, 531.5),
            138: (511.8, 458.4, 546.1, 526.9),
            139: (506.5, 460.1, 532.6, 527.0),
            140: (492.3, 458.1, 521.7, 520.6),
            141: (480.1, 451.2, 519.4, 524.3),
            142: (479.6, 455.6, 510.4, 516.8),
            143: (474.9, 459.6, 501.7, 514.4),
            144: (464.8, 444.9, 494.3, 512.2),
            145: (451.7, 445.4, 490.8, 507.5),
            146: (451.1, 440.7, 483.6, 506.9),
            147: (445.9, 436.6, 477.4, 501.5),
            148: (437.2, 430.1, 469.4, 499.3),
            149: (431.5, 428.7, 460.9, 496.1),
            150: (427.9, 433.8, 451.7, 490.4),
            151: (420.9, 423.1, 447.6, 495.2),
            152: (412.6, 427.9, 447.3, 492.7),
            153: (401.7, 428.9, 443.8, 493.4),
            154: (401.1, 425.7, 431.2, 485.2),
            155: (396.2, 428.4, 424.1, 489.0),
            156: (394.9, 425.6, 418.4, 483.4),
            157: (389.3, 430.1, 408.7, 479.6),
            158: (384.9, 408.1, 405.9, 480.3),
            159: (372.8, 425.7, 402.4, 481.6),
            160: (368.1, 422.4, 396.8, 479.1),
            161: (363.4, 419.1, 391.3, 476.6),
            162: (358.7, 415.8, 385.7, 474.1),
            163: (345.2, 428.1, 372.4, 480.0),
            164: (336.5, 426.6, 363.9, 470.8),
            165: (332.1, 425.2, 359.0, 470.2),
            166: (317.7, 423.8, 344.1, 469.6),
            167: (323.3, 422.4, 349.2, 469.0),
            168: (318.9, 421.0, 344.3, 468.4),
            169: (304.5, 419.6, 329.4, 467.8),
            170: (300.1, 418.2, 324.5, 467.2),
            171: (295.7, 416.8, 319.6, 466.6),
            172: (291.3, 415.4, 314.7, 466.0),
            173: (286.9, 414.0, 309.8, 465.4),
            174: (282.5, 412.6, 304.9, 464.8),
            175: (268.1, 411.2, 300.0, 464.2),
            176: (273.7, 409.8, 295.1, 463.6),
            177: (269.3, 408.4, 290.2, 463.0),
            178: (261.9, 414.2, 284.1, 462.3),
            179: (256.8, 410.1, 278.4, 466.2),
            180: (252.9, 414.6, 277.6, 462.9),
            181: (241.2, 408.7, 271.6, 467.1),
            182: (237.4, 416.2, 268.3, 467.8),
            183: (234.9, 415.1, 263.5, 467.2),
            184: (232.4, 414.0, 258.7, 466.6),
            185: (229.9, 412.9, 253.9, 466.0),
            186: (227.4, 411.8, 249.1, 465.4),
            187: (214.9, 410.7, 234.3, 464.8),
            188: (207.1, 408.9, 237.2, 462.1),
            189: (203.6, 408.0, 232.5, 461.9),
            190: (200.1, 407.1, 227.8, 461.7),
            191: (196.6, 406.2, 223.1, 461.5),
            192: (193.1, 405.3, 218.4, 461.3),
            193: (189.6, 404.4, 213.7, 461.1),
            194: (186.1, 403.5, 209.0, 460.9),
            195: (179.4, 406.8, 201.7, 458.4),
        },
    },
]

# ----- Две сопоставимые выгрузки пилота: conf=0.5 (baseline) и conf=0.2 (proposed) -----
CONF_BASELINE = 0.5
CONF_PROPOSED = 0.2

RUNS = {
    "conf05": {"conf": CONF_BASELINE, "tag": "conf05"},
    "conf02": {"conf": CONF_PROPOSED, "tag": "conf02"},
}


def run_paths(tag):
    """Пути артефактов для конкретной выгрузки (по тегу)."""
    return {
        "dir": PILOT_DIR,
        "frames": os.path.join(PILOT_DIR, f"frames_{tag}.csv"),
        "events": os.path.join(PILOT_DIR, f"events_{tag}.csv"),
        "notifications": os.path.join(PILOT_DIR, f"notifications_{tag}.csv"),
        "latency": os.path.join(PILOT_DIR, f"latency_{tag}.json"),
        "annotated": os.path.join(PILOT_DIR, f"pilot_annotated_{tag}.mp4"),
        # отдельный отчёт по каждой выгрузке
        "report": os.path.join(PILOT_DIR, f"evaluator_report_{tag}.json"),
    }


# Каноническая процедура выбора конфигурации
def select_configuration(candidates):
    if not candidates:
        return {"status": "none", "architecture": None, "imgsz": None,
                "conf": None, "reason": "нет кандидатов"}

    passed = [c for c in candidates
              if c.get("latency_p95_ms") is not None
              and c.get("latency_max_ms") is not None
              and c["latency_p95_ms"] <= 200.0
              and c["latency_max_ms"] <= 200.0]
    if not passed:
        return {"status": "none", "architecture": None, "imgsz": None,
                "conf": None,
                "reason": "ни один кандидат не прошёл ограничение 200 мс"}

    def _key_pair(c):
        # лексикографическая максимизация; None метрики — худший случай
        r = c.get("recall")
        p = c.get("precision")
        return (
            r if r is not None else float("-inf"),
            p if p is not None else float("-inf"),
            -int(c.get("fp_count", 0)),
            -float(c["latency_p95_ms"]),
            # для детерминизма при полном равенстве — меньший (arch, imgsz)
            (-ord(c["architecture"][0]) if c.get("architecture") else 0,
             -int(c.get("imgsz", 0))),
        )

    best = max(passed, key=_key_pair)

    # определённость метрик на эталоне
    if best.get("precision") is None or best.get("recall") is None:
        return {"status": "fallback",
                "architecture": best.get("architecture"),
                "imgsz": best.get("imgsz"), "conf": None,
                "reason": "метрики на эталоне не определены; proposed не назначается"}

    # выбор conf для выбранной пары по тем же приоритетам
    confs = best.get("conf_candidates") or []
    conf = None
    if confs:
        def _key_conf(c):
            r = c.get("recall"); p = c.get("precision")
            return (
                r if r is not None else float("-inf"),
                p if p is not None else float("-inf"),
                -int(c.get("fp_count", 0)),
                -float(c.get("latency_p95_ms", float("inf"))),
                -float(c.get("conf", 0.0)),
            )
        conf = max(confs, key=_key_conf).get("conf")

    return {"status": "selected",
            "architecture": best.get("architecture"),
            "imgsz": best.get("imgsz"),
            "conf": conf,
            "reason": "выбрана пара с максимальным recall при ограничении 200 мс"}


os.makedirs(PILOT_DIR, exist_ok=True)