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

# Отладочный порог длительности события (кадры).
# Для отладки: 5 кадров при 20 FPS = 0.25 с
MIN_EVENT_FRAMES = 5

MAIN_MIN_EVENT_SECONDS = 2.0 # основное правило: K_main = round(fps * 2.0)
                             # ПОСЛЕДОВАТЕЛЬНЫХ наблюдений вне ROI;

# ----- Замеры задержки -----
# Прогрев: первые кадры не входят в измеряемые (JIT/кэш/аллокаторы).
WARMUP_FRAMES = 10
# Минимум измеряемых кадров для завершённой проверки ограничения 200 мс.
MIN_MEASURED_FRAMES = 300
# Допуск по задержке (мс): p95 И max должны быть <= лимита.
LATENCY_LIMIT_MS = 200.0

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

# Размеченный вручную короткий фрагмент (эталон)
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
        # Непрерывный размеченный диапазон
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
    {
        "event_id": 4,
        "track_id": 5,
        "start_frame": 51,
        "end_frame": 92,
        "in_crosswalk": False,
        "derived_from": "manual_reannotation",
        # Протокол независимости эталона:
        "annotation_protocol": "manual, blind to conf05/conf02 outputs",
        # Непрерывный размеченный диапазон: трек 5 (conf02) наблюдается
        # вне ROI 42 кадра подряд — условие K_main = 40 достигается
        "reference_span": (51, 92),
        "unannotated_frames": {},
        "unannotated_frames_reason":
            "вне непрерывного размеченного фрагмента 51..92",
        "boxes": {
            51: (680.3, 362.4, 699.0, 406.7),
            52: (677.8, 358.8, 697.3, 405.3),
            53: (673.8, 354.3, 692.8, 399.3),
            54: (670.4, 347.3, 693.0, 401.3),
            55: (669.6, 346.0, 687.8, 389.4),
            56: (668.0, 343.2, 685.7, 385.4),
            57: (663.3, 338.2, 682.1, 383.2),
            58: (659.4, 333.9, 680.0, 382.9),
            59: (659.6, 335.4, 678.1, 379.2),
            60: (656.8, 326.4, 676.8, 374.0),
            61: (656.2, 327.2, 674.6, 371.0),
            62: (654.3, 324.4, 671.2, 364.8),
            63: (650.7, 319.4, 670.8, 367.2),
            64: (648.4, 318.6, 668.0, 365.2),
            65: (649.5, 319.0, 667.1, 360.9),
            66: (649.6, 316.4, 665.4, 354.0),
            67: (647.3, 316.1, 662.7, 352.9),
            68: (643.4, 310.6, 660.8, 352.2),
            69: (641.9, 310.9, 658.6, 350.5),
            70: (642.1, 307.5, 658.3, 346.1),
            71: (639.5, 306.8, 655.0, 343.8),
            72: (639.2, 303.5, 654.6, 340.2),
            73: (637.4, 301.4, 653.7, 340.1),
            74: (635.5, 301.4, 650.7, 337.5),
            75: (635.8, 300.6, 649.6, 333.3),
            76: (635.9, 299.8, 648.0, 328.5),
            77: (632.0, 295.8, 646.1, 329.4),
            78: (629.2, 292.6, 644.7, 329.4),
            79: (629.0, 291.3, 645.4, 330.3),
            80: (627.6, 290.3, 642.8, 326.5),
            81: (626.2, 287.1, 642.4, 325.7),
            82: (625.5, 286.2, 641.5, 324.2),
            83: (623.7, 284.7, 639.2, 321.7),
            84: (623.0, 283.0, 639.0, 321.1),
            85: (623.5, 281.3, 638.0, 315.6),
            86: (622.8, 280.4, 637.1, 314.4),
            87: (620.7, 277.4, 636.7, 315.4),
            88: (619.7, 274.6, 636.5, 314.6),
            89: (619.7, 275.0, 634.7, 311.0),
            90: (619.7, 274.9, 633.4, 307.6),
            91: (618.6, 272.7, 632.8, 306.6),
            92: (617.5, 271.9, 631.7, 305.8),
        },
    },
]

# ----- Две выгрузки пилота: conf=0.5 (baseline) и conf=0.2 (контрольный
# прогон с пониженным порогом). proposed — конфигурация, выбранная
# канонической процедурой и прошедшая все ограничения. -----
CONF_BASELINE = 0.5
CONF_CONTROL = 0.2

RUNS = {
    "conf05": {"conf": CONF_BASELINE, "tag": "conf05"},
    "conf02": {"conf": CONF_CONTROL, "tag": "conf02"},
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
    """Выбор конфигурации по правилу:
      - допуск 200 мс: p95 И max <= LATENCY_LIMIT_MS; проверяется и на
        уровне пары «архитектура-imgsz», и у итогового conf — conf с
        p95 или max выше лимита не проходит отбор и proposed не назначается;
      - максимизация recall; при равенстве — меньший p95, затем большее
        precision, затем меньшее fp_count;
      - затем устойчивый МИНИМУМ по полному config_id = (architecture,
        imgsz, conf), не зависящий от порядка строк;
      - требуются определённые recall, precision и итоговый conf,
        иначе статус fallback (proposed не назначается).
    """
    if not candidates:
        return {"status": "none", "architecture": None, "imgsz": None,
                "conf": None, "config_id": None, "reason": "нет кандидатов"}

    passed = [c for c in candidates
              if c.get("latency_p95_ms") is not None
              and c.get("latency_max_ms") is not None
              and c["latency_p95_ms"] <= LATENCY_LIMIT_MS
              and c["latency_max_ms"] <= LATENCY_LIMIT_MS]
    if not passed:
        return {"status": "none", "architecture": None, "imgsz": None,
                "conf": None, "config_id": None,
                "reason": "ни один кандидат не прошёл ограничение 200 мс"}

    def _conf_of(c):
        """Выбор conf внутри кандидата в том же порядке, что и для
        конфигураций: (recall, p95, precision, fp), затем conf как часть
        config_id. Возвращает dict или None. Допуск 200 мс применяется
        и к итоговому conf: до выбора отсеиваются conf с p95 или max выше
        лимита, поэтому недопустимый вариант не назначается proposed."""
        confs = c.get("conf_candidates") or []
        if not confs:
            return None

        admissible = [x for x in confs
                      if x.get("latency_p95_ms") is not None
                      and x.get("latency_max_ms") is not None
                      and x["latency_p95_ms"] <= LATENCY_LIMIT_MS
                      and x["latency_max_ms"] <= LATENCY_LIMIT_MS]
        if not admissible:
            return None

        def _key_conf(x):
            r = x.get("recall"); p = x.get("precision")
            return (
                r if r is not None else float("-inf"),
                -float(x.get("latency_p95_ms", float("inf"))),
                p if p is not None else float("-inf"),
                -int(x.get("fp_count", 0)),
                -float(x.get("conf", 0.0)),
            )
        return max(admissible, key=_key_conf)

    def _cid(c, conf):
        """Полный идентификатор конфигурации: (arch, imgsz, conf).
        conf=None недопустим (см. проверки ниже)."""
        return (c.get("architecture"), int(c.get("imgsz", 0)),
                float(conf) if conf is not None else None)

    def _defined(c):
        conf = _conf_of(c)
        return (c.get("recall") is not None
                and c.get("precision") is not None
                and conf is not None
                and conf.get("conf") is not None)

    # 1) среди прошедших допуск и с определёнными метриками — лучший
    defined = [c for c in passed if _defined(c)]
    if not defined:
        return {"status": "fallback",
                "architecture": None, "imgsz": None,
                "conf": None, "config_id": None,
                "reason": "метрики/conf на эталоне не определены или итоговый "
                          "conf не прошёл допуск 200 мс; proposed не назначается"}

    # 2) сначала максимизируем метрики (recall, затем p95, precision, fp),
    #    затем при ПОЛНОМ равенстве берём лексикографически МИНИМАЛЬНЫЙ
    #    полный config_id (устойчиво к порядку строк)
    def _metric_key(c):
        return (
            c["recall"],
            -float(c.get("latency_p95_ms", float("inf"))),
            c["precision"],
            -int(c.get("fp_count", 0)),
        )

    best_metric = max(defined, key=_metric_key)
    best_mkey = _metric_key(best_metric)
    tied = [c for c in defined if _metric_key(c) == best_mkey]
    best = min(tied, key=lambda c: _cid(c, _conf_of(c)["conf"]))

    best_conf = _conf_of(best)
    conf_val = best_conf["conf"]
    cid = _cid(best, conf_val)

    # 3) итоговая конфигурация должна быть определена и проходить допуск
    if conf_val is None or cid[0] is None or cid[1] is None:
        return {"status": "fallback",
                "architecture": best.get("architecture"),
                "imgsz": best.get("imgsz"), "conf": None,
                "config_id": None,
                "reason": "итоговый conf не определён; proposed не назначается"}

    return {"status": "selected",
            "architecture": cid[0], "imgsz": cid[1], "conf": cid[2],
            "config_id": cid,
            "reason": "выбрана конфигурация с максимальным recall "
                      "при допуске 200 мс (p95 и max); при равенстве — "
                      "меньший p95, больший precision, меньший fp, затем "
                      "минимальный полный config_id"}


os.makedirs(PILOT_DIR, exist_ok=True)