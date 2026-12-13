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

EXPERIMENT_DIR = os.path.join(DATA_DIR, "experiment") # папка для сохранения результатов основного эксперимента
PILOT_DIR = os.path.join(DATA_DIR, "pilot") # папка для сохранения результатов пилота
OUTPUT_DIR = EXPERIMENT_DIR # куда пишем артефакты основного эксперимента. При необходимости перезаписать результаты пилота поменять на PILOT_DIR
FRAMES_CSV = os.path.join(OUTPUT_DIR, "frames.csv")
EVENTS_CSV = os.path.join(OUTPUT_DIR, "events.csv")
LATENCY_JSON = os.path.join(OUTPUT_DIR, "latency.json")
ANNOTATED_VIDEO = os.path.join(OUTPUT_DIR, "pilot_annotated.mp4")
REPORT_JSON = os.path.join(OUTPUT_DIR, "evaluator_report.json")

# Размеченный вручную короткий фрагмент (эталон) - пилот
# REFERENCE_EVENTS = [
#     {
#         "event_id": 3,
#         "track_id": 3,
#         "start_frame": 131,
#         "end_frame": 195,
#         "in_crosswalk": False,
#         "derived_from": "manual_reannotation",
#         # Протокол независимости эталона:
#         "annotation_protocol": "manual, blind to conf05/conf02 outputs",
#         # Непрерывный размеченный диапазон
#         "reference_span": (131, 195),
#         # Кадры внутри span без рамки и причина (для пространственной проверки):
#         "unannotated_frames": {},
#         # Пояснение для отчёта: вне span разметки нет, это не ошибка трекера.
#         "unannotated_frames_reason":
#             "вне непрерывного размеченного фрагмента 131..195",
#         "boxes": {
#             131: (565.2, 476.7, 595.5, 548.9),
#             132: (558.7, 475.0, 588.7, 546.4),
#             133: (550.4, 472.5, 580.5, 544.1),
#             134: (543.6, 472.7, 571.2, 538.4),
#             135: (534.5, 464.9, 566.3, 540.7),
#             136: (527.5, 464.6, 557.4, 535.9),
#             137: (518.8, 462.9, 547.8, 532.0),
#             138: (510.8, 460.6, 539.6, 529.1),
#             139: (503.7, 458.8, 531.8, 525.7),
#             140: (497.3, 459.2, 523.6, 521.7),
#             141: (487.2, 451.3, 517.9, 524.4),
#             142: (481.5, 455.0, 507.2, 516.1),
#             143: (475.4, 455.3, 498.4, 510.1),
#             144: (466.3, 446.2, 494.6, 513.5),
#             145: (460.7, 445.8, 486.8, 507.9),
#             146: (453.4, 440.7, 481.2, 506.9),
#             147: (446.2, 438.3, 473.5, 503.2),
#             148: (438.8, 430.1, 467.9, 499.3),
#             149: (432.0, 428.7, 460.3, 496.1),
#             150: (427.9, 433.8, 451.7, 490.4),
#             151: (419.5, 424.7, 449.8, 496.8),
#             152: (414.8, 427.5, 442.0, 492.3),
#             153: (409.2, 428.9, 436.3, 493.4),
#             154: (403.7, 425.7, 428.7, 485.2),
#             155: (397.4, 428.4, 422.9, 489.0),
#             156: (393.2, 426.8, 417.5, 484.6),
#             157: (389.2, 428.4, 410.0, 477.9),
#             158: (380.2, 408.1, 410.5, 480.3),
#             159: (375.9, 425.7, 399.4, 481.6),
#             160: (369.9, 422.3, 393.7, 479.0),
#             161: (362.8, 420.4, 386.9, 477.9),
#             162: (355.5, 420.5, 380.0, 478.8),
#             163: (347.9, 428.1, 369.7, 480.0),
#             164: (343.7, 428.9, 362.3, 473.1),
#             165: (337.1, 425.5, 356.0, 470.5),
#             166: (329.0, 424.4, 348.2, 470.2),
#             167: (322.2, 422.4, 341.8, 469.0),
#             168: (315.9, 421.0, 335.8, 468.4),
#             169: (309.7, 419.6, 329.9, 467.8),
#             170: (304.9, 418.2, 325.5, 467.2),
#             171: (298.6, 416.8, 319.5, 466.6),
#             172: (291.7, 415.4, 313.0, 466.0),
#             173: (286.9, 414.0, 308.5, 465.4),
#             174: (282.0, 412.6, 303.9, 464.8),
#             175: (276.9, 411.7, 299.2, 464.7),
#             176: (271.7, 410.9, 294.3, 464.7),
#             177: (266.8, 410.4, 289.7, 465.0),
#             178: (262.9, 414.2, 283.1, 462.3),
#             179: (255.8, 410.1, 279.4, 466.2),
#             180: (255.1, 414.6, 275.4, 462.9),
#             181: (244.1, 408.7, 268.6, 467.1),
#             182: (242.0, 416.2, 263.7, 467.8),
#             183: (239.0, 413.7, 260.9, 465.8),
#             184: (233.1, 413.3, 255.2, 465.9),
#             185: (228.0, 412.7, 250.3, 465.8),
#             186: (223.0, 411.4, 245.5, 465.0),
#             187: (217.8, 410.2, 240.5, 464.3),
#             188: (213.0, 409.8, 235.3, 463.0),
#             189: (207.6, 408.5, 230.2, 462.4),
#             190: (202.3, 407.3, 225.2, 461.9),
#             191: (198.2, 406.2, 221.4, 461.5),
#             192: (193.6, 405.4, 217.1, 461.4),
#             193: (189.0, 404.6, 212.8, 461.3),
#             194: (184.3, 403.9, 208.4, 461.3),
#             195: (180.6, 406.5, 202.3, 458.1),
#         },
#     },
#     {
#         "event_id": 4,
#         "track_id": 5,
#         "start_frame": 51,
#         "end_frame": 92,
#         "in_crosswalk": False,
#         "derived_from": "manual_reannotation",
#         # Протокол независимости эталона:
#         "annotation_protocol": "manual, blind to conf05/conf02 outputs",
#         # Непрерывный размеченный диапазон: трек 5 (conf02) наблюдается
#         # вне ROI 42 кадра подряд — условие K_main = 40 достигается
#         "reference_span": (51, 92),
#         "unannotated_frames": {},
#         "unannotated_frames_reason":
#             "вне непрерывного размеченного фрагмента 51..92",
#         "boxes": {
#             51: (680.3, 362.4, 699.0, 406.7),
#             52: (677.8, 358.8, 697.3, 405.3),
#             53: (673.8, 354.3, 692.8, 399.3),
#             54: (670.4, 347.3, 693.0, 401.3),
#             55: (669.6, 346.0, 687.8, 389.4),
#             56: (668.0, 343.2, 685.7, 385.4),
#             57: (663.3, 338.2, 682.1, 383.2),
#             58: (659.4, 333.9, 680.0, 382.9),
#             59: (659.6, 335.4, 678.1, 379.2),
#             60: (656.8, 326.4, 676.8, 374.0),
#             61: (656.2, 327.2, 674.6, 371.0),
#             62: (654.3, 324.4, 671.2, 364.8),
#             63: (650.7, 319.4, 670.8, 367.2),
#             64: (648.4, 318.6, 668.0, 365.2),
#             65: (649.5, 319.0, 667.1, 360.9),
#             66: (649.6, 316.4, 665.4, 354.0),
#             67: (647.3, 316.1, 662.7, 352.9),
#             68: (643.4, 310.6, 660.8, 352.2),
#             69: (641.9, 310.9, 658.6, 350.5),
#             70: (642.1, 307.5, 658.3, 346.1),
#             71: (639.5, 306.8, 655.0, 343.8),
#             72: (639.2, 303.5, 654.6, 340.2),
#             73: (637.4, 301.4, 653.7, 340.1),
#             74: (635.5, 301.4, 650.7, 337.5),
#             75: (635.8, 300.6, 649.6, 333.3),
#             76: (635.9, 299.8, 648.0, 328.5),
#             77: (632.0, 295.8, 646.1, 329.4),
#             78: (629.2, 292.6, 644.7, 329.4),
#             79: (629.0, 291.3, 645.4, 330.3),
#             80: (627.6, 290.3, 642.8, 326.5),
#             81: (626.2, 287.1, 642.4, 325.7),
#             82: (625.5, 286.2, 641.5, 324.2),
#             83: (623.7, 284.7, 639.2, 321.7),
#             84: (623.0, 283.0, 639.0, 321.1),
#             85: (623.5, 281.3, 638.0, 315.6),
#             86: (622.8, 280.4, 637.1, 314.4),
#             87: (620.7, 277.4, 636.7, 315.4),
#             88: (619.7, 274.6, 636.5, 314.6),
#             89: (619.7, 275.0, 634.7, 311.0),
#             90: (619.7, 274.9, 633.4, 307.6),
#             91: (618.6, 272.7, 632.8, 306.6),
#             92: (617.5, 271.9, 631.7, 305.8),
#         },
#     },
# ]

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
        "dir": OUTPUT_DIR,
        "frames": os.path.join(OUTPUT_DIR, f"frames_{tag}.csv"),
        "events": os.path.join(OUTPUT_DIR, f"events_{tag}.csv"),
        "notifications": os.path.join(OUTPUT_DIR, f"notifications_{tag}.csv"),
        "latency": os.path.join(OUTPUT_DIR, f"latency_{tag}.json"),
        "annotated": os.path.join(OUTPUT_DIR, f"pilot_annotated_{tag}.mp4"),
        # отдельный отчёт по каждой выгрузке
        "report": os.path.join(OUTPUT_DIR, f"evaluator_report_{tag}.json"),
    }


# Каноническая процедура выбора конфигурации
def select_configuration(candidates):
    """Выбор конфигурации по правилу:
      - сначала ранжируются пары «архитектура-imgsz» по метрикам и
        задержке родительской строки (промежуточный отбор);
      - затем для победителя выбирается conf по метрикам и задержке
        ИТОГОВОЙ конфигурации (recall, precision, fp и p95/max conf);
      - допуск 200 мс: p95 И max <= LATENCY_LIMIT_MS; проверяется и на
        уровне пары «архитектура-imgsz», и у итогового conf — conf с
        p95 или max выше лимита не проходит отбор и proposed не назначается;
      - при равенстве — меньший p95, затем большее precision, затем
        меньшее fp_count;
      - затем устойчивый МИНИМУМ по полному config_id = (architecture,
        imgsz, conf), не зависящий от порядка строк;
      - требуются определённые метрики и задержка ИТОГОВОЙ конфигурации
        (recall, precision, fp, p95, max) и выбранный conf, иначе статус
        fallback (proposed не назначается).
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

        # ранжирование conf — по метрикам итоговой конфигурации;
        # conf с неопределённой метрикой не выбирается
        admissible = [x for x in admissible if _conf_defined(x)]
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

    def _conf_defined(x):
        """Метрики ИТОГОВОЙ конфигурации определены: recall, precision,
        fp_count и задержка p95/max. Conf с неопределённой метрикой не
        выбирается, даже если метрики родительской пары определены."""
        return (x is not None
                and x.get("recall") is not None
                and x.get("precision") is not None
                and x.get("fp_count") is not None
                and x.get("latency_p95_ms") is not None
                and x.get("latency_max_ms") is not None)

    def _cid(c, conf):
        """Полный идентификатор конфигурации: (arch, imgsz, conf).
        conf=None недопустим (см. проверки ниже)."""
        return (c.get("architecture"), int(c.get("imgsz", 0)),
                float(conf) if conf is not None else None)

    def _defined(c):
        """Пара определима для ранжирования: метрики и задержка
        родительской строки определены, итоговый conf определён, его
        метрики и задержка определены (см. _conf_defined в _conf_of)."""
        conf = _conf_of(c)
        return (c.get("recall") is not None
                and c.get("precision") is not None
                and c.get("latency_p95_ms") is not None
                and c.get("latency_max_ms") is not None
                and conf is not None
                and conf.get("conf") is not None)

    # 1) ранжирование пар «архитектура-imgsz» по метрикам и задержке
    #    РОДИТЕЛЬСКОЙ строки (промежуточный отбор); среди определимых
    #    выбирается лучшая пара — затем внутри неё conf выбирается по
    #    метрикам итоговой конфигурации (в _conf_of)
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


os.makedirs(OUTPUT_DIR, exist_ok=True)