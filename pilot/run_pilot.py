"""Прогон калибровочной камеры через детекцию+трекинг+логику событий.

Сокращённая ветвь: единый conf (без размерно-зависимого фильтра).
Две выгрузки: conf=0.5 (baseline) и conf=0.2 (контрольный прогон с
пониженным порогом уверенности); остальные настройки одинаковы. ByteTrack создаётся с явными численными
параметрами и фактическим frame_rate. Замеряются раздельно:
  - model_call_ms: ВЕСЬ вызов модели (препроцесс + инференс + постпроцесс
    внутри Ultralytics), а не только инференс;
  - model_plus_tracker_ms: вызов модели + обновление трекера;
  - notify_ms: обработка текущего кадра до обновления журнала событий
    (НЕ включает ожидание накопления K наблюдений и НЕ является сквозной
    задержкой уведомления).
Первые WARMUP_FRAMES кадров не входят в статистику. Флаг
meets_min_measured показывает, достигнут ли MIN_MEASURED_FRAMES — без
этого замеры считаются отладочными, а не завершённой проверкой 200 мс.

Счётчики этапов:
  - after_conf_threshold: боксы после порога уверенности. Это НЕ
    отдельный замер «до NMS»: промежуточный выход модели до NMS
    Ultralytics не отдаёт, поэтому этап фиксируется как «после порога»
    и НЕ выдаётся за отдельный замер до NMS;
  - after_nms: выход модели после NMS (то, что вернул Ultralytics).
    В этой выгрузке after_conf_threshold и after_nms получают число
    рамок из одного и того же выхода модели (res.boxes уже отфильтрован
    по conf) — это не два независимых замера;
  - assoc_candidates: число детекций на входе трекера (кандидаты
    ассоциации), а не раздельные группы ассоциации;
  - after_tracker: число треков на выходе трекера.
"""

import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import torch
import supervision as sv
from ultralytics import YOLO

from pilot import config_pilot as P
from pilot.event_log import EventLog

torch.set_num_threads(P.TORCH_NUM_THREADS)


def is_in_crosswalk(point):
    return cv2.pointPolygonTest(P.CROSSWALK, point, False) >= 0


def _make_tracker(frame_rate):
    return sv.ByteTrack(
        track_activation_threshold=P.TRACK_ACTIVATION_THRESHOLD,
        minimum_matching_threshold=P.MINIMUM_MATCHING_THRESHOLD,
        minimum_consecutive_frames=P.MINIMUM_CONSECUTIVE_FRAMES,
        lost_track_buffer=P.LOST_TRACK_BUFFER,
        frame_rate=frame_rate,
    )


def run_one(tag, conf):
    paths = P.run_paths(tag)
    model = YOLO(P.MODEL_PATH)
    cap = cv2.VideoCapture(P.SOURCE_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть видео: {P.SOURCE_VIDEO}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_rate = int(round(fps))
    # Основной порог двух секунд в кадрах от фактического FPS
    k_main = int(round(fps * P.MAIN_MIN_EVENT_SECONDS))

    out = cv2.VideoWriter(paths["annotated"], cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (w, h))

    tracker = _make_tracker(frame_rate)
    # Отладочный журнал (MIN_EVENT_FRAMES) — как раньше
    event_log = EventLog(P.GAP_FRAMES, P.MIN_EVENT_FRAMES)
    # Основной журнал (K_main = 2 с) — отдельно, чтобы не смешивать.
    # Подтверждение по K_main ПОСЛЕДОВАТЕЛЬНЫХ наблюдений вне ROI:
    # пропуск наблюдения сбрасывает накопление
    event_log_main = EventLog(P.GAP_FRAMES, k_main, consecutive_only=True)
    # измеряемые замеры (без прогрева)
    model_ms, mt_ms, ntf_ms = [], [], []
    stage_counts = {"after_conf_threshold": 0, "after_nms": 0,
                    "after_tracker": 0, "assoc_candidates": 0}

    with open(paths["frames"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "x1", "y1", "x2", "y2",
                         "cx", "cy", "in_crosswalk", "conf"])

        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            results = model(frame, conf=conf, iou=P.IOU, imgsz=P.IMGSZ,
                            classes=P.CLASSES, verbose=False)
            t1 = time.perf_counter()

            res = results[0]
            # after_nms: выход модели после NMS (то, что вернул Ultralytics)
            n_after_nms = len(res.boxes)
            # after_conf_threshold: боксы после порога уверенности.
            # Отдельного замера «до NMS модели» нет; честно фиксируем
            # как «после порога», не выдавая за этап до NMS.
            confs = res.boxes.conf
            n_after_conf = int((confs >= conf).sum()) if confs is not None else 0
            stage_counts["after_conf_threshold"] += n_after_conf
            stage_counts["after_nms"] += n_after_nms

            detections = sv.Detections.from_ultralytics(res)
            # assoc_candidates: вход трекера (кандидаты ассоциации)
            stage_counts["assoc_candidates"] += len(detections)
            detections = tracker.update_with_detections(detections)
            t2 = time.perf_counter()
            detections = detections[np.isin(detections.class_id, P.CLASSES)]
            stage_counts["after_tracker"] += len(detections)

            frame_rows = []
            for det in detections:
                xyxy = det[0]
                track_id = det[4]
                conf_val = det[2]
                if track_id is None:
                    continue
                cx = (xyxy[0] + xyxy[2]) / 2
                cy = (xyxy[1] + xyxy[3]) / 2
                in_cw = is_in_crosswalk((cx, cy))
                frame_rows.append((int(track_id), (cx, cy), in_cw,
                                   xyxy, conf_val))

            dets_light = [(t, c, in_cw) for t, c, in_cw, _, _ in frame_rows]
            event_log.update(frame_idx, dets_light)
            event_log_main.update(frame_idx, dets_light)
            t3 = time.perf_counter()

            # прогрев: первые WARMUP_FRAMES не входят в статистику
            if frame_idx >= P.WARMUP_FRAMES:
                model_ms.append((t1 - t0) * 1000.0)
                mt_ms.append((t2 - t0) * 1000.0)
                ntf_ms.append((t3 - t0) * 1000.0)

            for track_id, (cx, cy), in_cw, xyxy, conf_val in frame_rows:
                writer.writerow([frame_idx, track_id,
                                 f"{xyxy[0]:.1f}", f"{xyxy[1]:.1f}",
                                 f"{xyxy[2]:.1f}", f"{xyxy[3]:.1f}",
                                 f"{cx:.1f}", f"{cy:.1f}",
                                 int(in_cw), f"{conf_val:.4f}"])

            out.write(_annotate(frame, frame_rows, event_log))
            frame_idx += 1

    cap.release()
    out.release()

    event_log.finalize(frame_idx - 1)
    event_log_main.finalize(frame_idx - 1)
    _write_events(event_log, paths)
    _write_events_main(event_log_main, paths)
    _write_latency(model_ms, mt_ms, ntf_ms, fps, frame_rate,
                   stage_counts, paths)

    print(f"[{tag}] conf={conf}: кадров {frame_idx}, "
          f"событий(debug) {len(event_log.events)}, "
          f"значимых(debug) {len(event_log.significant_events())}, "
          f"событий(main 2s) {len(event_log_main.events)}, "
          f"значимых(main 2s) {len(event_log_main.significant_events())}")
    print(f"[{tag}] артефакты: {paths['dir']}")


def run():
    for tag, spec in P.RUNS.items():
        run_one(tag, spec["conf"])


def _annotate(frame, frame_rows, event_log):
    overlay = frame.copy()
    cv2.fillPoly(overlay, [P.CROSSWALK], (0, 255, 255))
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    cv2.polylines(frame, [P.CROSSWALK], True, (0, 200, 255), 2)

    for track_id, (cx, cy), in_cw, xyxy, conf_val in frame_rows:
        color = (0, 0, 255) if not in_cw else (0, 255, 0)
        cv2.rectangle(frame, (int(xyxy[0]), int(xyxy[1])),
                      (int(xyxy[2]), int(xyxy[3])), color, 2)
        label = f"ID {track_id} {'VIOL' if not in_cw else 'OK'}"
        cv2.putText(frame, label, (int(xyxy[0]), int(xyxy[1]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    cv2.putText(frame, f"open events: {len(event_log.open)}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def _write_events(event_log, paths):
    with open(paths["events"], "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "track_id", "start_frame", "end_frame",
                         "duration", "close_reason"])
        for ev in event_log.events:
            d = ev.as_dict()
            writer.writerow([d["event_id"], d["track_id"], d["start_frame"],
                             d["end_frame"], d["duration"], d["close_reason"]])

    with open(paths["notifications"], "w",
              newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "kind", "event_id"])
        for row in event_log.notifications:
            writer.writerow(row)


def _write_events_main(event_log_main, paths):
    """Основной журнал (2 с) в отдельные файлы, чтобы не смешивать
    с отладочным порогом."""
    ev_path = paths["events"].replace(".csv", "_main.csv")
    nt_path = paths["notifications"].replace(".csv", "_main.csv")
    with open(ev_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["event_id", "track_id", "start_frame", "end_frame",
                         "duration", "close_reason"])
        for ev in event_log_main.events:
            d = ev.as_dict()
            writer.writerow([d["event_id"], d["track_id"], d["start_frame"],
                             d["end_frame"], d["duration"], d["close_reason"]])
    with open(nt_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "track_id", "kind", "event_id"])
        for row in event_log_main.notifications:
            writer.writerow(row)


def _write_latency(model_ms, mt_ms, ntf_ms, fps, frame_rate,
                   stage_counts, paths):
    def stats(arr):
        a = np.array(arr)
        return {
            "frames": int(a.size),
            "mean": float(a.mean()) if a.size else None,
            "p50": float(np.percentile(a, 50)) if a.size else None,
            "p95": float(np.percentile(a, 95)) if a.size else None,
            "max": float(a.max()) if a.size else None,
        }
    measured_frames = len(mt_ms)
    payload = {
        "source_fps": float(fps),
        "tracker_frame_rate": int(frame_rate),
        "torch_num_threads": P.TORCH_NUM_THREADS,
        "warmup_frames": int(P.WARMUP_FRAMES),
        "measured_frames": int(measured_frames),
        "min_measured_frames": int(P.MIN_MEASURED_FRAMES),
        "meets_min_measured": bool(measured_frames >= P.MIN_MEASURED_FRAMES),
        "latency_limit_ms": float(P.LATENCY_LIMIT_MS),
        "model_call_ms": stats(model_ms),
        "model_plus_tracker_ms": stats(mt_ms),
        "notify_ms": stats(ntf_ms),
        "scope": {
            "model_call_ms": "весь вызов модели Ultralytics (препроцесс + "
                             "инференс + постпроцесс), не только инференс",
            "model_plus_tracker_ms": "model_call_ms + обновление трекера",
            "notify_ms": "обработка кадра до обновления журнала; НЕ включает "
                         "ожидание накопления K наблюдений и НЕ является "
                         "сквозной задержкой уведомления",
        },
        "effective_fps_model_plus_tracker": (
            float(1000.0 / np.mean(mt_ms)) if mt_ms and np.mean(mt_ms) else None
        ),
        "stage_counts": stage_counts,
        "stage_counts_note": "after_conf_threshold — боксы после порога "
                             "уверенности; after_nms — выход модели после "
                             "NMS; в этой выгрузке они получают число рамок "
                             "из одного и того же выхода модели (res.boxes "
                             "уже отфильтрован по conf) — не два независимых "
                             "замера; отдельного замера «до NMS» нет "
                             "(промежуточный выход модели до NMS Ultralytics "
                             "не отдаёт); assoc_candidates — вход трекера "
                             "(кандидаты ассоциации, не раздельные группы); "
                             "after_tracker — выход трекера",
        "note": "сокращённая ветвь: единый conf, без размерного фильтра; "
                "без прогрева и без MIN_MEASURED_FRAMES замеры отладочные, "
                "а не завершённая проверка 200 мс",
    }
    with open(paths["latency"], "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    run()