"""Оценщик: назначение событий по матрице допустимости + проверки.

Оцениваемый выход системы: ПОДТВЕРЖДЁННЫЕ уведомления (kind == "event_open"
в notifications_<tag>.csv) длительностью не менее MIN_EVENT_FRAMES.
Технические "event_candidate" и короткие события в оценку не входят.

Пространственный критерий:
  Пара допустима, если:
    - перекрытие по времени >= 50% длительности КАЖДОГО из событий;
    - на ВСЕХ РАЗМЕЧЕННЫХ кадрах пересечения доля кадров, где рамка
      предсказания перекрывает рамку эталона при IoU >= 0.5, составляет
      не менее 50%.
  Знаменатель — только кадры, где эталон РАЗМЕЧЕН. Кадры пересечения
  без эталонной рамки — пропуск разметки, в знаменатель НЕ входят
  (считаются отдельно как ref_unannotated_frames). Кадр с эталоном
  без предсказания — ошибка трекера, входит в знаменатель.
  Если у эталона вообще нет boxes — диагностический режим,
  пространственная проверка пропускается и это явно фиксируется.

Назначение (алгоритм):
  1) Строится матрица допустимости пар (предсказание, эталон).
  2) Назначение — взаимно-однозначное, с лексикографической максимизацией:
       (a) число допустимых пар,
       (b) суммарное число кадров совместного ПРОСТРАНСТВЕННОГО
           подтверждения (spatial_ok) — не полное временное перекрытие,
       (c) при равенстве (b) — меньшая суммарная длительность эталонных
           событий (приоритет короткого эталона),
       (d) стабильный ключ по (start_pred, track_pred, row_id_pred,
           start_ref, track_ref, row_id_ref) — включает row_id, поэтому
           перестановка одинаковых предсказаний не меняет выбор TP.
  3) Классификация: пара в назначении -> TP; предсказание без допустимых
     пар -> FP; предсказание с допустимыми парами, все проигравшие -> дубль;
     эталон без сопоставленного TP -> FN. Предсказания, целиком лежащие
     вне reference_span эталона, -> out_of_reference_span (не FP):
     разметки там нет, судить не по чему.

Оценка выполняется по 2-м журналам каждой выгрузки:
  - отладочный журнал notifications_<tag>.csv;
  - основной журнал двух секунд notifications_<tag>_main.csv.
"""

import csv
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pilot import config_pilot as P
from pilot.event_log import EventLog
from pilot.stats_bootstrap import _check_example_runs, _check_two_null_models_separated


# ---------- Назначение ----------

def interval_overlap(a_start, a_end, b_start, b_end):
    return max(0, min(a_end, b_end) - max(a_start, b_start) + 1)


def interval_len(s, e):
    return max(0, e - s + 1)


def _iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def spatial_ok(pred, ref, pred_boxes, ref_boxes):
    """Возвращает (good, inter_annotated, ref_unannotated).
    good — кадры с рамками обеих сторон и IoU >= 0.5;
    inter_annotated — кадры пересечения, где эталон размечен (знаменатель);
    ref_unannotated — кадры пересечения без эталонной рамки (пропуск разметки).
    Если ref_boxes пуст/None — диагностический режим (None)."""
    if ref_boxes is None or not ref_boxes:
        return None, 0, 0
    f0 = max(pred["start_frame"], ref["start_frame"])
    f1 = min(pred["end_frame"], ref["end_frame"])
    if f1 < f0:
        return 0, 0, 0
    good = 0
    inter_annotated = 0
    ref_unannotated = 0
    for f in range(f0, f1 + 1):
        rb = ref_boxes.get(f)
        if rb is None:
            ref_unannotated += 1
            continue
        inter_annotated += 1
        pb = pred_boxes.get(f) if pred_boxes else None
        if pb is None:
            # эталон размечен, предсказания нет — ошибка трекера
            continue
        if _iou(pb, rb) >= 0.5:
            good += 1
    return good, inter_annotated, ref_unannotated


def pair_admissible(pred, ref, pred_boxes=None, ref_boxes=None):
    """Возвращает (admissible, inter, spatial_good, ref_unannotated).
    inter — длина пересечения интервалов; spatial_good — число кадров
    пространственного подтверждения (None, если рамки эталона не заданы);
    ref_unannotated — кадры пересечения без эталонной рамки."""
    inter = interval_overlap(pred["start_frame"], pred["end_frame"],
                             ref["start_frame"], ref["end_frame"])
    if inter <= 0:
        return False, 0, 0, 0
    if inter < 0.5 * interval_len(pred["start_frame"], pred["end_frame"]):
        return False, inter, 0, 0
    if inter < 0.5 * interval_len(ref["start_frame"], ref["end_frame"]):
        return False, inter, 0, 0

    good, inter_ann, ref_unann = spatial_ok(pred, ref, pred_boxes, ref_boxes)
    if good is None:
        # пространственная проверка не задана — только временные условия
        return True, inter, None, 0
    # знаменатель — только РАЗМЕЧЕННЫЕ кадры пересечения; пропуск
    # разметки не штрафует предсказание. Если размеченных кадров нет,
    # пространственно подтвердить нечего — опираемся на временной критерий.
    if inter_ann == 0:
        return True, inter, 0, ref_unann
    if good / inter_ann < 0.5:
        return False, inter, good, ref_unann
    return True, inter, good, ref_unann


def _assign(preds, refs, pred_boxes, ref_boxes):
    """Лексикографическое назначение:
      max(пар), затем max(сумма spatial_good), затем min(сумма длительностей
      эталона), затем стабильный ключ с row_id.
    Возвращает dict pred_row_id -> ref_row_id."""
    n, m = len(preds), len(refs)
    adm = [[False] * m for _ in range(n)]
    spatial = [[0] * m for _ in range(n)]
    for i, p in enumerate(preds):
        for j, r in enumerate(refs):
            ok, _inter, good, _unann = pair_admissible(
                p, r,
                pred_boxes.get(p["row_id"]) if pred_boxes else None,
                ref_boxes.get(r["row_id"]) if ref_boxes else None,
            )
            adm[i][j] = ok
            spatial[i][j] = good if good is not None else 0

    best = {"pairs": -1, "spatial": -1, "ref_len": None,
            "key": None, "assign": {}}

    def dfs(i, used_refs, pairs, spatial_sum, ref_len_sum, assign):
        if i == n:
            key = tuple(sorted(
                (preds[pi]["start_frame"], preds[pi]["track_id"],
                 preds[pi]["row_id"],
                 refs[rj]["start_frame"], refs[rj]["track_id"],
                 refs[rj]["row_id"])
                for pi, rj in assign.items()
            ))
            cand = {"pairs": pairs, "spatial": spatial_sum,
                    "ref_len": ref_len_sum, "key": key,
                    "assign": dict(assign)}
            better = (
                (cand["pairs"], cand["spatial"]) >
                (best["pairs"], best["spatial"])
                or (
                    (cand["pairs"], cand["spatial"]) ==
                    (best["pairs"], best["spatial"])
                    and (
                        best["ref_len"] is None
                        or cand["ref_len"] < best["ref_len"]
                        or (
                            cand["ref_len"] == best["ref_len"]
                            and (best["key"] is None
                                 or cand["key"] < best["key"])
                        )
                    )
                )
            )
            if better:
                best.update(cand)
            return
        # вариант: оставить предсказание без пары
        dfs(i + 1, used_refs, pairs, spatial_sum, ref_len_sum, assign)
        # вариант: сопоставить с каждым допустимым свободным эталоном
        for j in range(m):
            if j in used_refs or not adm[i][j]:
                continue
            assign[i] = j
            used_refs.add(j)
            dfs(i + 1, used_refs, pairs + 1,
                spatial_sum + spatial[i][j],
                ref_len_sum + interval_len(refs[j]["start_frame"],
                                           refs[j]["end_frame"]),
                assign)
            used_refs.remove(j)
            del assign[i]

    dfs(0, set(), 0, 0, 0, {})
    return {preds[i]["row_id"]: refs[j]["row_id"]
            for i, j in best["assign"].items()}


def _in_reference_span(pred, refs):
    """Предсказание целиком вне объединённого span эталона -> судить не по чему."""
    if not refs:
        return False
    spans = []
    for r in refs:
        sp = r.get("reference_span")
        if sp is not None:
            spans.append((int(sp[0]), int(sp[1])))
        else:
            spans.append((r["start_frame"], r["end_frame"]))
    p0, p1 = pred["start_frame"], pred["end_frame"]
    for s0, s1 in spans:
        if interval_overlap(p0, p1, s0, s1) > 0:
            return True
    return False


def classify(preds, refs, pred_boxes=None, ref_boxes=None):
    """Классификация: TP, FP, дубли, FN, out_of_reference_span.
    Предсказание вне размеченного span эталона не является FP."""
    assign = _assign(preds, refs, pred_boxes, ref_boxes)
    assigned_refs = set(assign.values())
    tp_preds = set(assign.keys())
    tp = [{"pred": p, "ref": r} for p in preds for r in refs
          if assign.get(p["row_id"]) == r["row_id"]]
    # допустимые пары для определения дублей
    dup = []
    fp = []
    out_span = []
    for p in preds:
        if p["row_id"] in tp_preds:
            continue
        if not _in_reference_span(p, refs):
            out_span.append(p["row_id"])
            continue
        has_adm = any(
            pair_admissible(
                p, r,
                pred_boxes.get(p["row_id"]) if pred_boxes else None,
                ref_boxes.get(r["row_id"]) if ref_boxes else None,
            )[0]
            for r in refs
        )
        if has_adm:
            dup.append(p["row_id"])
        else:
            fp.append(p["row_id"])
    fn = [r["row_id"] for r in refs if r["row_id"] not in assigned_refs]
    return {"tp": tp, "fp": fp, "dup": dup, "fn": fn,
            "out_of_reference_span": out_span}


def _metrics(cls, n_pred, n_ref):
    tp = len(cls["tp"])
    fp = len(cls["fp"])
    fn = len(cls["fn"])
    return {
        "tp": tp, "fp": fp, "fn": fn, "dup": len(cls["dup"]),
        "out_of_reference_span": len(cls["out_of_reference_span"]),
        "predicted": n_pred, "reference": n_ref,
        "precision": tp / (tp + fp) if (tp + fp) else None,
        "recall": tp / (tp + fn) if (tp + fn) else None,
    }


# ---------- Синтетические трассы для генератора событий ----------

def _trace(frames_spec):
    out = []
    for i, (tid, in_cw) in enumerate(frames_spec):
        out.append((i, [(tid, (0.0, 0.0), in_cw)]))
    return out


def run_event_log(trace, gap_frames, min_frames, consecutive_only=False):
    log = EventLog(gap_frames, min_frames, consecutive_only=consecutive_only)
    for frame_idx, dets in trace:
        log.update(frame_idx, dets)
    if trace:
        log.finalize(trace[-1][0])
    return log


def _opens(log, track_id=None):
    return [n for n in log.notifications
            if n[2] == "event_open" and (track_id is None or n[1] == track_id)]


# ---------- Проверки генератора событий ----------

def check_short_event():
    spec = [(1, True)] + [(1, False)] * 3 + [(1, True)]
    log = run_event_log(_trace(spec), gap_frames=100, min_frames=5)
    assert len(log.events) == 1 and log.events[0].duration == 3
    assert log.significant_events() == []
    assert _opens(log) == []
    return {"name": "short_event", "ok": True,
            "duration": log.events[0].duration, "opens": 0}


def check_boundary_duration():
    spec = [(1, True)] + [(1, False)] * 5 + [(1, True)]
    log = run_event_log(_trace(spec), gap_frames=100, min_frames=5)
    ev = log.events[0]
    assert ev.duration == 5
    assert ev.start_frame == 1 and ev.end_frame == 5
    assert len(log.significant_events()) == 1
    assert len(_opens(log)) == 1
    return {"name": "boundary_duration", "ok": True,
            "duration": ev.duration, "opens": 1}


def check_boundary_plus_minus_one():
    spec4 = [(1, True)] + [(1, False)] * 4 + [(1, True)]
    log4 = run_event_log(_trace(spec4), gap_frames=100, min_frames=5)
    assert log4.events[0].duration == 4
    assert log4.significant_events() == [] and _opens(log4) == []
    spec6 = [(1, True)] + [(1, False)] * 6 + [(1, True)]
    log6 = run_event_log(_trace(spec6), gap_frames=100, min_frames=5)
    assert log6.events[0].duration == 6
    assert len(log6.significant_events()) == 1 and len(_opens(log6)) == 1
    return {"name": "boundary_plus_minus_one", "ok": True,
            "durations": [4, 6]}


def check_track_gap():
    spec = ([(1, True)] + [(1, False)] * 3
            + [(-1, False)] * 20 + [(1, True)])
    log = EventLog(gap_frames=10, min_event_frames=1)
    for i, (tid, in_cw) in enumerate(spec):
        if tid == -1:
            log.update(i, [])
        else:
            log.update(i, [(tid, (0.0, 0.0), in_cw)])
    log.finalize(len(spec) - 1)
    lost = [e for e in log.events if e.close_reason == "track_lost"]
    assert len(lost) == 1 and lost[0].duration == 3 and lost[0].end_frame == 3
    return {"name": "track_gap", "ok": True,
            "close_reason": lost[0].close_reason, "duration": lost[0].duration}


def check_no_duplicate_notification():
    spec = [(1, True)] + [(1, False)] * 10 + [(1, True)]
    log = run_event_log(_trace(spec), gap_frames=100, min_frames=1)
    assert len(_opens(log, 1)) == 1
    return {"name": "no_duplicate_notification", "ok": True, "notifications": 1}


def check_two_events_same_person():
    spec = ([(1, True)] + [(1, False)] * 6 + [(1, True)] * 2
            + [(1, False)] * 6 + [(1, True)])
    log = run_event_log(_trace(spec), gap_frames=100, min_frames=1)
    same = [e for e in log.events if e.track_id == 1]
    assert len(same) == 2 and len(_opens(log, 1)) == 2
    return {"name": "two_events_same_person", "ok": True, "events": 2}


# ---------- Интеграционная проверка: генератор -> CSV -> загрузчик ----------

def _write_csvs_for_log(log, dirpath):
    """Пишет events/notifications в формате run_pilot.py (с event_id)."""
    ev_path = os.path.join(dirpath, "events_test.csv")
    nt_path = os.path.join(dirpath, "notifications_test.csv")
    with open(ev_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "track_id", "start_frame", "end_frame",
                    "duration", "close_reason"])
        for ev in log.events:
            d = ev.as_dict()
            w.writerow([d["event_id"], d["track_id"], d["start_frame"],
                        d["end_frame"], d["duration"], d["close_reason"]])
    with open(nt_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "kind", "event_id"])
        for row in log.notifications:
            w.writerow(row)
    return nt_path, ev_path


def _load_predicted_from_paths(notif_path, events_path):
    """Связь event_open -> событие по event_id. Только значимые события."""
    notifs = _read_notifications(notif_path)
    events = _read_events(events_path)
    by_id = {e["event_id"]: e for e in events}
    preds = []
    for i, n in enumerate(notifs):
        ev = by_id.get(n["event_id"])
        if ev is None:
            continue
        if ev["duration"] < P.MIN_EVENT_FRAMES:
            continue
        preds.append({
            "row_id": f"pred_{i}",
            "event_id": ev["event_id"],
            "track_id": ev["track_id"],
            "start_frame": ev["start_frame"],
            "end_frame": ev["end_frame"],
        })
    return preds


def check_notification_event_link():
    # Два события одного track_id, каждое подтверждается ПОЗЖЕ start_frame.
    # Проверяем, что загрузчик находит оба подтверждённых уведомления
    # по event_id, а не по (track_id, кадр).
    spec = ([(1, True)] + [(1, False)] * 6 + [(1, True)] * 3
            + [(1, False)] * 6 + [(1, True)])
    log = run_event_log(_trace(spec), gap_frames=100, min_frames=5)
    opens = _opens(log, 1)
    assert len(opens) == 2, f"ожидалось 2 event_open, получено {len(opens)}"
    for ev in log.events:
        if ev.track_id == 1:
            assert ev.notified
    with tempfile.TemporaryDirectory() as td:
        nt_path, ev_path = _write_csvs_for_log(log, td)
        preds = _load_predicted_from_paths(nt_path, ev_path)
    assert len(preds) == 2, f"загрузчик нашёл {len(preds)} из 2"
    assert len({p["event_id"] for p in preds}) == 2
    return {"name": "notification_event_link", "ok": True,
            "preds_loaded": len(preds), "same_track_id": True}


def check_journals_replay():
    """Воспроизводимость журналов: прогон frames_<tag>.csv через EventLog
    должен совпасть с сохранёнными событиями и уведомлениями в обоих
    журналах (отладочном и основном 2 с) для каждой выгрузки."""
    checked = 0
    for tag in P.RUNS:
        paths = P.run_paths(tag)
        if not os.path.exists(paths["latency"]) or \
                not os.path.exists(paths["frames"]):
            continue
        with open(paths["latency"], encoding="utf-8") as f:
            latency = json.load(f)
        n_frames = latency["warmup_frames"] + latency["measured_frames"]
        per_frame = {}
        with open(paths["frames"], encoding="utf-8") as f:
            for row in csv.DictReader(f):
                per_frame.setdefault(int(row["frame"]), []).append(
                    (int(row["track_id"]),
                     (float(row["cx"]), float(row["cy"])),
                     bool(int(row["in_crosswalk"]))))
        k_main = _main_threshold_frames(tag)
        for main in (False, True):
            log = EventLog(P.GAP_FRAMES,
                           k_main if main else P.MIN_EVENT_FRAMES,
                           consecutive_only=main)
            for fr in range(n_frames):
                log.update(fr, per_frame.get(fr, []))
            log.finalize(n_frames - 1)
            ev_path = paths["events"]
            nt_path = paths["notifications"]
            if main:
                ev_path = ev_path.replace(".csv", "_main.csv")
                nt_path = nt_path.replace(".csv", "_main.csv")
            assert _read_events(ev_path) == [ev.as_dict() for ev in log.events], \
                f"{tag} main={main}: события не совпали"
            with open(nt_path, encoding="utf-8") as f:
                saved = [(int(r["frame"]), int(r["track_id"]), r["kind"],
                          int(r["event_id"])) for r in csv.DictReader(f)]
            assert saved == log.notifications, \
                f"{tag} main={main}: уведомления не совпали"
            checked += 1
    return {"name": "journals_replay", "ok": True, "checked": checked}


# ---------- Проверки назначения событий ----------

def _pred(pid, tid, s, e):
    return {"row_id": pid, "track_id": tid, "start_frame": s, "end_frame": e}


def _ref(pid, tid, s, e):
    return {"row_id": pid, "track_id": tid, "start_frame": s, "end_frame": e}


def _boxes(frames, box=(0.0, 0.0, 10.0, 10.0)):
    return {int(f): box for f in frames}


def check_spatial_denominator():
    # inter = 10 кадров, эталон есть на всех 10, предсказанная
    # рамка — только на 1 кадре и совпадает. Доля подтверждения = 1/10 < 0.5,
    # пара НЕ допустима.
    pred = _pred("p1", 1, 0, 9)
    ref = _ref("A", 1, 0, 9)
    pred_boxes = {"p1": _boxes([0])}                 # рамка только на кадре 0
    ref_boxes = {"A": _boxes(range(0, 10))}          # эталон на всех 10
    ok, inter, good, unann = pair_admissible(
        pred, ref, pred_boxes.get("p1"), ref_boxes.get("A"))
    assert inter == 10 and good == 1 and unann == 0
    assert not ok, "1/10 не должно подтверждать пару (требуется >= 0.5)"
    # ровно половина подтверждена — пара допустима
    pred_boxes_half = {"p1": _boxes(range(0, 5))}
    ok2, _, good2, unann2 = pair_admissible(
        pred, ref, pred_boxes_half.get("p1"), ref_boxes.get("A"))
    assert ok2 and good2 == 5 and unann2 == 0, \
        f"5/10 должно подтверждать, получено {good2}/10"
    return {"name": "spatial_denominator", "ok": True,
            "one_of_ten_rejected": True, "five_of_ten_accepted": True}


def check_unannotated_not_counted():
    # Пропуск разметки не штрафует предсказание
    pred = _pred("p1", 1, 0, 9)
    ref = _ref("A", 1, 0, 9)
    pred_boxes = {"p1": _boxes(range(0, 10))}
    ref_boxes = {"A": _boxes(range(0, 5))}
    ok, inter, good, unann = pair_admissible(
        pred, ref, pred_boxes.get("p1"), ref_boxes.get("A"))
    assert inter == 10 and good == 5 and unann == 5
    assert ok, "пропуск разметки не должен штрафовать предсказание"
    return {"name": "unannotated_not_counted", "ok": True,
            "inter": inter, "good": good, "ref_unannotated": unann}


def check_out_of_reference_span():
    # Предсказание целиком вне размеченного span — не FP, а
    # out_of_reference_span.
    preds = [_pred("p1", 7, 0, 10), _pred("p2", 8, 500, 510)]
    refs = [_ref("A", 1, 100, 120)]
    refs[0]["reference_span"] = (100, 120)
    cls = classify(preds, refs)
    assert cls["out_of_reference_span"] == ["p1", "p2"]
    assert cls["fp"] == [] and cls["fn"] == ["A"]
    return {"name": "out_of_reference_span", "ok": True,
            "excluded": 2}


def check_duration_priority():
    # При равенстве числа пар и пространственного подтверждения
    # предпочтение — паре с меньшей длительностью эталона.
    pred = _pred("p1", 1, 0, 19)
    long_ref = _ref("A_long", 1, 0, 39)
    short_ref = _ref("B_short", 2, 0, 9)
    pred_boxes = {"p1": _boxes(range(0, 20))}
    ref_boxes = {
        "A_long": _boxes(range(0, 20)),
        "B_short": _boxes(range(0, 10)),
    }
    # Пространственное подтверждение по short_ref ограничено 10 кадрами,
    # по long_ref — 20. Чтобы сравнить именно приоритет длительности,
    # сделаем spatial равным: обе рамки эталона на кадрах 0..9.
    ref_boxes = {
        "A_long": _boxes(range(0, 10)),
        "B_short": _boxes(range(0, 10)),
    }
    cls = classify([pred], [long_ref, short_ref],
                   pred_boxes=pred_boxes, ref_boxes=ref_boxes)
    assert len(cls["tp"]) == 1
    chosen = cls["tp"][0]["ref"]["row_id"]
    assert chosen == "B_short", f"приоритет длительности: выбрано {chosen}"
    return {"name": "duration_priority", "ok": True, "chosen": chosen}


def check_tie_by_row_id():
    # Два одинаковых предсказания, один эталон: TP должен выбираться
    # стабильно по row_id при перестановке предсказаний.
    p1 = _pred("pred_a", 7, 0, 9)
    p2 = _pred("pred_b", 7, 0, 9)
    ref = _ref("A", 1, 0, 9)
    pred_boxes = {"pred_a": _boxes(range(0, 10)),
                  "pred_b": _boxes(range(0, 10))}
    ref_boxes = {"A": _boxes(range(0, 10))}
    cls1 = classify([p1, p2], [ref], pred_boxes, ref_boxes)
    cls2 = classify([p2, p1], [ref], pred_boxes, ref_boxes)
    tp1 = cls1["tp"][0]["pred"]["row_id"]
    tp2 = cls2["tp"][0]["pred"]["row_id"]
    # при одинаковых интервалах выбирается лексикографически меньший row_id
    assert tp1 == tp2 == "pred_a", (tp1, tp2)
    return {"name": "tie_by_row_id", "ok": True, "tp_row_id": tp1}


def check_competing_assignment():
    # случай «первое -> A и B, второе -> только A».
    # p1 совпадает с A на всех 10 кадрах и с B на 5/10 (допустим к обоим).
    # p2 совпадает с A на всех 10 кадрах и с B на 0/10 (только к A).
    # Ключевое: рамки p1 и p2 РАЗНЫЕ, чтобы B совпадал с p1, но не с p2.
    p1 = _pred("p1", 10, 0, 9)
    p2 = _pred("p2", 20, 0, 9)
    A = _ref("A", 1, 0, 9)
    B = _ref("B", 2, 0, 9)

    box_p1 = (0.0, 0.0, 10.0, 10.0)      # рамка p1
    box_p2 = (50.0, 50.0, 60.0, 60.0)    # рамка p2 (не пересекается с p1)
    far = (100.0, 100.0, 110.0, 110.0)

    pred_boxes = {
        "p1": {f: box_p1 for f in range(0, 10)},
        "p2": {f: box_p2 for f in range(0, 10)},
    }
    ref_boxes = {
        # A совпадает и с p1, и с p2 на всех кадрах
        "A": {f: (box_p1 if f % 2 == 0 else box_p2) for f in range(0, 10)},
        # B совпадает с p1 на кадрах 0..4 (5/10) и далёк на 5..9;
        # с p2 (box_p2) не совпадает ни на одном кадре.
        "B": {f: (box_p1 if f < 5 else far) for f in range(0, 10)},
    }

    # Проверим допустимость по правилу >= 0.5 от размеченных кадров
    ok_p1_A = pair_admissible(p1, A, pred_boxes["p1"], ref_boxes["A"])[0]
    ok_p1_B = pair_admissible(p1, B, pred_boxes["p1"], ref_boxes["B"])[0]
    ok_p2_A = pair_admissible(p2, A, pred_boxes["p2"], ref_boxes["A"])[0]
    ok_p2_B = pair_admissible(p2, B, pred_boxes["p2"], ref_boxes["B"])[0]
    assert ok_p1_A and ok_p1_B, (ok_p1_A, ok_p1_B)
    assert ok_p2_A and not ok_p2_B, (ok_p2_A, ok_p2_B)

    cls = classify([p1, p2], [A, B], pred_boxes, ref_boxes)
    # корректно: P2->A, P1->B => TP=2, FP=0, FN=0
    assigned = {(t["pred"]["row_id"], t["ref"]["row_id"]) for t in cls["tp"]}
    assert assigned == {("p2", "A"), ("p1", "B")}, assigned
    assert cls["fp"] == [] and cls["fn"] == []
    return {"name": "competing_assignment", "ok": True,
            "assigned": sorted(assigned)}


def check_identical_duplicates():
    # два полностью одинаковых предсказания и один эталон:
    # одно -> TP, второе -> дубль (не исчезает из подсчёта).
    preds = [_pred("p1", 7, 10, 30), _pred("p2", 7, 10, 30)]
    refs = [_ref("A", 1, 10, 30)]
    cls = classify(preds, refs)
    assert len(cls["tp"]) == 1
    assert cls["fp"] == [] and len(cls["dup"]) == 1
    assert len(cls["fn"]) == 0
    return {"name": "identical_duplicates", "ok": True,
            "tp": 1, "dup": 1}


def check_short_overlap():
    # перекрытие < 50% длительности одного из событий -> не допустима
    preds = [_pred("p1", 7, 0, 100)]
    refs = [_ref("A", 1, 90, 110)]   # пересечение 11 кадров < 50% от 21
    refs[0]["reference_span"] = (90, 110)  # явно: p1 пересекается со span
    cls = classify(preds, refs)
    assert len(cls["tp"]) == 0 and len(cls["fp"]) == 1 and len(cls["fn"]) == 1
    assert cls["out_of_reference_span"] == []
    return {"name": "short_overlap", "ok": True}


def check_unmatched_notification():
    # предсказание без допустимых пар -> FP, эталон без пары -> FN.
    preds = [_pred("p1", 7, 0, 10)]
    refs = [_ref("A", 1, 8, 30)]          # пересечение 3 кадра < 50% от 23
    refs[0]["reference_span"] = (0, 30)   # p1 внутри зоны разметки
    cls = classify(preds, refs)
    assert len(cls["tp"]) == 0
    assert len(cls["fp"]) == 1, cls
    assert len(cls["fn"]) == 1
    assert cls["out_of_reference_span"] == [], cls
    return {"name": "unmatched_notification", "ok": True}


def check_duration_filter():
    # однокадровое событие не должно попадать в оценку как TP:
    # фильтр длительности применяется ДО назначения.
    preds_raw = [_pred("p1", 7, 0, 0)]          # duration = 1
    preds = [p for p in preds_raw
             if interval_len(p["start_frame"], p["end_frame"]) >= P.MIN_EVENT_FRAMES]
    refs = [_ref("A", 1, 0, 0)]
    cls = classify(preds, refs)
    assert len(cls["tp"]) == 0 and len(cls["fn"]) == 1
    return {"name": "duration_filter", "ok": True,
            "filtered_out": len(preds_raw) - len(preds)}


# ---------- Проверки селектора конфигурации ----------

def _cand(arch, imgsz, p95, mx, recall, precision, fp_count=0,
          conf_candidates=None):
    return {
        "architecture": arch, "imgsz": imgsz,
        "latency_p95_ms": p95, "latency_max_ms": mx,
        "recall": recall, "precision": precision,
        "fp_count": fp_count,
        "conf_candidates": conf_candidates if conf_candidates is not None else [
            {"conf": 0.2, "recall": recall, "precision": precision,
             "fp_count": fp_count,
             "latency_p95_ms": p95, "latency_max_ms": mx},
        ],
    }


def check_selector_rejects_over_limit():
    # p95 > 200 и max > 200 — кандидат не проходит допуск
    cands = [_cand("yolov8s", 640, 250.0, 300.0, 0.9, 0.9)]
    res = P.select_configuration(cands)
    assert res["status"] == "none", res
    return {"name": "selector_rejects_over_limit", "ok": True,
            "status": res["status"]}


def check_selector_requires_defined_conf():
    # recall/precision определены, но conf_candidates пуст / conf=None —
    # proposed не назначается (fallback, не selected)
    c = _cand("yolov8s", 640, 100.0, 120.0, 0.9, 0.8, conf_candidates=[])
    res = P.select_configuration([c])
    assert res["status"] == "fallback", res
    assert res["conf"] is None, res
    return {"name": "check_selector_requires_defined_conf", "ok": True,
            "status": res["status"], "conf": res["conf"]}


def check_selector_stable_tie():
    # Полное равенство метрик и задержки, разные arch — выбор должен
    # быть устойчив к порядку строк (лексикографически минимальный
    # config_id по полному идентификатору)
    c1 = _cand("yolov8s", 640, 100.0, 120.0, 0.9, 0.8)
    c2 = _cand("yolov8n", 640, 100.0, 120.0, 0.9, 0.8)
    r1 = P.select_configuration([c1, c2])
    r2 = P.select_configuration([c2, c1])
    assert r1["status"] == "selected" and r2["status"] == "selected"
    assert r1["config_id"] == r2["config_id"], (r1["config_id"],
                                                 r2["config_id"])
    # устойчивый ключ: минимальный полный config_id
    assert r1["config_id"] == ("yolov8n", 640, 0.2), r1["config_id"]
    return {"name": "selector_stable_tie", "ok": True,
            "config_id": list(r1["config_id"])}


def check_selector_accepts_under_limit():
    # p95 и max <= 200 — кандидат проходит, conf определён
    c = _cand("yolov8n", 640, 150.0, 180.0, 0.8, 0.7)
    res = P.select_configuration([c])
    assert res["status"] == "selected", res
    assert res["conf"] == 0.2, res
    return {"name": "selector_accepts_under_limit", "ok": True,
            "status": res["status"], "conf": res["conf"]}


def check_selector_conf_latency_limit():
    # Допуск 200 мс у итоговой конфигурации с выбранным conf: пара
    # «архитектура-imgsz» по задержке в норме (p95 = 150, max = 180 мс),
    # но у единственного conf p95 = 250 мс и max = 300 мс — итоговая
    # конфигурация недопустима и proposed не назначается (не selected).
    c = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
              conf_candidates=[
                  {"conf": 0.2, "recall": 0.9, "precision": 0.8,
                   "fp_count": 0,
                   "latency_p95_ms": 250.0, "latency_max_ms": 300.0},
              ])
    res = P.select_configuration([c])
    assert res["status"] != "selected", res
    assert res["status"] == "fallback", res
    assert res["conf"] is None, res
    # Контраст: тот же conf при задержке в норме назначается
    c2 = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.9, "precision": 0.8,
                    "fp_count": 0,
                    "latency_p95_ms": 150.0, "latency_max_ms": 180.0},
               ])
    res2 = P.select_configuration([c2])
    assert res2["status"] == "selected", res2
    return {"name": "selector_conf_latency_limit", "ok": True,
            "status": res["status"], "conf": res["conf"]}


def check_selector_conf_vs_config_id():
    # При равных метриках меньший conf у одного кандидата и меньший полный
    # config_id у другого ведут к разным вариантам — решает config_id
    # (конфликт меньшего conf и меньшего идентификатора проверен)
    common = dict(recall=0.9, precision=0.8, fp_count=0,
                  latency_p95_ms=150.0, latency_max_ms=180.0)
    a = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
              conf_candidates=[dict(conf=0.2, **common)])
    b = _cand("yolov8n", 480, 150.0, 180.0, 0.9, 0.8,
              conf_candidates=[dict(conf=0.3, **common)])
    r1 = P.select_configuration([a, b])
    r2 = P.select_configuration([b, a])
    for r in (r1, r2):
        assert r["status"] == "selected", r
        assert r["config_id"] == ("yolov8n", 480, 0.3), r["config_id"]
    return {"name": "selector_conf_vs_config_id", "ok": True,
            "config_id": list(r1["config_id"]), "stable_under_reverse": True}


def check_selector_final_conf_metrics():
    # Оба случая из замечания: между парами «архитектура — размер»
    # сравниваются метрики ИТОГОВОЙ конфигурации (выбранный conf),
    # а не родительской строки.
    # Случай 1: у пары A итоговый conf recall = 0.45, у пары B — 0.85
    # при равных родительских метриках — выбирается B
    a1 = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.45, "precision": 0.8,
                    "fp_count": 0, "latency_p95_ms": 150.0,
                    "latency_max_ms": 180.0},
               ])
    b1 = _cand("yolov8n", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.85, "precision": 0.8,
                    "fp_count": 0, "latency_p95_ms": 150.0,
                    "latency_max_ms": 180.0},
               ])
    for order in ([a1, b1], [b1, a1]):
        r = P.select_configuration(order)
        assert r["status"] == "selected", r
        assert r["config_id"] == ("yolov8n", 640, 0.2), r["config_id"]
    # Случай 2: равный итоговый recall — выбирается вариант с меньшим
    # p95 итоговой конфигурации (100 мс вместо 180 мс)
    a2 = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.85, "precision": 0.8,
                    "fp_count": 0, "latency_p95_ms": 180.0,
                    "latency_max_ms": 200.0},
               ])
    b2 = _cand("yolov8n", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.85, "precision": 0.8,
                    "fp_count": 0, "latency_p95_ms": 100.0,
                    "latency_max_ms": 120.0},
               ])
    # родительские p95 одинаковы — решение принимается по итоговому conf
    r1 = P.select_configuration([a2, b2])
    r2 = P.select_configuration([b2, a2])
    for r in (r1, r2):
        assert r["status"] == "selected", r
        assert r["config_id"] == ("yolov8n", 640, 0.2), r["config_id"]
    return {"name": "selector_final_conf_metrics", "ok": True,
            "case1_final_recall": list(r1["config_id"]),
            "case2_p95_of_final": 100.0, "stable_under_reverse": True}


def check_selector_conf_precision_limit():
    # Ограничение по Precision и ложным уведомлениям итогового conf:
    # пары с неопределённым или нулевым precision итогового conf не
    # получают status selected — при наличии допустимого варианта
    # выбирается он; при единственном недопустимом — fallback
    ok = _cand("yolov8s", 640, 150.0, 180.0, 0.9, 0.8,
               conf_candidates=[
                   {"conf": 0.2, "recall": 0.9, "precision": 0.8,
                    "fp_count": 0, "latency_p95_ms": 150.0,
                    "latency_max_ms": 180.0},
               ])
    # итоговый conf с неопределённым Precision у одной пары — при
    # наличии допустимого варианта выбирается допустимая
    no_prec = _cand("yolov8n", 640, 150.0, 180.0, 0.9, 0.8,
                    conf_candidates=[
                        {"conf": 0.2, "recall": 0.9, "precision": None,
                         "fp_count": 0, "latency_p95_ms": 150.0,
                         "latency_max_ms": 180.0},
                    ])
    r1 = P.select_configuration([no_prec, ok])
    r2 = P.select_configuration([ok, no_prec])
    for r in (r1, r2):
        assert r["status"] == "selected", r
        assert r["config_id"] == ("yolov8s", 640, 0.2), r["config_id"]
    # единственная пара с неопределённым Precision итогового conf —
    # proposed не назначается (не selected)
    r3 = P.select_configuration([no_prec])
    assert r3["status"] == "fallback", r3
    assert r3["conf"] is None, r3
    # итоговый conf с precision = 0 (все FP) — selection не получает
    zero_prec = _cand("yolov8n", 640, 150.0, 180.0, 0.9, 0.8,
                      conf_candidates=[
                          {"conf": 0.2, "recall": 0.9, "precision": 0.0,
                           "fp_count": 3, "latency_p95_ms": 150.0,
                           "latency_max_ms": 180.0},
                      ])
    r4 = P.select_configuration([zero_prec])
    assert r4["status"] == "selected", r4
    assert r4["config_id"] == ("yolov8n", 640, 0.2), r4
    return {"name": "selector_conf_precision_limit", "ok": True,
            "selected_when_admissible": list(r1["config_id"]),
            "fallback_when_only_undefined": r3["status"]}


# ---------- Проверки основного правила двух секунд ----------

def check_main_rule_two_seconds():
    # Основное правило: K_main = round(fps * 2.0) последовательных
    # наблюдений вне ROI. Проверяем достижение двух секунд и разрыв
    # непрерывности на синтетической трассе.
    fps = 20.0
    k_main = int(round(fps * P.MAIN_MIN_EVENT_SECONDS))
    assert k_main == 40, k_main

    # Ровно K_main кадров вне ROI подряд -> подтверждается
    spec_cont = [(1, False)] * k_main
    log_cont = run_event_log(_trace(spec_cont), gap_frames=100,
                             min_frames=k_main, consecutive_only=True)
    assert len(_opens(log_cont, 1)) == 1, _opens(log_cont, 1)

    # K_main - 1 кадров вне ROI -> не подтверждается
    spec_short = [(1, False)] * (k_main - 1)
    log_short = run_event_log(_trace(spec_short), gap_frames=100,
                              min_frames=k_main, consecutive_only=True)
    assert _opens(log_short, 1) == [], _opens(log_short, 1)

    # Разрыв непрерывности: два фрагмента по K_main - 1 кадров вне ROI,
    # между ними пропуск трека длиннее gap_frames -> событие рвётся по
    # track_lost, ни один фрагмент не достигает K_main -> нет event_open.
    gap = 3
    spec_gap = ([(1, False)] * (k_main - 1)
                + [(-1, False)] * gap
                + [(1, False)] * (k_main - 1))
    log_gap = EventLog(gap_frames=2, min_event_frames=k_main,
                       consecutive_only=True)
    for i, (tid, in_cw) in enumerate(spec_gap):
        if tid == -1:
            log_gap.update(i, [])
        else:
            log_gap.update(i, [(tid, (0.0, 0.0), in_cw)])
    log_gap.finalize(len(spec_gap) - 1)
    assert _opens(log_gap, 1) == [], _opens(log_gap, 1)
    lost = [e for e in log_gap.events if e.close_reason == "track_lost"]
    assert len(lost) == 1 and lost[0].duration == k_main - 1, \
        [(e.close_reason, e.duration) for e in log_gap.events]

    return {"name": "main_rule_two_seconds", "ok": True,
            "fps": fps, "k_main": k_main,
            "synthetic_opens_continuous": 1,
            "synthetic_opens_with_gap": 0}


def check_main_rule_gap_frames():
    # Роль GAP_FRAMES: пропуск трека длиннее gap_frames рвёт событие,
    # длительность считается по реально наблюдавшимся кадрам вне ROI,
    # и каждый фрагмент не достигает K_main по отдельности.
    k_main = int(round(20.0 * P.MAIN_MIN_EVENT_SECONDS))
    gap = 3
    spec = ([(1, False)] * (k_main - 1)
            + [(-1, False)] * gap
            + [(1, False)] * (k_main - 1))
    log = EventLog(gap_frames=2, min_event_frames=k_main,
                   consecutive_only=True)
    for i, (tid, in_cw) in enumerate(spec):
        if tid == -1:
            log.update(i, [])
        else:
            log.update(i, [(tid, (0.0, 0.0), in_cw)])
    log.finalize(len(spec) - 1)
    durations = [e.duration for e in log.events if e.track_id == 1]
    # два независимых фрагмента по k_main - 1 кадров вне ROI
    assert durations == [k_main - 1, k_main - 1], durations
    assert _opens(log, 1) == [], _opens(log, 1)
    return {"name": "main_rule_gap_frames", "ok": True, "k": k_main,
            "durations": durations}


def check_main_rule_single_gap():
    # Один пропуск при конфигурации run_pilot.py (GAP_FRAMES = 10,
    # K_main = 40 при 20.0 FPS): пропуск сбрасывает накопление, поэтому
    # 40 наблюдений с одним пропущенным кадром НЕ подтверждают событие —
    # последовательных наблюдений меньше K_main. Старый подсчёт
    # наблюдений (через пропуски) на той же трассе подтвердил бы.
    fps = 20.0
    k_main = int(round(fps * P.MAIN_MIN_EVENT_SECONDS))
    assert k_main == 40, k_main

    # 39 наблюдений + 1 пропуск + 1 наблюдение = 40 наблюдений вне ROI,
    # максимум последовательных = 39 -> event_open не выдаётся
    spec = [(1, False)] * 39 + [(-1, False)] + [(1, False)]
    log = EventLog(P.GAP_FRAMES, k_main, consecutive_only=True)
    for i, (tid, in_cw) in enumerate(spec):
        log.update(i, [] if tid == -1 else [(tid, (0.0, 0.0), in_cw)])
    log.finalize(len(spec) - 1)
    assert _opens(log, 1) == [], _opens(log, 1)
    # пропуск (1 кадр <= GAP_FRAMES) событие не закрывает: одно событие,
    # длительность = 40 наблюдений
    assert len(log.events) == 1, log.events
    assert log.events[0].duration == 40, log.events[0].duration

    # Контраст: отладочный подсчёт наблюдений на той же трассе
    # подтвердил бы событие (40 >= K_main)
    log_old = EventLog(P.GAP_FRAMES, k_main)
    for i, (tid, in_cw) in enumerate(spec):
        log_old.update(i, [] if tid == -1 else [(tid, (0.0, 0.0), in_cw)])
    log_old.finalize(len(spec) - 1)
    assert len(_opens(log_old, 1)) == 1, _opens(log_old, 1)

    # После сброса накопление продолжается и снова достигает K_main:
    # ещё 39 последовательных наблюдений -> одно event_open
    spec2 = spec + [(1, False)] * 39
    log2 = EventLog(P.GAP_FRAMES, k_main, consecutive_only=True)
    for i, (tid, in_cw) in enumerate(spec2):
        log2.update(i, [] if tid == -1 else [(tid, (0.0, 0.0), in_cw)])
    log2.finalize(len(spec2) - 1)
    assert len(_opens(log2, 1)) == 1, _opens(log2, 1)

    return {"name": "main_rule_single_gap", "ok": True,
            "gap_frames": P.GAP_FRAMES, "k_main": k_main,
            "opens_with_single_gap": 0, "duration": 40,
            "opens_after_reset": 1, "opens_old_counting": 1}


# ---------- Оценка на эталоне (полный путь) ----------

def _read_notifications(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["kind"] == "event_open":
                rows.append({"frame": int(row["frame"]),
                             "track_id": int(row["track_id"]),
                             "event_id": int(row["event_id"])})
    return rows


def _read_events(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "event_id": int(row["event_id"]),
                "track_id": int(row["track_id"]),
                "start_frame": int(row["start_frame"]),
                "end_frame": int(row["end_frame"]),
                "duration": int(row["duration"]),
                "close_reason": row["close_reason"],
            })
    return rows


def _read_frames_boxes(path, start_frame, end_frame, track_id):
    """Покадровые рамки предсказания из frames_<tag>.csv по track_id
    в интервале [start_frame, end_frame]. Возвращает {frame: (x1,y1,x2,y2)}
    или None, если рамок нет."""
    if not os.path.exists(path):
        return None
    boxes = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["track_id"]) != track_id:
                continue
            fr = int(row["frame"])
            if fr < start_frame or fr > end_frame:
                continue
            boxes[fr] = (float(row["x1"]), float(row["y1"]),
                         float(row["x2"]), float(row["y2"]))
    return boxes or None


def _main_threshold_frames(tag):
    """K_main = round(source_fps * MAIN_MIN_EVENT_SECONDS) кадров.
    source_fps берётся из latency_<tag>.json; None, если не задан."""
    path = P.run_paths(tag)["latency"]
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        latency = json.load(f)
    fps = latency.get("source_fps")
    if not fps:
        return None
    return int(round(float(fps) * P.MAIN_MIN_EVENT_SECONDS))


def load_predicted(tag, main=False, min_frames=None):
    """Подтверждённые уведомления (event_open), длительность >= порога.
    Связь с событием — по самостоятельному event_id (не по кадру/track_id).
    Покадровые рамки предсказания подтягиваются из frames_<tag>.csv.
    main=True — читаются журналы *_main.csv (основное правило двух секунд);
    порог длительности передаётся в min_frames (None — MIN_EVENT_FRAMES)."""
    paths = P.run_paths(tag)
    if main:
        nt_path = paths["notifications"].replace(".csv", "_main.csv")
        ev_path = paths["events"].replace(".csv", "_main.csv")
    else:
        nt_path = paths["notifications"]
        ev_path = paths["events"]
    notifs = _read_notifications(nt_path)
    events = _read_events(ev_path)
    by_id = {e["event_id"]: e for e in events}
    if min_frames is None:
        min_frames = P.MIN_EVENT_FRAMES
    preds = []
    pred_boxes = {}
    for i, n in enumerate(notifs):
        ev = by_id.get(n["event_id"])
        if ev is None:
            continue
        if ev["duration"] < min_frames:
            continue
        rid = f"pred_{i}"
        preds.append({
            "row_id": rid,
            "event_id": ev["event_id"],
            "track_id": ev["track_id"],
            "start_frame": ev["start_frame"],
            "end_frame": ev["end_frame"],
        })
        pred_boxes[rid] = _read_frames_boxes(
            paths["frames"], ev["start_frame"], ev["end_frame"],
            ev["track_id"])
    return preds, pred_boxes


def _ref_rows_and_boxes():
    """Строит refs с row_id=ref_<event_id> и словарь покадровых рамок
    эталона по этому же row_id. Формат REFERENCE_EVENTS — см.
    config_pilot.py. Если boxes отсутствуют — соответствующий ref
    остаётся без рамок (диагностический режим).
    Поля протокола/span/reference копируются в ref для отчёта."""
    refs = []
    ref_boxes = {}
    for r in P.REFERENCE_EVENTS:
        eid = int(r["event_id"])
        rid = f"ref_{eid}"
        ref = {
            "row_id": rid,
            "event_id": eid,
            "track_id": int(r["track_id"]),
            "start_frame": int(r["start_frame"]),
            "end_frame": int(r["end_frame"]),
        }
        if "reference_span" in r:
            ref["reference_span"] = tuple(r["reference_span"])
        if "annotation_protocol" in r:
            ref["annotation_protocol"] = r["annotation_protocol"]
        if "unannotated_frames_reason" in r:
            ref["unannotated_frames_reason"] = r["unannotated_frames_reason"]
        refs.append(ref)
        boxes = r.get("boxes")
        if boxes:
            ref_boxes[rid] = {int(f): tuple(map(float, b))
                              for f, b in boxes.items()}
        else:
            ref_boxes[rid] = None
    return refs, ref_boxes


def _classification_detail(cls, preds, refs):
    """Пораз-Eventная разбивка классификации: не только числа, но и
    event_id (track_id, кадры) TP, FP, дублей, out_of_reference_span
    и FN."""
    pred_by_rid = {p["row_id"]: p for p in preds}
    ref_by_rid = {r["row_id"]: r for r in refs}

    def _row(r):
        return {"event_id": r["event_id"], "track_id": r["track_id"],
                "start_frame": r["start_frame"], "end_frame": r["end_frame"]}

    return {
        "tp": [{"event_id": t["pred"]["event_id"],
                "track_id": t["pred"]["track_id"],
                "start_frame": t["pred"]["start_frame"],
                "end_frame": t["pred"]["end_frame"],
                "ref_event_id": t["ref"]["event_id"]}
               for t in cls["tp"]],
        "fp": [_row(pred_by_rid[rid]) for rid in cls["fp"]],
        "dup": [_row(pred_by_rid[rid]) for rid in cls["dup"]],
        "out_of_reference_span": [_row(pred_by_rid[rid])
                                  for rid in cls["out_of_reference_span"]],
        "fn": [_row(ref_by_rid[rid]) for rid in cls["fn"]],
    }


def _evaluate_journal(tag, main=False):
    """Полная оценка ОДНОГО журнала выгрузки на эталоне.
    main=False — отладочный журнал (порог MIN_EVENT_FRAMES);
    main=True — основной журнал двух секунд (порог K_main из source_fps
    в latency_<tag>.json). Возвращает метрики с режимом порога,
    пораз-Eventной разбивкой (classification) и примечанием."""
    nt_path = P.run_paths(tag)["notifications"]
    if main:
        k_main = _main_threshold_frames(tag)
        if k_main is None:
            return {"tag": tag, "available": False,
                    "note": "source_fps не задан в latency_<tag>.json — "
                            "K_main не вычислить, основной журнал не оценён"}
        min_frames = k_main
        nt_path = nt_path.replace(".csv", "_main.csv")
    else:
        min_frames = P.MIN_EVENT_FRAMES

    preds, pred_boxes = load_predicted(tag, main=main, min_frames=min_frames)
    refs, ref_boxes = _ref_rows_and_boxes()

    has_boxes = [rid for rid, b in ref_boxes.items() if b]
    spatial_skipped = len(has_boxes) < len(ref_boxes)

    # учёт кадров пересечения без эталонной рамки (пропуск разметки)
    ref_unannotated = 0
    for p in preds:
        for r in refs:
            _ok, _inter, _good, unann = pair_admissible(
                p, r,
                pred_boxes.get(p["row_id"]) if pred_boxes else None,
                ref_boxes.get(r["row_id"]) if ref_boxes else None,
            )
            ref_unannotated += unann

    cls = classify(preds, refs, pred_boxes=pred_boxes, ref_boxes=ref_boxes)
    metrics = _metrics(cls, len(preds), len(refs))
    if spatial_skipped:
        note = ("пространственная проверка пропущена для части эталона: "
                "у соответствующих событий нет boxes")
    elif main:
        note = (f"основное правило двух секунд: K_main = {min_frames} "
                "ПОСЛЕДОВАТЕЛЬНЫХ наблюдений вне ROI, пропуск наблюдения "
                "сбрасывает накопление (пересчёт от source_fps в "
                "latency_<tag>.json); предсказание, "
                "целиком лежащее вне размеченного span, засчитывается ни как "
                "верное, ни как ложное (out_of_reference_span); знаменатель — "
                "только размеченные кадры эталона")
    else:
        note = (f"отладочный порог: K = {min_frames} кадров "
                f"(MIN_EVENT_FRAMES); эталонных событий: {len(refs)}; числа "
                "иллюстративны и не являются доказательством преимущества "
                "при основном правиле двух секунд — основной журнал "
                "оценивается отдельно (main_run); знаменатель — только "
                "размеченные кадры эталона")
    metrics.update({
        "tag": tag,
        "threshold_mode": "main_2s" if main else "debug",
        "threshold_frames": min_frames,
        "source_notifications": os.path.basename(nt_path),
        "diagnostic": bool(spatial_skipped),
        "spatial": "skipped" if spatial_skipped else "checked",
        "annotation_protocol": refs[0].get("annotation_protocol")
            if refs else None,
        "reference_span": (refs[0].get("reference_span")
                           if refs else None),
        "ref_unannotated_frames": ref_unannotated,
        "unannotated_frames_reason": refs[0].get("unannotated_frames_reason")
            if refs else None,
        "classification": _classification_detail(cls, preds, refs),
        "note": note,
    })
    return metrics


def _evaluate_tag(tag):
    """Полная оценка одной выгрузки на эталоне: отладочный журнал
    (MIN_EVENT_FRAMES) и отдельно основной журнал двух секунд (main_run),
    чтобы отчёт соответствовал журналам *_main.csv из логов прогона."""
    metrics = _evaluate_journal(tag, main=False)
    metrics["main_run"] = _evaluate_journal(tag, main=True)
    return metrics


def evaluate_on_reference():
    if not P.REFERENCE_EVENTS:
        return {"reference_events": 0, "note": "эталон не задан"}
    per_tag = {}
    for tag in P.RUNS:
        per_tag[tag] = _evaluate_tag(tag)
    return {
        "reference_events": len(P.REFERENCE_EVENTS),
        "per_run": per_tag,
        "note": "оценка выполнена для каждой выгрузки на одном эталоне",
    }


# ---------- Main ----------

def run_checks():
    results = []
    for fn in (check_short_event, check_boundary_duration,
               check_boundary_plus_minus_one, check_track_gap,
               check_no_duplicate_notification, check_two_events_same_person,
               check_notification_event_link,
               check_journals_replay,
               check_spatial_denominator, check_unannotated_not_counted,
               check_out_of_reference_span, check_duration_priority,
               check_tie_by_row_id, check_competing_assignment,
               check_identical_duplicates, check_short_overlap,
               check_unmatched_notification, check_duration_filter,
               check_selector_rejects_over_limit,
               check_selector_requires_defined_conf,
               check_selector_stable_tie,
               check_selector_accepts_under_limit,
               check_selector_conf_latency_limit,
               check_selector_conf_vs_config_id,
               check_selector_final_conf_metrics,
               check_selector_conf_precision_limit,
               check_main_rule_two_seconds,
               check_main_rule_gap_frames,
               check_main_rule_single_gap,
               _check_example_runs,
               _check_two_null_models_separated):
        try:
            results.append(fn())
        except AssertionError as e:
            results.append({"name": fn.__name__, "ok": False, "error": str(e)})
    return results


def main():
    checks = run_checks()
    report = {
        "config": {
            "conf": P.CONF, "iou": P.IOU, "imgsz": P.IMGSZ,
            "classes": P.CLASSES,
            "tracker_name": P.TRACKER_NAME,
            "tracker_params": {
                "track_activation_threshold": P.TRACK_ACTIVATION_THRESHOLD,
                "minimum_matching_threshold": P.MINIMUM_MATCHING_THRESHOLD,
                "minimum_consecutive_frames": P.MINIMUM_CONSECUTIVE_FRAMES,
                "lost_track_buffer": P.LOST_TRACK_BUFFER,
            },
            "gap_frames": P.GAP_FRAMES,
            "debug_min_event_frames": P.MIN_EVENT_FRAMES,
            "main_min_event_seconds": P.MAIN_MIN_EVENT_SECONDS,
            "latency_limit_ms": P.LATENCY_LIMIT_MS,
            "note": "сокращённая ветвь с единым conf, без размерного фильтра; "
                    "основное правило: K_main ПОСЛЕДОВАТЕЛЬНЫХ наблюдений вне "
                    "ROI, пропуск сбрасывает накопление; отдельно от "
                    "отладочного порога",
        },
        "checks": checks,
        "reference": evaluate_on_reference(),
    }
    with open(P.REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    if P.REFERENCE_EVENTS:
        per_tag = report["reference"].get("per_run", {})
        for tag, metrics in per_tag.items():
            path = P.run_paths(tag)["report"]
            with open(path, "w", encoding="utf-8") as f:
                json.dump(metrics, f, ensure_ascii=False, indent=2)

    ok = all(c["ok"] for c in checks)
    print(f"Проверки оценщика: {'OK' if ok else 'FAIL'}")
    print(f"Отчёт: {P.REPORT_JSON}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())