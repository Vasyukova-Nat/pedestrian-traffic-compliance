# Технический пилот (калибровочная камера)

## Команда запуска
```
python pilot/run_pilot.py     # прогон видео, артефакты в data/detected/pilot/
python pilot/evaluator.py     # проверки оценщика, отчёт
```

## Конфигурация (config_pilot.py)
- модель: `yolov8s.pt`, conf = 0.2 (proposed) / 0.5 (baseline), iou = 0.7,
  imgsz = 640, classes = [0], трекер ByteTrack
- gap_frames = 10, min_event_frames = 5
- разметка перехода — `crosswalk_coordinates` из `config.py` (ручная)

## Исходное видео
- `data/captured/selenium_video_15.mp4`, ~23 с, калибровочная камера.

## Выгрузки (data/pilot/)
- `frames_<tag>.csv`, `events_<tag>.csv`, `notifications_<tag>.csv`,
  `latency_<tag>.json`, `pilot_annotated_<tag>.mp4`
- `evaluator_report.json`, `evaluator_report_<tag>.json`

## Независимый эталон
- Один непрерывный фрагмент: человек 3, кадры 131–195 (нарушитель вне ROI).
- Ручная разметка, blind к выходам conf05/conf02 (`derived_from:
  manual_reannotation`, `annotation_protocol` в `REFERENCE_EVENTS`).
- Вне непрерывного span разметки нет: предсказания вне него получают
  `out_of_reference_span` и не считаются FP.
- Кадры пересечения без эталонной рамки — пропуск разметки, в знаменатель
  пространственной проверки не входят (`ref_unannotated_frames`).
- Оценка иллюстративная (1 событие в эталоне), не статистически значимая.

## Проверки оценщика (синтетические трассы)
Короткое/граничное событие, разрыв трека, дубли уведомлений, два события
одного человека, связь уведомление→событие, пространственный знаменатель,
пропуск разметки, out_of_reference_span, приоритет длительности, tie по
row_id, конкурирующее назначение, дубли, краткое пересечение,
несопоставленное уведомление, фильтр длительности.
