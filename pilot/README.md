# Технический пилот (калибровочная камера)

## Команда запуска
```
python pilot/run_pilot.py     # прогон видео, артефакты в data/detected/pilot/
python pilot/evaluator.py     # проверки оценщика, отчёт
```

## Конфигурация
- Две выгрузки: conf=0.5 (baseline) и conf=0.2 (proposed), остальное общее.
- Отладочный порог `MIN_EVENT_FRAMES = 5` (0.25 с при 20 FPS) — только отладка.
- Основное правило: `MAIN_MIN_EVENT_SECONDS = 2.0`, `K_main = round(fps*2.0)`
  ПОСЛЕДОВАТЕЛЬНЫХ наблюдений вне ROI; пропуск наблюдения сбрасывает
  накопление. Проверяется на синтетических трассах (`main_rule_two_seconds`,
  `main_rule_gap_frames`, `main_rule_single_gap` — один пропуск при
  конфигурации run_pilot); результаты отладочного режима на него не
  переносятся.
- Допуск задержки: `LATENCY_LIMIT_MS = 200` (p95 и max), проверяется и у
  итогового conf: недопустимый conf proposed не назначается.
- `after_conf_threshold` — боксы после порога уверенности; это не отдельный
  замер «до NMS» (Ultralytics не отдаёт промежуточный выход до NMS).

## Выгрузки (data/pilot/)
- `frames_<tag>.csv`, `events_<tag>.csv`, `notifications_<tag>.csv`,
  `latency_<tag>.json`, `pilot_annotated_<tag>.mp4`
- Основной журнал 2 с: `events_<tag>_main.csv`, `notifications_<tag>_main.csv`
- `evaluator_report.json`, `evaluator_report_<tag>.json`

## Независимый эталон
- Один непрерывный фрагмент: человек 3, кадры 131–195 (вне ROI).
- Ручная разметка, blind к выходам conf05/conf02.
- Вне span — `out_of_reference_span`, не FP; пропуск разметки не входит
  в знаменатель пространственной проверки.
- Оценка иллюстративная (1 событие), не статистически значимая.

## Отчёты оценщика
- `evaluator_report_<tag>.json`: режим порога (`threshold_mode` /
  `threshold_frames`), разбивка по событиям (`classification` — event_id
  TP, FP, дублей, out_of_reference_span, FN) и отдельная оценка основного
  журнала двух секунд (`main_run`, порог K_main из latency_<tag>.json).
- Оценка на отладочном пороге (K = 5) на одном эталонном событии — не
  доказательство преимущества при основном правиле двух секунд.

## Две нулевые гипотезы
- `H0_weak` (равенство отношений) — бутстрэп-интервал, `confirmatory_weak_h0`.
- `H0_strong` (обменяемость внутри блока) — нужна для p-value; из `H0_weak`
  не следует, поэтому `signflip_pvalue` помечен `exploratory` и не является
  подтверждающим тестом. Разделение проверяется кейсом
  `two_null_models_separated`.