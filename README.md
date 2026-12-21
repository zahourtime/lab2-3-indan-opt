# Калибровка скоринговой модели InDan методами оптимизации

Групповой проект по курсу **«Методы оптимизации / Оптимизация для ML и инженерных задач»** (лабораторные № 2–3), выполненный как продолжение аналитического портала **InDan** (`Industrial Data and AI Task Setting`).

## Структура проекта

```text
lab2-3-indan-opt/
├── data/                # indan_vendors_dataset.csv, train/test.csv, real_vendors.json, README_DATA.md
├── src/
│   ├── problem.py       # общая постановка: L2-Log-Loss, grad, hess, ограничения, project_simplex
│   ├── unconstrained.py # MO_5, MO_7, MO_8 (FR/PR, DFP), MO_9 (Ньютон, Ньютон–Рафсон, Марквардт)
│   ├── metrics.py       # Log-Loss, Brier, ECE, ROC-AUC, F1, bootstrap 95% CI
│   └── constrained_template.py  # контракт для Этапа Б (реализация src/constrained.py — Участник 2)
├── scripts/
│   ├── build_dataset.py         # генерация датасета (seed=42)
│   └── run_participant1.py      # CV, проверка производных, Этап А, метрики и графики
├── results/             # CSV и JSON с таблицами результатов
├── plots/               # графики EDA, CV, сходимости, весов и калибровки
└── requirements.txt

```

