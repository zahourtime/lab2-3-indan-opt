# Lab 2–3: Калибровка скоринговой модели InDan методами оптимизации

Групповой проект по курсу **«Методы оптимизации / Оптимизация для ML и инженерных задач»** (лабораторные № 2–3), выполненный как продолжение аналитического портала **InDan** (`Industrial Data and AI Task Setting`).

## Структура проекта

```text
lab2-3-indan-opt/
├── data/
│   ├── indan_vendors_dataset.csv      # 120 профилей (8 real + 112 scenario)
│   ├── train.csv / test.csv           # стратифицированный split 80/20 (96 / 24)
│   ├── real_vendors.json              # точная выгрузка 8 вендоров из portal-data.json
│   ├── dataset_summary.json           # метаданные и проверки качества
│   └── README_DATA.md                 # описание схемы, источников и ограничений
├── src/
│   ├── problem.py                     # ОБЩИЙ контракт задачи: f, grad, hess, g_eq, g_ineq
│   ├── unconstrained.py               # Участник 1: MO_5, MO_7, MO_8, MO_9
│   ├── metrics.py                     # Участник 1: метрики, калибровка, bootstrap 95% CI
│   └── constrained_template.py        # Шаблон для Участника 2 -> src/constrained.py
├── scripts/
│   ├── build_dataset.py               # генерация data/ (seed=42)
│   └── run_participant1.py            # полный прогон части Участника 1
├── results/                           # CSV/JSON таблицы с результатами
├── plots/                             # графики PNG (EDA, CV, сходимость, калибровка, InDan)
├── HANDOFF_PARTICIPANT_2.md           # подробное ТЗ и промпт для нейронки Участника 2
└── requirements.txt
```

## Быстрый запуск (часть Участника 1)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python scripts/build_dataset.py
python scripts/run_participant1.py
```

*(На текущем Mac все зависимости уже установлены в `/usr/local/bin/python3.12`.)*

## Что уже сделано (Участник 1)

- Выгружены 8 реальных вендоров InDan и построена расширенная выборка `N = 120` с явной пометкой `source_type` (`real` / `scenario`).
- Задана строго выпуклая функция потерь (L2-регуляризованный Log-Loss) в `src/problem.py` с аналитическими градиентом и гессианом (проверено конечными разностями: ошибка `~1e-10`).
- Подобран коэффициент регуляризации `λ = 0.3` по 5-fold стратифицированной кросс-валидации на `train`.
- Реализованы и сравнены с `SciPy L-BFGS-B` и `sklearn` методы:
  - Свенн + золотое сечение (`MO_5`),
  - градиентный спуск с постоянным шагом и наискорейший спуск (`MO_7`),
  - Флетчер — Ривс, Полак — Рибьер и DFP (`MO_8`),
  - Ньютон, Ньютон — Рафсон и Марквардт (`MO_9`).
- Посчитаны метрики качества, калибровка (`Brier`, `ECE`), 95% bootstrap ДИ и отдельный срез на 8 реальных вендорах InDan.
- Все результаты и графики сохранены в `results/` и `plots/`.

## Что осталось (Участник 2)

Подробная инструкция, формулы из конспектов и готовый промпт для нейросети находятся в [HANDOFF_PARTICIPANT_2.md](HANDOFF_PARTICIPANT_2.md).
