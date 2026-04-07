# Инструкция по запуску

Этот пакет соответствует логике задания 4:
- базовая модель: compact decoder-only transformer;
- 1 слой, 4 головы, embedding 32;
- контекст 125;
- словарь 115;
- LoRA подключается только к `q_proj` и `v_proj`;
- LoRA rank = 4, alpha = 8;
- distortions-поднабор: `typo_noise`, `asr_noise`, `mixed_language`, `punctuation_noise`, `short_child`.

## Что должно быть рядом
Нужен файл из задания 3:

`zadanie3_oceanarium_lora_dataset.csv`

По умолчанию путь уже прописан в `konfig.json`:
`/mnt/data/zadanie3_oceanarium_lora_dataset.csv`

Если путь другой — просто поправь `put_k_ishodniku` в `konfig.json`.

## Порядок запуска

### 1. Подготовка поднаборов и токенизатора
```bash
python 01_podgotovit_dannye.py --konfig konfig.json
```

### 2. Обучение базовой модели и LoRA-адаптера
```bash
python 02_obuchit_model.py --konfig konfig.json
```

### 3. Генерация adversarial-датасета
```bash
python 03_sgenerirovat_adversarial.py --konfig konfig.json
```

### 4. Подсчёт метрик и примеров до/после LoRA
```bash
python 04_poschitat_metriki.py --konfig konfig.json
```

## Что появится в папке `vyhody`
- `baza_obuch.csv`
- `baza_valid.csv`
- `lora_obuch.csv`
- `lora_valid.csv`
- `tokenizator.json`
- `baza_model.pt`
- `lora_model.pt`
- `training_log.csv`
- `parametry_modeli.json`
- `adversarial_generated.csv`
- `adversarial_generated.xlsx`
- `metriki.json`
- `primery_do_i_posle.csv`

## Что именно делает код

### `01_podgotovit_dannye.py`
Берёт датасет из задания 3 и:
- заново делит общий корпус на `baza_obuch` и `baza_valid` в пропорции 85/15;
- отдельно собирает LoRA-поднабор только по семействам искажений;
- для LoRA тоже делает 85/15 split;
- сохраняет токенизатор на 115 символов.

### `02_obuchit_model.py`
Делает два этапа:
1. короткое base training на более широком корпусе;
2. LoRA-дотюнинг на distortions-поднаборе.

### `03_sgenerirovat_adversarial.py`
Генерирует 1000 строк через adapter-assisted pipeline:
- строит управляющий префикс;
- получает сырое продолжение от модели;
- проводит controlled mutation;
- отбрасывает слабые строки;
- убирает дубли.

### `04_poschitat_metriki.py`
Считает:
- val loss базовой модели;
- val loss модели с LoRA;
- средний domain score итогового датасета;
- число точных дублей после фильтрации;
- делает CSV с примерами поведения модели до и после LoRA.

## Ограничения
Это компактный CPU-friendly прототип. Он нужен для воспроизводимого proof-of-concept, а не для production-grade генерации. Поэтому итоговый датасет получается не только за счёт direct generation, но и за счёт controlled mutation + quality gate.
