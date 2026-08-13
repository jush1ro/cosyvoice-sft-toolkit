# Инструкция по запуску SFT обучения CosyVoice

Данные скрипты предназначены для развертывания, подготовки датасета с помощью **Whisper large-v3** и запуска fine-tuning (SFT) модели **CosyVoice** на Linux-сервере с NVIDIA GPU.

---

## 📁 Рекомендуемая структура папок проекта

Поместите ваш аудиофайл `example.wav` в корневую папку рядом с `sft_scripts`:

```text
my_cosyvoice_project/               <--- Ваша корневая папка проекта
│
├── example.wav                      <--- СЮДА ПОМЕЩАЕТСЯ ВАШ ЗВУКОВОЙ ФАЙЛ
│
├── sft_scripts/                     <--- Папка с нашими скриптами
│   ├── prepare_dataset.py
│   ├── train_custom.sh
│   ├── download_models.py
│   ├── test_generation.py
│   ├── requirements_sft.txt
│   └── instructions.md
│
├── CosyVoice/                       <--- Клонированный репозиторий CosyVoice (Шаг 2)
├── pretrained_models/               <--- Сюда скачиваются модели (Шаг 2.1)
├── data/                            <--- Сюда нарезается датасет (Шаг 4)
└── output/                          <--- Сюда сохраняются результаты тестов (Шаг 6)
```

---


## ⚙️ Оптимизированные параметры обучения (Tuned Hyperparameters)

В скрипты внедрены следующие настройки:

1. **Модель транскрибации**: `faster-whisper` (`large-v3`) с автоматической проверкой доступности CUDA и автопереключением float16 / float32.
2. **Скорость обучения (Learning Rate)**: `2e-5` (`0.00002`). В отличие от базового `0.001`, этот LR предотвращает разрушение претренированных весов.
3. **Количество эпох (`max_epoch`)**: `15` эпох по умолчанию. Защищает модель от переобучения и образования роботизированного шума при тонкой настройке на 1 диктора.
4. **Накопление градиентов (`accum_grad`)**: `4` (стабилизирует градиенты и имитирует большой batch size без вылетов по VRAM).
5. **Обучаемые модели**: `llm` и `flow`. (Вокодер `hifigan` берется базовый претренированный, что сохраняет высокое качество 24kHz звучания без шумов).

---

## 🖥️ Шаг 0: Подготовка сервера и установка драйверов NVIDIA (включая Nebius AI Cloud с H100 NVLink)

### ⚡ Важные особенности серверов Nebius с NVIDIA H100 NVLink (`gpu-h100-sxm`)

При создании виртуальной машины на **Nebius AI Cloud** с видеокартой **NVIDIA® H100 NVLink** (платформа `gpu-h100-sxm`, 80 GB VRAM) обратите внимание на ключевые нюансы:

1. **Обязательная установка NVIDIA Fabric Manager (`nvidia-fabricmanager`)**:
   - Графические ускорители H100 в исполнении SXM5 соединяются через шину **NVLink** и коммутаторы **NVSwitch**.
   - Для работы этих GPU одного лишь драйвера NVIDIA (`nvidia-driver`) **недостаточно**! В системе **обязательно** должен быть установлен и запущен пакет **`nvidia-fabricmanager`**, причем его версия должна **строго совпадать** с версией основного драйвера (например, `nvidia-driver-550` + `nvidia-fabricmanager-550`).
   - *Без запущенного Fabric Manager CUDA-приложения и PyTorch будут выдавать ошибки инициализации памяти/NVLink fabric.*

2. **Совместимость PyTorch с H100 (архитектура Hopper)**:
   - Ускоритель NVIDIA H100 относится к архитектуре Hopper (`sm_90`) и требует CUDA 11.8+ или CUDA 12.1+.
   - В нашем **Шаге 1** устанавливается `torch==2.3.1` с поддержкой `cu121` (CUDA 12.1), который **полностью совместим из коробки** с H100 и задействует ускорение Tensor Cores.

---

### 📥 Пошаговая настройка Ubuntu-сервера на Nebius / Linux:

#### Вариант A: Если драйверы еще НЕ установлены (Чистая установка Ubuntu)

```bash
# 1. Обновление списка системных пакетов
sudo apt update && sudo apt upgrade -y

# 2. Установка стабильной серии драйверов NVIDIA (например, 550)
sudo apt install -y nvidia-driver-550

# 3. КРИТИЧЕСКИ ВАЖНО ДЛЯ H100 NVLink (SXM): Установка Fabric Manager той же версии (550)
sudo apt install -y nvidia-fabricmanager-550

# 4. Активация и запуск службы Fabric Manager
sudo systemctl enable --now nvidia-fabricmanager

# 5. Перезагрузка сервера
sudo reboot
```

#### Вариант Б: Если вы выбрали образ Nebius с предустановленными драйверами

```bash
# 1. Проверьте установленную версию драйвера через nvidia-smi
nvidia-smi

# 2. Проверьте статус службы Fabric Manager
systemctl status nvidia-fabricmanager

# 3. Если Fabric Manager отсутствует или не запущен, установите совпадающую версию:
# (Например, если nvidia-smi показывает драйвер 550.x.x):
sudo apt install -y nvidia-fabricmanager-550
sudo systemctl enable --now nvidia-fabricmanager
```

#### 🔍 Проверка готовности сервера

1. Команда `nvidia-smi` должна выводить таблицу с информацией о **NVIDIA H100 80GB**.
2. **Относительно службы `nvidia-fabricmanager`**:
   - **Для мульти-GPU серверов (8x GPU H100)**: Команда `systemctl status nvidia-fabricmanager` должна показывать статус **`active (running)`**.
   - **Для серверов с 1x GPU H100** (одиночная виртуальная машина): Служба `nvidia-fabricmanager` завершается с ошибкой `status=1/FAILURE` — **это абсолютно нормально** (`NV_WARN_NOTHING_TO_DO`), так как на 1-карточной системе отсутствует коммутатор NVSwitch. В этом случае службу можно просто отключить:
     ```bash
     sudo systemctl disable --now nvidia-fabricmanager
     ```

Если `nvidia-smi` выводит карту H100 80GB без ошибок — сервер полностью готов, переходите к **Шагу 1**.

---

## 🛠️ Шаг 1: Подготовка окружения (Conda или uv)

Вы можете использовать **Conda (Miniconda)** или **uv**.

### Вариант А: Через Conda (Miniconda) — Стандартный способ

```bash
# 1. Быстрая автоматическая установка Miniconda
mkdir -p ~/miniconda3
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
rm -rf ~/miniconda3/miniconda.sh

# 2. Инициализация Conda в bash и принятие TOS
~/miniconda3/bin/conda init bash
source ~/.bashrc
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# 3. Создание и активация окружения Python 3.10
conda create -n cosyvoice python=3.10 -y
conda activate cosyvoice

# 4. Установка PyTorch 2.3.1 с поддержкой CUDA 12.1
pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121

# 5. Установка системного FFmpeg
sudo apt-get update && sudo apt-get install ffmpeg -y
```

### Вариант Б: Через менеджер uv (Сверхбыстрый альтернативный способ)

```bash
# 1. Установка uv и создание venv (Python 3.10)
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv venv cosyvoice_venv --python 3.10
source cosyvoice_venv/bin/activate

# 2. Установка PyTorch 2.3.1 и FFmpeg
uv pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 --index-url https://download.pytorch.org/whl/cu121
sudo apt-get update && sudo apt-get install ffmpeg -y
```


---

## 🛠️ Шаг 2: Установка CosyVoice и зависимостей

```bash
# Клонирование CosyVoice с инициализацией сабмодулей
git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
cd CosyVoice

# Фиксация репозитория на проверенном коммите (на котором проводилось обучение)
git checkout 074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc
git submodule update --init --recursive

# Исправление ошибки 'pkg_resources' для openai-whisper
pip install "setuptools<70" wheel
pip install --no-build-isolation openai-whisper==20231117
pip install -r requirements.txt

# Исправление багов CosyVoice 3.0:
# 1) KeyError: 'instruct_token' в cosyvoice/llm/llm.py при SFT обучении
# 2) AssertionError: <|endofprompt|> in cosyvoice/cli/frontend.py при инференсе
python -c "
path1 = 'cosyvoice/llm/llm.py'
with open(path1, 'r') as f: text = f.read()
target1 = \"instruct_token = batch['instruct_token'].to(device)\n            instruct_token_len = batch['instruct_token_len'].to(device)\n            instruct_token_emb = self.llm.model.model.embed_tokens(instruct_token)\"
repl1 = \"if 'instruct_token' in batch:\n                instruct_token = batch['instruct_token'].to(device)\n                instruct_token_len = batch['instruct_token_len'].to(device)\n                instruct_token_emb = self.llm.model.model.embed_tokens(instruct_token)\n            else:\n                instruct_token, instruct_token_emb, instruct_token_len = None, None, None\"
if target1 in text:
    with open(path1, 'w') as f: f.write(text.replace(target1, repl1))

path2 = 'cosyvoice/cli/frontend.py'
with open(path2, 'r') as f: text2 = f.read()
t2 = 'def frontend_sft(self, tts_text, spk_id):'
r2 = 'def frontend_sft(self, tts_text, spk_id):\n        if \"<|endofprompt|>\" not in tts_text:\n            tts_text = \"You are a helpful assistant.<|endofprompt|>\" + tts_text'
if t2 in text2 and '<|endofprompt|>' not in text2:
    with open(path2, 'w') as f: f.write(text2.replace(t2, r2))
"
cd ..

# Установка зависимостей sft_scripts
pip install -r sft_scripts/requirements_sft.txt
```

---

## 📦 Шаг 2.1: Скачивание моделей CosyVoice и поддержка русского языка

В CosyVoice доступны следующие предобученные модели:
- **`Fun-CosyVoice3-0.5B`** *(Рекомендуется для русского языка)*: Новая мультиязычная модель **CosyVoice 3.0** (500M параметров). Официально поддерживает 9 языков, включая **русский**. Идеально подходит для Zero-Shot генерации (`inference_zero_shot`).
- **`CosyVoice2-0.5B`**: Модель **CosyVoice 2.0** (500M параметров). Обладает высоким качеством тембра, но токенизатор из коробки рассчитан на китайский + английский.
- `CosyVoice-300M`: Классическая модель CosyVoice v1.
- `CosyVoice-300M-SFT`: Мультиспикерная SFT модель.
- `CosyVoice-300M-Instruct`: Модель с поддержкой промптов управления эмоциями и интонациями.
- `CosyVoice-ttsfrd`: Модуль текстовой нормализации (Text Normalization Frontend).

> ⚠️ **КРИТИЧЕСКИ ВАЖНО: Почему при SFT обучении получается китайская речь?**
>
> Базовые токенизаторы в `CosyVoice-300M` и `CosyVoice2-0.5B` используют китайский `pypinyin` / `jieba` и английский `g2p_en`. При подаче кириллицы (русского текста) модуль `text_frontend.py` не может корректно распознать русский текст и конвертирует его в неизвестные токены `<unk>` или китайские фонемы/иероглифы. Из-за мощного китайского претрейна LLM-модели при SFT обучении без русского G2P модель «скатывается» в китайскую речь.

Для авто-скачивания моделей используйте скрипт `download_models.py`:

```bash
# 1. Скачивание мультиязычной модели Fun-CosyVoice3-0.5B (Рекомендуется для работы с русским)
python sft_scripts/download_models.py --models Fun-CosyVoice3-0.5B

# 2. Скачивание модели CosyVoice2-0.5B
python sft_scripts/download_models.py --models CosyVoice2-0.5B

# 3. (Опционально) Скачивание ВСЕХ моделей
python sft_scripts/download_models.py --models all

# 4. (Опционально) Скачивание и авто-установка компонента нормализации текста ttsfrd
python sft_scripts/download_models.py --models CosyVoice-ttsfrd --setup_ttsfrd
```

---

## 🛠️ Шаг 2.2: Полноценное SFT обучение на русском языке (Решение проблемы китайского вывода)

Чтобы **полноценно обучить модель** под ваш голос и получить чистое русское звучание без китайских фонем, необходимо использовать мультиязычную базовую модель **`Fun-CosyVoice3-0.5B`** (CosyVoice 3.0).

### Почему именно `Fun-CosyVoice3-0.5B` для обучения?
* **Встроенная поддержка кириллицы**: В отличие от CosyVoice v1/v2 (где токенизатор жестко привязан к китайскому `pypinyin`), в **CosyVoice 3.0** токенизатор Qwen2/BPE содержит встроенный русский словарь и текстовые эмбеддинги для 9 языков.
* **Отсутствие китайских галлюцинаций**: Модель корректно сопоставляет русский текст с токенами русской речи при извлечении датасета и в процессе бакпропагации.

### Ключевые параметры полноценного обучения:
1. **Базовая модель**: `Fun-CosyVoice3-0.5B` (установлена по умолчанию в `train_custom.sh`).
2. **Количество эпох (`MAX_EPOCH=15`)**: На 1 диктора рекомендуется от 10 до 20 эпох. При слишком большом числе эпох (например, 150) модель теряет базовые знания языка.
3. **Скорость обучения (`LEARNING_RATE=0.00002`)**: Низкий LR (`2e-5`) защищает веса русского языка от разрушения и плавно подстраивает модель под ваш тембр.

---

## 🛠️ Шаг 3: Исправление сигнатуры функции `compute_fbank` в CosyVoice

В файле `CosyVoice/cosyvoice/dataset/processor.py` (примерно строка 158) добавьте `**kwargs`:

```python
def compute_fbank(data,
                  feat_extractor,
                  num_frames=-1,
                  mode='train',
                  **kwargs):  # <--- ДОБАВИТЬ **kwargs
```

---

## 🛠️ Шаг 4: Подготовка датасета (Whisper large-v3)

Поместите ваш аудиофайл `example.wav` в корень и запустите:

```bash
python sft_scripts/prepare_dataset.py \
    --input_wav example.wav \
    --output_dir data/custom \
    --speaker_name spk1 \
    --whisper_model large-v3 \
    --language ru
```

**Что происходит**:
- Проверяется поддержка CUDA и автоматически загружается модель **Whisper large-v3**.
- Аудио режется на фрагменты 3–10 секунд с сохранением микропауз.
- Распознанный текст очищается и записывается в Kaldi-структуры (`wav.scp`, `text`, `utt2spk`, `spk2utt`).

---

## 🛠️ Шаг 5: Запуск полноценного Fine-Tuning обучения

Для запуска полного цикла SFT обучения модели **`Fun-CosyVoice3-0.5B`** на вашем русском датасете выполните:

```bash
# Запуск SFT обучения (по умолчанию используется Fun-CosyVoice3-0.5B)
bash sft_scripts/train_custom.sh
```

Вы также можете явно задавать параметры через переменные окружения:
```bash
# Пример: Запуск SFT на 15 эпох с моделями Fun-CosyVoice3-0.5B и LR=2e-5
MODEL_NAME="Fun-CosyVoice3-0.5B" MAX_EPOCH=15 LEARNING_RATE=0.00002 bash sft_scripts/train_custom.sh
```

**Этапы выполнения**:
1. Авто-скачивание базовой мультиязычной модели `Fun-CosyVoice3-0.5B`.
2. Извлечение эмбеддингов диктора (`campplus`) и токенов речи (`speech_tokenizer_v1`).
3. Подготовка паркет-файлов с русскими текстами и токенами речи.
4. Генерация SFT-конфига `data/cosyvoice_sft.yaml` на базе `cosyvoice3.yaml`.
5. Полноценное обучение генеративных компонентов `llm` и `flow`.
6. Экспорт финальной обученной модели в **`exp/cosyvoice/exported/`**.

> 💡 *Примечание*: Если ваш датасет больше 2 часов идеального студийного аудио и вы хотите дообучать и вокодер `hifigan`, запустите:
> `TRAIN_MODELS="llm flow hifigan" bash sft_scripts/train_custom.sh`


---

## 🚀 Шаг 6: Проверка генерации голоса (Inference)

После окончания обучения готовая SFT-модель находится в `exp/cosyvoice/exported/`. Запустите тестовый скрипт генерации:

```bash
# Синтез речи вашим обученным голосом:
python sft_scripts/test_generation.py \
    --text "Привет! Это тестовая генерация моего обученного голоса." \
    --speaker_name spk1 \
    --output_dir output
```

Сгенерированный `.wav` файл появится в папке `output/sft_result_1.wav`.

**Дополнительные опции `test_generation.py`**:
- `--text`: Текст для озвучки.
- `--model_dir`: Путь к модели (по умолчанию `exp/cosyvoice/exported`).
- `--prompt_wav`: (Опционально) Аудио для Zero-Shot клонирования.

---

## 📥 Шаг 7: Перенос обученной модели на локальный ПК и запуск

### 1. Какие файлы забирать с сервера?

После завершения обучения все необходимые веса и конфиги автоматический собираются в одну готовую папку на сервере:

`exp/cosyvoice/exported/`

**Внутри этой папки находятся**:
- `llm.pt` — обученная языковая модель.
- `flow.pt` — обученная модель Flow Matching.
- `hifigan.pt` — модель вокодера.
- `campplus.onnx` и `speech_tokenizer_v1.onnx` — экстракторы и токенизаторы.
- `*.json` и `*.yaml` — конфигурационные файлы.

---

### 2. Как скачать модель с сервера на ваш ПК?

#### Способ А: Упаковка в архив на сервере и скачивание через `scp` (Рекомендуется)

1. **На сервере** (упакуйте папку экспорта в архив):
   ```bash
   tar -czvf exported_model.tar.gz exp/cosyvoice/exported/
   ```

2. **На вашем локальном компьютере** (в терминале PowerShell / CMD или Linux/Mac):
   ```bash
   scp user@your_server_ip:/path/to/my_cosyvoice_project/exported_model.tar.gz ./
   ```
   *(Замените `user@your_server_ip` и путь к файлу на ваши параметры подключения)*.

3. **Разархивируйте архив на вашем локальном ПК**:
   - На Linux/Mac: `tar -xzvf exported_model.tar.gz`
   - На Windows: с помощью **7-Zip** или **WinRAR**.

#### Способ Б: Через графический клиент (WinSCP / FileZilla)
Просто подключитесь к вашему серверу через WinSCP или FileZilla и перетащите папку `exp/cosyvoice/exported` к себе на локальный диск.

---

### 3. Как запустить обученную модель на локальном ПК?

1. **Скопируйте папку со скриптами `sft_scripts` на ваш локальный ПК**.
2. **Установите CosyVoice локально**:
   ```bash
   git clone --recursive https://github.com/FunAudioLLM/CosyVoice.git
   cd CosyVoice
   git submodule update --init --recursive
   pip install -r requirements.txt
   cd ..
   pip install -r sft_scripts/requirements_sft.txt
   ```
3. **Поместите скачанную папку `exported` в проект** (например, в `my_local_model/`).
4. **Запустите генерацию голоса**:
   ```bash
   python sft_scripts/test_generation.py \
       --model_dir my_local_model \
       --text "Привет! Это озвучка моим обученным голосом прямо с локального компьютера." \
       --speaker_name spk1 \
       --output_dir output
   ```
   Сгенерированный файл будет сохранен в `output/sft_result_1.wav`.


