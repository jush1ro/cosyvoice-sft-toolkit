#!/bin/bash
# Скрипт для запуска SFT обучения CosyVoice (По умолчанию CosyVoice2-0.5B)
# Запускать на Linux машине с NVIDIA GPU

set -e

# 0. Активация окружения (поддержка uv и Conda)
if [ -f "$(pwd)/cosyvoice_venv/bin/activate" ]; then
    source $(pwd)/cosyvoice_venv/bin/activate
elif command -v conda &> /dev/null && conda env list | grep -q "cosyvoice"; then
    eval "$(conda shell.bash hook)"
    conda activate cosyvoice
fi

export PATH="$HOME/bin:$PATH"

# 1. Настройка путей и GPU
export PYTHONPATH=$(pwd)/CosyVoice:$(pwd)/CosyVoice/third_party/Matcha-TTS:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-"0"}
num_gpus=$(echo $CUDA_VISIBLE_DEVICES | awk -F "," '{print NF}')

data_dir="data/custom" 
MODEL_NAME=${MODEL_NAME:-"Fun-CosyVoice3-0.5B"}
pretrained_model_dir="pretrained_models/$MODEL_NAME"

# Параметры SFT из рекомендаций
MAX_EPOCH=${MAX_EPOCH:-15}
LEARNING_RATE=${LEARNING_RATE:-"0.00002"} # 2e-5 для защиты от разрушения претрейн весов
ACCUM_GRAD=${ACCUM_GRAD:-4}              # Накопление градиентов для стабильности
TRAIN_MODELS=${TRAIN_MODELS:-"llm flow"} # Обучаем LLM и Flow

echo "========================================================================="
echo "🚀 SFT Конфигурация CosyVoice (Мультиязычная поддержка)"
echo "Базовая модель: $MODEL_NAME"
echo "Эпохи (MAX_EPOCH): $MAX_EPOCH"
echo "Learning Rate: $LEARNING_RATE"
echo "Accum Grad: $ACCUM_GRAD"
echo "Обучаемые модели: $TRAIN_MODELS"
echo "========================================================================="

echo "=== Шаг 1: Скачивание базовой модели $MODEL_NAME ==="
if [ ! -d "$pretrained_model_dir" ]; then
    python sft_scripts/download_models.py --models $MODEL_NAME
fi

campplus_onnx="$pretrained_model_dir/campplus.onnx"
tokenizer_onnx="$pretrained_model_dir/speech_tokenizer_v1.onnx"
if [ ! -f "$tokenizer_onnx" ]; then
    tokenizer_onnx=$(ls $pretrained_model_dir/*tokenizer*.onnx 2>/dev/null | head -n 1 || echo "$pretrained_model_dir/speech_tokenizer_v1.onnx")
fi

echo "=== Шаг 2: Извлечение эмбеддингов спикера ==="
python CosyVoice/tools/extract_embedding.py --dir $data_dir \
    --onnx_path $campplus_onnx

echo "=== Шаг 3: Извлечение токенов речи ==="
python CosyVoice/tools/extract_speech_token.py --dir $data_dir \
    --onnx_path $tokenizer_onnx

echo "=== Шаг 4: Подготовка данных в формат Parquet ==="
mkdir -p $data_dir/parquet
python CosyVoice/tools/make_parquet_list.py --num_utts_per_parquet 1000 \
    --num_processes 2 \
    --src_dir $data_dir \
    --des_dir $data_dir/parquet

echo "=== Шаг 5: Подготовка списков и tuned конфига SFT ==="
mkdir -p data
cat $data_dir/parquet/data.list > data/train.data.list
cp data/train.data.list data/dev.data.list # Валидация на обучающей выборке для малых датасетов

# Автовыбор базового yaml файла
base_config="CosyVoice/examples/libritts/cosyvoice/conf/cosyvoice.yaml"
if [ -f "CosyVoice/examples/libritts/cosyvoice3/conf/cosyvoice3.yaml" ] && [[ "$MODEL_NAME" == *"CosyVoice3"* ]]; then
    base_config="CosyVoice/examples/libritts/cosyvoice3/conf/cosyvoice3.yaml"
elif [ -f "CosyVoice/examples/libritts/cosyvoice2/conf/cosyvoice2.yaml" ] && [[ "$MODEL_NAME" == *"CosyVoice2"* ]]; then
    base_config="CosyVoice/examples/libritts/cosyvoice2/conf/cosyvoice2.yaml"
fi

sft_config="data/cosyvoice_sft.yaml"
cp $base_config $sft_config

# Замена гипепараметров в конфиге для Fine-Tuning
python -c "
import re
with open('$sft_config', 'r') as f:
    content = f.read()

def update_train_conf(match):
    block = match.group(0)
    block = re.sub(r'(\blr:\s*)[^\n]+', r'\g<1>$LEARNING_RATE', block, count=1)
    block = re.sub(r'(\bmax_epoch:\s*)\d+', r'\g<1>$MAX_EPOCH', block, count=1)
    block = re.sub(r'(\baccum_grad:\s*)\d+', r'\g<1>$ACCUM_GRAD', block, count=1)
    block = re.sub(r'(\bgrad_clip:\s*)[^\n]+', r'\g<1>5.0', block, count=1)
    return block

content = re.sub(r'train_conf:\n(?:[ \t]+[^\n]*\n)+', update_train_conf, content, count=1)

with open('$sft_config', 'w') as f:
    f.write(content)

print('✓ Настроен SFT конфиг ($base_config -> $sft_config): lr=$LEARNING_RATE, max_epoch=$MAX_EPOCH, accum_grad=$ACCUM_GRAD')
"

train_engine=torch_ddp
job_id=$RANDOM

qwen_pretrain_path="$pretrained_model_dir/CosyVoice-BlankEN"
if [ ! -d "$qwen_pretrain_path" ] && [ -f "$pretrained_model_dir/config.json" ]; then
    qwen_pretrain_path="$pretrained_model_dir"
fi

qwen_cmd_arg=""
if [ -d "$qwen_pretrain_path" ]; then
    qwen_cmd_arg="--qwen_pretrain_path $qwen_pretrain_path"
fi

echo "=== Шаг 6: Запуск SFT Fine-Tuning ==="
for model in $TRAIN_MODELS; do
    echo "=== Начинаем обучение модели $model ==="
    torchrun --nnodes=1 --nproc_per_node=$num_gpus \
        --rdzv_id=$job_id --rdzv_backend="c10d" --rdzv_endpoint="localhost:1234" \
        CosyVoice/cosyvoice/bin/train.py \
        --train_engine $train_engine \
        --config $sft_config \
        --train_data data/train.data.list \
        --cv_data data/dev.data.list \
        --model $model \
        --checkpoint $pretrained_model_dir/$model.pt \
        --model_dir exp/cosyvoice/$model/$train_engine \
        --tensorboard_dir tensorboard/cosyvoice/$model/$train_engine \
        --onnx_path $pretrained_model_dir \
        $qwen_cmd_arg \
        --ddp.dist_backend nccl \
        --num_workers 2 \
        --prefetch 10 \
        --pin_memory \
        --use_amp
done

echo "=== Шаг 7: Усреднение весов чекпоинтов ==="
for model in $TRAIN_MODELS; do
    echo "Усреднение моделей для $model..."
    python CosyVoice/cosyvoice/bin/average_model.py \
        --dst_model exp/cosyvoice/$model/$train_engine/${model}.pt \
        --src_path exp/cosyvoice/$model/$train_engine \
        --num 5 \
        --val_best
done

echo "=== Шаг 8: Сборка и экспорт готовой SFT модели ==="
mkdir -p exp/cosyvoice/exported

# Экспорт спикерских эмбеддингов в spk2info.pt для SFT инференса
python -c "
import os, torch
import torch.nn.functional as F
spk_emb_file = '$data_dir/spk2embedding.pt'
if os.path.exists(spk_emb_file):
    spk2emb = torch.load(spk_emb_file)
    spk2info = {}
    for spk, emb in spk2emb.items():
        emb_tensor = torch.tensor(emb, dtype=torch.float32)
        if emb_tensor.ndim == 1:
            emb_tensor = emb_tensor.unsqueeze(0)
        emb_tensor = F.normalize(emb_tensor, dim=1)
        spk2info[spk] = {'embedding': emb_tensor}
    torch.save(spk2info, 'exp/cosyvoice/exported/spk2info.pt')
    print('✓ Экспортирован spk2info.pt для спикеров:', list(spk2info.keys()))
"

# Копируем служебные конфиги и ONNX модели
cp $pretrained_model_dir/*.onnx exp/cosyvoice/exported/ 2>/dev/null || true
cp $pretrained_model_dir/*.json exp/cosyvoice/exported/ 2>/dev/null || true
cp $pretrained_model_dir/*.yaml exp/cosyvoice/exported/ 2>/dev/null || true
if [ -d "$pretrained_model_dir/CosyVoice-BlankEN" ]; then
    cp -r $pretrained_model_dir/CosyVoice-BlankEN exp/cosyvoice/exported/
fi

# Копируем обученные LLM и Flow
if [ -f "exp/cosyvoice/llm/$train_engine/llm.pt" ]; then
    cp exp/cosyvoice/llm/$train_engine/llm.pt exp/cosyvoice/exported/
else
    cp $pretrained_model_dir/llm.pt exp/cosyvoice/exported/
fi

if [ -f "exp/cosyvoice/flow/$train_engine/flow.pt" ]; then
    cp exp/cosyvoice/flow/$train_engine/flow.pt exp/cosyvoice/exported/
else
    cp $pretrained_model_dir/flow.pt exp/cosyvoice/exported/
fi

# Копируем обученный или базовый HiFi-GAN / hift.pt
if [ -f "exp/cosyvoice/hifigan/$train_engine/hifigan.pt" ]; then
    cp exp/cosyvoice/hifigan/$train_engine/hifigan.pt exp/cosyvoice/exported/
else
    cp $pretrained_model_dir/hifigan.pt exp/cosyvoice/exported/ 2>/dev/null || true
fi
if [ -f "$pretrained_model_dir/hift.pt" ]; then
    cp $pretrained_model_dir/hift.pt exp/cosyvoice/exported/ 2>/dev/null || true
fi

echo "========================================================================="
echo "🎉 SFT Обучение на базе $MODEL_NAME завершено успешно!"
echo "Готовая модель собрана в директории: exp/cosyvoice/exported/"
echo "========================================================================="
