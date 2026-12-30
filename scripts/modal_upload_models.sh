#!/usr/bin/env bash
set -euo pipefail

# DeepAtomize — Upload des 3 modèles open-source vers le Modal Volume persistant (`deepatomize-storage`)
# puis déploiement du backend GPU NVIDIA T4 scale-to-zero (`modal_app.py`).
#
# Prérequis :
#   pip install modal
#   modal setup
#   (exécuter depuis la racine du dépôt `lingala-sts-pipeline/`)

VOLUME_NAME="${MODAL_VOLUME_NAME:-deepatomize-storage}"

if [[ -n "${MODAL_CMD:-}" ]]; then
  read -r -a MODAL_BIN <<< "${MODAL_CMD}"
elif [[ -x "env/bin/python" ]]; then
  MODAL_BIN=(env/bin/python -m modal)
else
  MODAL_BIN=(modal)
fi

echo "[1/5] Vérification / création du volume Modal '${VOLUME_NAME}'..."
"${MODAL_BIN[@]}" volume create "${VOLUME_NAME}" 2>/dev/null || true

echo "[2/5] Upload ASR : models/sunflowers-ct2-int8 -> /models/sunflowers-ct2-int8"
"${MODAL_BIN[@]}" volume put "${VOLUME_NAME}" models/sunflowers-ct2-int8 /models/sunflowers-ct2-int8

echo "[3/5] Upload TTT : models/nllb-ft-v1-ct2-int8 -> /models/nllb-ft-v1-ct2-int8"
"${MODAL_BIN[@]}" volume put "${VOLUME_NAME}" models/nllb-ft-v1-ct2-int8 /models/nllb-ft-v1-ct2-int8

echo "[4/5] Upload TTS : models/simba-tts-lin-onnx -> /models/simba-tts-lin-onnx"
"${MODAL_BIN[@]}" volume put "${VOLUME_NAME}" models/simba-tts-lin-onnx /models/simba-tts-lin-onnx

echo "[5/5] Déploiement Modal Serverless T4 (scale-to-zero)..."
"${MODAL_BIN[@]}" deploy modal_app.py

echo "Terminé. Note : pour migrer une base SQLite existante, exécuter optionnellement :"
echo "  ${MODAL_BIN[*]} volume put ${VOLUME_NAME} data/app.db /backups/app.db"
