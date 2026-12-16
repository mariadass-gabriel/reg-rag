#!/usr/bin/env bash
# Deploy an already pushed image to a private Cloud Run service (0 to 1 instance).
set -euo pipefail
: "${PROJECT_ID:?}" "${REGION:?}" "${SERVICE:?}" "${RUNTIME_SA:?}" "${IMAGE:?}"
: "${LLM_SECRET:?}" "${LLM_BASE_URL:?}" "${LLM_MODEL_NAME:?}"
[ "${CONFIRM_DEPLOY:-}" = "yes" ] || { echo "Set CONFIRM_DEPLOY=yes to deploy."; exit 1; }

env_vars="REGRAG_LLM_BACKEND=openai,REGRAG_AGENT=langgraph,REGRAG_CONFIG=C"
env_vars+=",REGRAG_LLM_BASE_URL=${LLM_BASE_URL},REGRAG_LLM_MODEL_NAME=${LLM_MODEL_NAME}"

gcloud run deploy "${SERVICE}" \
    --project "${PROJECT_ID}" \
    --region "${REGION}" \
    --image "${IMAGE}" \
    --service-account "${RUNTIME_SA}@${PROJECT_ID}.iam.gserviceaccount.com" \
    --cpu 8 \
    --memory 8Gi \
    --cpu-boost \
    --concurrency 2 \
    --timeout 300 \
    --min-instances 0 \
    --max-instances 1 \
    --set-env-vars "${env_vars}" \
    --set-secrets "REGRAG_LLM_API_KEY=${LLM_SECRET}:latest" \
    --no-allow-unauthenticated \
    --quiet
