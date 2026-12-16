#!/usr/bin/env bash
# One-time GCP setup: APIs, registry, service accounts, secret, budget. Creates billable resources.
set -euo pipefail
: "${PROJECT_ID:?}" "${REGION:?}" "${AR_REPO:?}" "${DEPLOY_SA:?}" "${RUNTIME_SA:?}"
: "${LLM_SECRET:?}" "${BILLING_ACCOUNT:?}" "${BUDGET_AMOUNT:?}"
[ "${CONFIRM_SETUP:-}" = "yes" ] || { echo "Set CONFIRM_SETUP=yes to run."; exit 1; }

deploy_email="${DEPLOY_SA}@${PROJECT_ID}.iam.gserviceaccount.com"
runtime_email="${RUNTIME_SA}@${PROJECT_ID}.iam.gserviceaccount.com"
here="$(dirname "$0")"

gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
    iam.googleapis.com cloudresourcemanager.googleapis.com secretmanager.googleapis.com \
    billingbudgets.googleapis.com --project "${PROJECT_ID}"

# Budget first: it only sends alerts, it does not stop spending.
gcloud billing budgets create --billing-account "${BILLING_ACCOUNT}" \
    --display-name "reg-rag" --budget-amount "${BUDGET_AMOUNT}" \
    --filter-projects "projects/${PROJECT_ID}" \
    --threshold-rule percent=0.5 --threshold-rule percent=0.9 --threshold-rule percent=1.0

gcloud artifacts repositories create "${AR_REPO}" --repository-format docker \
    --location "${REGION}" --project "${PROJECT_ID}"
gcloud artifacts repositories set-cleanup-policies "${AR_REPO}" --location "${REGION}" \
    --project "${PROJECT_ID}" --policy "${here}/cleanup-policy.json" --no-dry-run

gcloud iam service-accounts create "${DEPLOY_SA}" --project "${PROJECT_ID}"
gcloud iam service-accounts create "${RUNTIME_SA}" --project "${PROJECT_ID}"
gcloud artifacts repositories add-iam-policy-binding "${AR_REPO}" --location "${REGION}" \
    --project "${PROJECT_ID}" --member "serviceAccount:${deploy_email}" \
    --role roles/artifactregistry.writer
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member "serviceAccount:${deploy_email}" --role roles/run.admin --condition None
gcloud iam service-accounts add-iam-policy-binding "${runtime_email}" --project "${PROJECT_ID}" \
    --member "serviceAccount:${deploy_email}" --role roles/iam.serviceAccountUser

# The key value is read from the terminal and never written to disk.
read -r -s -p "LLM API key: " llm_key
echo
printf "%s" "${llm_key}" | gcloud secrets create "${LLM_SECRET}" --data-file - \
    --project "${PROJECT_ID}"
gcloud secrets add-iam-policy-binding "${LLM_SECRET}" --project "${PROJECT_ID}" \
    --member "serviceAccount:${runtime_email}" --role roles/secretmanager.secretAccessor

echo "Done. Set a spending cap on the LLM key at the provider before deploying."
