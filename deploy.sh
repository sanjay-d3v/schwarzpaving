#!/bin/bash

# Cloud Run Deployment Script for PaveIQ
# Usage: bash deploy.sh

set -e

# Configuration
PROJECT_ID="unumwayai"
SERVICE_NAME="paveiq-agent"
REGION="us-central1"
IMAGE_NAME="paveiq"

echo "🚀 PaveIQ Cloud Run Deployment"
echo "================================"
echo "Project: $PROJECT_ID"
echo "Service: $SERVICE_NAME"
echo "Region: $REGION"
echo ""

# Set gcloud project
gcloud config set project $PROJECT_ID

# Build and push Docker image
echo "📦 Building Docker image..."
gcloud builds submit \
  --tag gcr.io/$PROJECT_ID/$IMAGE_NAME:latest \
  --timeout=1800s

echo "✅ Image built: gcr.io/$PROJECT_ID/$IMAGE_NAME:latest"
echo ""

# Deploy to Cloud Run
echo "🚀 Deploying to Cloud Run..."
gcloud run deploy $SERVICE_NAME \
  --image gcr.io/$PROJECT_ID/$IMAGE_NAME:latest \
  --region $REGION \
  --platform managed \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --timeout 3600 \
  --max-instances 10 \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=$PROJECT_ID,GOOGLE_CLOUD_LOCATION=$REGION" \
  --service-account paveiq-agent@$PROJECT_ID.iam.gserviceaccount.com

echo "✅ Deployment complete!"
echo ""
echo "Service URL:"
gcloud run services describe $SERVICE_NAME --region $REGION --format 'value(status.url)'
