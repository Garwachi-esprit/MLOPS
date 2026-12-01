"""deploiement_prefect.py - Planification des flows Prefect (Atelier 3, étape 5).

Terminal 1 : prefect server start
Terminal 2 : prefect config set PREFECT_API_URL="http://127.0.0.1:4200/api"
             python deploiement_prefect.py
Terminal 3 : prefect deployment ls
             prefect deployment run 'all/ml-pipeline-all'
             prefect deployment run 'train/ml-pipeline-train'
"""
from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, train_flow

if __name__ == "__main__":
    serve(
        # Pipeline complet : tous les jours à 02:00
        all_flow.to_deployment(name="ml-pipeline-all", cron="0 2 * * *"),
        # Réentraînement : tous les jours à 03:00
        train_flow.to_deployment(name="ml-pipeline-train", cron="0 3 * * *"),
        # Évaluation : une fois par jour (toutes les 24 h)
        evaluate_flow.to_deployment(name="ml-pipeline-evaluate", interval=86400),
    )
