"""M1 -- Suivi des essais MLflow (désactivable : MLFLOW_DESACTIVE=1)."""
import os
import pathlib


def tracer(nom_run, params, metriques, fichiers=(), tags=None):
    if os.environ.get("MLFLOW_DESACTIVE") == "1":
        return None
    try:
        import mlflow
    except ImportError:
        return None
    mlflow.set_experiment("tri-en-orbite")
    with mlflow.start_run(run_name=nom_run) as run:
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        mlflow.log_metrics({k: float(v) for k, v in metriques.items() if isinstance(v, (int, float))})
        for f in fichiers:
            if pathlib.Path(f).exists():
                mlflow.log_artifact(str(f))
        if tags:
            mlflow.set_tags(tags)
        return run.info.run_id
