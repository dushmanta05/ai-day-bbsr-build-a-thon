from celery import Celery
from dotenv import load_dotenv

load_dotenv()

from db.connection import DATABASE_URL

broker_url = f"sqla+{DATABASE_URL}"
backend_url = f"db+{DATABASE_URL}"

app = Celery(
    "worker",
    broker=broker_url,
    backend=backend_url,
    include=["celery_app.tasks"],
)

app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    broker_connection_retry_on_startup=True,
    worker_pool="threads",
    worker_concurrency=4,
    worker_max_tasks_per_child=100,
    worker_disable_rate_limits=True,
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    database_table_schemas={"task": "public", "group": "public"},
    database_engine_options={
        "pool_recycle": 3600,
        "pool_pre_ping": True,
    },
)
