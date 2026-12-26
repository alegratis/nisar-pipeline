# Shared lock: the scheduler thread (main.py) and the admin re-ingest
# endpoint (admin.py) must never run an ingest at the same time.
import threading

RUN_LOCK = threading.Lock()
