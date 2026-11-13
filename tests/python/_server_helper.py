"""Start/stop an inference server for tests, waiting on its ready signal.

The server needs several seconds to import torch, initialise CUDA, load the
model and run a warm-up forward. Tests must wait for ``ready_event`` rather
than sleeping a fixed time, or they fail whenever the machine is busy.
"""

import multiprocessing as mp
import threading

from src.training.inference_server import inference_server_main
from src.training.orchestrator import wait_for_server_ready

DEFAULT_MODEL_PATH = "models/current_best.pt"
READY_TIMEOUT_S = 120


def start_server(inference_queue, response_queues, model_path=DEFAULT_MODEL_PATH,
                 in_thread=False):
    """Start the server (process by default, or thread) and block until ready.

    Returns ``(handle, stop_event)``. Raises if the server dies or is not
    ready within READY_TIMEOUT_S.
    """
    if in_thread:
        stop_event, ready_event = threading.Event(), threading.Event()
        handle = threading.Thread(
            target=inference_server_main,
            args=(inference_queue, response_queues, model_path, stop_event, ready_event),
            daemon=True,
        )
    else:
        stop_event, ready_event = mp.Event(), mp.Event()
        handle = mp.Process(
            target=inference_server_main,
            args=(inference_queue, response_queues, model_path, stop_event, ready_event),
            daemon=False,
        )
    handle.start()
    try:
        ready = wait_for_server_ready(ready_event, handle, timeout=READY_TIMEOUT_S)
    except Exception:
        stop_server(handle, stop_event, inference_queue)
        raise
    if not ready:
        stop_server(handle, stop_event, inference_queue)
        raise TimeoutError(f"Inference server not ready after {READY_TIMEOUT_S}s")
    return handle, stop_event


def stop_server(handle, stop_event, inference_queue):
    """Signal shutdown and join; terminate a process that does not exit."""
    stop_event.set()
    try:
        inference_queue.put(None)
    except Exception:
        pass
    handle.join(timeout=10)
    if handle.is_alive() and hasattr(handle, "terminate"):
        handle.terminate()
        handle.join(timeout=5)
