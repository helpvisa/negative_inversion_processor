# This file is part of Negative Inversion Processor.
#
# Negative Inversion Processor  is free software: you can redistribute it
# and/or modify it under the terms of the GNU General Public License as
# published by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
# 
# Negative Inversion Processor is distributed in the hope that it will be
# useful, but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General
# Public License for more details.
# 
# You should have received a copy of the GNU General Public License along with
# Negative Inversion Processor. If not, see <https://www.gnu.org/licenses/>. 

import sys
import threading
import traceback
from PySide6.QtCore import QRunnable, QThreadPool, Slot, QObject, Signal


# custom worker class for handling multithreading
class WorkerSignals(QObject):
    """
    Signals from a running Worker thread.

    finished: int thread_id
    error: tuple (exctype, value, traceback.format_exc())
    result: object data returned from thread processing
    progress: tuple (thread_id, progress_value)
    """
    finished = Signal(int)
    error = Signal(tuple)
    result = Signal(object)
    progress = Signal(tuple)


class Worker(QRunnable):
    """
    Worker thread for processing images in parallel to UI actions.
    """
    def __init__(self, function, thread_id, stop_event, *args, **kwargs):
        super().__init__()
        self.function = function
        self.args = args
        self.kwargs = kwargs
        self.signals = WorkerSignals()
        self.thread_id = thread_id
        self.stop_event = stop_event

    @Slot()
    def run(self):
        """
        Initialize the function passed in on thread creation, with args.
        """
        # print(f"Thread started: {self.thread_id}", file=sys.stderr)
        try:
            result = self.function(*self.args,
                                   **self.kwargs)
        except Exception:
            if not self.stop_event.is_set():
                exctype, value = sys.exc_info()[:2]
                traceback.print_exc()
                self.signals.error.emit((exctype, value, traceback.format_exc()))
        else:
            if not self.stop_event.is_set():
                self.signals.result.emit(result)
        finally:
            if not self.stop_event.is_set():
                self.signals.finished.emit(self.thread_id)


class WorkerThreadPool(QThreadPool):
    """
    Custom QThreadPool manager with included functionality.
    """
    def __init__(self):
        super().__init__()
        self.thread_count = self.maxThreadCount()
        print(f"Multithreading active with {self.thread_count} threads.",
              file=sys.stderr)
        # indexable dict for tracking thread activity
        self.active_threads = {}
        # incrementer for indexing threads in above dict
        self.thread_id = 0
        # monitor stop event to interrupt and close threads if application exits
        self.stop_event = threading.Event()

    def instantiate_thread(self, func, *args, **kwargs):
        self.thread_id += 1
        thread = Worker(func,
                        thread_id=self.thread_id,
                        stop_event=self.stop_event,
                        *args,
                        **kwargs)
        # this was added in later; probably being overwritten everywhere
        # a thread is being created atm
        self.active_threads[self.thread_id] = thread
        return thread

    def remove_thread(self, thread_id):
        self.active_threads.pop(thread_id, None)

    def shutdown(self):
        """
        Signal all running worker threads to abort.
        """
        self.stop_event.set()
        self.clear()
        self.waitForDone()
