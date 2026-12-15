"""
Progress of the long jobs that are not trainings (the Basque Country pass, the translation
repair) on wandb, project tfm-latxa-annotator, next to the trainings.

One run per task with a fixed id, so a job that is stopped and resumed keeps adding to the
same run; the x axis is documents done in total, which keeps growing across resumes. Every
call swallows its own errors: wandb being unreachable must never stop the job itself.
"""
import os
import re
import time


class Progress:
    def __init__(self, name, total, already_done=0, job_type="annotation", config=None):
        self.total, self.base, self.t0, self.run = total, already_done, time.time(), None
        try:
            import wandb
            rid = re.sub(r"[^A-Za-z0-9_-]", "-", name)[:64]
            self.run = wandb.init(project=os.environ.get("WANDB_PROJECT", "tfm-latxa-annotator"),
                                  id=rid, name=rid, resume="allow", job_type=job_type,
                                  config=dict(config or {}, docs_total=total))
            self.run.define_metric("*", step_metric="docs_done")
            print(f"  progress on wandb: {self.run.url}", flush=True)
        except Exception as e:                      # noqa: BLE001 - never fatal
            print(f"  wandb not available ({e}); progress only in this log", flush=True)

    def log(self, done_here, **extra):
        """done_here: documents finished by this process; extra: any other numbers to plot."""
        if self.run is None:
            return
        try:
            rate = done_here / max(time.time() - self.t0, 1e-9) * 3600
            done = self.base + done_here
            self.run.log({"docs_done": done, "progress": done / max(self.total, 1),
                          "docs_per_hour": rate,
                          "hours_left": (self.total - done) / max(rate, 1e-9), **extra})
        except Exception:                           # noqa: BLE001
            pass

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:                       # noqa: BLE001
                pass
