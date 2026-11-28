"""Clean up mini-SWE-agent Docker containers on Windows and Linux."""

import subprocess
from contextlib import suppress

from minisweagent.environments.docker import DockerEnvironment


class WindowsSafeDockerEnv(DockerEnvironment):
    def cleanup(self) -> None:
        container_id = getattr(self, "container_id", None)
        if not container_id:
            return
        self.container_id = None
        with suppress(Exception):
            subprocess.run([self.config.executable, "rm", "-f", container_id], timeout=60)
