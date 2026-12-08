from __future__ import annotations

from pathlib import Path

import docker
import docker.errors

from repository.repo_config import DockerConfig


class DockerManager:
    """Thin wrapper around the Docker client: building and caching images."""

    def __init__(self, project_root: Path):
        self.client = docker.from_env()
        self.root = project_root

    def ensure_image(self, cfg: DockerConfig) -> None:
        try:
            self.client.images.get(cfg.image)
            return
        except docker.errors.ImageNotFound:
            pass
        context = self.root / cfg.context
        dockerfile = (self.root / cfg.dockerfile).relative_to(context)
        self.client.images.build(path=str(context), dockerfile=dockerfile.as_posix(),
                                 tag=cfg.image, rm=True)