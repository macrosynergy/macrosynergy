FROM python:3.12-slim-bookworm AS base

RUN apt-get update

ARG MS_VERSION
COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /bin/uv

# develop: macrosynergy from the build context (a checkout of develop). The
# source is bind-mounted, not copied, so no source layer lands in the image.
FROM base AS develop
RUN --mount=type=bind,target=/src,rw uv pip install --system --no-cache --torch-backend cpu "/src[torch,datastream]"

# release: macrosynergy==MS_VERSION from PyPI. Keep it last: docker-ecr-push.yml
# builds the default (last) stage for a release.
FROM base AS release
RUN uv pip install --system --no-cache --torch-backend cpu "macrosynergy[torch,datastream]==${MS_VERSION}"
