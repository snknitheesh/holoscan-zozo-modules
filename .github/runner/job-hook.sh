#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 zozo
# SPDX-License-Identifier: Apache-2.0
#
# Job hook for the self-hosted runners: the runner runs it before and after every job
# (ACTIONS_RUNNER_HOOK_JOB_STARTED and ACTIONS_RUNNER_HOOK_JOB_COMPLETED in its .env;
# see .github/RUNNERS.md). It removes every container with the CI label: a runner runs
# one job at a time, so any such container is left over from a job that died before
# its own cleanup ran (a crashed runner, a killed docker CLI). A container without the
# CI label, running or stopped, is never touched: one made from the published image
# may be someone's development container.

set -uo pipefail

label=io.github.snknitheesh.holoscan-zozo-modules.ci
hook="holoscan-zozo-modules job hook"

if ! ci="$(docker ps --all --quiet --filter "label=${label}")"; then
  echo "${hook}: cannot reach Docker; no containers removed" >&2
  exit 0
fi
# One container ID per line; an array of them.
mapfile -t ids < <(printf '%s\n' "${ci}" | sed '/^$/d')
if [ "${#ids[@]}" -eq 0 ]; then
  echo "${hook}: no CI containers left over"
  exit 0
fi
echo "${hook}: removing left-over CI container(s): ${ids[*]}"
docker rm --force "${ids[@]}" > /dev/null || echo "${hook}: docker rm failed" >&2
exit 0
