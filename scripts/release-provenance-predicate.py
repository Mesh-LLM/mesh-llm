#!/usr/bin/env python3
"""Generate a SLSA Provenance v1.0 predicate binding the prepared release source commit.

actions/attest-build-provenance builds its default SLSA v1.0 predicate from the
GitHub Actions OIDC token's triggering SHA (claims.sha). When release.yml
commits a version bump to main in the metadata job, the builds check out
needs.metadata.outputs.source_sha rather than the pre-bump triggering SHA.

This script builds a SLSA v1.0 predicate matching the GitHub Actions Workflow
buildType (`https://actions.github.io/buildtypes/workflow/v1`) and records the
prepared build SHA (`source_sha`) as the primary resolved dependency (and
retains the triggering SHA when it differs).
"""

import argparse
import json
import os
import sys

GITHUB_BUILD_TYPE = "https://actions.github.io/buildtypes/workflow/v1"


def build_predicate(
    *,
    server_url: str,
    repository: str,
    workflow_ref: str,
    ref: str,
    triggering_sha: str,
    source_sha: str,
    event_name: str,
    run_id: str,
    run_attempt: str,
) -> dict:
    prefix = f"{repository}/"
    workflow_path = workflow_ref[len(prefix):] if workflow_ref.startswith(prefix) else workflow_ref
    workflow_path = workflow_path.split("@", 1)[0]

    resolved_dependencies = [
        {
            "uri": f"git+{server_url}/{repository}@{ref}",
            "digest": {"gitCommit": source_sha},
        }
    ]
    if triggering_sha and triggering_sha != source_sha:
        resolved_dependencies.append(
            {
                "uri": f"git+{server_url}/{repository}@{ref}",
                "digest": {"gitCommit": triggering_sha},
            }
        )

    return {
        "buildDefinition": {
            "buildType": GITHUB_BUILD_TYPE,
            "externalParameters": {
                "workflow": {
                    "ref": ref,
                    "repository": f"{server_url}/{repository}",
                    "path": workflow_path,
                }
            },
            "internalParameters": {
                "github": {
                    "event_name": event_name,
                }
            },
            "resolvedDependencies": resolved_dependencies,
        },
        "runDetails": {
            "builder": {
                "id": f"{server_url}/{workflow_ref}",
            },
            "metadata": {
                "invocationId": f"{server_url}/{repository}/actions/runs/{run_id}/attempts/{run_attempt}",
            },
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-sha", required=True, help="Prepared build commit SHA (MESH_RELEASE_COMMIT)")
    parser.add_argument("--output", required=True, help="Path to write the SLSA v1.0 predicate JSON")
    args = parser.parse_args(argv)

    predicate = build_predicate(
        server_url=os.environ.get("GITHUB_SERVER_URL", "https://github.com").rstrip("/"),
        repository=os.environ["GITHUB_REPOSITORY"],
        workflow_ref=os.environ["GITHUB_WORKFLOW_REF"],
        ref=os.environ["GITHUB_REF"],
        triggering_sha=os.environ.get("GITHUB_SHA", ""),
        source_sha=args.source_sha,
        event_name=os.environ.get("GITHUB_EVENT_NAME", "workflow_dispatch"),
        run_id=os.environ.get("GITHUB_RUN_ID", "0"),
        run_attempt=os.environ.get("GITHUB_RUN_ATTEMPT", "1"),
    )

    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(predicate, fh, indent=2)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
