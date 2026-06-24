"""Custom resource: trigger and wait for a CodeBuild project on every deploy."""

import boto3

cb = boto3.client("codebuild")


def on_event(event, context):
    request_type = event["RequestType"]
    project_name = event["ResourceProperties"]["ProjectName"]

    if request_type == "Delete":
        return {"PhysicalResourceId": event.get("PhysicalResourceId", "noop")}

    resp = cb.start_build(projectName=project_name)
    build_id = resp["build"]["id"]
    print(f"Started build {build_id} on project {project_name}")
    return {
        "PhysicalResourceId": build_id,
        "Data": {"BuildId": build_id},
    }


def is_complete(event, context):
    request_type = event["RequestType"]
    if request_type == "Delete":
        return {"IsComplete": True}

    build_id = event["PhysicalResourceId"]
    resp = cb.batch_get_builds(ids=[build_id])
    if not resp["builds"]:
        return {"IsComplete": False}

    build = resp["builds"][0]
    status = build["buildStatus"]
    print(f"Build {build_id} status: {status}")

    if status == "IN_PROGRESS":
        return {"IsComplete": False}
    if status == "SUCCEEDED":
        return {"IsComplete": True, "Data": {"BuildStatus": status}}

    raise RuntimeError(f"CodeBuild {build_id} ended with status {status}")
