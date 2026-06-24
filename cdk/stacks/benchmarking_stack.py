"""Benchmarking stack: deploy once per region.

Creates:
  - VPC (public subnets only, no NAT — Fargate tasks get public IPs)
  - ECR repo for the container image
  - S3 buckets: results, codebuild source
  - Secrets Manager secret per benchmark env key (populated from CDK context)
  - CodeBuild project that builds & pushes the image to ECR, auto-triggered on deploy
  - ECS Fargate cluster + one TaskDefinition per benchmark in BENCHMARKS
  - Lambda that returns a presigned URL for the result PDF
  - Step Function: Choice(benchmarkType) -> ECS runTask.sync -> presign -> output
"""

from __future__ import annotations

from pathlib import Path

from aws_cdk import (
    CustomResource,
    Duration,
    RemovalPolicy,
    SecretValue,
    Stack,
)
from aws_cdk import aws_codebuild as codebuild
from aws_cdk import aws_ec2 as ec2
from aws_cdk import aws_ecr as ecr
from aws_cdk import aws_ecs as ecs
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_s3 as s3
from aws_cdk import aws_s3_assets as s3_assets
from aws_cdk import aws_secretsmanager as secretsmanager
from aws_cdk import aws_stepfunctions as sfn
from aws_cdk import aws_stepfunctions_tasks as sfn_tasks
from aws_cdk import custom_resources as cr
from constructs import Construct

from .benchmarks_registry import BENCHMARKS


REPO_ROOT = Path(__file__).resolve().parents[2]
CONTAINER_DIR = REPO_ROOT / "container"
LAMBDA_DIR = REPO_ROOT / "cdk" / "lambda"


class BenchmarkingStack(Stack):
    def __init__(self, scope: Construct, construct_id: str, **kwargs) -> None:
        super().__init__(scope, construct_id, **kwargs)

        # ------------------------------------------------------------------
        # Networking — minimal public-only VPC (no NAT, lowest cost)
        # ------------------------------------------------------------------
        vpc = ec2.Vpc(
            self, "BenchmarkVpc",
            max_azs=2,
            nat_gateways=0,
            subnet_configuration=[
                ec2.SubnetConfiguration(
                    name="public",
                    subnet_type=ec2.SubnetType.PUBLIC,
                    cidr_mask=24,
                ),
            ],
        )

        # ------------------------------------------------------------------
        # ECR repository
        # ------------------------------------------------------------------
        repo = ecr.Repository(
            self, "BenchmarkImageRepo",
            image_scan_on_push=True,
            removal_policy=RemovalPolicy.DESTROY,
            empty_on_delete=True,
        )

        # ------------------------------------------------------------------
        # S3 results bucket
        # ------------------------------------------------------------------
        results_bucket = s3.Bucket(
            self, "ResultsBucket",
            block_public_access=s3.BlockPublicAccess.BLOCK_ALL,
            encryption=s3.BucketEncryption.S3_MANAGED,
            enforce_ssl=True,
            removal_policy=RemovalPolicy.DESTROY,
            auto_delete_objects=True,
            lifecycle_rules=[
                s3.LifecycleRule(
                    id="expire-old-results",
                    expiration=Duration.days(30),
                ),
            ],
        )

        # ------------------------------------------------------------------
        # Secrets per benchmark env key (populated from CDK context)
        # ------------------------------------------------------------------
        secrets_by_env_key: dict[str, secretsmanager.Secret] = {}
        for spec in BENCHMARKS:
            for env_key in spec.secret_env_keys:
                if env_key in secrets_by_env_key:
                    continue
                ctx_key = env_key.lower()
                ctx_value = self.node.try_get_context(ctx_key)
                if not ctx_value:
                    raise RuntimeError(
                        f"Missing required CDK context value '{ctx_key}'. "
                        f"Pass it with `cdk deploy -c {ctx_key}=<value>`."
                    )
                secret = secretsmanager.Secret(
                    self, f"Secret-{env_key}",
                    secret_string_value=SecretValue.unsafe_plain_text(ctx_value),
                    description=f"Secret for env var {env_key}",
                    removal_policy=RemovalPolicy.DESTROY,
                )
                secrets_by_env_key[env_key] = secret

        # ------------------------------------------------------------------
        # Source asset for CodeBuild — zip of container/ directory
        # ------------------------------------------------------------------
        source_asset = s3_assets.Asset(
            self, "ContainerSourceAsset",
            path=str(CONTAINER_DIR),
        )

        # ------------------------------------------------------------------
        # CodeBuild project that builds + pushes the image
        # ------------------------------------------------------------------
        image_tag = "v1"
        build_project = codebuild.Project(
            self, "ImageBuildProject",
            source=codebuild.Source.s3(
                bucket=source_asset.bucket,
                path=source_asset.s3_object_key,
            ),
            build_spec=codebuild.BuildSpec.from_source_filename("buildspec.yml"),
            environment=codebuild.BuildEnvironment(
                build_image=codebuild.LinuxBuildImage.STANDARD_7_0,
                privileged=True,  # required for docker build
                compute_type=codebuild.ComputeType.MEDIUM,
            ),
            environment_variables={
                "IMAGE_REPO_URI": codebuild.BuildEnvironmentVariable(value=repo.repository_uri),
                "IMAGE_TAG": codebuild.BuildEnvironmentVariable(value=image_tag),
                "AWS_DEFAULT_REGION": codebuild.BuildEnvironmentVariable(value=self.region),
            },
            timeout=Duration.minutes(45),
        )
        repo.grant_pull_push(build_project)

        # ------------------------------------------------------------------
        # Custom resource that triggers + waits for CodeBuild on every deploy
        # ------------------------------------------------------------------
        trigger_fn = lambda_.Function(
            self, "CodeBuildTriggerFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.on_event",
            code=lambda_.Code.from_asset(str(LAMBDA_DIR / "codebuild_trigger")),
            timeout=Duration.seconds(60),
            environment={"PROJECT_NAME": build_project.project_name},
        )
        is_complete_fn = lambda_.Function(
            self, "CodeBuildIsCompleteFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.is_complete",
            code=lambda_.Code.from_asset(str(LAMBDA_DIR / "codebuild_trigger")),
            timeout=Duration.seconds(30),
        )
        for fn in (trigger_fn, is_complete_fn):
            fn.add_to_role_policy(iam.PolicyStatement(
                actions=["codebuild:StartBuild", "codebuild:BatchGetBuilds"],
                resources=[build_project.project_arn],
            ))

        provider = cr.Provider(
            self, "CodeBuildTriggerProvider",
            on_event_handler=trigger_fn,
            is_complete_handler=is_complete_fn,
            query_interval=Duration.seconds(20),
            total_timeout=Duration.minutes(60),
            log_retention=logs.RetentionDays.ONE_WEEK,
        )

        # SourceAssetHash forces a re-trigger whenever source changes.
        build_trigger = CustomResource(
            self, "TriggerImageBuild",
            service_token=provider.service_token,
            properties={
                "ProjectName": build_project.project_name,
                "SourceObjectKey": source_asset.s3_object_key,
            },
        )
        build_trigger.node.add_dependency(build_project)
        build_trigger.node.add_dependency(repo)

        # ------------------------------------------------------------------
        # ECS cluster + task definitions per benchmark
        # ------------------------------------------------------------------
        cluster = ecs.Cluster(
            self, "BenchmarkCluster",
            vpc=vpc,
            container_insights_v2=ecs.ContainerInsights.ENABLED,
        )

        # Image is referenced by tag pushed by CodeBuild
        container_image = ecs.ContainerImage.from_ecr_repository(repo, image_tag)

        log_group = logs.LogGroup(
            self, "BenchmarkLogGroup",
            retention=logs.RetentionDays.TWO_WEEKS,
            removal_policy=RemovalPolicy.DESTROY,
        )

        task_defs: dict[str, ecs.FargateTaskDefinition] = {}
        for spec in BENCHMARKS:
            task_role = iam.Role(
                self, f"TaskRole-{spec.name}",
                assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
            )
            results_bucket.grant_put(task_role)
            task_role.add_to_policy(iam.PolicyStatement(
                actions=[
                    "bedrock:InvokeModel",
                    "bedrock:InvokeModelWithResponseStream",
                    "bedrock:Converse",
                    "bedrock:ConverseStream",
                ],
                resources=["*"],
            ))

            execution_role = iam.Role(
                self, f"TaskExecRole-{spec.name}",
                assumed_by=iam.ServicePrincipal("ecs-tasks.amazonaws.com"),
                managed_policies=[
                    iam.ManagedPolicy.from_aws_managed_policy_name(
                        "service-role/AmazonECSTaskExecutionRolePolicy"
                    ),
                ],
            )

            task_def = ecs.FargateTaskDefinition(
                self, f"TaskDef-{spec.name}",
                cpu=spec.cpu,
                memory_limit_mib=spec.memory_mib,
                ephemeral_storage_gib=spec.ephemeral_storage_gib,
                task_role=task_role,
                execution_role=execution_role,
            )

            secrets_for_container: dict[str, ecs.Secret] = {}
            for env_key in spec.secret_env_keys:
                secrets_for_container[env_key] = ecs.Secret.from_secrets_manager(
                    secrets_by_env_key[env_key]
                )

            container = task_def.add_container(
                f"Benchmark-{spec.name}",
                image=container_image,
                logging=ecs.LogDriver.aws_logs(
                    stream_prefix=spec.name,
                    log_group=log_group,
                ),
                environment={
                    "BENCHMARK_NAME": spec.name,
                    "AWS_REGION_NAME": self.region,
                },
                secrets=secrets_for_container,
            )

            task_def.node.add_dependency(build_trigger)
            task_defs[spec.name] = task_def

        # ------------------------------------------------------------------
        # Presign Lambda — produces a presigned URL for the output PDF
        # ------------------------------------------------------------------
        presign_fn = lambda_.Function(
            self, "PresignFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            code=lambda_.Code.from_asset(str(LAMBDA_DIR / "presign")),
            timeout=Duration.seconds(30),
            environment={
                "RESULTS_BUCKET": results_bucket.bucket_name,
                "PRESIGN_EXPIRATION_SECONDS": "604800",  # 7 days max for SigV4
            },
        )
        results_bucket.grant_read(presign_fn)

        # ------------------------------------------------------------------
        # Normalize Input Lambda — adds defaults for missing optional parameters
        # ------------------------------------------------------------------
        normalize_fn = lambda_.Function(
            self, "NormalizeInputFn",
            runtime=lambda_.Runtime.PYTHON_3_12,
            handler="handler.handler",
            code=lambda_.Code.from_asset(str(LAMBDA_DIR / "normalize_input")),
            timeout=Duration.seconds(10),
        )

        # ------------------------------------------------------------------
        # Step Function
        # ------------------------------------------------------------------
        # Normalize input to add defaults for optional parameters
        normalize_step = sfn_tasks.LambdaInvoke(
            self, "NormalizeInput",
            lambda_function=normalize_fn,
            payload_response_only=True,
        )

        # Choice routes on $.benchmarkType to per-benchmark RunTask states.
        choice = sfn.Choice(self, "RouteByBenchmark")

        public_subnets = ec2.SubnetSelection(subnet_type=ec2.SubnetType.PUBLIC)

        for spec in BENCHMARKS:
            run_task = sfn_tasks.EcsRunTask(
                self, f"RunTask-{spec.name}",
                cluster=cluster,
                task_definition=task_defs[spec.name],
                launch_target=sfn_tasks.EcsFargateLaunchTarget(
                    platform_version=ecs.FargatePlatformVersion.LATEST,
                ),
                assign_public_ip=True,
                subnets=public_subnets,
                integration_pattern=sfn.IntegrationPattern.RUN_JOB,
                container_overrides=[
                    sfn_tasks.ContainerOverride(
                        container_definition=task_defs[spec.name].default_container,
                        environment=[
                            sfn_tasks.TaskEnvironmentVariable(
                                name="RESULTS_BUCKET",
                                value=results_bucket.bucket_name,
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="RESULTS_PREFIX",
                                value=sfn.JsonPath.string_at("$$.Execution.Name"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="ANTHROPIC_MODEL_ID",
                                value=sfn.JsonPath.string_at("$.anthropicModelId"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="OPENAI_MODEL_ID",
                                value=sfn.JsonPath.string_at("$.openaiModelId"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="ANTHROPIC_API_KEY",
                                value=sfn.JsonPath.string_at("$.anthropicApiKey"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="OPENAI_API_KEY",
                                value=sfn.JsonPath.string_at("$.openaiApiKey"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="BEDROCK_API_KEY",
                                value=sfn.JsonPath.string_at("$.bedrockApiKey"),
                            ),
                            sfn_tasks.TaskEnvironmentVariable(
                                name="BENCHMARK_RUNS",
                                value=sfn.JsonPath.string_at("$.benchmarkRuns"),
                            ),
                        ],
                    ),
                ],
                result_path=sfn.JsonPath.DISCARD,
            )

            presign_step = sfn_tasks.LambdaInvoke(
                self, f"Presign-{spec.name}",
                lambda_function=presign_fn,
                payload=sfn.TaskInput.from_object({
                    "key.$": "States.Format('{}/report.pdf', $$.Execution.Name)",
                }),
                payload_response_only=True,
                result_path="$.presigned",
            )

            success = sfn.Pass(
                self, f"Success-{spec.name}",
                parameters={
                    "benchmarkType.$": "$.benchmarkType",
                    "executionName.$": "$$.Execution.Name",
                    "presignedUrl.$": "$.presigned.url",
                    "expiresAtIso.$": "$.presigned.expiresAtIso",
                    "s3Uri.$": "$.presigned.s3Uri",
                },
            )

            branch = run_task.next(presign_step).next(success)
            choice.when(
                sfn.Condition.string_equals("$.benchmarkType", spec.name),
                branch,
            )

        choice.otherwise(sfn.Fail(
            self, "UnknownBenchmark",
            error="UnknownBenchmark",
            cause="benchmarkType input did not match any registered benchmark.",
        ))

        # Start with normalize step, then route to benchmark
        definition = normalize_step.next(choice)

        sfn.StateMachine(
            self, "BenchmarkStateMachine",
            definition_body=sfn.DefinitionBody.from_chainable(definition),
            timeout=Duration.minutes(90),
            tracing_enabled=True,
        )
