# Docker Operations Runbook

This runbook covers building, starting, verifying, troubleshooting, and cleaning
up the Text2SQL backend and its Redis and Qdrant dependencies.

Run all commands from the repository root:

```bash
cd /home/mohitk/workspace/distribution_db_chatbot_ai
```

## Service layout

| Service | Container | Address | Purpose |
| --- | --- | --- | --- |
| Backend | `distribution-db-chatbot` | `http://localhost:8000` | Text2SQL API |
| Redis | `redington-redis` | `redis://localhost:6379/0` | Filter-value and alias caches |
| Qdrant | `redington-qdrant` | `http://localhost:6333` | Example/vector retrieval |

All three services must be running. The backend uses host networking because
`.env` points to Redis and Qdrant through `localhost`.

## Prerequisites

1. Create `.env` from `.env.example` and configure Gemini, Snowflake, Redis,
   Qdrant, JWT, and other required settings.
2. If Google credentials are used, place the service account file at
   `credentials/service-account.json`.
3. Confirm available disk space before building:

```bash
df -h /
```

## Start Redis from scratch

Create a persistent Redis container:

```bash
sudo docker run -d \
  --name redington-redis \
  --network host \
  -v redington-redis-data:/data \
  --restart unless-stopped \
  redis:7-alpine \
  redis-server --appendonly yes
```

Verify Redis:

```bash
sudo docker exec redington-redis redis-cli ping
```

The expected response is `PONG`.

If Docker reports that the container name is already in use, do not create a
second container. Start and test the existing container:

```bash
sudo docker start redington-redis
sudo docker exec redington-redis redis-cli ping
```

Inspect Redis logs when it does not start:

```bash
sudo docker ps -a --filter name=redington-redis
sudo docker logs --tail 100 redington-redis
```

## Start or verify Qdrant

The existing deployment uses `redington-qdrant`. Check it before starting the
backend:

```bash
sudo docker ps -a --filter name=redington-qdrant
curl http://localhost:6333/healthz
```

If the container exists but is stopped:

```bash
sudo docker start redington-qdrant
```

Do not delete the Qdrant container or its volume unless the vector data has
been reviewed and backed up.

## Build the backend image

```bash
sudo docker build -t distribution-db-chatbot:latest .
```

The legacy-builder deprecation message is a warning, not a build failure. A
successful build ends with messages similar to:

```text
Successfully built <image-id>
Successfully tagged distribution-db-chatbot:latest
```

Do not replace the running backend unless the new image builds successfully.

## Start the backend

```bash
sudo docker run -d \
  --name distribution-db-chatbot \
  --network host \
  --env-file .env \
  -v "$PWD/data:/app/data" \
  -v "$PWD/credentials:/app/credentials:ro" \
  --restart unless-stopped \
  distribution-db-chatbot:latest
```

The `data` bind mount preserves Chroma data, vector data, schemas, and chat
history outside the backend container. Credentials are mounted read-only.

## Start the backend with settings from AWS Secrets Manager

Use this instead of `--env-file` when the settings are in AWS Secrets Manager and
the VM's IAM role can read them. Images built by the Docker workflow already
contain the secret's ARN, so no settings need to be passed; images built on the
server need `--build-arg APP_SECRETS_NAME=<ARN>` or `-e APP_SECRETS_NAME=<ARN>`.
See section 6.1 of `ARCHITECTURE.md` for the format and the IAM policy.

```bash
sudo docker run -d   --name distribution-db-chatbot   --network host   -e APP_SECRETS_NAME=arn:aws:secretsmanager:eu-west-1:354918382818:secret:dsa-AI-chatbot-dev-Y1ER0O   -v "$PWD/data:/app/data"   -v "$PWD/credentials:/app/credentials:ro"   --restart unless-stopped   distribution-db-chatbot:latest
```

Check the logs for `Loaded N settings from AWS secret`. If the secret cannot be
read, the backend stops at startup and logs the reason. Test the role from the
VM with:

```bash
aws secretsmanager describe-secret --secret-id <ARN> --region eu-west-1
```

Use `describe-secret`, not `get-secret-value`, so the values are not printed.

## Safe redeploy (recommended)

`scripts/deploy.sh` replaces the backend container without risking the SQLite
data (chat history, user profiles, usage analytics). Run it from the repository
root:

```bash
DRY_RUN=1 DOCKER="sudo docker" bash scripts/deploy.sh   # shows every step, changes nothing
DOCKER="sudo docker" bash scripts/deploy.sh
```

It:

1. Refuses to run if `./data` is missing, because the database lives there.
2. Builds the new image while the old container keeps serving users. A failed
   build leaves the old container untouched.
3. Stops the old container with a 60-second grace period, so running chats
   finish and usage analytics are flushed. Anything not yet written is kept in
   `analytics_journal/` and replayed by the new container.
4. Backs up every `.db` file in `./data` to `data/backups/<timestamp>/`,
   checks the copies, and keeps the newest 7.
5. Starts the new container with the same `data` and `credentials` mounts.
6. Waits for `/health`. If the new container does not become healthy, it puts
   the old container back and exits with an error.

Settings (all optional, set before the command):

| Variable | Default | Use |
| --- | --- | --- |
| `DOCKER` | `docker` | `"sudo docker"` on the VM |
| `IMAGE_SOURCE` | `build` | `pull` to use an image from the registry, `none` to use `IMAGE` as is |
| `IMAGE` | `distribution-db-chatbot:latest` | Image to run, e.g. `ghcr.io/...:development` with `IMAGE_SOURCE=pull` |
| `ENV_FILE` | empty | `.env` when settings come from a file instead of AWS Secrets Manager |
| `APP_SECRETS_NAME` | empty | Secret ARN, if the image was not built with it |
| `EXTRA_RUN_ARGS` | empty | Any other `docker run` options the current container uses |
| `KEEP_BACKUPS` | `7` | Number of backups to keep |
| `STOP_TIMEOUT` | `60` | Seconds for running chats to finish |

Before the first use, compare the dry-run `docker run` line with the command
that started the current container (`sudo docker inspect distribution-db-chatbot`)
and add anything missing with `EXTRA_RUN_ARGS`.

The container also refuses to start when the database folder is not on a
mounted volume, and logs `Refusing to start: ... is not on a mounted volume`.
This prevents a run without `-v "$PWD/data:/app/data"` from silently losing the
data on the next redeploy. Set `ALLOW_EPHEMERAL_DATA=1` only for throwaway tests.

## Rebuild and replace the backend

Build first, then replace only the backend container:

```bash
sudo docker build -t distribution-db-chatbot:latest .
sudo docker rm -f distribution-db-chatbot

sudo docker run -d \
  --name distribution-db-chatbot \
  --network host \
  --env-file .env \
  -v "$PWD/data:/app/data" \
  -v "$PWD/credentials:/app/credentials:ro" \
  --restart unless-stopped \
  distribution-db-chatbot:latest
```

Removing the backend container does not remove the bind-mounted application
data. Do not remove Redis or Qdrant during a backend replacement.

## Restart all existing services

Start dependencies before restarting the backend:

```bash
sudo docker start redington-redis
sudo docker start redington-qdrant
sudo docker restart distribution-db-chatbot
```

## Verify the complete deployment

```bash
sudo docker ps --filter name=redington
sudo docker ps --filter name=distribution-db-chatbot
sudo docker exec redington-redis redis-cli ping
curl http://localhost:6333/healthz
curl -I http://localhost:8000/api/chatbot/docs
```

A healthy deployment has these characteristics:

- All three containers have an `Up` status.
- Redis returns `PONG`.
- Qdrant responds on port 6333.
- The backend documentation endpoint returns `HTTP 200`.
- Backend logs show `Snowflake connection ready`.
- Backend logs show Redis filter-cache initialization without connection errors.
- Backend logs show Qdrant example retrieval using `http://localhost:6333`.
- All Gunicorn workers report `Application startup complete`.

The API documentation is available at:

```text
http://<server-ip>:8000/api/chatbot/docs
```

Port 8000 must be permitted by the host firewall or cloud security group for
remote access.

## Logs and common operations

```bash
# Recent backend logs
sudo docker logs --tail 100 distribution-db-chatbot

# Only logs produced during the last two minutes
sudo docker logs --since 2m distribution-db-chatbot

# Follow backend logs
sudo docker logs -f distribution-db-chatbot

# Restart the backend
sudo docker restart distribution-db-chatbot

# Stop the backend
sudo docker stop distribution-db-chatbot

# Show all containers and writable-layer sizes
sudo docker ps -a --size
```

## Redis connection refused

An error like the following means Redis was unavailable when a backend worker
or cache refresh tried to connect:

```text
Error 111 connecting to localhost:6379. Connection refused
```

Recover in this order:

```bash
sudo docker start redington-redis
sudo docker exec redington-redis redis-cli ping
sudo docker restart distribution-db-chatbot
sleep 10
sudo docker logs --since 30s distribution-db-chatbot
```

After the backend starts without new Redis errors, retry the filter-cache
refresh. Old connection errors remain in the full container log, so use
`--since` to distinguish current errors from historical ones.

## Container-name conflict

This message means a container already exists, even if it is stopped:

```text
Conflict. The container name is already in use
```

Inspect it before deciding what to do:

```bash
sudo docker ps -a --filter name=<container-name>
sudo docker logs --tail 100 <container-name>
```

Start a valid stopped container with `sudo docker start <container-name>`. Only
remove it when intentionally replacing that specific container.

## Disk usage and cleanup

Check filesystem and Docker usage:

```bash
df -hT
sudo du -x -h --max-depth=1 / | sort -h
sudo du -x -h --max-depth=1 /home | sort -h
sudo du -x -h --max-depth=1 /var | sort -h
sudo docker system df -v
sudo docker ps -a --size
```

Docker stores image and container layers under `/var/lib/docker/overlay2`.
Never manually delete files from that directory.

Standard cleanup of unused Docker objects:

```bash
sudo docker system prune
```

Review the proposed removal list before confirming. Avoid
`docker system prune -a --volumes` unless unused images and persistent volumes
have been carefully reviewed and backed up.

Other common space consumers on this server include per-user VS Code Server
installations under `~/.vscode-server`. Do not remove another user's active
server installation without coordinating with that user.

## Persistence and destructive-operation warnings

- Redis persists data in the `redington-redis-data` Docker volume.
- Qdrant uses its existing linked Docker volume for vector data.
- The backend persists project data through `$PWD/data:/app/data`.
- The backend credentials directory is mounted read-only.
- `docker rm -f distribution-db-chatbot` removes only the backend container when
  the mounts above are used.
- Do not use `--volumes`, remove Qdrant volumes, or delete `overlay2` manually
  unless data loss is intended and backups have been verified.
