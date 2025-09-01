# RAG Learning Playground - Docker Deployment

## Quick Start

### Prerequisites
- Docker installed on your system
- Docker Compose (usually included with Docker Desktop)

### 1. Build and Run

```bash
# Clone or copy the project files to your target machine
# Then run:

docker-compose up --build
```

The application will be available at: http://localhost:8501

### 2. Alternative: Manual Docker Commands

```bash
# Build the image
docker build -t rag-learning-playground .

# Run the container
docker run -d \
  --name rag-playground \
  -p 8501:8501 \
  -v rag_data:/app/data \
  rag-learning-playground
```

## Configuration

### Environment Variables
You can customize the application by setting environment variables:

```bash
# In docker-compose.yml, add to environment section:
environment:
  - OPENAI_API_KEY=your_openai_key_here
  - ANTHROPIC_API_KEY=your_anthropic_key_here
```

### Persistent Data
- Vector database and embeddings are stored in the `rag_data` volume
- Data persists between container restarts

## Management Commands

```bash
# View logs
docker-compose logs -f

# Stop the application
docker-compose down

# Restart
docker-compose restart

# Update and rebuild
docker-compose down
docker-compose up --build

# Clean up (removes data!)
docker-compose down -v
```

## Production Considerations

### Security
- The container runs as non-root user (appuser)
- Only necessary ports are exposed
- No sensitive data in the image

### Performance
- Multi-stage build for smaller image size
- Optimized Python dependencies installation
- Health checks for container monitoring

### Monitoring
- Built-in health checks
- Streamlit metrics available at `/_stcore/health`

## Troubleshooting

### Container won't start
```bash
# Check logs
docker-compose logs rag-playground

# Check if port is available
netstat -tulpn | grep 8501
```

### Out of memory
```bash
# Add memory limits to docker-compose.yml
services:
  rag-playground:
    # ... other config
    deploy:
      resources:
        limits:
          memory: 2G
        reservations:
          memory: 1G
```

### Data persistence issues
```bash
# Check volume
docker volume ls
docker volume inspect rag-learning-playground_rag_data
```

## File Structure for Deployment

```
your-deployment-folder/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
├── app.py
├── config.py
├── vector_store.py
├── document_processor.py
├── embedding_manager.py
├── llm_providers.py
└── DOCKER_DEPLOYMENT.md
```

## API Keys Setup

1. Create a `.env` file in your deployment folder:
```bash
OPENAI_API_KEY=your_openai_api_key_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here
```

2. Update docker-compose.yml to use the .env file:
```yaml
services:
  rag-playground:
    # ... other config
    env_file:
      - .env
```

That's it! Your RAG Learning Playground is now running in Docker. 🐳