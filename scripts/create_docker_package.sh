#!/bin/bash
# Create Docker deployment package for RAG Learning Playground

echo "📦 Creating Docker deployment package..."

# Create package directory
PACKAGE_DIR="rag-playground-docker"
rm -rf $PACKAGE_DIR
mkdir -p $PACKAGE_DIR

# Copy essential files for Docker deployment
echo "📋 Copying essential files..."
cp Dockerfile $PACKAGE_DIR/
cp docker-compose.yml $PACKAGE_DIR/
cp .dockerignore $PACKAGE_DIR/
cp requirements.txt $PACKAGE_DIR/
cp DOCKER_DEPLOYMENT.md $PACKAGE_DIR/

# Copy Python application files
echo "🐍 Copying application files..."
cp *.py $PACKAGE_DIR/
# Remove any test or development files
rm -f $PACKAGE_DIR/enhanced_3d_viz.py 2>/dev/null

# Copy configuration files
cp .env.example $PACKAGE_DIR/ 2>/dev/null || echo "No .env.example found"

# Create a simple README for the package
cat > $PACKAGE_DIR/README.md << 'EOF'
# RAG Learning Playground - Docker Package

## Quick Start

1. **Prerequisites**: Install Docker and Docker Compose
2. **Deploy**: Run `docker-compose up --build`
3. **Access**: Open http://localhost:8501

## Full Documentation

See `DOCKER_DEPLOYMENT.md` for complete deployment instructions.

## Configuration

1. Copy `.env.example` to `.env` (if available)
2. Add your API keys to the `.env` file
3. Restart the container: `docker-compose restart`

That's it! 🚀
EOF

# Create archive
echo "📦 Creating archive..."
tar -czf rag-playground-docker.tar.gz $PACKAGE_DIR/

echo "✅ Docker package created successfully!"
echo "📁 Package folder: $PACKAGE_DIR/"
echo "📦 Archive: rag-playground-docker.tar.gz"
echo ""
echo "🚀 To deploy on another machine:"
echo "   1. Copy rag-playground-docker.tar.gz to target machine"
echo "   2. Extract: tar -xzf rag-playground-docker.tar.gz"
echo "   3. Deploy: cd $PACKAGE_DIR && docker-compose up --build"